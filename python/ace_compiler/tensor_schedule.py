"""Explain a tensor schedule before compilation, using the runtime's dispatch grid."""

import re

from .auto_plan import DEFAULT_L2_BYTES, plan_tensor_projections
from .prefill import apply_ffn_grid_layout, execution_grid, grid_layout, hybrid_tensor_plan
from .stage_profile import (BUCKET_ROWS, compute_candidate3b_k_block, mlir_projection_functions,
                            parse_mlir_access_profiles, projection_movement)


def projection_layout(p, *, tile_n_blocks=2):
    """The shared panel32 ABI and the expected schedule of one worker."""
    m, n, k = p["local_m"], p["local_n"], p["local_k"]
    kb, nb = p["k_block"], p["n_block"] or n
    repacks = (n + nb - 1) // nb
    span = 32 * kb * p["a_pack_cols"]
    return dict(shape_m=m, shape_n=n, shape_k=k, tile_m_blocks=m // 16, tile_n_blocks=tile_n_blocks,
                k_block=kb, k_splits=(k + kb - 1) // kb, use_n_block=bool(p["n_block"]),
                n_block=nb, n_blocks=repacks, apack_repacks=repacks, apack_bytes=span,
                l2_working_set_bytes=span + 4 * m * nb + 32 * tile_n_blocks * kb, flops=2 * m * n * k)


def _manual_layout(plan, name, m, n, k):
    """Reconstruct the requested manual schedule before consulting the emitted attributes."""
    single = plan.get("tensor_prefer_single_k", False)
    strip = plan.get("tensor_n_block", 256)
    if type(single) is not bool or type(strip) is not int or strip not in (0, 256):
        raise ValueError("invalid manual tensor schedule")
    kb = compute_candidate3b_k_block(m, k, is_kv_proj=name == "v", prefer_single_k=single)
    nb = strip if kb < k and n > strip and name != "v" else 0
    grouped = "tensor_panel32_groups" in plan
    group = next(g for g in (4, 2, 1) if m // 16 * 2 * g <= 8 and n % (32 * g) == 0) if grouped else 1
    p = dict(local_m=m, local_n=n, local_k=k, k_block=kb, n_block=nb, a_pack_cols=m // 16 + 1)
    layout = projection_layout(p, tile_n_blocks=2 * group)
    if grouped:
        layout["panel32_group"] = group
    return layout


def _modeled_bytes(s, capacity):
    """Recheck ACEAccessProfileEmission's spill arithmetic against the selected schedule."""
    m, n, k = s["shape_m"], s["shape_n"], s["shape_k"]
    partial = 4 * m * n * (s["k_splits"] - 1) if s["l2_working_set_bytes"] > capacity else 0
    a_bytes = 2 * m * k
    excess = a_bytes + 4 * m * s["n_block"] + s["apack_bytes"] - capacity
    rescans = (s["apack_repacks"] - 1) * min(a_bytes, max(0, excess))
    return dict(dram_read_bytes=s["logical_read_bytes"] + partial + rescans,
                dram_write_bytes=s["logical_write_bytes"] + partial)


def _check_outer_loops(func, body, s):
    """Resolve SSA constants in the actual M, optional N and main K loops."""
    k, kb = s["shape_k"], s["k_block"]
    expected = [(0, s["shape_m"], s["shape_m"])]
    if s["use_n_block"]:
        expected.append((0, s["shape_n"], s["n_block"]))
    expected.append((0, k - k % kb, kb))
    constants, loops = {}, []
    for line in body.splitlines():
        const = re.match(r"\s*(%\w+) = arith.constant (\d+) : index", line)
        if const:
            constants[const[1]] = int(const[2])
        loop = re.match(r"\s*scf.for %\w+ = (%\w+) to (%\w+) step (%\w+)", line)
        if loop:
            loops.append(tuple(constants.get(v) for v in loop.groups()))
            if len(loops) == len(expected):
                break
    if loops != expected:
        raise ValueError(f"@{func} M/N/K loops {loops}, expected {expected}")
    # Static K tails get their own transpose body after the main loop.
    if body.count('"ace.tilemovcol_insert"') != 1 + int(k % kb != 0):
        raise ValueError(f"@{func} missing or unexpected transpose body for K tail")


def _sibling_layout(m, name, widths, k, auto_spec):
    """The emitter uses V's K block for QKV and Gate's for Gate+Up, with no N strip."""
    kv = name == "qkv"
    if auto_spec is not None:
        local = auto_spec["by_local_m"][str(m)]
        kb, pad = local["v" if kv else "gate"]["k_block"], local["q"]["anti_alias_pad"]
    else:
        kb, pad = compute_candidate3b_k_block(m, k, is_kv_proj=kv), m != 16
    spec = dict(local_m=m, local_k=k, local_n=sum(widths), n_block=0,
                k_block=kb, a_pack_cols=m // 16 + int(pad))
    return projection_layout(spec), pad


def _check_sibling_signature(func, body, m, k, widths, bias, kv):
    """Validate each assembled panel and corresponding host-visible output."""
    signature = body.split(")", 1)[0]
    for j, width in enumerate(widths):
        weight = f"memref<{width//32}x{k//2}x2x32xbf16> {{ace.weights_vnni2_{j}}}"
        bias_arg = f"memref<{width}xf32> {{ace.bias_{j}}}"
        if signature.count(weight) != 1 or (bias_arg in signature) != bias:
            raise ValueError(f"@{func} invalid sibling {j} panel32 weight or bias")
    marks = {
        "ns": ("64", widths),
        "bias_flags": ("32", [int(bias)] * len(widths)),
        "kv_flags": ("32", [0] * (len(widths) - 1) + [int(kv)]),
    }
    for key, (bits, values) in marks.items():
        actual = re.findall(r"\bace\.sibling_" + key + r" = array<i" + bits + r": ([\d, ]+)>", body)
        if actual != [", ".join(map(str, values))]:
            raise ValueError(f"@{func} incorrect sibling {key}")
    if (f"ace.sibling_ways = {len(widths)} : i32" not in body
            or (f"memref<{m*widths[-1]}xbf16> {{ace.kv_out}}" in signature) != kv):
        raise ValueError(f"@{func} inconsistent sibling count or V output")


def verify_tensor_lowering(cfg, plan, tp, ftp, variants, *, auto_spec=None, align_apack=False):
    """Check base and sibling variants, including buckets unused by the current grid."""
    if set(variants) != set(BUCKET_ROWS):
        raise ValueError(f"expected all tensor MLIR variants {BUCKET_ROWS}")
    grid = hybrid_tensor_plan(cfg, tp, ftp)
    target = auto_spec["l2_bytes"] if auto_spec else DEFAULT_L2_BYTES
    groups = {}
    fusion_cfg = plan.get("compiler_plan", {}).get("prefill", {}).get("fusion", {})
    siblings = {"qkv": ("q", "k", "v"), "gate_up": ("gate", "up")}
    for m, text in variants.items():
        kernels = parse_mlir_access_profiles(text, require_movement=True, include_fused=True)
        if ("qkv" in kernels) != bool(fusion_cfg.get("sibling_shared_apack", False)):
            raise ValueError(f"M={m} sibling kernels disagree with the planned dispatch")
        bodies = dict(mlir_projection_functions(text))
        for name, s in kernels.items():
            func = f"tensor_m{m}_{name}_proj"
            if s["func"] != func:
                raise ValueError(f"expected @{func}, got @{s['func']}")
            body = bodies[func]
            names = siblings.get(name, (name,))
            widths = [grid["local_widths"].get(key, cfg["hidden_size"]) for key in names]
            n = sum(widths)
            kv_width = widths[-1] if "v" in names else 0
            k = grid["k_splits"].get(name, cfg["hidden_size"])
            kv_fused_on = bool(fusion_cfg.get("kv_epilogue", True))
            bias_pre_on = bool(fusion_cfg.get("bias_residual_tile", True))
            bias = cfg["qkv_bias"] and name in ("q", "k", "v", "qkv")
            eff_bias = bias and bias_pre_on
            expected = dict(shape_m=m, shape_n=n, shape_k=k, flops=2 * m * n * k,
                            logical_read_bytes=2 * k * (m + n) + (4 * n if eff_bias else 0),
                            logical_write_bytes=m * n * 4 - (m * kv_width * 2 if kv_fused_on else 0),
                            kv_publish_bytes=2 * m * kv_width,
                            ddr_channel_mask=plan["prefill_channel_mask"])
            if name in siblings:
                layout, pad = _sibling_layout(m, name, widths, k, auto_spec)
                expected.update(layout)
                _check_sibling_signature(func, body, m, k, widths, bias, bool(kv_width))
            elif auto_spec:
                p = auto_spec["by_local_m"][str(m)][name]
                expected.update(projection_layout(p))
                pad = p["anti_alias_pad"]
            else:
                expected.update(_manual_layout(plan, name, m, n, k))
                pad = True
            if s.get("panel32_group") != expected.get("panel32_group"):
                raise ValueError(f"@{func} unexpected panel32 group")
            if "panel32_group" in expected:
                groups.setdefault(str(m), {})[name] = expected["panel32_group"]
            # The MLIR footprint sums all C outputs; only the widest sibling
            # is updated at once when deciding whether partial C can spill.
            active = dict(expected)
            active["l2_working_set_bytes"] -= 4 * m * (n - max(widths))
            expected.update(_modeled_bytes(active, target))
            for key, value in expected.items():
                if s[key] != value:
                    raise ValueError(f"@{func} {key}={s[key]}, expected {value}")
            if re.findall(r"\bace\.anti_alias_pad\s*=\s*(\w+)", body) != [str(pad).lower()]:
                raise ValueError(f"@{func} anti_alias_pad differs from schedule")
            capacities = re.findall(r"\bace\.l2_capacity_bytes\s*=\s*(\d+)", body)
            if capacities != ([] if target == DEFAULT_L2_BYTES else [str(target)]):
                raise ValueError(f"@{func} expected L2 capacity {target}")
            if any(int(v) != s["k_block"] for v in re.findall(r"\bace\.k_block\s*=\s*(-?\d+)", body)):
                raise ValueError(f"@{func} inconsistent K block in nested loops")
            # K-split views must retain the physical full-K panel pitch.
            pitch = grid["panel_stride_elements"].get(name)
            layout = f", strided<[{pitch}, 64, 32, 1]>" if pitch else ""
            signature = body.split(")", 1)[0]
            weight = f"memref<{n//32}x{k//2}x2x32xbf16{layout}> {{ace.weights_vnni2}}"
            if ((name not in siblings and (weight not in signature or ("{ace.bias}" in signature) != bias))
                    or ("{ace.kv_out}" in signature) != bool(kv_width)
                    or ("ace.kv_fused = true" in body) != (bool(kv_width) and kv_fused_on)
                    or ("ace.bias_residual_preseeded = true" in body) != eff_bias):
                raise ValueError(f"@{func} panel32 view or epilogue mismatch")
            cols = m // 16 + int(pad)
            alignment = "{alignment = 64 : i64} " if align_apack else ""
            pack = f"{alignment}: memref<{s['k_block']//2}x{cols}x32xbf16>"
            if re.findall(r"memref\.alloca\(\) ([^\n]+)", body) != [pack]:
                raise ValueError(f"@{func} expected one activation scratch allocation {pack}")
            _check_outer_loops(func, body, s)
    if plan.get("tensor_panel32_groups", {}) != groups:
        raise ValueError("recorded panel32 groups disagree with requested register grid")


def projection_grid(tp, ftp, grid, *, fused=False):
    """Return physical calls. The N dimension of a sibling already covers all its outputs."""
    names = ("qkv", "o", "gate_up", "down") if fused else ("q", "k", "v", "o", "gate", "up", "down")
    for name in names:
        if name in ("gate", "up", "gate_up", "down"):
            workers = grid.get("ffn_active_threads", grid["active_threads"])
            degree = ftp
        else:
            workers = grid["active_threads"]
            degree = tp
        if workers < degree or workers % degree or grid["padded_rows"] % (workers // degree):
            raise ValueError(f"invalid Prefill worker grid for {name}")
        m = grid["padded_rows"] // (workers // degree)
        if m not in BUCKET_ROWS:
            raise ValueError(f"unsupported local row count {m} for {name}")
        yield name, workers, m


def dispatched_projections(spec, grid):
    """Select exactly the local kernels used under this epoch's worker allocation."""
    for name, workers, m in projection_grid(spec["tp_attn"], spec["tp_ffn"], grid):
        yield name, workers, spec["by_local_m"][str(m)][name]


def physical_projections(plan, grid, *, tf=False, corun=False):
    """Resolve symbols for a verified auto-plan using the actual two worker grids.

    A single-variant bundle can run at a different thread count from its
    compiled profile. Use its verified blocking in that case. A joint dispatch
    must have a profile for every physical call, including its pipeline.
    """
    if tf and corun:
        raise ValueError("cannot select both tf and corun variants")
    fusion = plan.get("compiler_plan", {}).get("prefill", {}).get("fusion", {})
    fused = fusion.get("sibling_shared_apack", False)
    if corun:
        variant = plan["corun_prefill"]["corun_plan"]
        auto = variant["tensor_auto_plan"]
        eff_grid = dict(grid, active_threads=4, ffn_active_threads=4)
        suffix = "_corun"
        dual_key = "corun_prefill"
    else:
        variant = plan["joint_prefill"]["tf_plan"] if tf else plan
        auto = plan["tensor_auto_plan"]
        eff_grid = grid
        suffix = "_tf" if tf else ""
        dual_key = "corun_prefill" if "corun_prefill" in plan else "joint_prefill"
    for name, workers, m in projection_grid(auto["tp_attn"], auto["tp_ffn"], eff_grid, fused=fused):
        local = auto["by_local_m"][str(m)]
        base = local[{"qkv": "q", "gate_up": "gate"}.get(name, name)]
        symbol = f"tensor_m{m}{suffix}_{name}_proj"
        if fused:
            desc = next((stage["projections"][name]
                         for bucket in variant["stage_profile"]["buckets"]
                         if bucket["padded_m"] == eff_grid["padded_rows"] or dual_key not in plan
                         for stage in bucket["stages"].values()
                         if name in stage.get("projections", {}) and
                         stage["projections"][name]["shape_m"] == m), None)
            if desc is None and dual_key in plan:
                raise ValueError(f"joint dispatch has no compiled descriptor for {symbol}")
            if desc is None and name in ("qkv", "gate_up"):
                group = ("q", "k", "v") if name == "qkv" else ("gate", "up")
                desc, _ = _sibling_layout(m, name, [local[n]["local_n"] for n in group],
                                          base["local_k"], auto)
            desc = dict(desc or projection_layout(base), func=symbol)
        else:
            desc = projection_layout(base)
        yield name, symbol, workers, dict(desc, apack_stride_bytes=64 * base["a_pack_cols"])


def projection_instructions(s, bias):
    """Count one BF16 kernel invocation in the current LLVM ACE and gem5 op classes."""
    m, n, k = s["shape_m"], s["shape_n"], s["shape_k"]
    tiles = (m // 16) * (n // 16)
    splits = s["k_splits"]
    # One 16x32 transpose has a zero, 16 column inserts and 16 row reads.
    pack = (m // 16) * (k // 32) * 33 * s["apack_repacks"]
    # Each split initializes its tiles and exports 16 rows per tile.
    # V converts its final rows instead of exporting FP32 (same op class).
    output = tiles * 17 * splits
    preload = tiles * 16 * (splits - 1 + int(bias))
    return dict(matrix_op=m * n * k // 512, pack_matrix_mov=pack, output_matrix_mov=output,
                preload_matrix_mov=preload, release_matrix_mov=1, matrix_mov=pack + output + preload + 1)


def explain_tensor_plan(cfg, tp, ffn_tp=None, *, mode=None, l2_bytes=DEFAULT_L2_BYTES,
                        prefill_threads=None, valid_rows=None, l2_streaming_policy=None):
    """Predict packing work for one layer, without invoking a compiler or simulator."""
    ftp = tp if ffn_tp is None else ffn_tp
    if tp == 8:
        from .paired_gqa import explain_paired
        return explain_paired(cfg, ftp, prefill_threads, valid_rows, mode, l2_bytes, l2_streaming_policy)
    if l2_streaming_policy is not None:
        raise ValueError("L2 insertion policy requires paired TP8")
    spec = plan_tensor_projections(cfg, tp, ftp, mode="auto" if mode is None else mode, l2_bytes=l2_bytes)
    threads = max(2 * tp, ftp) if prefill_threads is None else prefill_threads
    layout = grid_layout(cfg, 2, tp, threads)
    apply_ffn_grid_layout(layout, cfg, tp, threads, ftp)
    layout["tail_tiles"] = True
    if valid_rows is not None and (type(valid_rows) is not int or not 1 <= valid_rows <= 64):
        raise ValueError("valid_rows must be in [1, 64] for one Prefill chunk")
    buckets = []
    for rows in BUCKET_ROWS if valid_rows is None else (valid_rows,):
        grid = execution_grid(layout, rows, 1)
        projections = {}
        totals = {}
        per_worker = [dict(matrix_op=0, matrix_mov=0) for _ in range(threads)]
        for name, workers, p in dispatched_projections(spec, grid):
            m = p["local_m"]
            s = projection_layout(p)
            movement = projection_movement(s)
            ops = projection_instructions(s, cfg["qkv_bias"] and name in ("q", "k", "v"))
            for index in range(workers):
                for key in per_worker[index]:
                    per_worker[index][key] += ops[key]
            # The comparator changes only N striping, with K and the grid held fixed.
            moves = ops["pack_matrix_mov"] * workers // s["apack_repacks"]
            counts = dict(
                extra_pack_payload_bytes=workers * 2 * movement["a_extra_bytes"],
                partial_c_bytes=workers * movement["partial_c_bytes"],
                avoided_pack_matrix_mov_vs_n256=moves * (p["candidate_strips"] - s["apack_repacks"]),
                **{key: workers * value for key, value in ops.items()},
            )
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
            projections[name] = dict(
                workers=workers, local_m=m, local_n=p["local_n"], local_k=p["local_k"],
                k_block=s["k_block"], k_splits=s["k_splits"], n_block=p["n_block"],
                effective_n=s["n_block"], packs_per_worker=s["apack_repacks"],
                apack_stride_bytes=64 * p["a_pack_cols"], apack_span_bytes=s["apack_bytes"],
                live_pack_payload_bytes=2 * m * s["k_block"], k_rule=p["k_rule"], n_rule=p["rule"],
                candidate_per_worker=dict(n256_packs=p["candidate_strips"],
                                          repack_span_bytes=p["repack_span_bytes"],
                                          repack_payload_bytes=p["repack_payload_bytes"],
                                          partial_c_upper_bound_bytes=p["partial_c_saved_bytes"]),
                all_workers=counts,
            )
        buckets.append(dict(valid_rows=rows, padded_m=grid["padded_rows"],
                            local_m_attn=projections["q"]["local_m"],
                            local_m_ffn=projections["gate"]["local_m"],
                            totals=totals, per_worker=per_worker, projections=projections))
    return dict(source="static_plan", scope="one layer, one chunk, loop accesses before caching",
                mode=spec["mode"], tp_attn=tp, tp_ffn=ftp, prefill_threads=threads,
                l2_bytes=l2_bytes, l2_budget_divisor=spec["l2_budget_divisor"], buckets=buckets)
