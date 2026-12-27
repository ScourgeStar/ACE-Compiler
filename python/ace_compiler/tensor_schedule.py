"""Explain a tensor schedule before compilation, using the runtime's dispatch grid."""

import re

from .auto_plan import DEFAULT_L2_BYTES, plan_tensor_projections
from .prefill import apply_ffn_grid_layout, execution_grid, grid_layout, hybrid_tensor_plan
from .stage_profile import (BUCKET_ROWS, mlir_projection_functions, parse_mlir_access_profiles,
                            projection_movement)


def projection_layout(p):
    """The shared panel32 ABI and the expected schedule of one auto-planned worker."""
    m, n, k = p["local_m"], p["local_n"], p["local_k"]
    kb, nb = p["k_block"], p["n_block"] or n
    repacks = (n + nb - 1) // nb
    span = 32 * kb * p["a_pack_cols"]
    return dict(shape_m=m, shape_n=n, shape_k=k, tile_m_blocks=m // 16, tile_n_blocks=2,
                k_block=kb, k_splits=(k + kb - 1) // kb, use_n_block=bool(p["n_block"]),
                n_block=nb, n_blocks=repacks, apack_repacks=repacks, apack_bytes=span,
                l2_working_set_bytes=span + 4 * m * nb + 64 * kb, flops=2 * m * n * k)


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


def verify_tensor_lowering(cfg, plan, tp, ftp, variants, *, auto_spec=None, align_apack=False):
    """Check all 21 variants, including those unused by the profile thread count."""
    if set(variants) != set(BUCKET_ROWS):
        raise ValueError(f"expected all tensor MLIR variants {BUCKET_ROWS}")
    grid = hybrid_tensor_plan(cfg, tp, ftp)
    target = auto_spec["l2_bytes"] if auto_spec else DEFAULT_L2_BYTES
    for m, text in variants.items():
        kernels = parse_mlir_access_profiles(text, require_movement=True)
        bodies = dict(mlir_projection_functions(text))
        for name, s in kernels.items():
            func = f"tensor_m{m}_{name}_proj"
            if s["func"] != func:
                raise ValueError(f"expected @{func}, got @{s['func']}")
            body = bodies[func]
            n = grid["local_widths"].get(name, cfg["hidden_size"])
            k = grid["k_splits"].get(name, cfg["hidden_size"])
            bias = cfg["qkv_bias"] and name in ("q", "k", "v")
            expected = dict(shape_m=m, shape_n=n, shape_k=k, flops=2 * m * n * k,
                            logical_read_bytes=2 * k * (m + n) + (4 * n if bias else 0),
                            logical_write_bytes=m * n * (2 if name == "v" else 4),
                            kv_publish_bytes=2 * m * n if name == "v" else 0,
                            ddr_channel_mask=plan["prefill_channel_mask"])
            if auto_spec:
                p = auto_spec["by_local_m"][str(m)][name]
                expected.update(projection_layout(p))
                pad = p["anti_alias_pad"]
            else:
                pad = True
            for key, value in expected.items():
                if s[key] != value:
                    raise ValueError(f"@{func} {key}={s[key]}, expected {value}")
            if min(s["dram_read_bytes"], s["dram_write_bytes"]) <= 0:
                raise ValueError(f"@{func} invalid access profile")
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
            if (weight not in signature or ("{ace.bias}" in signature) != bias
                    or ("{ace.kv_out}" in signature) != (name == "v")
                    or ("ace.kv_fused = true" in body) != (name == "v")):
                raise ValueError(f"@{func} panel32 view or epilogue mismatch")
            cols = m // 16 + int(pad)
            alignment = "{alignment = 64 : i64} " if align_apack else ""
            pack = f"{alignment}: memref<{s['k_block']//2}x{cols}x32xbf16>"
            if re.findall(r"memref\.alloca\(\) ([^\n]+)", body) != [pack]:
                raise ValueError(f"@{func} expected one activation scratch allocation {pack}")
            _check_outer_loops(func, body, s)


def dispatched_projections(spec, grid):
    """Select exactly the local kernels used under this epoch's worker allocation."""
    for name in ("q", "k", "v", "o", "gate", "up", "down"):
        if name in ("gate", "up", "down"):
            workers = grid.get("ffn_active_threads", grid["active_threads"])
            degree = spec["tp_ffn"]
        else:
            workers = grid["active_threads"]
            degree = spec["tp_attn"]
        if workers < degree or workers % degree or grid["padded_rows"] % (workers // degree):
            raise ValueError(f"invalid Prefill worker grid for {name}")
        m = grid["padded_rows"] // (workers // degree)
        if m not in BUCKET_ROWS:
            raise ValueError(f"unsupported local row count {m} for {name}")
        yield name, workers, spec["by_local_m"][str(m)][name]


def explain_tensor_plan(cfg, tp, ffn_tp=None, *, mode="auto", l2_bytes=DEFAULT_L2_BYTES,
                        prefill_threads=None, valid_rows=None):
    """Predict packing work for one layer, without invoking a compiler or simulator."""
    ftp = tp if ffn_tp is None else ffn_tp
    spec = plan_tensor_projections(cfg, tp, ftp, mode=mode, l2_bytes=l2_bytes)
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
        totals = dict(extra_pack_payload_bytes=0, partial_c_bytes=0, pack_matrix_mov=0,
                      avoided_pack_matrix_mov_vs_n256=0)
        for name, workers, p in dispatched_projections(spec, grid):
            m = p["local_m"]
            s = projection_layout(p)
            movement = projection_movement(s)
            # One 16x32 BF16 transpose has 1 tilezero, 16 inserts and 16 extracts.
            # The comparator changes only N striping, with K and the grid held fixed.
            moves = (m // 16) * (p["local_k"] // 32) * 33 * workers
            counts = dict(
                extra_pack_payload_bytes=workers * 2 * movement["a_extra_bytes"],
                partial_c_bytes=workers * movement["partial_c_bytes"],
                pack_matrix_mov=moves * s["apack_repacks"],
                avoided_pack_matrix_mov_vs_n256=moves * (p["candidate_strips"] - s["apack_repacks"]),
            )
            for key in totals:
                totals[key] += counts[key]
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
                            totals=totals, projections=projections))
    return dict(source="static_plan", scope="one layer, one chunk, loop accesses before caching",
                mode=spec["mode"], tp_attn=tp, tp_ffn=ftp, prefill_threads=threads,
                l2_bytes=l2_bytes, l2_budget_divisor=spec["l2_budget_divisor"], buckets=buckets)
