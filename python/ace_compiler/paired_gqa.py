"""Paired GQA TP8 lowering, common to ordinary model bundles and the window probes."""

from hashlib import sha256

from .auto_plan import DEFAULT_L2_BYTES, validate_tensor_grid
from .compile_target import target_for_build
from .p94_coopt import (_build_bucket_mlir, _derive_makespan_buckets, coopt_kernel_header,
                        committed_matrix_mov, compile_coopt_buckets)
from .stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from .tensor_link import verify_linked_projections
from .unified_plan import build_unified_compiler_plan

DEFAULT_POLICY = "streaming_bypass_brrip"
OPTIONS = dict(sibling_apack_fusion=True, paired_gqa_tp8=True, fused_gate_up_swiglu=True,
               frontend_coopt=True)
FLAGS = dict(ftp=8, d1_datapath=True, d3_loadbal=True, d4_cache=False)
ARTIFACTS = ("tensor_kernels.h", "model.o", "opt.mlir", "plan.h", "placement.h", "metadata.h",
             *(f"tensor_m{m}.{suffix}" for m in BUCKET_ROWS for suffix in ("mlir", "opt.mlir", "o")))


def _check(condition, message):
    if not condition:
        raise ValueError("paired_gqa_tp8: " + message)


def paired_target(cfg, placement, l2_bytes, policy):
    validate_tensor_grid(cfg, 8, 8, paired_gqa_tp8=True)
    _check(placement and placement.get("policy") == "shared", "shared placement required")
    _check(cfg["intermediate_size"] >= cfg["hidden_size"] and not cfg["intermediate_size"] % 512,
           "FFN must hold Q scratch and provide complete 64-column tails per shard")
    _check(l2_bytes == DEFAULT_L2_BYTES, "requires 512 KiB private L2")
    return target_for_build(cfg, placement, l2_bytes=l2_bytes, l2_ways=16,
                            l2_streaming_policy=DEFAULT_POLICY if policy is None else policy,
                            ddr_pim_arbitration="doorbell_dynamic_qos")


def _header(cfg):
    return coopt_kernel_header(cfg, BUCKET_ROWS, **FLAGS)


def _receipt(cfg, contract, profiles):
    d, width = cfg["hidden_size"], cfg["intermediate_size"] // 8
    bulk = 2048 if width >= 2048 else 0
    variants = contract["prefill"]["tensor_variants"]
    for m in BUCKET_ROWS:
        specs = variants["by_local_m"][str(m)]
        ffn = variants["fused_ffn_by_local_m"][str(m)]
        expect = {n: (p["local_n"], p["local_k"], p["k_block"]) for n, p in specs.items()}
        expect.update(qkv=(sum(specs[n]["local_n"] for n in ("q", "k", "v")), d, d),
                      gate_up=(2 * width, d, specs["gate"]["k_block"]),
                      down_c64=(64, width, specs["down"]["k_block"]),
                      gate_up_swiglu=(2 * width, d, ffn["k_block"]),
                      gate_up_swiglu_c64=(128, d, ffn["k_block"]))
        if bulk:
            expect["gate_up_swiglu_c512"] = (2 * bulk, d, ffn["k_block"])
        _check(profiles[m].keys() == expect.keys(), f"M{m} projection inventory differs")
        for name, (n, k, kb) in expect.items():
            p = profiles[m][name]
            _check((p["func"], p["shape_m"], p["shape_n"], p["shape_k"], p["k_block"],
                    p["k_splits"], p["ddr_channel_mask"]) ==
                   (f"tensor_m{m}_{name}_proj", m, n, k, kb, (k + kb - 1) // kb, 15),
                   f"M{m} {name} lowering differs from the compiler plan")
            _check(p.get("k_accum_split", False) == (m == 16),
                   f"M{m} {name} parity accumulation differs from the front-end schedule")
            if name.startswith("gate_up_swiglu"):
                _check(p["out_cols"] * 2 == n and
                       p["l2_streaming_bypass"] == ffn["l2_streaming_bypass_attr"],
                       f"M{m} {name} cache policy or width differs")
        whole = profiles[m]["gate_up_swiglu"]
        winner = ffn["winner_metrics"]
        _check(all(whole[k] == winner[k] for k in
                   ("n_block", "n_stripes", "apack_calls", "apack_bytes", "active_scratch_bytes",
                    "resident_reuse_bytes", "partial_sum_bytes")) and
               whole["est_matrix_mov"] == winner["matrix_mov_per_worker"],
               f"M{m} fused FFN packing or data movement differs")
    buckets = _derive_makespan_buckets(cfg, BUCKET_ROWS, profiles, tp=8, ftp=8,
                                      d1_datapath=True, d3_loadbal=True)
    return dict(version=1, compiler_plan_sha256=contract["sha256"], default_qos=0,
                ffn_width=width, bulk_cols=bulk, tails_per_worker=(width-bulk)//64,
                dispatch=["qkv", "o", "gate_up_swiglu", "down"], makespan_buckets=buckets,
                profiles={str(m): profiles[m] for m in BUCKET_ROWS})


def compile_paired(cfg, out, ace_opt, plan):
    contract = plan["compiler_plan"]
    results, profiles = compile_coopt_buckets(cfg, out, ace_opt, BUCKET_ROWS, contract,
                                              tp=8, d2_frontend=True, align_apack=True, **FLAGS)
    (out / "tensor_kernels.h").write_text(_header(cfg), encoding="ascii")
    plan["tensor_auto_plan"] = contract["prefill"]["tensor_variants"]
    plan["paired_gqa_lowering"] = _receipt(cfg, contract, profiles)
    return [out / (r["stem"] + ".o") for r in results]


def verify_paired(bundle, cfg, plan, manifest):
    _check(manifest.get("paired_gqa_version") == 1 and manifest.get("fast_runtime") is True
           and manifest.get("tensor_parallel") == manifest.get("ffn_tensor_parallel", 8) == 8
           and not any(k in plan for k in ("joint_prefill", "corun_prefill", "tensor_lowering",
                                          "deployment", "decode_micro_batch", "lm_head")),
           "incompatible runtime or missing paired receipt")
    for name in ARTIFACTS:
        f = bundle / name
        _check(f.is_file() and sha256(f.read_bytes()).hexdigest() == manifest["sha256"].get(name),
               f"artifact mismatch: {name}")
    placement, target = plan["placement"], plan["compile_target"]
    machine = paired_target(cfg, placement, target["l2_bytes"], target["l2_streaming_policy"])
    contract = build_unified_compiler_plan(cfg, machine, placement, tensor_parallel=8,
                                            ffn_tensor_parallel=8, tensor_auto_mode="balanced", **OPTIONS)
    _check(machine.as_dict() == target and contract == plan["compiler_plan"],
           "cannot reproduce target or compiler plan")
    _check((bundle / "tensor_kernels.h").read_text() == _header(cfg), "kernel table differs")
    profiles = {}
    for m in BUCKET_ROWS:
        source = _build_bucket_mlir(cfg, m, tp=8, unified_plan=contract, **FLAGS)
        _check((bundle / f"tensor_m{m}.mlir").read_text() == source, f"M{m} input MLIR differs")
        profiles[m] = parse_mlir_access_profiles((bundle / f"tensor_m{m}.opt.mlir").read_text(),
                                                  include_fused=True)
    _check(_receipt(cfg, contract, profiles) == plan.get("paired_gqa_lowering"),
           "cannot reproduce paired lowering from optimized MLIR")
    return verify_linked_projections(bundle, fused=True, paired_width=cfg["intermediate_size"] // 8)


def paired_work(execution, width, *, receipt=None, workers=8):
    """Reconstruct physical work from observed splits and the worker executing each tail."""
    layers = dict.fromkeys(BUCKET_ROWS, 0)
    for event, (begin, end) in zip(execution["events"], execution["layer_ranges"], strict=True):
        if event[1]:
            layers[16 if event[3] <= 16 else 32 if event[3] <= 32 else 64] += end - begin
    buckets = execution.get("tp8_buckets")
    stolen = execution.get("tp8_stolen")
    _check(isinstance(buckets, list) and len(buckets) == 3 and type(stolen) is int,
           "missing dispatch counters")
    tails = (width - (2048 if width >= 2048 else 0)) // 64
    callbacks = 6 * sum(layers.values())
    min_stolen = total_tails = 0
    delta = [0] * workers
    ops, mov = [0] * workers, [0] * workers
    for i, (m, obs) in enumerate(zip(BUCKET_ROWS, buckets, strict=True)):
        split, calls = obs.get("split"), obs.get("tail_calls")
        _check(obs.get("padded_m") == m and type(split) is int and 0 <= split <= layers[m]
               and isinstance(calls, list) and len(calls) == 8
               and all(type(n) is int and n >= 0 for n in calls)
               and sum(calls) == 8 * tails * split, f"M{m} FFN tail work mismatch")
        min_stolen += sum(max(n - tails * split, 0) for n in calls)
        total_tails += sum(calls)
        callbacks += calls[0] - (split if width < 2048 else 0)
        if receipt is not None:
            b = receipt["makespan_buckets"][i]
            p = receipt["profiles"][str(m)]
            one_tail = committed_matrix_mov(p["gate_up_swiglu_c64"])
            total_mov = layers[m] * b["committed_matrix_mov_whole_1l"] + split * b["extra_matrix_mov_per_split_layer"]
            d = p["q"]["shape_k"]
            matrices = d * (2 * d + 16 * p["k"]["shape_n"] + 24 * width)
        for core, count in enumerate(calls):
            diff = count - tails * split
            delta[core] += m * diff
            if receipt is not None:
                mov[core] += total_mov // 8 + diff * one_tail
                ops[core] += m * layers[m] * matrices // (8 * 512) + m * diff * 128 * d // 512
    _check(min_stolen <= stolen <= total_tails, "impossible tail transfer count")
    result = dict(callbacks=callbacks, row_tail_delta=delta)
    if receipt is not None:
        result.update(totals=dict(matrix_op=sum(ops), matrix_mov=sum(mov)),
                      per_core=dict(matrix_op=ops, matrix_mov=mov))
    return result


def gem5_options(layout):
    policy = layout.get("l2_streaming_policy")
    _check(policy in (DEFAULT_POLICY, "lru"), "missing or invalid L2 insertion policy")
    _check(layout.get("tensor_l2_bytes") == DEFAULT_L2_BYTES and layout.get("private_l2")
           and layout.get("num_cores") == 9 and layout.get("decode_thread")
           and layout.get("prefill_threads") == 8 and layout.get("pim_channels") == 4
           and layout.get("memory_map") == "shared_ddr" and layout.get("pim_detail")
           and layout.get("pim_cacheable_io") and layout.get("pim_quantum_divisor") == 8
           and not any(layout.get(key) for key in ("pim_rank_stagger", "pim_host_turn_ns",
                                                    "pim_dual_row_buffer")),
           "launch settings differ from the paired machine")
    return ["--num-ace-move-units", "2", "--uop-cache-entries", "512",
            "--uop-cache-assoc", "8", "--o3-wide-lsu"] + (
            ["--l2-hint-brrip"] if policy == DEFAULT_POLICY else [])


def check_machine(cfg, layout):
    """Compare actual object parameters with the model bundle, including the live window."""
    gem5_options(layout)
    streaming = layout["l2_streaming_policy"] == DEFAULT_POLICY
    _check(cfg["board.cache_hierarchy.pim_doorbell"]["type"] == "AcePimDoorbell",
           "incorrect doorbell type")
    for i in range(9):
        key = f"board.cache_hierarchy.l2caches{i}.replacement_policy"
        rp = cfg[key]
        _check(rp["type"] == ("BRRIPRP" if streaming else "LRURP"), f"core {i} L2 policy")
        if streaming:
            _check(rp.getint("streaming_paddr_base") == layout["window_base"] and
                   rp.getint("streaming_paddr_size") == layout["window_bytes"] and
                   rp.getboolean("hit_priority") is False, f"core {i} streaming window")
        core = f"board.processor.cores{i}.core"
        for name, value in (("uopCacheEntries", 512), ("uopCacheAssoc", 8), ("LQEntries", 64),
                            ("SQEntries", 64), ("numROBEntries", 256), ("fetchWidth", 12),
                            ("decodeWidth", 12), ("issueWidth", 12), ("commitWidth", 12)):
            _check(cfg[core].getint(name) == value, f"core {i} {name}")
        pool = core + ".instQueues.fuPool."
        moves = [cfg[k.rsplit(".", 1)[0]].getint("count") for k in cfg
                 if k.startswith(pool) and cfg[k].get("opClass") == "MatrixMov"]
        _check(moves == [2], f"core {i} MatrixMov units")


def explain_paired(cfg, ftp, threads, valid_rows, mode, l2_bytes, policy):
    """Describe the physical fused functions. Split decisions need FFN-start telemetry."""
    _check(ftp == 8 and threads in (None, 8) and mode in (None, "balanced"),
           "requires FFN8, eight workers and balanced blocking")
    _check(valid_rows is None or (type(valid_rows) is int and 1 <= valid_rows <= 64),
           "valid_rows must be in [1, 64]")
    placement = {"policy": "shared"}
    target = paired_target(cfg, placement, l2_bytes, policy)
    contract = build_unified_compiler_plan(cfg, target, placement, tensor_parallel=8,
                                            ffn_tensor_parallel=8, tensor_auto_mode="balanced", **OPTIONS)
    spec = contract["prefill"]["tensor_variants"]
    buckets = []
    for rows in BUCKET_ROWS if valid_rows is None else (valid_rows,):
        m = 16 if rows <= 16 else 32 if rows <= 32 else 64
        p = spec["by_local_m"][str(m)]
        ffn = spec["fused_ffn_by_local_m"][str(m)]
        width = p["gate"]["local_n"]
        bulk = 2048 if width >= 2048 else 0
        qkv = dict(local_n=sum(p[n]["local_n"] for n in ("q", "k", "v")),
                   local_k=cfg["hidden_size"], k_block=p["v"]["k_block"])
        projections = dict(qkv=qkv, o=p["o"], gate_up_swiglu=ffn, down=p["down"])
        buckets.append(dict(valid_rows=rows, padded_m=m, projections=projections,
                            bulk_cols=bulk, tail_calls_per_split_layer=8 * ((width - bulk) // 64)))
    return dict(source="static_plan", mode="balanced", paired_gqa_tp8=True, tp_attn=8, tp_ffn=8,
                prefill_threads=8, l2_bytes=l2_bytes, l2_streaming_policy=target.l2_streaming_policy,
                compiler_plan_sha256=contract["sha256"], buckets=buckets)
