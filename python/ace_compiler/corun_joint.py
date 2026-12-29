"""Build and verify dual-concurrency ACE Prefill variants (CORUN4 + SOLO8) with 2A+2B scheduling."""
import hashlib
import json
from pathlib import Path
import subprocess

from .compile_target import target_for_build
from .stage_profile import BUCKET_ROWS
from .tensor_kernels import compile_tensor_kernels, verify_tensor_artifacts
from .tensor_link import _elf, verify_linked_projections
from .unified_plan import build_unified_compiler_plan, plan_digest

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = Path(__file__).with_name("p93_calibration.json")
POLICIES = {
    "joint": 1,
    "sequential": 2,
    "joint_2a": 3,
    "joint_2b": 4,
    "corun4": 5,
    "solo8": 6,
}
KERNELS = ("CORUN4", "SOLO8")
MODES = ("serial", "immediate", "pim_gated", "host_gated")
AUXILIARY = ("corun_catalog.h", "ace-corun-probe")
WINDOW_KEYS = ("rows", "pos", "p_layers", "d_layers", "batch", "kv_sum", "budget_us")


def _check(ok, reason):
    if not ok:
        raise ValueError("corun Prefill: " + reason)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract(cfg, plan, *, solo8):
    placement = plan["placement"]
    _check((cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"],
            cfg["num_key_value_heads"], cfg["head_dim"]) == (3584, 18944, 28, 4, 128)
           and cfg["qkv_bias"] and placement["policy"] == "shared"
           and not placement.get("layer_skew") and not placement["replica_bytes"]
           and not any(key in plan for key in ("decode_micro_batch", "lm_head", "deployment"))
           and plan.get("prefill_channel_mask") == plan.get("pim_channel_mask") == 15,
           "expected shared Qwen2 7B geometry and one addressed Decode group")
    return build_unified_compiler_plan(
        cfg, target_for_build(cfg, placement, l2_bytes=524288), placement,
        sibling_apack_fusion=True, sw_pipeline=solo8, tensor_parallel=4,
        ffn_tensor_parallel=8 if solo8 else 4, tensor_auto_mode="balanced")


def secondary_plan(cfg, primary):
    child = {k: primary[k] for k in ("pipeline_mode", "prefill_channel_mask", "pim_channel_mask")}
    child["compiler_plan"] = _contract(cfg, primary, solo8=False)
    return child


def compile_corun_objects(cfg, bundle, ace_opt, plan):
    """Compile the secondary CORUN4 (TP4/FFN4, no-SWP, balanced) kernel table."""
    folder = bundle / "corun"
    folder.mkdir()
    child = secondary_plan(cfg, plan)
    objects = compile_tensor_kernels(
        cfg, folder, ace_opt, child, 4, 4, auto_plan="balanced",
        movement_timing=True, fuse_siblings=True, symbol_suffix="_corun",
        profile_threads=4, allow_corun_movement=True)
    return objects, child


def _describe(folder, variant, tag, calibration):
    enabled = tag == "SOLO8"
    p = variant["stage_profile"]
    _check(p["version"] == 3 and p["mlir_verified"] and
           variant["tensor_lowering"]["verified_projections"] == 27, "unverified tensor profile")
    services = []
    for m, b in zip(BUCKET_ROWS, p["buckets"], strict=True):
        _check(b["padded_m"] == m, "wrong row bucket")
        measured = calibration["kernels"][tag][str(m)]
        code = _elf(folder / f"tensor_m{m}.o", relocatable=True)[2]
        _check(code == measured["text_sha256"], f"uncalibrated machine code for {tag} M{m}")
        projections = {k: v for stage in b["stages"].values()
                       for k, v in stage.get("projections", {}).items()}
        _check(set(projections) == {"qkv", "o", "gate_up", "down"}, "wrong dispatch family")
        for name, proj in projections.items():
            pipe = proj["pipeline"]
            _check(pipe["enabled"] is enabled and pipe["unroll"] == (2 if enabled else 1)
                   and pipe["distance"] == (16 if enabled else 0)
                   and (pipe["prefetch_sites"] > 0) == enabled,
                   f"wrong emitted pipeline for {tag} M{m} {name}")
        w_gemm = (b["stages"]["qkv"]["time_work"] +
                  b["stages"]["o_proj"]["time_work"] +
                  b["stages"]["ffn"]["time_work"])
        gemm_rate = measured["gemm_work_per_us"]
        ffn_rate = measured["ffn_work_per_us"]
        _check(abs(w_gemm / gemm_rate - measured["solo_gemm_us"]) < 1e-5,
               f"GEMM work changed for {tag} M{m}")
        _check(abs(b["stages"]["ffn"]["time_work"] / ffn_rate - measured["solo_ffn_us"]) < 1e-5,
               f"FFN work changed for {tag} M{m}")
        services.append(dict(rows=m, text_sha256=code,
                             gemm_work_per_us=gemm_rate,
                             ffn_work_per_us=ffn_rate,
                             prefill_loss=measured["prefill_loss"],
                             decode_loss=measured["decode_loss"]))
    return dict(kernel=tag, profile_sha256=p["profile_sha256"],
                compiler_plan_sha256=variant["compiler_plan"]["sha256"], service=services)


def _catalog(bundle, cfg, plan, child):
    _check(CALIBRATION.is_file(), f"missing frozen calibration {CALIBRATION}")
    _check(plan["compiler_plan"] == _contract(cfg, plan, solo8=True),
           "primary compiler plan disagrees with the calibrated SOLO8 plan")
    expected = secondary_plan(cfg, plan)
    _check(all(child.get(k) == v for k, v in expected.items()) and
           set(child) == {*expected, "stage_profile", "tensor_lowering", "tensor_auto_plan"},
           "secondary CORUN4 plan diverges from the shared target")
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    descriptors = [_describe(bundle / "corun", child, "CORUN4", calibration),
                   _describe(bundle, plan, "SOLO8", calibration)]
    catalog = dict(version=1, calibration_sha256=_sha(CALIBRATION),
                   family=calibration["family"],
                   decode_time_scale=calibration["decode_time_scale"],
                   attn_us_per_worker_elem=calibration["attn_us_per_worker_elem"],
                   kernels=descriptors, modes=list(MODES), policies=POLICIES,
                   scope="decode_worker_completion_and_makespan_us",
                   corun_plan=child)
    catalog["sha256"] = plan_digest(catalog)
    return catalog


def _header(catalog):
    lines = ["#pragma once",
             '#include "stage_profile.h"',
             '#include "corun/stage_profile.h"',
             '#include "ace/Runtime/ace_corun_policy.h"',
             "static const ace_corun_catalog_t ace_corun_catalog = {",
             f'    "{catalog["sha256"]}",',
             f'    {catalog["decode_time_scale"]!r},',
             f'    {catalog["attn_us_per_worker_elem"]!r}, {{']
    for tag, desc in zip(KERNELS, catalog["kernels"], strict=True):
        suffix = "_corun" if tag == "CORUN4" else ""
        lines.append(f'    {{ &ace_compiled_stage_profile{suffix}, "{desc["profile_sha256"]}", {{')
        for s in desc["service"]:
            lines.append("        {" + ", ".join(repr(s[k]) for k in (
                "gemm_work_per_us", "ffn_work_per_us", "prefill_loss", "decode_loss")) + "},")
        lines.append("    } },")
    return "\n".join([*lines, "    }", "};", ""])


def compile_corun(cfg, bundle, ace_opt, plan, cc):
    objects, child = compile_corun_objects(cfg, bundle, ace_opt, plan)
    catalog = _catalog(bundle, cfg, plan, child)
    (bundle / "corun_catalog.h").write_text(_header(catalog), encoding="ascii")
    subprocess.run([cc, "-std=c11", "-O2", "-ffp-contract=off", "-I", ROOT / "include",
                    "-I", bundle, ROOT / "tools/ace-run/corun_probe.c",
                    "-o", bundle / "ace-corun-probe"], check=True)
    plan["corun_prefill"] = catalog
    return objects


def linked_pair(bundle, binaries=None):
    binaries = binaries or [bundle / "ace-sde", bundle / "ace-gem5"]
    return {
        tag: verify_linked_projections(folder, binaries, fused=True, symbol_suffix=suffix)
        for tag, folder, suffix in (("CORUN4", bundle / "corun", "_corun"),
                                    ("SOLO8", bundle, ""))
    }


def verify_corun(cfg, bundle, plan, manifest):
    _check(manifest.get("corun_prefill_version") == 1 and manifest.get("fast_runtime") is True
           and (manifest.get("tensor_parallel"), manifest.get("ffn_tensor_parallel")) == (4, 8)
           and plan.get("compiler_plan_schema") == 2 and plan.get("pim_phase_version") == 1
           and isinstance(plan.get("corun_prefill"), dict), "inconsistent bundle flags")
    recorded = plan["corun_prefill"]
    child = recorded.get("corun_plan")
    _check(isinstance(child, dict), "missing CORUN4 lowering")
    verify_tensor_artifacts(bundle / "corun", cfg, child, 4, 4, symbol_suffix="_corun",
                            profile_threads=4, allow_corun_movement=True)
    expected = _catalog(bundle, cfg, plan, child)
    _check(expected == recorded and (bundle / "corun_catalog.h").read_text() == _header(expected)
           and all(manifest["sha256"].get(k) == _sha(bundle / k) for k in AUXILIARY),
           "catalog, executable or header mismatch")
    linked_pair(bundle)


def probe(bundle, policy, windows):
    """Replay the exact C 2A+2B decision on the host, once per list of windows."""
    _check(policy in POLICIES, "unknown corun policy")
    if not windows:
        return []
    rows = []
    for w in windows:
        vals = [w[k] for k in WINDOW_KEYS]
        _check(all(type(v) is int and 0 <= v < 1 << (64 if k == "kv_sum" else 32)
                   for k, v in zip(WINDOW_KEYS, vals, strict=True)), "invalid window")
        rows.append(" ".join(map(str, [POLICIES[policy], *vals])))
    proc = subprocess.run([bundle / "ace-corun-probe"], input="\n".join(rows) + "\n",
                          text=True, capture_output=True)
    _check(not proc.returncode and len(proc.stdout.splitlines()) == len(rows),
           "host corun probe rejected a window")
    return [json.loads(s) for s in proc.stdout.splitlines()]


def configure(layout, plan, engine, mode, policy, budget_us):
    _check(type(budget_us) is int and 0 <= budget_us < 2**32, "invalid Decode budget")
    if policy is None:
        return
    _check("joint_policy" not in layout, "cannot combine --joint-policy and --corun-policy")
    _check(policy in POLICIES and "corun_prefill" in plan and mode == "cross" and
           engine in ("sde", "gem5") and layout.get("prefill_threads") == 8 and
           1 <= layout.get("decode_batch", 1) <= 64 and
           layout.get("decode_thread") is True and "pim_phase_aware" not in layout and
           layout.get("attention_order", "fused") == "fused" and
           not any(layout.get(k) for k in ("tpot_slo_ns", "ttft_slo_ns", "slice_coarse")) and
           layout.get("scheduler_policy", "cadence") == "cadence",
           "use a --joint-corun bundle, cross mode, 8 Prefill workers, a dedicated Decode worker "
           "(batch 1-64) and fixed slices without a manual phase override")
    if engine == "gem5":
        _check(layout.get("private_l2") and layout.get("num_cores") == 9
               and layout.get("pim_detail") and layout.get("pim_quantum_divisor") == 8
               and layout.get("pim_cacheable_io") and
               not any(layout.get(k) for k in ("pim_dual_row_buffer", "pim_host_turn_ns",
                                               "pim_rank_stagger")),
               "gem5 needs 9 cores, private L2, detailed rank PIM, qdiv8 and cacheable I/O")
    layout.update(corun_policy=policy, decode_budget_us=budget_us,
                  corun_catalog_sha256=plan["corun_prefill"]["sha256"])


class CorunAudit:
    """Reconstruct queue inputs and re-score the 2A+2B journal with the host probe."""

    def __init__(self, bundle, plan, layout, mode, execution, count):
        self.policy = layout.get("corun_policy") if not mode else None
        self.bundle = bundle
        self.windows = []
        self.records = execution.get("corun")
        if not self.policy:
            _check("corun" not in execution, "unexpected corun journal")
            return
        self.budget = layout.get("decode_budget_us")
        _check(type(self.budget) is int and 0 <= self.budget < 2**32
               and isinstance(plan.get("corun_prefill"), dict), "invalid corun execution settings")
        self.layers = plan["layers"]
        self.catalog = plan["corun_prefill"]["sha256"]
        _check(bundle is not None and self.policy in POLICIES and
               layout.get("corun_catalog_sha256") == self.catalog and
               isinstance(self.records, list) and len(self.records) == count,
               "missing corun journal or catalog")

    def epoch(self, dispatch, rows, pos, begin, end, batch, kv_sum):
        n = len(batch)
        p_layers = end - begin
        w = dict(rows=rows, pos=pos, p_layers=p_layers, d_layers=self.layers if n else 0,
                 batch=n, kv_sum=kv_sum, budget_us=self.budget)
        _check(len(self.windows) < len(self.records), "extra epoch")
        r = self.records[len(self.windows)]
        self.windows.append(w)
        ints = ("count", "policy", "fallback", "solo_kernel", "dispatched", "bound_layers",
                "corun4_layers", "solo8_layers", "actual_mode", "actual_k_ovlp")
        _check(isinstance(r, dict) and all(type(r.get(k)) is int for k in ints)
               and isinstance(r.get("window"), dict) and isinstance(r.get("selected"), dict)
               and all(type(r["window"].get(k)) is int for k in WINDOW_KEYS)
               and all(type(r["selected"].get(k)) is int
                       for k in ("kernel", "mode", "k_ovlp", "handover", "feasible"))
               and all(type(r["selected"].get(k)) in (int, float)
                       for k in ("roi_us", "decode_us", "host_gate_wait_us")),
               "malformed corun decision")
        c4, s8 = r["corun4_layers"], r["solo8_layers"]
        sel = r["selected"]
        _check(r["window"] == w and r["bound_layers"] == p_layers and c4 + s8 == p_layers
               and r["actual_mode"] == sel["mode"] and r["actual_k_ovlp"] == sel["k_ovlp"],
               "queue, mode or layer-count mismatch")
        if not rows:
            _check(r["dispatched"] == 2 and c4 == 0 and s8 == 0, "spurious decode-only binding")
        elif c4 and s8:
            _check(r["dispatched"] == 3 and sel["handover"] == 1 and sel["kernel"] == 0,
                   "unexpected mixed-kernel handover")
        elif c4:
            _check(r["dispatched"] == 0 and sel["kernel"] == 0, "unexpected CORUN4 binding")
        else:
            _check(r["dispatched"] == 1 and (sel["kernel"] == 1 or sel["handover"] == 1),
                   "unexpected SOLO8 binding")
        if sel["mode"] == 3:
            _check(1 <= sel["k_ovlp"] < p_layers and s8 >= p_layers - sel["k_ovlp"],
                   "host-gated tail must run on SOLO8")
        dispatch.phase = r["actual_mode"] == 2
        host_ko = r["actual_k_ovlp"] if r["actual_mode"] == 3 else None
        return r["actual_mode"] == 0, host_ko

    def finish(self):
        if not self.policy:
            return
        from math import isclose
        _check(len(self.windows) == len(self.records), "unconsumed corun decision")
        scored = probe(self.bundle, self.policy, self.windows)
        for r, q in zip(self.records, scored, strict=True):
            _check(r.get("catalog") == self.catalog and all(r.get(k) == q[k] for k in
                   ("policy", "fallback", "solo_kernel", "profile", "catalog"))
                   and r["count"] == len(q["options"]), "decision metadata mismatch")
            a, b = r["selected"], q["selected"]
            _check(all(a[k] == b[k] for k in ("kernel", "mode", "k_ovlp", "handover", "feasible"))
                   and all(isclose(a[k], b[k], rel_tol=1e-10, abs_tol=1e-12)
                           for k in ("roi_us", "decode_us", "host_gate_wait_us")),
                   "guest and host corun decisions differ")
            start, stop, hgw = (r.get("selector_ticks"), r.get("decode_end_ticks"),
                                r.get("host_gate_wait_ticks"))
            _check(all(type(t) is int and 0 <= t < 2**64 for t in (start, stop, hgw))
                   and (start < stop if r["window"]["batch"] and start else not stop)
                   and (r["actual_mode"] == 3 or hgw == 0), "invalid corun timing")


def budget_ranges(bundle, policy, window, options):
    """Exact Decode-budget decision intervals for a positive integer bound."""
    from math import ceil
    limits = sorted({1, *(ceil(p["decode_us"]) for p in options if 1 < p["decode_us"] <= 2**32 - 1)})
    scores = probe(bundle, policy, [dict(window, budget_us=b) for b in limits])
    ranges = []
    last = None
    for start, end, q in zip(limits, limits[1:] + [2**32], scores, strict=True):
        p = q["selected"]
        decision = dict(kernel=KERNELS[p["kernel"]], mode=MODES[p["mode"]],
                        k_ovlp=p["k_ovlp"], handover=bool(p["handover"]),
                        feasible=bool(p["feasible"]), fallback=bool(q["fallback"]))
        if decision == last:
            ranges[-1]["max_us"] = end - 1
        else:
            ranges.append(dict(min_us=start, max_us=end - 1, **decision))
        last = decision
    return ranges


def explain(bundle, rows, pos, p_layers, d_layers, kv_before, budget_us=0):
    """Explain joint (2A+2B), 2A-only, 2B-only and sequential selectors on one window."""
    from .framework import open_bundle
    from .prefill import execution_grid
    from .tensor_schedule import physical_projections, projection_instructions
    cfg, plan, _ = open_bundle(bundle)
    _check("corun_prefill" in plan, "build the model with --joint-corun first")
    limit = cfg["max_position_embeddings"]
    _check(all(type(v) is int for v in (rows, pos, p_layers, d_layers))
           and 0 <= pos and 1 <= rows <= 64 and pos + rows <= limit
           and 1 <= p_layers <= plan["layers"] and 1 <= d_layers <= plan["layers"]
           and 1 <= len(kv_before) <= 64
           and all(type(v) is int and 1 <= v < limit for v in kv_before),
           "expected a paired window within the compiled context and layer count")
    w = dict(rows=rows, pos=pos, p_layers=p_layers, d_layers=d_layers, batch=len(kv_before),
             kv_sum=sum(kv_before) + len(kv_before), budget_us=budget_us)
    eval_policies = ("joint", "sequential", "joint_2a", "joint_2b")
    scores = {name: probe(bundle, name, [w])[0] for name in eval_policies}
    for name, q in scores.items():
        _check(q["catalog"] == plan["corun_prefill"]["sha256"] and q["policy"] == POLICIES[name]
               and q["options"] == scores["joint"]["options"], "host probe and plan disagree")

    def describe(p):
        return dict(kernel=KERNELS[p["kernel"]], mode=MODES[p["mode"]],
                    k_ovlp=p["k_ovlp"], handover=bool(p["handover"]),
                    feasible=bool(p["feasible"]),
                    predicted_roi_us=p["roi_us"], predicted_decode_us=p["decode_us"],
                    predicted_host_gate_wait_us=p["host_gate_wait_us"])

    choices = {name: dict(describe(q["selected"]), fallback=bool(q["fallback"]),
                          profile_sha256=q["profile"]) for name, q in scores.items()}
    catalog = plan["corun_prefill"]
    idx = next(i for i, m in enumerate(BUCKET_ROWS) if rows <= m)
    grid = execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=8, prefill_threads=8,
                               tail_tiles=True), rows, p_layers)
    _check(grid["padded_rows"] == BUCKET_ROWS[idx], "wrong physical grid")
    kernels = {}
    for k, name in enumerate(KERNELS):
        v = catalog["corun_plan"] if not k else plan
        b = v["stage_profile"]["buckets"][idx]
        desc = catalog["kernels"][k]
        service = desc["service"][idx]
        calls = {}
        work = {}
        for stage, s in b["stages"].items():
            work[stage] = {key: s[key] for key in (
                "workers", "row_groups", "time_work", "movement",
                "logical_read_bytes", "logical_write_bytes", "dram_read_bytes",
                "dram_write_bytes", "l2_working_set_bytes")}
        stages = {proj: stage for stage, s in b["stages"].items() for proj in s.get("projections", {})}
        totals = {}
        for proj, symbol, workers, p in physical_projections(plan, grid, corun=not k):
            stage = stages[proj]
            _check(workers == b["stages"][stage]["workers"], "wrong number of workers")
            counts = projection_instructions(p, proj == "qkv")
            for key, count in counts.items():
                totals[key] = totals.get(key, 0) + workers * p_layers * count
            calls[symbol] = dict(stage=stage, workers=workers,
                                 instructions_per_call=counts, **{key: p[key] for key in (
                                     "shape_m", "shape_k", "shape_n", "k_block", "k_splits",
                                     "n_block", "n_blocks", "apack_repacks",
                                     "apack_stride_bytes", "pipeline")})
        order = ["norm", "qkv"]
        if b["attn_groups"] > 1:
            order.append("attn_o")
        order.extend(["reduce_o", "ffn", "reduce_down"])
        kernels[name] = dict(profile_sha256=desc["profile_sha256"], functions=calls,
                             window_instructions=totals, stage_work_per_layer=work,
                             worker_barriers_per_layer=order, bucket_service=service)
    _check(kernels["CORUN4"]["window_instructions"]["matrix_op"] ==
           kernels["SOLO8"]["window_instructions"]["matrix_op"],
           "ACE MatrixOP work mismatch between CORUN4 and SOLO8")
    dec = plan["stage_profile"]["decode"]
    pim = dict(commands=d_layers * (dec["linear_cmds_per_microbatch"] + len(kv_before) * dec["kv_cmds_per_req"]),
               weight_and_kv_bytes=d_layers * (dec["weight_bytes_per_layer"] +
                                               w["kv_sum"] * dec["kv_bytes_per_token_per_layer"]),
               kv_before=list(kv_before), semantics=plan["stage_profile"]["kv_publication_semantics"])
    solo = probe(bundle, "joint", [dict(w, batch=0, d_layers=0, kv_sum=0, budget_us=0)])[0]
    for p in solo["options"]:
        kernels[KERNELS[p["kernel"]]]["predicted_solo_prefill_us"] = p["roi_us"]
    return dict(scope="2A+2B model predictions excluding selection and token sampling",
                inputs=w, padded_rows=BUCKET_ROWS[idx], catalog_sha256=catalog["sha256"],
                solo_prefill_winner=KERNELS[scores["joint"]["solo_kernel"]],
                decisions=choices,
                candidates=[describe(p) for p in scores["joint"]["options"]],
                predicted_budget_ranges={k: budget_ranges(bundle, k, w, q["options"])
                                         for k, q in scores.items()},
                calibration_sha256=catalog["calibration_sha256"],
                decode=pim, variants=kernels)
