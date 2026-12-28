"""Build and verify two ACE Prefill variants over a single PIM weight arena."""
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
CALIBRATION = Path(__file__).with_name("p92_calibration.json")
POLICIES = {"joint": 1, "sequential": 2, "tf": 3, "tfp": 4}
KERNELS = ("TF", "TFP")
MODES = ("serial", "immediate", "gated")
AUXILIARY = ("joint_catalog.h", "ace-joint-probe")
WINDOW_KEYS = ("rows", "pos", "p_layers", "d_layers", "batch", "kv_sum", "budget_us")


def _check(ok, reason):
    if not ok:
        raise ValueError("joint Prefill: " + reason)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract(cfg, plan, *, pipeline):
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
        sibling_apack_fusion=True, sw_pipeline=pipeline, tensor_parallel=4,
        ffn_tensor_parallel=8, tensor_auto_mode="auto")


def _secondary(cfg, primary):
    child = {k: primary[k] for k in ("pipeline_mode", "prefill_channel_mask", "pim_channel_mask")}
    child["compiler_plan"] = _contract(cfg, primary, pipeline=False)
    return child


def _describe(folder, variant, tag, calibration):
    enabled = tag == "TFP"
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
        rate = measured["work_per_us"]
        _check(abs(b["stages"]["ffn"]["time_work"] / rate - measured["solo_us"]) < 1e-6,
               f"FFN work changed for {tag} M{m}")
        services.append(dict(rows=m, text_sha256=code, work_per_us=rate,
                             lost_service=measured["lost_service"],
                             decode_loss=calibration["pipeline_decode_loss"] if enabled else 0.0))
    return dict(kernel=tag, profile_sha256=p["profile_sha256"],
                compiler_plan_sha256=variant["compiler_plan"]["sha256"], service=services)


def _catalog(bundle, cfg, plan, child):
    _check(plan["compiler_plan"] == _contract(cfg, plan, pipeline=True),
           "primary compiler plan disagrees with the calibrated TFP plan")
    expected = _secondary(cfg, plan)
    _check(all(child.get(k) == v for k, v in expected.items()) and
           set(child) == {*expected, "stage_profile", "tensor_lowering", "tensor_auto_plan"}
           and child["tensor_auto_plan"] == plan["tensor_auto_plan"],
           "secondary plan diverges from the shared target")
    calibration = json.loads(CALIBRATION.read_text())
    descriptors = [_describe(bundle/"tf", child, "TF", calibration),
                   _describe(bundle, plan, "TFP", calibration)]
    catalog = dict(version=1, calibration_sha256=_sha(CALIBRATION), family=calibration["family"],
                   kernels=descriptors, modes=list(MODES), policies=POLICIES,
                   scope="decode_worker_completion_us", tf_plan=child)
    catalog["sha256"] = plan_digest(catalog)
    return catalog


def _header(catalog):
    lines = ["#pragma once", '#include "stage_profile.h"', '#include "tf/stage_profile.h"',
             '#include "ace/Runtime/ace_joint_policy.h"',
             "static const ace_joint_catalog_t ace_joint_catalog = {",
             f'    "{catalog["sha256"]}", {{']
    for tag, desc in zip(KERNELS, catalog["kernels"]):
        suffix = "_tf" if tag == "TF" else ""
        lines.append(f'    {{ &ace_compiled_stage_profile{suffix}, "{desc["profile_sha256"]}", {{')
        for s in desc["service"]:
            lines.append("        {" + ", ".join(repr(s[k]) for k in
                         ("work_per_us", "lost_service", "decode_loss")) + "},")
        lines.append("    } },")
    return "\n".join([*lines, "    }", "};", ""])


def compile_joint(cfg, bundle, ace_opt, plan, cc):
    folder = bundle / "tf"
    folder.mkdir()
    child = _secondary(cfg, plan)
    objects = compile_tensor_kernels(cfg, folder, ace_opt, child, 4, 8, auto_plan=True,
                                     movement_timing=True, fuse_siblings=True, symbol_suffix="_tf")
    catalog = _catalog(bundle, cfg, plan, child)
    (bundle/"joint_catalog.h").write_text(_header(catalog), encoding="ascii")
    subprocess.run([cc, "-std=c11", "-O2", "-ffp-contract=off", "-I", ROOT/"include",
                    "-I", bundle, ROOT/"tools/ace-run/joint_probe.c", "-o", bundle/"ace-joint-probe"],
                   check=True)
    plan["joint_prefill"] = catalog
    return objects


def linked_pair(bundle, binaries=None):
    binaries = binaries or [bundle/"ace-sde", bundle/"ace-gem5"]
    return {tag: verify_linked_projections(folder, binaries, fused=True, symbol_suffix=suffix)
            for tag, folder, suffix in (("TF", bundle/"tf", "_tf"), ("TFP", bundle, ""))}


def verify_joint(cfg, bundle, plan, manifest):
    _check(manifest.get("joint_prefill_version") == 1 and manifest.get("fast_runtime") is True
           and (manifest.get("tensor_parallel"), manifest.get("ffn_tensor_parallel")) == (4, 8)
           and plan.get("compiler_plan_schema") == 2 and plan.get("pim_phase_version") == 1
           and isinstance(plan.get("joint_prefill"), dict), "inconsistent bundle flags")
    recorded = plan["joint_prefill"]
    child = recorded.get("tf_plan")
    _check(isinstance(child, dict), "missing TF lowering")
    verify_tensor_artifacts(bundle/"tf", cfg, child, 4, 8, symbol_suffix="_tf")
    expected = _catalog(bundle, cfg, plan, child)
    _check(expected == recorded and (bundle/"joint_catalog.h").read_text() == _header(expected)
           and all(manifest["sha256"].get(k) == _sha(bundle/k) for k in AUXILIARY),
           "catalog, executable or header mismatch")
    linked_pair(bundle)


def probe(bundle, policy, windows):
    """Replay the exact C decision on the host, once per list of windows."""
    _check(policy in POLICIES, "unknown policy")
    if not windows:
        return []
    rows = []
    for w in windows:
        vals = [w[k] for k in WINDOW_KEYS]
        _check(all(type(v) is int and 0 <= v < 1 << (64 if k == "kv_sum" else 32)
                   for k, v in zip(WINDOW_KEYS, vals)), "invalid window")
        rows.append(" ".join(map(str, [POLICIES[policy], *vals])))
    proc = subprocess.run([bundle/"ace-joint-probe"], input="\n".join(rows)+"\n",
                          text=True, capture_output=True)
    _check(not proc.returncode and len(proc.stdout.splitlines()) == len(rows),
           "host probe rejected a window")
    return [json.loads(s) for s in proc.stdout.splitlines()]


def configure(layout, plan, engine, mode, policy, budget_us):
    _check(type(budget_us) is int and 0 <= budget_us < 2**32, "invalid Decode budget")
    if policy is None:
        _check(not budget_us, "a budget requires --joint-policy")
        return
    _check(policy in POLICIES and "joint_prefill" in plan and mode == "cross" and
           engine in ("sde", "gem5") and layout.get("prefill_threads") == 8 and
           1 <= layout.get("decode_batch", 1) <= 64 and
           layout.get("decode_thread") is True and "pim_phase_aware" not in layout and
           layout.get("attention_order", "fused") == "fused" and
           not any(layout.get(k) for k in ("tpot_slo_ns", "ttft_slo_ns", "slice_coarse")) and
           layout.get("scheduler_policy", "cadence") == "cadence",
           "use a dual bundle, cross mode, 8 Prefill workers, a dedicated Decode worker (batch 1-64) "
           "and fixed slices without a manual phase override")
    if engine == "gem5":
        _check(layout.get("private_l2") and layout.get("num_cores") == 9
               and layout.get("pim_detail") and layout.get("pim_quantum_divisor") == 8
               and layout.get("pim_cacheable_io") and
               not any(layout.get(k) for k in ("pim_dual_row_buffer", "pim_host_turn_ns",
                                                "pim_rank_stagger")),
               "gem5 needs 9 cores, private L2, detailed rank PIM, qdiv8 and cacheable I/O")
    layout.update(joint_policy=policy, decode_budget_us=budget_us,
                  joint_catalog_sha256=plan["joint_prefill"]["sha256"])


class JointAudit:
    """Reconstruct queue inputs and re-score the journal with the host probe."""

    def __init__(self, bundle, plan, layout, mode, execution, count):
        self.policy = layout.get("joint_policy") if not mode else None
        self.bundle = bundle
        self.windows = []
        self.records = execution.get("joint")
        if not self.policy:
            _check("joint" not in execution, "unexpected journal")
            return
        self.budget = layout.get("decode_budget_us")
        _check(type(self.budget) is int and 0 <= self.budget < 2**32
               and isinstance(plan.get("joint_prefill"), dict), "invalid joint execution settings")
        self.layers = plan["layers"]
        self.catalog = plan["joint_prefill"]["sha256"]
        _check(bundle is not None and self.policy in POLICIES and
               layout.get("joint_catalog_sha256") == self.catalog and
               isinstance(self.records, list) and len(self.records) == count, "missing journal or catalog")

    def epoch(self, dispatch, rows, pos, begin, end, batch, kv_sum):
        n = len(batch)
        w = dict(rows=rows, pos=pos, p_layers=end - begin, d_layers=self.layers if n else 0,
                 batch=n, kv_sum=kv_sum, budget_us=self.budget)
        _check(len(self.windows) < len(self.records), "extra epoch")
        r = self.records[len(self.windows)]
        self.windows.append(w)
        ints = ("count", "policy", "fallback", "solo_kernel", "dispatched", "actual_mode", "bound_layers")
        _check(isinstance(r, dict) and all(type(r.get(k)) is int for k in ints)
               and isinstance(r.get("window"), dict) and isinstance(r.get("selected"), dict)
               and all(type(r["window"].get(k)) is int for k in WINDOW_KEYS)
               and all(type(r["selected"].get(k)) is int for k in ("kernel", "mode", "feasible"))
               and all(type(r["selected"].get(k)) in (int, float) for k in ("roi_us", "decode_us")),
               "malformed decision")
        _check(r["window"] == w and r["bound_layers"] == end - begin and
               r["dispatched"] == (r["selected"]["kernel"] if rows else 2)
               and r["actual_mode"] == r["selected"]["mode"], "queue or binding mismatch")
        dispatch.phase = r["actual_mode"] == 2
        return r["actual_mode"] == 0

    def finish(self):
        if not self.policy:
            return
        from math import isclose
        _check(len(self.windows) == len(self.records), "unconsumed decision")
        scored = probe(self.bundle, self.policy, self.windows)
        for r, q in zip(self.records, scored, strict=True):
            _check(r.get("catalog") == self.catalog and all(r.get(k) == q[k] for k in
                   ("policy", "fallback", "solo_kernel", "profile", "catalog"))
                   and r["count"] == len(q["options"]), "decision metadata mismatch")
            a, b = r["selected"], q["selected"]
            _check(all(a[k] == b[k] for k in ("kernel", "mode", "feasible")) and
                   all(isclose(a[k], b[k], rel_tol=1e-10) for k in ("roi_us", "decode_us")),
                   "guest and host decisions differ")
            start, stop = r.get("selector_ticks"), r.get("decode_end_ticks")
            _check(all(type(t) is int and 0 <= t < 2**64 for t in (start, stop))
                   and (start < stop if r["window"]["batch"] and start else not stop), "invalid timing")


def budget_ranges(bundle, policy, window, options):
    """Exact intervals for an integer bound. Zero means unconstrained and is separate.

    The C model scores each action independently of the requested bound. Only
    crossing a predicted completion can add feasible actions. Let the C policy
    resolve ties and restrictions at each boundary, and merge adjacent decisions.
    """
    from math import ceil
    limits = sorted({1, *(ceil(p["decode_us"]) for p in options if 1 < p["decode_us"] <= 2**32-1)})
    scores = probe(bundle, policy, [dict(window, budget_us=b) for b in limits])
    ranges = []
    last = None
    for start, end, q in zip(limits, limits[1:]+[2**32], scores, strict=True):
        p = q["selected"]
        decision = dict(kernel=KERNELS[p["kernel"]], mode=MODES[p["mode"]],
                        feasible=bool(p["feasible"]), fallback=bool(q["fallback"]))
        if decision == last:
            ranges[-1]["max_us"] = end-1
        else:
            ranges.append(dict(min_us=start, max_us=end-1, **decision))
        last = decision
    return ranges


def explain(bundle, rows, pos, p_layers, d_layers, kv_before, budget_us=0):
    """Explain the two real selectors on the same physical window without timing."""
    from .framework import open_bundle
    from .prefill import execution_grid
    from .tensor_schedule import physical_projections, projection_instructions
    cfg, plan, _ = open_bundle(bundle)
    _check("joint_prefill" in plan, "build the model with --joint-prefill first")
    limit = cfg["max_position_embeddings"]
    _check(all(type(v) is int for v in (rows, pos, p_layers, d_layers))
           and 0 <= pos and 1 <= rows <= 64 and pos + rows <= limit
           and 1 <= p_layers <= plan["layers"] and 1 <= d_layers <= plan["layers"]
           and 1 <= len(kv_before) <= 64
           and all(type(v) is int and 1 <= v < limit for v in kv_before),
           "expected a paired window within the compiled context and layer count")
    w = dict(rows=rows, pos=pos, p_layers=p_layers, d_layers=d_layers, batch=len(kv_before),
             kv_sum=sum(kv_before)+len(kv_before), budget_us=budget_us)
    scores = {name: probe(bundle, name, [w])[0] for name in ("joint", "sequential")}
    for name, q in scores.items():
        _check(q["catalog"] == plan["joint_prefill"]["sha256"] and q["policy"] == POLICIES[name]
               and q["options"] == scores["joint"]["options"], "host probe and plan disagree")
    def describe(p):
        return dict(kernel=KERNELS[p["kernel"]], mode=MODES[p["mode"]], feasible=bool(p["feasible"]),
                    predicted_roi_us=p["roi_us"], predicted_decode_us=p["decode_us"])
    choices = {}
    for name, q in scores.items():
        choices[name] = dict(describe(q["selected"]), fallback=bool(q["fallback"]),
                             profile_sha256=q["profile"])
    catalog = plan["joint_prefill"]
    idx = next(i for i, m in enumerate(BUCKET_ROWS) if rows <= m)
    grid = execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=8, prefill_threads=8,
                               tail_tiles=True), rows, p_layers)
    _check(grid["padded_rows"] == BUCKET_ROWS[idx], "wrong physical grid")
    kernels = {}
    for k, name in enumerate(KERNELS):
        v = catalog["tf_plan"] if not k else plan
        b = v["stage_profile"]["buckets"][idx]
        desc = catalog["kernels"][k]
        service = desc["service"][idx]
        calls = {}
        work = {}
        for stage, s in b["stages"].items():
            work[stage] = {key: s[key] for key in ("workers", "row_groups", "time_work", "movement",
                           "logical_read_bytes", "logical_write_bytes", "dram_read_bytes",
                           "dram_write_bytes", "l2_working_set_bytes")}
        stages = {proj: stage for stage, s in b["stages"].items() for proj in s.get("projections", {})}
        totals = {}
        for proj, symbol, workers, p in physical_projections(plan, grid, tf=not k):
            stage = stages[proj]
            _check(workers == b["stages"][stage]["workers"], "wrong number of workers")
            counts = projection_instructions(p, proj == "qkv")
            for key, count in counts.items():
                totals[key] = totals.get(key, 0) + workers * p_layers * count
            calls[symbol] = dict(stage=stage, workers=workers,
                                 instructions_per_call=counts, **{key: p[key] for key in
                                 ("shape_m", "shape_k", "shape_n", "k_block", "k_splits",
                                  "n_block", "n_blocks", "apack_repacks", "apack_stride_bytes", "pipeline")})
        order = ["norm", "qkv"]
        if b["attn_groups"] > 1:
            order.append("attn_o")
        order.extend(["reduce_o", "ffn", "reduce_down"])
        kernels[name] = dict(profile_sha256=desc["profile_sha256"], functions=calls,
                             window_instructions=totals, stage_work_per_layer=work,
                             worker_barriers_per_layer=order,
                             ffn_service=service, solo_ffn_us_per_layer=(
                                 b["stages"]["ffn"]["time_work"] / service["work_per_us"]))
    _check(kernels["TF"]["window_instructions"] == kernels["TFP"]["window_instructions"],
           "ACE work mismatch between candidates")
    dec = plan["stage_profile"]["decode"]
    pim = dict(commands=d_layers*(dec["linear_cmds_per_microbatch"] + len(kv_before)*dec["kv_cmds_per_req"]),
               weight_and_kv_bytes=d_layers*(dec["weight_bytes_per_layer"] +
                                            w["kv_sum"]*dec["kv_bytes_per_token_per_layer"]),
               kv_before=list(kv_before), semantics=plan["stage_profile"]["kv_publication_semantics"])
    solo = probe(bundle, "joint", [dict(w, batch=0, d_layers=0, kv_sum=0, budget_us=0)])[0]
    for p in solo["options"]:
        kernels[KERNELS[p["kernel"]]]["predicted_solo_prefill_us"] = p["roi_us"]
    return dict(scope="model predictions only, excluding selection and token sampling", inputs=w,
                padded_rows=BUCKET_ROWS[idx], catalog_sha256=catalog["sha256"],
                solo_prefill_winner=KERNELS[scores["joint"]["solo_kernel"]], decisions=choices,
                candidates=[describe(p) for p in scores["joint"]["options"]],
                predicted_budget_ranges={k: budget_ranges(bundle, k, w, q["options"])
                                         for k, q in scores.items()},
                calibration_sha256=catalog["calibration_sha256"], decode=pim, variants=kernels)
