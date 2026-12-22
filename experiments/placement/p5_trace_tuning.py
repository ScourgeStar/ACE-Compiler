"""Fit Shared K/B and Prefill grid from two-layer projections, then replay unseen rows.

Usage from the project root:
python3 -B experiments/placement/p5_trace_tuning.py --out build/trace_tuning.json
python3 -B experiments/placement/p5_trace_tuning.py --check experiments/placement/p5_trace_tuning.json
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import p4_qwen7b_azure_eval as p4
from ace_compiler.framework import digest, read, require
from p4_provenance import fingerprint

HERE, p3 = p4.HERE, p4.p3
RATES = {"code": (0.003, 0.006, 0.008), "conv": (0.008, 0.014, 0.024)}
SPLITS = {"train": (1200, 1400), "holdout": (1400, 1600)}
GRIDS = {5: "1x4", 9: "2x4"}
KS = (0, 2, 4, 7, 14)
BATCHES = (1, 2, 3, 4)
CANDIDATES = [(cores, k, b) for cores in GRIDS for k in KS for b in BATCHES]
NAMES = ("p3_qwen7b_summary.json", "p4_7b_tp_baseline.json", "p4_7b_tp_opt.json",
         "p4_7b_shape_calibration.json", "p5_7b_pairs.json", "p5_windows.json")
MAX_GEN = 256


def inputs():
    """Read only archived timing points and the P5 window exclusion list."""
    paths = [HERE/name for name in NAMES]
    old, new = read(paths[3]), read(paths[4])
    require((len(old), len(new)) == (42, 11) and
            len({r["tag"] for r in old+new}) == 53, "expected 42+11 distinct points")
    with TemporaryDirectory() as tmp:
        combined = Path(tmp)/"combined.json"
        combined.write_text(json.dumps(old+new), encoding="utf-8")
        systems = p4.build_p4_calibration(*paths[:3], combined)
    cfg = p4.normalize_config(read(p3.QWEN7B_CFG_PATH))
    plan = p4.plan_placement(cfg, "shared")
    specs, slots = {}, {}
    for cores, grid in GRIDS.items():
        spec = systems[f"p4_opt_{grid}_k4_crs"]
        require(spec["cores"] == cores and spec["placement"] == "shared" and not spec["replica_bytes"]
                and spec["pim_channels"] == spec["host_channels"] == 4
                and {a[2] for a in spec["overlap"]} == {1, 3, 4}, "wrong system calibration")
        specs[cores] = spec
        for c, k, b in CANDIDATES:
            if c == cores:
                slots[c, k, b] = p4.deployment.slot_capacity(
                    cfg, plan, 32, p3.KV_ROWS, generation=MAX_GEN, decode_batch=b,
                    prefill_threads=cores-1, tensor_parallel=4, prefill_slice_layers=k)
    require(set(slots.values()) == {79}, "recheck the common capacity for this calibration")
    dependencies = (p4.deployment.slot_capacity, p4.deployment._reservation,
                    p4.deployment._layout, p4.deployment._fits, p4.framework.prepare_batch,
                    p4.framework.memory_layout, p4.prefill.grid_layout, p4.prefill.tensor_plan,
                    p4.plan_placement)
    sources = {path.name: digest(path) for path in
               (*paths, p3.QWEN7B_CFG_PATH, Path(p3.__file__), Path(p4.__file__), Path(__file__))}
    sources["planning"] = hashlib.sha256("".join(map(inspect.getsource, dependencies)).encode()).hexdigest()
    return specs, slots, sources


def load_split(kind, split):
    """Keep both 200-row intervals outside prior calibration and O3 bursts."""
    lo, hi = SPLITS[split]
    require(1200 <= lo < hi and hi-lo == 200 and SPLITS["train"][1] <= SPLITS["holdout"][0],
            "invalid or overlapping calibration and holdout")
    windows = read(HERE/"p5_windows.json")["summary"]["trace_meta"]
    excluded = [(meta["window_start_idx"], meta["window_stop_idx"])
                for name, meta in windows.items() if name.startswith(kind+"_")]
    require(len(excluded) == 3 and all(b <= lo or a >= hi for a, b in excluded), "overlapping O3 rows")
    path = p4.ROOT/f"experiments/traces/AzureLLMInferenceTrace_{kind}.csv"
    before, through = {}, {}
    p3.load_azure_trace(path, lo, max_gen=MAX_GEN, clipping=before)
    rows = p3.load_azure_trace(path, hi, max_gen=MAX_GEN, clipping=through)[lo:]
    require(len(rows) == hi-lo and rows[-1][0] > rows[0][0], "missing trace interval")
    clipping = {k: through[k]-v for k, v in before.items() if k != "max_kv_rows"}
    meta = dict(rows_half_open=[lo, hi], source_sha256=digest(path), rows_sha256=fingerprint(rows),
                raw_span_s=rows[-1][0]-rows[0][0], max_kv_rows=max(c+g-1 for _, c, g in rows),
                output_tokens=sum(g for _, _, g in rows), **clipping)
    return rows, meta


def replay(rows, spec, slots, case, kind, rate, policy="cross"):
    cores, k, b = case
    require(spec["cores"] == cores and policy in ("cross", "serial"), "wrong core grid or policy")
    _, ttft, tpot = p4.WORKLOADS["azure_"+kind]
    config = dict(spec, slice_k=k, policy=policy)
    result = p4.simulate_with_pos_slope(
        rows, config, slots=slots, mem_gib=32, decode_batch=b, offered_rps=rate,
        ttft_slo_s=ttft, tpot_slo_s=tpot)
    require(not result["oom"] and result["total"] == result["completed"] == len(rows)
            and result["decode_steps"] == sum(g-1 for _, _, g in rows)
            and result["prefill_chunks"] == sum((p+63)//64 for _, p, _ in rows)
            and result["prefill_slices"] == result["prefill_chunks"] * (28//(k or 28))
            and (policy != "serial" or not (result["saved_s"] or result["paired_batches"])),
            "incomplete work or invalid Serial credit")
    return dict(config=list(case), policy=policy, good_requests=result["good_requests"],
                elapsed_s=round(result["elapsed_s"], 9), paired_batches=result["paired_batches"],
                ttft_p99_ms=round(result["ttft_p99_ms"], 3), tpot_p99_ms=round(result["tpot_p99_ms"], 3))


def choose(scores, budget):
    """Higher SLO count wins, then shorter span, fewer cores/slices, lower B."""
    require(budget in GRIDS and len(scores) == len(CANDIDATES), "wrong training matrix")
    def rank(i):
        good, seconds = scores[i]
        cores, k, b = CANDIDATES[i]
        return -good, seconds, cores, 28//(k or 28), b
    return min((i for i, (c, _, _) in enumerate(CANDIDATES) if c <= budget), key=rank)


def fit(specs, slots):
    training, traces = [], {}
    for kind, rates in RATES.items():
        rows, traces[kind] = load_split(kind, "train")
        for rate in rates:
            scores = []
            for case in CANDIDATES:
                r = replay(rows, specs[case[0]], slots[case], case, kind, rate)
                scores.append([r["good_requests"], r["elapsed_s"]])
            winners = {str(budget): choose(scores, budget) for budget in GRIDS}
            training.append(dict(trace=kind, rps=rate, scores=scores, winner_indices=winners))
    return dict(traces=traces, candidates=[list(c) for c in CANDIDATES], trials=training)


def holdout(specs, slots, training):
    cases, traces = [], {}
    for kind, rates in RATES.items():
        rows, traces[kind] = load_split(kind, "holdout")
        for rate in rates:
            trial, = [t for t in training["trials"] if (t["trace"], t["rps"]) == (kind, rate)]
            evaluated = {}
            def run(case, policy="cross"):
                if (case, policy) not in evaluated:
                    evaluated[case, policy] = replay(rows, specs[case[0]], slots[case], case, kind, rate, policy)
                return evaluated[case, policy]
            for budget in GRIDS:
                selected = CANDIDATES[trial["winner_indices"][str(budget)]]
                require(selected[0] <= budget, "over budget")
                cases.append(dict(trace=kind, rps=rate, budget=budget,
                                  tuned=run(selected), serial=run(selected, "serial"),
                                  fixed=run((budget, 4, 4)), fixed_same_grid=run((selected[0], 4, 4))))
    return dict(traces=traces, cases=cases)


def totals(cases):
    def counts(key):
        return sum(c[key]["good_requests"] for c in cases)
    def signs(key):
        delta = [c["tuned"]["good_requests"]-c[key]["good_requests"] for c in cases]
        return [sum(d > 0 for d in delta), delta.count(0), sum(d < 0 for d in delta)]
    return dict(scored_requests=sum(200 for _ in cases),
                good_requests={k: counts(k) for k in ("tuned", "fixed", "fixed_same_grid", "serial")},
                wins_ties_losses={k: signs(k) for k in ("fixed", "fixed_same_grid", "serial")})


def experiment():
    specs, slots, sources = inputs()
    training = fit(specs, slots)
    frozen = fingerprint(training)
    test = holdout(specs, slots, training)
    require(frozen == fingerprint(training), "holdout changed training choices")
    return dict(kind="analytical_projection", version=1, sources_sha256=sources,
                settings=dict(source_layers=2, projected_layers=28, placement="shared", mem_gib=32,
                              dram="ddr5_4ch", slots=79, max_gen=MAX_GEN, kv_rows=p3.KV_ROWS,
                              projection_bytes=specs[5]["projection_bytes"], replica_bytes=0,
                              ttft_tpot_s={key: list(p4.WORKLOADS["azure_"+key][1:]) for key in RATES},
                              config_order=["cores", "slice_k", "decode_batch"],
                              score_order=["good_requests", "elapsed_s"],
                              rank="max good, min elapsed (ns), min cores, min slices, min B"),
                training=training, training_sha256=frozen, holdout=test,
                totals={str(b): totals([r for r in test["cases"] if r["budget"] == b]) for b in GRIDS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("choose a fresh output")
    report = experiment()
    if args.check:
        require(read(args.check) == report, "projection differs from archive")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(report["totals"])
