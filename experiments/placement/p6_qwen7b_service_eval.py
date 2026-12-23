"""Rebuild P6 analytical service estimates or compare them with the archive.

All simulations use the same queue, head accounting, energy assumptions and
partial-slice overhead. Historical controls and hardware sensitivities are
identified separately from the P6 serial versus cross-request comparison.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))

from ace_compiler import deployment
from ace_compiler.framework import read, require
from ace_compiler.weights import normalize_config
import p3_qwen7b_azure_sim as p3
import p4_qwen7b_azure_eval as p4
import p5_trace_tuning as p5
import p6_adaptive_tuning as p6t

ARCHIVE = HERE / "p6_qwen7b_service_eval.json"
HISTORICAL = ("p3_qwen7b_summary", "p4_7b_tp_baseline", "p4_7b_tp_opt",
              "p4_7b_shape_calibration", "p5_7b_pairs")
V2 = ("p6_7b_p0_contention_v2", "p6_7b_p2_7b_anchors")
SLO = {"code": (120., 0.500), "conv": (60., 0.400)}
STRESS = {"code": (0.008, 0.016, 0.024), "conv": (0.014, 0.024, 0.036)}
FIRST = {"code": (0.016, 0.024, 0.032), "conv": (0.024, 0.036, 0.048)}


def index(rows):
    result = {r["tag"]: r for r in rows}
    require(len(result) == len(rows), "duplicate calibration tag")
    return result


def cost(table, tag, mode, *, m=64, pos=0, b=4, kv=128, dual=False):
    r = table.get(tag, {})
    require(all(r.get(k) == v for k, v in dict(
        placement="shared", mode=mode, m=m, b=b, s_kv=kv, pos_offset=pos,
        dec_batches=1, refresh_deadline_misses=0, tp=4,
        sim_extra=["--pim-dual-row-buffer"] if dual else []).items()),
        f"invalid or missing single-batch anchor {tag}")
    require((r["grid"], r["ffn_tp"], r["num_cores"]) ==
            (("1x4", 4, 5) if mode == "decode" and b == 4 else
             ("2x4+ffn1x8", 8, 8 if mode == "prefill" else 9)),
            f"wrong grid in {tag}")
    return p4._cost(r)


def hybrid_curves(v2, prior):
    """Use one simulator generation for the P6 Decode curve and overlap.

    B1..3 have a single measured S128 point each. Estimate the KV increment
    per request from B4 on the same simulator, preserving all observations.
    """
    base = {b: cost(v2, f"anc_dec_shared_b{b}_s128", "decode", b=b) for b in (1, 2, 3)}
    base[4] = cost(v2, "dec_v2_b4_s128_legacy", "decode")
    high = cost(v2, "dec_v2_b4_s2048_legacy", "decode", kv=2048)
    delta = [a-b for a, b in zip(high, base[4])]
    require(min(delta) >= 0 and all(base[b][0] <= base[b+1][0] for b in (1, 2, 3)),
            "nonmonotone Decode calibration")
    dec = {(b, 128): v for b, v in base.items()}
    dec[4, 2048] = high
    for b in (1, 2, 3):
        dec[b, 2048] = tuple(x + dx*b/4 for x, dx in zip(base[b], delta))

    pre = {(64, 0): cost(v2, "pre_v2_hyb8p_m64_pos0", "prefill")[:2]}
    single = []
    for m, b in ((64, 1), (64, 2), (64, 3), (32, 4), (16, 4)):
        ser, cross = [cost(v2, f"anc_hyb8p_m{m}_b{b}_s128_{policy}", policy, m=m, b=b)
                      for policy in ("serial", "cross")]
        local = tuple(x-y for x, y in zip(ser[:2], base[b][:2]))
        require(min(local) > 0, "serial-minus-decode must leave positive Prefill work")
        if m != 64:
            pre[m, 0] = local
        eff = (ser[0]-cross[0])/min(local[0], base[b][0])
        require(eff <= 1, "impossible overlap")
        single.append((m, 0, b, 128, eff))

    # The two position probes are paired within the older 8P reuse suite.
    # Transfer only their incremental context cost, never the base latency.
    lo, hi = [cost(prior, f"pre_hyb8p_m64_pos{pos}", "prefill", pos=pos) for pos in (0, 512)]
    increase = [a-b for a, b in zip(hi[:2], lo[:2])]
    require(min(increase) >= 0, "invalid context cost")
    for m in (16, 32, 64):
        pre[m, 512] = tuple(x + dx*m/64 for x, dx in zip(pre[m, 0], increase))

    # Optimistic hardware sensitivity. Isolate the overlap effect by keeping
    # the same standalone costs and computing efficiency from Dual-RB probes.
    dual = []
    for kv, tag in ((128, "pair_hyb8p_b4_db1_cross_drb"), (2048, "pair_hyb8p_b4_s2048_cross_drb")):
        d = cost(v2, f"dec_v2_b4_s{kv}_drb", "decode", kv=kv, dual=True)[0]
        c = cost(v2, tag, "cross", kv=kv, dual=True)[0]
        p = pre[64, 0][0]
        eff = (p+d-c)/min(p, d)
        require(eff <= 1, "impossible Dual-RB overlap")
        dual.append((kv, eff))
    return p4._curves(pre), p4._curves(dec), single, dual


def build_p6_systems():
    names = (*HISTORICAL, *V2, "p6_7b_p0_8p_reuse", "p6_7b_lmhead")
    sources = {s: HERE / (s + ".json") for s in names}
    with TemporaryDirectory() as tmp:
        combined = Path(tmp) / "historical.json"
        combined.write_text(json.dumps(read(sources[HISTORICAL[3]]) + read(sources[HISTORICAL[4]])),
                            encoding="utf-8")
        systems = p4.build_p4_calibration(*(sources[s] for s in HISTORICAL[:3]), combined)
    v2 = index([row for name in V2 for row in read(sources[name])])
    pre, dec, single, dual = hybrid_curves(v2, index(read(sources["p6_7b_p0_8p_reuse"])))
    head_rows = read(sources["p6_7b_lmhead"])
    heads = p6t.head_costs(head_rows)
    for scfg in systems.values():
        scfg.update(head_backend="cpu_1c", head_cost=heads["cpu_1c"], comparison="historical")
    base = systems["p4_opt_2x4_k4_crs"]
    for key, policy, head, drb in (
        ("p6_hyb8p_cpu_k4_crs", "cross", "cpu_1c", False),
        ("p6_hyb8p_k4_ser", "serial", "pim_4ch", False),
        ("p6_hyb8p_k4_crs", "cross", "pim_4ch", False),
        ("p6_hyb8p_drb_k4_crs", "cross", "pim_4ch", True),
    ):
        systems[key] = dict(base, label=key, grid="2x4+ffn1x8", ffn_tensor_parallel=8,
                            policy=policy, prefill=pre, decode=dec, overlap=single if policy == "cross" else [],
                            dual_efficiency={(64, 4): dual} if drb else {},
                            head_backend=head, head_cost=heads[head],
                            comparison="hardware-sensitivity" if drb else "P6",
                            overlap_source="v2 single-batch", active_grid_tail_proxy=[])

    standard = systems["p6_hyb8p_k4_crs"]
    systems["p6_hyb8p_exact_k4_crs"] = dict(standard, same_context=True, comparison="overlap-sensitivity")
    systems["p6_hyb8p_capped"] = dict(standard, k_coarse=4, comparison="cadence-sensitivity")

    files = [*sources.values(), p3.QWEN7B_CFG_PATH, Path(__file__),
             *(Path(module.__file__) for module in (p3, p4, p5, p6t)),
             ROOT / "tools/ace-run/cadence.h", ROOT / "tools/ace-run/replay.c",
             *(ROOT / f"experiments/traces/AzureLLMInferenceTrace_{k}.csv" for k in SLO)]
    meta = dict(
        sha256_lf={str(p.relative_to(ROOT).as_posix()): hashlib.sha256(
            p.read_text(encoding="utf-8").encode()).hexdigest() for p in files},
        model="Qwen2.5-7B BF16, 28 layers, 4 DDR5 channels, maximum 4096 KV rows",
        cost_units=["ns", "decimal GB host reads", "decimal GB PIM bursts"],
        head_costs=heads, head_pim_batches_measured=sorted(r["batch"] for r in head_rows if r["mode"] == "pim_4ch"),
        hybrid_8p_overlap_single_rb=single, dual_m64_b4_pos0=dual,
        partial_slice_ns=p6t.SLICE_OVERHEAD_NS,
        dynamic=dict(fine=2, coarse=7, capped_coarse=4, layers=28, ttft_release_fraction=0.7,
                     tpot_reserve_fraction=0.1),
        slo_seconds=SLO,
        limits=[
            "14x two-layer zero-weight timing, uniform layers. No 28-layer O3 service measurement.",
            "Historical grids use P3-P5 costs and CPU-1c sampling. Compare policies within a grid and head backend.",
            "P6 v2 and anchors share a simulator. B4 standalone Decode is a 5-core proxy for 9 cores.",
            "B1-B3 at S128 are measured. Scale the B4 S128-S2048 KV increment by B/4. Flat below, linear above.",
            "Hybrid M64 uses v2 reads. M16/32 use serial minus Decode. Earlier Hybrid pos0-512 deltas scale by M/64.",
            "Single-RB transfers efficiency only within measured M and B. Unmatched shapes receive zero savings.",
            "The strict context sensitivity also requires matching Prefill position and mean input KV.",
            "Dual-RB only changes M64 B4 pos0 overlap inside S128-2048. All other pairs use Single-RB.",
            "Each first token adds a separate B1 head. Decode adds one PIM batch (missing B2/3 interpolated) or B CPU-1c calls.",
            "Head ROIs include one embedding, final norm and greedy sampling. Prompt embedding traffic is not separately calibrated.",
            "Every partial slice adds the same assumed 200 us. Slice barriers and heads earn no overlap credit.",
            "Power coefficients are scenarios. Static CPU, DRAM and PIM plus dynamic host reads, PIM bursts and dense MACs.",
            "24 GiB is capacity analysis only. Each holdout group replays 400 unique rows at three rates, capped at 256 outputs.",
        ],
    )
    return systems, meta


# (short ID, calibration, dynamic slicing, display label)
CONTROLS = (
    ("cpu_avx512", "cpu_avx512_1x4_opt", False, "CPU AVX-512"),
    ("cpu_ace16", "cpu_ace16_1x4_opt", False, "CPU ACE16"),
    ("full", "p4_opt_full_k4_crs", False, "Full 2+2"),
    ("staggered", "p4_opt_ghalf_k4_crs", False, "Staggered G-half"),
    ("selective", "p4_opt_sel125_k4_crs", False, "Selective 12.5%"),
    ("p3", "p3_4x1_k0", False, "P3 Shared 4x1"),
)
POLICIES = (
    ("p4_1x4_k4", "p4_opt_1x4_k4_crs", False, "P4 1x4 fixed K4"),
    ("p5_2x4_k4", "p4_opt_2x4_k4_crs", False, "P5 2x4 fixed K4"),
    ("p6_hyb8p_cpu", "p6_hyb8p_cpu_k4_crs", False, "P6 Hybrid, CPU head, K4"),
    ("p6_hyb8p_ser", "p6_hyb8p_k4_ser", False, "P6 Hybrid, PIM head, serial K4"),
    ("p6_hyb8p_k4", "p6_hyb8p_k4_crs", False, "P6 Hybrid, PIM head, cross K4"),
    ("p6_hyb8p_exact", "p6_hyb8p_exact_k4_crs", False, "P6 K4, strict context sensitivity"),
    ("p6_hyb8p_dyn4", "p6_hyb8p_capped", True, "P6 Hybrid, PIM head, dynamic K2..4"),
    ("p6_hyb8p_dyn", "p6_hyb8p_k4_crs", True, "P6 Hybrid, PIM head, dynamic K"),
    ("p6_hyb8p_drb_dyn", "p6_hyb8p_drb_k4_crs", True, "P6 Dual-RB sensitivity, dynamic K"),
)


def evaluate():
    cfg = normalize_config(read(p3.QWEN7B_CFG_PATH))
    plans = p4._plans(cfg)
    systems, meta = build_p6_systems()
    traces = {}
    for kind in SLO:
        path = ROOT / f"experiments/traces/AzureLLMInferenceTrace_{kind}.csv"
        traces[kind, "first"] = p3.load_azure_trace(path, 200)
        traces[kind, "holdout"] = p5.load_split(kind, "holdout")[0]

    @lru_cache(maxsize=None)
    def slots(key, dynamic, mem):
        s = systems[key]
        return deployment.grid_slot_capacity(
            cfg, plans[s["placement"]], mem, p3.KV_ROWS, generation=p5.MAX_GEN,
            decode_batch=4, prefill_threads=s["prefill_threads"], tensor_parallel=s["tensor_parallel"],
            ffn_tensor_parallel=s.get("ffn_tensor_parallel"), pim_lm_head=s["head_backend"] == "pim_4ch",
            prefill_slice_layers=2 if dynamic else s["slice_k"])

    @lru_cache(maxsize=None)
    def run(key, dynamic, mem, kind, split, rate):
        ttft, tpot = SLO[kind]
        return p6t.simulate_service(traces[kind, split], systems[key], slots=slots(key, dynamic, mem),
                                    mem_gib=mem, dynamic=dynamic, offered_rps=rate,
                                    k_coarse=systems[key].get("k_coarse", 7),
                                    ttft_slo_s=ttft, tpot_slo_s=tpot)

    first = []
    for kind, rates in FIRST.items():
        for mem in (24, 32):
            for rate in rates:
                for _, key, dynamic, label in CONTROLS + POLICIES:
                    s = systems[key]
                    r = run(key, dynamic, mem, kind, "first", rate)
                    first.append(dict(
                        trace="azure_"+kind, mem_gib=mem, offered_rps=rate,
                        system=key+("_dyn" if dynamic else ""), label=label,
                        comparison=s["comparison"], head=s["head_backend"], oom=r["oom"],
                        slots=slots(key, dynamic, mem), weight_ratio=s["weight_ratio"],
                        good_requests=r["good_requests"], slo_pct=r["slo_attainment_pct"],
                        goodput_rps=r["goodput_rps"], output_tok_s=r["total_tok_s"],
                        ttft_p99_ms=r["ttft_p99_ms"], tpot_p99_ms=r["tpot_p99_ms"],
                        ttft_p50_ms=r["ttft_p50_ms"], tpot_p50_ms=r["tpot_p50_ms"],
                        itl_p99_ms=r["itl_p99_ms"], output_tok_per_j=r["total_tok_per_j"]))

    def holdout(loads):
        results = {}
        for sid, key, dynamic, label in POLICIES:
            runs = []
            hist, coverage = Counter(), Counter()
            for kind, rates in loads.items():
                for rate in rates:
                    r = run(key, dynamic, 32, kind, "holdout", rate)
                    require(not r["oom"], "unexpected 32 GiB OOM")
                    hist.update(r["batch_hist"])
                    coverage.update(r["coverage"])
                    runs.append(dict(trace="azure_"+kind, rps=rate, good=r["good_requests"],
                                     slo_pct=r["slo_attainment_pct"], ttft_p99_ms=r["ttft_p99_ms"],
                                     tpot_p99_ms=r["tpot_p99_ms"], itl_p99_ms=r["itl_p99_ms"],
                                     output_tok_s=r["total_tok_s"], goodput_rps=r["goodput_rps"],
                                     output_tok_per_j=r["total_tok_per_j"], head_ns=r["head_ns"],
                                     saved_ns=r["saved_ns"], slice_overhead_ns=r["slice_overhead_ns"],
                                     k_hist=r["k_hist"]))
            good = sum(r["good"] for r in runs)
            results[sid] = dict(
                label=label, comparison=systems[key]["comparison"], head=systems[key]["head_backend"],
                slots=slots(key, dynamic, 32), good_of_1200=good, slo_pct=100*good/1200,
                worst_ttft_p99_ms=max(r["ttft_p99_ms"] for r in runs),
                worst_tpot_p99_ms=max(r["tpot_p99_ms"] for r in runs),
                worst_itl_p99_ms=max(r["itl_p99_ms"] for r in runs),
                batch_hist=dict(hist), coverage=dict(coverage), splits=runs)
        return results

    return dict(version=2, note="Analytical service estimates from archived O3 timing and explicit proxies.",
                meta=meta, azure_200=first, holdout_1200_p5_rates=holdout(p5.RATES),
                holdout_1200_stress_rates=holdout(STRESS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path)
    group.add_argument("--check", type=Path, nargs="?", const=ARCHIVE)
    args = parser.parse_args()
    report = evaluate()
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(json.loads(encoded) == read(args.check), "P6 service projection differs from archive")
        print("P6 service projection verified")
    else:
        (args.out or ARCHIVE).write_bytes(encoded.encode())
    for key in ("holdout_1200_p5_rates", "holdout_1200_stress_rates"):
        print(key)
        for sid, row in report[key].items():
            print(f"  {sid:25s} {row['good_of_1200']:4d}/1200  "
                  f"worst TTFT99={row['worst_ttft_p99_ms']/1000:.1f}s TPOT99={row['worst_tpot_p99_ms']:.1f}ms")


if __name__ == "__main__":
    main()
