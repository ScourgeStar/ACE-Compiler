"""Audit matched 4P+1D gem5 Azure bursts and summarize paired window contrasts.

Use --summary with the original directories and optionally --control for the
retained P4 conv_w1. Use --check on a portable archive to recompute trace
selection and statistics without gem5, NumPy or the raw simulator directories.
"""
import argparse
from collections import Counter
import configparser
from itertools import product
import json
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from bench_p4_cadence_azure import MODEL_8L_TP4, extract_multi_windows
from ace_compiler.framework import digest, read, require
from ace_compiler.replay import _distribution
from ace_compiler.weights import normalize_config
from p4_provenance import fingerprint

POLICIES = ("serial", "cross", "adaptive")
TARGETS = {"code": (35_000_000, 2_200_000), "conv": (22_000_000, 1_500_000)}
NAMES = tuple(f"{kind}_w{i}" for kind in TARGETS for i in range(3))
CONTROL = "conv_w1"
PREVIOUS = HERE / "p4_heldout_conv_w1.json"
# The retained run used this same ELF and toolchain. Keep the differences in
# the launch-side Python source explicit even after comparing the raw outputs.
HOST_FILES = tuple("python/ace_compiler/" + name for name in
                   ("__main__.py", "deployment.py", "framework.py"))
LAYOUT = dict(memory_gib=2, slots=6, decode_batch=4, fast_runtime=True, tail_tiles=True, placement="shared",
              memory_map="shared_ddr", replica_bytes=0, num_cores=5, private_l2=True,
              prefill_threads=4, decode_thread=True, prefill_grid="1x4", tensor_parallel=4,
              prefill_slice_layers=2, pim_detail=True, pim_cacheable_io=True,
              pim_quantum_divisor=8, stable_argv=True)
DRAM = dict(devices_per_rank=4, device_bus_width=8, ranks_per_channel=2, banks_per_rank=32,
            bank_groups_per_rank=8, pim_granularity="rank", pim_cmd_launch_lat=150000,
            pim_internal_bw_mult="4.0", pim_quantum_divisor=8, tck=454, trefi=3900000,
            trfc=295000, trp=14545)
DOORBELL = dict(pim_reduction_lanes=16, pim_kv_fence=20000, pim_clwb_lat_per_line=4000,
                pim_detail="true", pim_cacheable_io="true")


def hardware(path):
    """Assert hardware parameters from the per-run gem5 config, in ticks."""
    cfg = configparser.ConfigParser(interpolation=None, strict=False)
    cfg.read(path)
    def check(section, values):
        require(section in cfg and all(cfg[section].get(k) == str(v) for k, v in values.items()),
                f"wrong gem5 settings in {section}")
    check("board.processor.clk_domain", dict(clock=500))
    for n in range(5):
        check(f"board.processor.cores{n}.core", dict(type="BaseO3CPU"))
        check(f"board.cache_hierarchy.l2caches{n}", dict(size=524288))
    for n in range(4):
        check(f"board.memory.mem_ctrl{n}.dram", DRAM)
    check("board.cache_hierarchy.pim_doorbell", DOORBELL)


def origin(path, control):
    data = read(path)
    prov = data["provenance"]
    require(prov == read(path.parent / "provenance.json") and prov["suite"] == "cadence"
            and prov["runner"] == "bench_p4_cadence_azure.py", "wrong provenance")
    if control:
        require(digest(path) == digest(PREVIOUS), "unexpected historical control")
    else:
        require(prov["revision"] and prov["dirty"] is False, "expected clean primary sources")
    bundle = path.parent / "bundle_shared_t4"
    require(read(bundle / "config.json") == normalize_config(MODEL_8L_TP4), "different model")
    files = prov["files"]
    return dict(summary_sha256=digest(path), provenance_sha256=digest(path.parent / "provenance.json"),
                revision=prov["revision"], dirty=prov["dirty"], retained_control=control,
                host={k: files[k] for k in HOST_FILES},
                identity=dict(tools=prov["tools"], bundle={f: digest(bundle / f)
                              for f in ("manifest.json", "config.json", "plan.json", "ace-gem5", "weights.bin")},
                              other_sources_sha256=fingerprint({k: v for k, v in files.items()
                                                                if k not in HOST_FILES})))


def reference_drift(folder, name):
    """Compare TP1 and TP4 NumPy predictions through each first divergence.

    These are predictions from the same input, not guest tensor captures.
    Keep one compact record per request. Only the prefix through the first
    disagreement has identical input histories for the two models.
    """
    import numpy as np
    from p5_quality import compare
    from framework.oracle import Reference
    bundle = folder / "bundle_shared_t4"
    models = [Reference(read(bundle / "config.json"), bundle / "weights.bin", tp) for tp in (1, 4)]
    rows = []
    for req in read(folder / f"{name}.json"):
        prompt = np.asarray(req["prompt"], dtype=np.uint32)
        left, right = [m.forward(prompt, req["max_new_tokens"]) for m in models]
        cmp = compare(left, right, len(prompt))
        step = cmp["first_different_step_1based"]
        item = dict(id=req["id"], common_steps=cmp["common_input_steps"],
                    margin_certified_steps=cmp["margin_certified_steps"],
                    max_abs_logits=cmp["max_abs_logits"], max_abs_kv=cmp["max_abs_kv"])
        if step is not None:
            item["divergence"] = dict(step_1based=step, tp1_token=int(left[0][step-1]),
                                      tp4_token=int(right[0][step-1]),
                                      tp1_margin=cmp["step_margin_a"][-1],
                                      tp4_margin=cmp["step_margin_b"][-1],
                                      max_abs_logits=cmp["step_max_abs_logits"][-1])
        rows.append(item)
    return rows


def load_window(path, name):
    # The existing auditor reconstructs actual.bin, dispatch windows, the graph,
    # DDR counters, receipts, and two independent NumPy greedy references.
    from p4_window_audit import POLICIES as tags, audit_window
    audit = audit_window(path, name)
    if digest(path) == digest(PREVIOUS):
        require(fingerprint(audit) == fingerprint(read(HERE / "p4_heldout_audit.json")),
                "retained P4 re-audit differs")
    audit["source_requests_sha256"] = fingerprint(read(path.parent / f"{name}.json"))
    audit["numpy_tp1_vs_tp4"] = reference_drift(path.parent, name)
    for policy, row in audit["runs"].items():
        run = path.parent / "runs" / f"{name}_1x4_k2_{tags[policy][0]}"
        report = read(run / "result.json")
        folder = run / ("gem5-" + policy) / "gem5"
        hardware(folder / "config.ini")
        raw = read(folder / "summary.json")
        require(all(report["memory"].get(k) == v for k, v in LAYOUT.items())
                and raw["dram"] == "ddr5_4ch" and raw["placement"] == "shared_ddr"
                and raw["num_cores"] == 5 and raw["private_l2"] and raw["pim_detail"]
                and raw["pim_cacheable_io"] and raw["pim_quantum_divisor"] == 8,
                f"{name} inconsistent runtime or DDR configuration")
        events = report["execution"]
        batches = Counter(len(b) for b in events["decode_batches"] if b)
        ring = raw["ring_counters"]
        outcomes = report["requests"]
        device = report["device"]
        row.update(receipt_sha256=digest(run / "receipt.json"), output_sha256=report["output_sha256"],
                   matrix_ops_by_core=device["matrix_ops_per_core"], pim_macs=device["pim_macs"],
                   kv_publications=device["detail_counters"]["pimKvPublications"],
                   batch_histogram=[batches[b] for b in range(1, 5)],
                   dispatch_sequence_sha256=fingerprint([events[k] for k in
                       ("events", "decode_batches", "layer_ranges")]),
                   prefill_overlap_ticks=ring["pimPrefillOverlapTicks"],
                   active_ticks=ring["pimActiveWindowTicks"],
                   quanta_by_channel=[ch["QuantaCompleted"] for ch in device["channels"]],
                   dram_read_bytes=int(raw["roi_metrics"]["dram_read_bytes_total"]),
                   dram_write_bytes=int(raw["roi_metrics"]["dram_write_bytes_total"]),
                   roi_ticks=raw["roi_end_tick"]-raw["roi_begin_tick"],
                   itl_p99_ns=report["metrics"]["itl_ns"]["p99"],
                   # Per request. Store integer numerators to check inclusive SLOs exactly.
                   latency_ns=[[r["first_token_ns"] - r["arrival_ns"],
                                r["finish_ns"] - r["first_token_ns"]] for r in outcomes])
    return audit


def collect(paths, control):
    origins, windows = [], {}
    for path in paths + ([control] if control else []):
        historical = path == control
        source = origin(path, historical)
        origins.append(source)
        groups = {r["suite"] for r in read(path)["runs"] if r["suite"] in NAMES}
        require(groups and (not historical or groups == {CONTROL}), "missing expected Azure suites")
        for name in sorted(groups):
            require(name not in windows, f"duplicate window {name}")
            windows[name] = load_window(path, name)
    return dict(origins=sorted(origins, key=lambda o: o["summary_sha256"]),
                windows=dict(sorted(windows.items())))


def check_window(name, window, expected):
    kind = name.split("_")[0]
    ttft, tpot = TARGETS[kind]
    require(window["window"] == name and window["trace"] == expected["source_csv"]
            and window["rows_half_open"] == [expected["window_start_idx"], expected["window_stop_idx"]]
            and window["scaled_span_ns"] == expected["scaled_span_ns"]
            and window["raw_span_s"] == expected["raw_span_s"]
            and window["requests"] == len(expected["gens"]) == 8
            and window["output_tokens"] == sum(expected["gens"])
            and window["ttft_slo_ns"] == ttft and window["tpot_slo_ns"] == tpot
            and window["dispatch_version"] == 1 and window["dedicated_thresholds"] == [[0]*3]*3
            and window["source"] == "synthetic" and window["model"] == MODEL_8L_TP4["model_name"]
            and set(window["runs"]) == set(POLICIES), f"invalid control, SLO or trace in {name}")
    tp4 = window["numpy_greedy_only"]["tp4"]
    require(tp4["matching_requests"] == 8 and not tp4["first_differences"]
            and tp4["tokens_sha256"] == window["common_greedy_tokens_sha256"], "TP4 tokens differ")
    runs = window["runs"]
    # Derive the arithmetic from the scaled trace lengths, independently of
    # the guest event stream. ABI 2 only emits M16/32/64 tail kernels.
    gens, prompts = expected["gens"], expected["prompts"]
    gaps = [g-1 for g in gens]
    padded = sum(next(m for m in (16, 32, 64) if m >= min(64, p-i))
                 for p in prompts for i in range(0, p, 64))
    positions = sum(sum(range(p+1, p+g)) for p, g in zip(prompts, gens, strict=True))
    cfg = MODEL_8L_TP4
    d, h = cfg["hidden_size"], cfg["head_dim"]*cfg["num_key_value_heads"]
    weights = d*(2*d+2*h+3*cfg["intermediate_size"])
    layers = cfg["num_hidden_layers"]
    matrix_ops = layers*padded*weights//(512*4)
    macs = layers*(sum(gaps)*weights + 2*d*positions)
    for policy, row in runs.items():
        lat = row["latency_ns"]
        require(len(lat) == len(gens) and row["elapsed_ns"] > 0 and
                all(a + b <= row["elapsed_ns"] and a >= 0 and b >= 0
                    for a, b in lat), "invalid service latency")
        good = sum(a <= ttft and b <= n*tpot for (a, b), n in zip(lat, gaps))
        hist = row["batch_histogram"]
        require(row["good_requests"] == good and row["goodput_rps"] == good*1e9/row["elapsed_ns"]
                and row["ttft_p99_ns"] == max(a for a, _ in lat)
                and row["tpot_p99_ns"] == max(b/n for (_, b), n in zip(lat, gaps))
                and row["speedup_vs_serial"] == runs["serial"]["elapsed_ns"]/row["elapsed_ns"],
                f"latency or SLO mismatch in {name} {policy}")
        require(len(hist) == 4 and all(type(x) is int and x >= 0 for x in hist)
                and sum(b*n for b, n in enumerate(hist, 1)) == sum(gaps) == row["decode_steps"]
                and row["matrix_ops_by_core"] == [matrix_ops]*4 + [0] and row["pim_macs"] == macs
                and row["kv_publications"] == layers*sum(gens)
                and row["kv_visibility_ticks"] >= DOORBELL["pim_kv_fence"] * row["kv_publications"]
                and row["pim_commands"] == layers*(7*sum(hist)+8*sum(gaps))
                and row["pim_commands"] <= row["rank_jobs"] <= 8*row["pim_commands"]
                and len(row["quanta_by_channel"]) == 4 and min(row["quanta_by_channel"]) > 0
                and sum(row["quanta_by_channel"]) >= row["rank_jobs"]
                and row["max_quantum_ns"] > 0 and row["refresh_deadline_misses"] == 0
                and 0 < row["elapsed_ns"]*1000 <= row["roi_ticks"]
                and 0 < row["active_ticks"] <= row["roi_ticks"]
                and 0 <= row["prefill_overlap_ticks"] <= row["active_ticks"]
                and row["dispatch_windows"] == sum(w["count"] for w in row["window_counts"])
                and (policy != "serial" or not (row["dispatch_windows"] or row["prefill_overlap_ticks"])),
                f"work or device counter mismatch in {name} {policy}")
    require(window["cross_adaptive_same_windows"] ==
            (runs["cross"]["windows_sha256"] == runs["adaptive"]["windows_sha256"]),
            "window comparison mismatch")
    require(window["source_requests_sha256"] == expected["requests_hash"], "different burst contents")
    require(set(window["same_across_policies"]) == {"events", "decode_batches", "layer_ranges"}
            and all(window["same_across_policies"].values()) ==
            (len({r["dispatch_sequence_sha256"] for r in runs.values()}) == 1), "schedule mismatch")
    tp1 = window["numpy_greedy_only"]["tp1"]
    diffs = tp1["first_differences"]
    require(len({d["id"] for d in diffs}) == len(diffs) == 8 - tp1["matching_requests"]
            and all(1 <= d["id"] <= 8 and d["actual"] != d["reference"]
                    and 1 <= d["step_1based"] <= expected["gens"][d["id"]-1] for d in diffs),
            "TP1 disagreements do not add up")
    drift = window["numpy_tp1_vs_tp4"]
    require([r["id"] for r in drift] == list(range(1, 9)), "wrong reference request order")
    disagreements = []
    for row, generated in zip(drift, expected["gens"], strict=True):
        steps = row["common_steps"]
        require(0 <= row["margin_certified_steps"] <= steps <= generated and steps > 0
                and min(row["max_abs_logits"], row["max_abs_kv"]) >= 0, "invalid reference drift")
        if d := row.get("divergence"):
            require(d["step_1based"] == steps and row["margin_certified_steps"] < steps
                    and 0 <= d["tp1_margin"] <= 2*d["max_abs_logits"] <= 2*row["max_abs_logits"],
                    "divergent token contradicts margin bound")
            disagreements.append(dict(id=row["id"], step_1based=steps, actual=d["tp4_token"],
                                      reference=d["tp1_token"]))
        else:
            require(steps == generated, "short reference prefix without disagreement")
    require(disagreements == diffs, "inconsistent reference token differences")


def resamples(windows):
    """Enumerate all ordered paired bootstrap draws within each workload."""
    groups = [[w for w in windows if w["window"].startswith(kind+"_")] for kind in TARGETS]
    for left, right in product(*(product(g, repeat=len(g)) for g in groups)):
        yield left + right


def contrast(windows, baseline, candidate):
    def estimate(sample):
        def totals(policy):
            r = [w["runs"][policy] for w in sample]
            duration = sum(x["elapsed_ns"] for x in r)
            return duration, sum(x["good_requests"] for x in r)*1e9/duration
        a, ga = totals(baseline)
        b, gb = totals(candidate)
        return a/b, gb-ga
    def interval(values):
        data = sorted(values)
        if len(data) == 1:
            return None
        return [data[ceil(q*len(data))-1] for q in (0.025, 0.975)]
    ratio, gain = estimate(windows)
    boot = [estimate(sample) for sample in resamples(windows)]
    ratios = [w["runs"][baseline]["elapsed_ns"]/w["runs"][candidate]["elapsed_ns"] for w in windows]
    return dict(elapsed_speedup=ratio, speedup_interval_95=interval(v[0] for v in boot),
                goodput_delta_rps=gain, goodput_delta_interval_95=interval(v[1] for v in boot),
                bootstrap_draws=len(boot), faster_windows=sum(r > 1 for r in ratios),
                window_speedup_range=[min(ratios), max(ratios)])


def group(windows, metadata):
    n = sum(w["requests"] for w in windows)
    drift = [r for w in windows for r in w["numpy_tp1_vs_tp4"]]
    result = dict(windows=[w["window"] for w in windows], requests=n,
                  output_tokens=sum(w["output_tokens"] for w in windows),
                  numpy_tp1_vs_tp4=dict(common_steps=sum(r["common_steps"] for r in drift),
                                         margin_certified_steps=sum(r["margin_certified_steps"] for r in drift),
                                         max_abs_logits=max(r["max_abs_logits"] for r in drift),
                                         max_abs_kv=max(r["max_abs_kv"] for r in drift)),
                  tp1_matching=sum(w["numpy_greedy_only"]["tp1"]["matching_requests"] for w in windows),
                  tp4_matching=sum(w["numpy_greedy_only"]["tp4"]["matching_requests"] for w in windows),
                  same_schedule_all_policies=sum(all(w["same_across_policies"].values()) for w in windows),
                  same_dispatch_windows=sum(w["cross_adaptive_same_windows"] for w in windows),
                  same_cross_adaptive_schedule=sum(
                      w["runs"]["cross"]["dispatch_sequence_sha256"] ==
                      w["runs"]["adaptive"]["dispatch_sequence_sha256"] for w in windows))
    for policy in POLICIES:
        runs = [w["runs"][policy] for w in windows]
        duration = sum(r["elapsed_ns"] for r in runs)
        good = sum(r["good_requests"] for r in runs)
        latency = [pair for r in runs for pair in r["latency_ns"]]
        gaps = [g-1 for w in windows for g in metadata[w["window"]]["gens"]]
        result[policy] = dict(
            total_ms=duration/1e6, good_requests=good, goodput_rps=good*1e9/duration,
            output_tokens_per_s=result["output_tokens"]*1e9/duration,
            ttft_ns=_distribution(t for t, _ in latency),
            tpot_ns=_distribution(t/g for (_, t), g in zip(latency, gaps, strict=True)),
            batch_histogram=list(map(sum, zip(*(r["batch_histogram"] for r in runs)))),
            pim_commands=sum(r["pim_commands"] for r in runs),
            matrix_ops=sum(sum(r["matrix_ops_by_core"]) for r in runs),
            pim_macs=sum(r["pim_macs"] for r in runs),
            kv_publications=sum(r["kv_publications"] for r in runs),
            dispatch_windows=sum(r["dispatch_windows"] for r in runs),
            host_blocks=sum(r["host_blk"] for r in runs),
            max_quantum_ns=max(r["max_quantum_ns"] for r in runs),
            refresh_misses=sum(r["refresh_deadline_misses"] for r in runs),
            prefill_overlap_pct=100*sum(r["prefill_overlap_ticks"] for r in runs) /
                                 sum(r["active_ticks"] for r in runs))
    result["cross_vs_serial"] = contrast(windows, "serial", "cross")
    result["adaptive_vs_cross"] = contrast(windows, "cross", "adaptive")
    return result


def summarize(data):
    windows = data["windows"]
    require(set(windows) == set(NAMES), "expected six matched bursts")
    sources = {o["summary_sha256"]: o for o in data["origins"]}
    require(len(sources) == len(data["origins"]) and
            set(sources) == {w["summary_sha256"] for w in windows.values()}, "source mismatch")
    primary = [s for s in sources.values() if not s["retained_control"]]
    require(primary and all(not s["dirty"] and s["revision"] == primary[0]["revision"]
                            and s["host"] == primary[0]["host"]
                            and s["provenance_sha256"] == primary[0]["provenance_sha256"]
                            for s in primary), "mixed primary revisions")
    metadata = {}
    for kind in TARGETS:
        trace = ROOT / "experiments/traces" / f"AzureLLMInferenceTrace_{kind}.csv"
        for name, _, meta in extract_multi_windows(trace, kind=kind):
            metadata[name] = meta
    retained, fresh = [], []
    for name in NAMES:
        window = windows[name]
        source = sources[window["summary_sha256"]]
        require(source["identity"] == primary[0]["identity"], "incompatible tool, source or bundle hashes")
        require(source["dirty"] == window["dirty"], "unreported source edits")
        if source["retained_control"]:
            require(name == CONTROL and source["summary_sha256"] == digest(PREVIOUS), "unrecognized P4 input")
            retained.append(window)
        else:
            fresh.append(window)
        check_window(name, window, metadata[name])
    all_windows = [windows[k] for k in NAMES]
    groups = {"primary": fresh, "all_matched": all_windows}
    # A different wall clock can change which requests are ready to batch.
    # Keep the full experiment and separately report identical event streams.
    for key, rows in list(groups.items()):
        fixed = [w for w in rows if all(w["same_across_policies"].values())]
        if fixed and len(fixed) < len(rows):
            groups[key+"_same_schedule"] = fixed
    if retained:
        groups["retained"] = retained
    for kind in TARGETS:
        groups[kind] = [w for w in all_windows if w["window"].startswith(kind+"_")]
    return dict(kind="gem5_o3_scaled_azure_windows", version=1, memory=LAYOUT, dram=DRAM,
                doorbell=DOORBELL, ticks_per_ns=1000,
                interval_method="paired, stratified by trace, exhaustive ordered bootstrap, nearest rank",
                trace_meta=metadata, groups={k: group(v, metadata) for k, v in groups.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--summary", type=Path, nargs="+", help="raw P4 runner summaries from one clean build")
    action.add_argument("--check", type=Path, help="recompute controls, trace selection and aggregate statistics")
    ap.add_argument("--control", type=Path, help="original retained P4 conv_w1 raw summary")
    ap.add_argument("--out", type=Path, help="new portable audit JSON")
    args = ap.parse_args()
    if args.check:
        if args.out or args.control:
            ap.error("--check accepts no output or raw control")
        report = read(args.check)
        data = report["evidence"]
        require(fingerprint(data) == report["evidence_sha256"] and
                summarize(data) == report["summary"], "archive mismatch")
    else:
        if not args.out:
            ap.error("--summary requires --out")
        if args.out.exists():
            ap.error("use a new output path")
        data = collect(args.summary, args.control)
        report = dict(evidence_sha256=fingerprint(data), evidence=data, summary=summarize(data))
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    for name, item in report["summary"]["groups"].items():
        print(name, item["requests"], "requests", item["cross_vs_serial"])


if __name__ == "__main__":
    main()
