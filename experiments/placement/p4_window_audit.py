"""Recheck a raw P4 Azure 1x4 K=2 triplet and compare greedy tokens with two NumPy references.

Run from the repository with OPENBLAS_NUM_THREADS=1. Point --summary at the
original experiment directory's summary, not a standalone copy. Without --out
the deterministic JSON is printed for comparison with an archived audit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests"), str(HERE)]

from ace_compiler.framework import check_device, digest, open_bundle, read, require
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import _audit, _decode, metrics, read_arrivals
from bench_p4_cadence_azure import extract_multi_windows
from economics import evaluate
from framework.oracle import Reference
from p4_provenance import fingerprint, reuse


POLICIES = {"serial": ("ser", 1), "cross": ("crs", 0), "adaptive": ("adp", 2)}


def verify_run(bundle, cfg, plan, inputs, requests, row, tag, policy, mode, simulator):
    folder = bundle.parent / "runs" / tag
    case = folder / f"gem5-{policy}"
    files = ["result.json", *(f"{case.name}/gem5/{f}" for f in ("summary.json", "stats.txt", "config.ini"))]
    require(digest(folder / "receipt.json") == row["receipt_sha256"] and
            reuse(folder, dict(inputs, policy=policy), files), f"{tag}: invalid receipt")
    path = folder / "result.json"
    report = read(path)
    ex, layout = report["execution"], report["memory"]
    require(report["policy"] == policy and report["source"] == "synthetic" and
            layout["tensor_parallel"] == 4 and layout["prefill_grid"] == inputs["grid"] and
            layout["private_l2"] and layout["decode_thread"] and layout["prefill_slice_layers"] == inputs["k"] and
            report["simulator_sha256"] == simulator and report["bundle_sha256"] == digest(bundle / "manifest.json")
            and report["requests_sha256"] == digest(folder / "requests.json")
            and requests == read(folder / "requests.json") and report["output_sha256"] == digest(case / "actual.bin"),
            f"{tag}: invalid replay identity")

    # Reparse guest output so timestamps, token IDs and actual dispatch events
    # used for the comparison are tied to the raw capture.
    replay = dict(ex)
    results, events = _decode(case / "actual.bin", requests, replay, layout, cfg, None)
    _audit(requests, results, events, replay, plan, layout, mode, False)
    require(results == report["requests"] and replay == ex, f"{tag}: guest output differs")
    device = check_device(case, cfg, results, requests, ex, layout)
    m = metrics(results, ex["elapsed_ns"])
    require(device == report["device"] and m == report["metrics"], f"{tag}: counter mismatch")
    slo = evaluate(report, ttft_ns=inputs["ttft"], tpot_ns=inputs["tpot"])
    raw = read(case / "gem5" / "summary.json")
    channels, detail = device["channels"], device["detail_counters"]
    checked = dict(policy=policy, grid=layout["prefill_grid"], slice_k=layout["prefill_slice_layers"],
                   num_cores=raw["num_cores"], request_sha256=inputs["requests"], elf_sha256=inputs["elf"],
                   ttft_slo_ns=inputs["ttft"], tpot_slo_ns=inputs["tpot"], elapsed_ms=ex["elapsed_ns"]/1e6,
                   ttft_p99_ms=m["ttft_ns"]["p99"]/1e6, tpot_p99_ms=m["tpot_ns"]["p99"]/1e6,
                   good_requests=slo["good_requests"], total_requests=slo["total"], goodput_rps=slo["goodput_rps"],
                   paired_steps=ex["paired_steps"], decode_steps=ex["decode_steps"],
                   max_quantum_ns=max(c["MaxQuantumTicks"] for c in channels)/1000,
                   refresh_deadline_misses=sum(c["RefreshDeadlineMisses"] for c in channels),
                   kv_visibility_ticks=detail["pimKvVisibilityTicks"],
                   host_blk=int(raw["roi_metrics"]["host_pkts_blocked_by_pim"]))
    for key, value in checked.items():
        require(value == row[key], f"{tag}: summary mismatch for {key}")

    graph = execution_from_result(bundle, path)
    epochs = [e for e in graph["epochs"] if e.get("dispatch_windows")]
    wins = [w for e in epochs for w in e["dispatch_windows"]]
    require(len(wins) == ex["dispatch_windows"] and all(e["dispatch_verified"] for e in epochs),
            f"{tag}: unverified dispatch")
    counts = Counter((tuple(w["prefill"]), tuple(w["decode"])) for w in wins)
    audit = dict(elapsed_ns=ex["elapsed_ns"], ttft_p99_ns=m["ttft_ns"]["p99"], tpot_p99_ns=m["tpot_ns"]["p99"],
                 good_requests=slo["good_requests"], goodput_rps=slo["goodput_rps"], epochs=ex["epochs"],
                 decode_steps=ex["decode_steps"], nodes=len(graph["nodes"]), dispatch_windows=len(wins),
                 dispatch_checksum=str(ex["dispatch_checksum"]), windows_sha256=fingerprint(wins),
                 window_counts=[dict(prefill=p, decode=d, count=n) for (p, d), n in sorted(counts.items())],
                 host_blk=checked["host_blk"], max_quantum_ns=checked["max_quantum_ns"],
                 refresh_deadline_misses=checked["refresh_deadline_misses"],
                 kv_visibility_ticks=checked["kv_visibility_ticks"],
                 coherence_ticks=device["ring_counters"]["pimCoherenceTicks"],
                 pim_commands=detail["pimDetailedCommands"], rank_jobs=detail["pimRankJobs"])
    return report, audit


def reference_check(cfg, weights, requests, tokens, tp):
    model = Reference(cfg, weights, tp)
    expected, mismatches = [], []
    for req, actual in zip(requests, tokens, strict=True):
        seq, _, _ = model.forward(np.asarray(req["prompt"], dtype=np.uint32), req["max_new_tokens"])
        ref = seq.tolist()
        expected.append(ref)
        for i, (a, b) in enumerate(zip(actual, ref, strict=True), 1):
            if a != b:
                mismatches.append(dict(id=req["id"], step_1based=i, actual=a, reference=b))
                break
    return dict(matching_requests=len(requests)-len(mismatches), first_differences=mismatches,
                tokens_sha256=fingerprint(expected))


def audit_window(summary, window):
    root = summary.parent
    data = read(summary)
    provenance, meta = data["provenance"], data["meta"][window]
    require(provenance == read(root / "provenance.json") and provenance["suite"] == "cadence",
            "invalid cadence provenance")
    kind = window.split("_")[0]
    require(kind in ("code", "conv"), "expected an Azure code or conv window")
    trace = ROOT / "experiments" / "traces" / f"AzureLLMInferenceTrace_{kind}.csv"
    windows = {name: (rows, info) for name, rows, info in extract_multi_windows(trace, kind=kind)}
    require(window in windows and windows[window][1] == meta, "cannot reproduce window from Azure CSV")
    bundle = root / "bundle_shared_t4"
    build = dict(provenance=digest(root / "provenance.json"), config=digest(root / "model_8l_tp4.json"),
                 build=dict(placement="shared", tensor_parallel=4))
    require(reuse(bundle, build, ["manifest.json", "config.json", "plan.json", "ace-gem5", "ace-sde",
                                 "ace-host", "weights.bin"]), "missing TP4 bundle")
    cfg, plan, _ = open_bundle(bundle)
    source = root / f"{window}.json"
    requests = read_arrivals(source, cfg)
    require(read(source) == windows[window][0] and
            all(r["cancel_ns"] is None and r["eos_token"] is None for r in requests),
            "expected an unmodified fixed-length Azure window")
    reports, runs = {}, {}
    for policy, (suffix, mode) in POLICIES.items():
        tag = f"{window}_1x4_k2_{suffix}"
        rows = [r for r in data["runs"] if r["tag"] == tag]
        require(len(rows) == 1, f"missing or ambiguous {tag}")
        if policy == "serial":
            inputs = dict(bundle=digest(bundle / "receipt.json"), elf=digest(bundle / "ace-gem5"),
                          requests=digest(source), grid="1x4", cores=5, threads=4, decode_thread=True,
                          attention="fused", k=2, ttft=rows[0]["ttft_slo_ns"], tpot=rows[0]["tpot_slo_ns"],
                          slots=6, batch=4)
        reports[policy], runs[policy] = verify_run(bundle, cfg, plan, inputs, requests, rows[0], tag,
                                                   policy, mode, provenance["tools"]["gem5.fast"])
    serial = reports["serial"]
    tokens = [r["token_ids"] for r in serial["requests"]]
    for policy, report in reports.items():
        require(report["memory"] == serial["memory"] and report["requests_sha256"] == serial["requests_sha256"]
                and tokens == [r["token_ids"] for r in report["requests"]], f"{policy}: policy mismatch")
        runs[policy]["speedup_vs_serial"] = runs["serial"]["elapsed_ns"]/runs[policy]["elapsed_ns"]
    equal = {key: all(r["execution"][key] == serial["execution"][key] for r in reports.values())
             for key in ("events", "decode_batches", "layer_ranges")}
    return dict(summary_sha256=digest(summary), dirty=provenance["dirty"], model=serial["model"],
                source=serial["source"], window=window, trace=trace.name, raw_span_s=meta["raw_span_s"],
                rows_half_open=[meta["window_start_idx"], meta["window_stop_idx"]],
                scaled_span_ns=meta["scaled_span_ns"], requests_sha256=serial["requests_sha256"],
                requests=len(requests), output_tokens=sum(map(len, tokens)), ttft_slo_ns=inputs["ttft"],
                tpot_slo_ns=inputs["tpot"], dispatch_version=plan["dispatch_version"],
                dedicated_thresholds=plan["adaptive_policy"]["min_kv_for_cross_dedicated"],
                same_across_policies=equal, cross_adaptive_same_windows=(
                    runs["cross"]["windows_sha256"] == runs["adaptive"]["windows_sha256"]),
                runs=runs, common_greedy_tokens_sha256=fingerprint(tokens),
                numpy_greedy_only={f"tp{tp}": reference_check(cfg, bundle / "weights.bin", requests, tokens, tp)
                                   for tp in (4, 1)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--window", required=True, choices=[f"{k}_w{i}" for k in ("code", "conv") for i in range(3)])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    audit = audit_window(args.summary, args.window)
    text = json.dumps(audit, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            print(text, file=stream)
    else:
        print(text)
    return int(audit["numpy_greedy_only"]["tp4"]["matching_requests"] != audit["requests"])


if __name__ == "__main__":
    raise SystemExit(main())
