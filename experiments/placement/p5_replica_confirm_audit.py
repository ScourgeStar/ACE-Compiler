"""Verify all 5 x 4 independent H64 runs. Report paired ROI, without selecting a mask."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_replica_confirm as confirm
from ace_compiler.framework import (audit_execution, check_device, decode_output, digest,
                                    open_bundle, read, require, write)
from ace_compiler.graph import execution_from_result
from ace_compiler.requests import normalize_requests

trial, cache = confirm.trial, confirm.cache
SUMMARY = HERE / "p5_replica_confirm.json"


def inspect(root, seed, label, profile):
    bundle, request, out, key = confirm.task(root, seed, label)
    require(cache.reuse(out, key, confirm.CAPTURE), "incomplete confirmation")
    cfg, plan, manifest = open_bundle(bundle)
    reqs = normalize_requests(read(request), cfg)
    report, oracle = read(out / "result.json"), read(out / "oracle.json")
    layout, pl = report["memory"], plan["placement"]
    require(report["verified"] and report["source"] == "synthetic"
            and report["engine"] == "gem5" and report["policy"] == "cross"
            and report["bundle_sha256"] == key["bundle"]
            and report["simulator_sha256"] == profile["tools"]["gem5.fast"]
            and report["requests_sha256"] == digest(out / "requests.json")
            and read(out / "requests.json") == reqs, "unexpected trial identity")
    required = ("memory_gib", "num_cores", "private_l2", "pim_detail", "pim_quantum_divisor",
                "pim_cacheable_io", "decode_thread", "prefill_slice_layers", "slots", "decode_batch")
    require(all(layout.get(k) == key["schedule"][k] for k in required)
            and layout.get("prefill_threads", 1) == layout.get("tensor_parallel", 1) == 1
            and layout["group_size"] == 2 and layout["replica_masks"] == pl["masks"]
            and layout["replica_bytes"] == pl["replica_bytes"], "changed execution layout")
    guest = out / "gem5-cross"
    require(oracle["passed"] and oracle["greedy_match"] and report["checks"]
            == ["sde-cross", "sde-serial", "gem5-cross"], "numerical checks missing")
    results = decode_output(guest / "actual.bin", reqs, cfg, True, None)
    require(results == report["requests"], "guest output mismatch")
    for engine in report["checks"]:
        require(digest(out / engine / "actual.bin") == report["output_sha256"], "output mismatch")
        audit_execution(read(out / engine / "execution.json"), reqs, results, plan, layout,
                        int(engine == "sde-serial"))
    ex = read(guest / "execution.json")
    dag = execution_from_result(bundle, out / "result.json")
    require(ex == report["execution"] and sum(bool(e.get("dispatch_verified"))
            for e in dag["epochs"]) == ex["paired_steps"], "unverified launch")
    dev = check_device(guest, cfg, results, reqs, ex, layout)
    raw = read(guest / "gem5/summary.json")
    ticks = dev["roi_end_tick"] - dev["roi_begin_tick"]
    require(trial.study.hardware(guest / "gem5/config.ini") == profile["identity"]["hardware"]
            and raw["roi_us"] == ticks / 1e6 and raw["guest_metrics"] == ex
            and dev == report["device"] and len(dev["channels"]) == 4, "wrong hardware, ROI or DDR")
    work = dict(requests=report["requests_sha256"], output=report["output_sha256"],
                events=cache.fingerprint([ex[k] for k in ("events", "layer_ranges", "decode_batches")]),
                matrix_ops=dev["matrix_ops"], pim_macs=dev["pim_macs"], commands=ex["commands"],
                chunks=ex["chunks"], decode_steps=ex["decode_steps"])
    return work, dict(masks=pl["masks"], replica_bytes=pl["replica_bytes"],
                      elf=manifest["sha256"]["ace-gem5"], sde=manifest["sha256"]["ace-sde"],
                      receipt=digest(out / "receipt.json"), roi_ticks=ticks,
                      dispatch_windows=ex["dispatch_windows"], paired_steps=ex["paired_steps"],
                      overlap_ticks=ex["paired_in_flight_ticks"], rank_jobs=dev["rank_jobs"],
                      kv_visibility_ticks=dev["detail_counters"]["pimKvVisibilityTicks"],
                      max_quantum_ticks=max(c["MaxQuantumTicks"] for c in dev["channels"]),
                      refresh_misses=sum(c["RefreshDeadlineMisses"] for c in dev["channels"]),
                      host_blocks=int(raw["roi_metrics"]["host_pkts_blocked_by_pim"]),
                      host_read_bytes=int(raw["roi_metrics"]["dram_read_bytes_total"]),
                      max_abs_logits=oracle["max_abs_logits"], max_abs_kv=oracle["max_abs_kv"])


def collect(root):
    frozen = confirm.verify_frozen(root)
    profile, meta = read(trial.PROFILE), read(root / "provenance.json")
    groups = []
    for seed, _, _ in confirm.CASES:
        rows, work = {}, None
        for label in confirm.LABELS:
            actual, rows[label] = inspect(root, seed, label, profile)
            require(work is None or work == actual, "unequal workload or output")
            work = actual
        groups.append(dict(seed=seed, work=work, rows=rows))
    return dict(design=frozen, design_sha256=cache.fingerprint(frozen),
                provenance=digest(root / "provenance.json"), revision=meta["revision"],
                dirty=meta["dirty"], tools=meta["tools"],
                driver=meta["files"]["experiments/placement/p5_replica_confirm.py"],
                audit=digest(Path(__file__)), groups=groups)


def check(data):
    frozen = confirm.design()
    require(data["design"] == frozen and data["design_sha256"] == cache.fingerprint(frozen)
            and data["tools"] == read(trial.PROFILE)["tools"]
            and [g["seed"] for g in data["groups"]] == [s for s, _, _ in confirm.CASES],
            "changed frozen experiment")
    cfg = confirm.bench.config()
    sizes = trial.study.plan_placement(cfg, "shared")["matrix_bytes"]
    requests = {cache.fingerprint(confirm.bench.workload(k)) for k in ("train", "holdout")}
    receipts, sde = set(), {}
    differences = {k: [] for k in confirm.LABELS[1:]}
    for (seed, n, m), group in zip(confirm.CASES, data["groups"], strict=True):
        raw = confirm.workload(seed, n, m)
        require(cache.fingerprint(raw) not in requests, "request reuse")
        requests.add(cache.fingerprint(raw))
        encoded = (json.dumps(normalize_requests(raw, cfg), indent=2) + "\n").encode()
        events = [[0, 1, 0, n], [1, 1, 0, n], [2, 2, 1, m], [3, 2, 1, m]]
        work = group["work"]
        require(work["requests"] == hashlib.sha256(encoded).hexdigest()
                and work["events"] == cache.fingerprint([events, [[0, 2], [2, 4]]*2, [[], [], [1], [1]]])
                and work["commands"] == 88 and work["chunks"] == work["decode_steps"] == 2
                and work["matrix_ops"] == 9216 and work["pim_macs"] == 294912 + 2*64*4*(2*n+3),
                "wrong fixed H64 work")
        rows = group["rows"]
        require(set(rows) == set(confirm.LABELS), "missing candidate")
        for label, row in rows.items():
            expected = frozen["candidates"][label]
            require(all(row[k] == v for k, v in expected.items())
                    and sde.setdefault(label, row["sde"]) == row["sde"]
                    and row["receipt"] not in receipts, "wrong candidate binary or receipt")
            receipts.add(row["receipt"])
            trial.archive._check_dispatch(row, sizes)
            require(0 <= row["max_abs_logits"] < 0.01 and 0 <= row["max_abs_kv"] < 0.01
                    and 0 < row["max_quantum_ticks"] < row["roi_ticks"] and not row["refresh_misses"]
                    and row["kv_visibility_ticks"] == rows["baseline"]["kv_visibility_ticks"] > 0
                    and row["rank_jobs"] == 144, "invalid numerical or DDR evidence")
            if label != "baseline":
                differences[label].append(rows["baseline"]["roi_ticks"] - row["roi_ticks"])
    return {name: dict(wins=sum(v > 0 for v in vals), ties=vals.count(0),
                       losses=sum(v < 0 for v in vals), min_ticks=min(vals),
                       median_ticks=median(vals), max_ticks=max(vals))
            for name, vals in differences.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="recheck all original captures")
    parser.add_argument("--out", type=Path, help="existing summary to check or new destination")
    args = parser.parse_args()
    dest = args.out or SUMMARY
    data = collect(confirm.locate(args.work)) if args.work else read(dest)
    print("Savings against frozen zero-replica control", check(data))
    if args.work:
        if dest.exists():
            require(read(dest) == data, "changed trial summary")
        else:
            write(dest, data)


if __name__ == "__main__":
    main()
