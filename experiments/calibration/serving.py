"""Equal-work, no-capture gem5 O3 baselines for cross-request inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import (GEM5, SE, build, check_device, digest, open_bundle, read,
                                    require, run, write)
from ace_compiler.replay import _audit, _decode, metrics, replay
from roi import measure

CONFIG = ROOT / "models/qwen-tiny-cross.json"
BATCH = ROOT / "examples/framework/batch.json"


def workloads():
    rows = read(BATCH)
    # All requests arrive together. Only change the middle prompt length
    # across the two boundary cases. No padding or EOS in the inputs.
    def tail(n):
        return [rows[0], dict(rows[1], prompt=[(17*i+1) % 256 for i in range(n)]), *rows[2:]]

    return {"one_slot": (rows, 1, 1), "one_lane": (rows, 3, 1), "two_lanes": (rows, 3, 2),
            "prompt64": (tail(64), 3, 2), "prompt65": (tail(65), 3, 2)}


def execute(root, case):
    rows, slots, lanes = workloads()[case]
    dest = root / case
    dest.mkdir()
    bundle = root / "model"
    write(dest / "batch.json", rows)
    write(dest / "timed.json", [dict(r, arrival_ns=0) for r in rows])
    options = dict(slots=slots, decode_batch=lanes)
    # Check complete logits and KV separately. The timings below include
    # only the streaming scheduler/forward pass and token timestamp records.
    run(bundle, dest / "batch.json", dest / "gate", engine="sde", verify=True, **options)
    for mode in ("serial", "cross"):
        replay(bundle, dest / "timed.json", dest / mode, engine="gem5", policy=mode,
               pim_detail=True, stable_argv=True, max_ticks=20_000_000_000, **options)


def tokens(rows):
    return [[o[k] for k in ("id", "token_ids", "valid_kv", "finish_reason")] for o in rows]


def collect_case(root, case, cfg, plan, bundle_hash, simulator_hash):
    rows, slots, lanes = workloads()[case]
    dest = root / case
    gate = read(dest / "gate/result.json")
    oracle = read(dest / "gate/oracle.json")
    require(gate["verified"] and gate["checks"] == ["sde-cross", "sde-serial"] and
            gate["bundle_sha256"] == bundle_hash and oracle["passed"] and
            all(digest(dest / "gate" / mode / "actual.bin") == gate["output_sha256"]
                for mode in gate["checks"]), "SDE or NumPy gate failed")
    require(read(dest / "gate/requests.json") ==
            [dict(r, arrival_epoch=0, eos_token=None) for r in rows], "incorrect validation inputs")
    reports = {}
    for mode in ("serial", "cross"):
        job = dest / mode
        raw = job / ("gem5-" + mode)
        report = read(job / "result.json")
        trace, e, layout = report["requests"], report["execution"], report["memory"]
        reqs = read(job / "requests.json")
        require(reqs == [dict(r, arrival_ns=0, eos_token=None, cancel_ns=None) for r in rows]
                and report["requests_sha256"] == digest(job / "requests.json")
                and report["bundle_sha256"] == bundle_hash and report["policy"] == mode
                and report["simulator_sha256"] == simulator_hash
                and report["engine"] == "gem5" and report["clock"] == "gem5"
                and report["output_sha256"] == digest(raw / "actual.bin")
                and layout["slots"] == slots and layout["decode_batch"] == lanes
                and layout["pim_detail"] and layout["stable_argv"]
                and tokens(trace) == tokens(gate["requests"]),
                "workload, token, capacity or binary mismatch")
        decoded, events = _decode(raw / "actual.bin", reqs, e, layout, cfg, None)
        summary = read(raw / "gem5/summary.json")
        require(summary["guest_args"] == ["--replay", "../../../model/weights.bin",
                                          "batch.bin", "actual.bin"], "unexpected guest arguments")
        checked = dict(summary["guest_metrics"])
        _audit(reqs, decoded, events, checked, plan, layout, mode == "serial", False)
        require(checked == e and decoded == trace and metrics(trace, e["elapsed_ns"]) == report["metrics"],
                "corrupt timing record")
        for field in ("epochs", "slots", "events", "decode_batches", "commands", "chunks",
                      "graph_events", "decode_steps", "publications", "plan_callbacks"):
            require(gate["execution"][field] == e[field], f"schedule differs at {field}")
        device = check_device(raw, cfg, trace, reqs, e, layout)
        require(device == report["device"], "inconsistent gem5 device counts")
        stat = measure(raw / "gem5", 4)
        require(stat["ticks"] >= 1000*e["elapsed_ns"] and
                stat["matrix_ops"] == device["matrix_ops"], "bad ROI")
        require(bool(e["paired_in_flight_ticks"]) == bool(e["paired_steps"]), "bad pairing")
        reports[mode] = dict(roi=stat, metrics=report["metrics"], timed_events=events,
                             paired_epochs=e["paired_steps"], paired_decodes=e["paired_decode_steps"],
                             in_flight_ticks=e["paired_in_flight_ticks"], pim=device)
    a, b = reports["serial"], reports["cross"]
    require(a["roi"]["config"] == b["roi"]["config"] and
            a["pim"]["roi_begin_tick"] == b["pim"]["roi_begin_tick"] and
            a["pim"]["detail_counters"] == b["pim"]["detail_counters"] and
            a["pim"]["pim_macs"] == b["pim"]["pim_macs"] and
            a["pim"]["detail_parameters"] == b["pim"]["detail_parameters"],
            "unequal machine or PIM work")
    return dict(slots=slots, decode_batch=lanes, prompts=[len(r["prompt"]) for r in rows],
                capacity=layout["capacity"], arena_bytes=layout["arena_bytes"],
                tokens=tokens(trace), reference=gate["reference"], gate_sha256=gate["output_sha256"],
                workload_sha256=report["requests_sha256"], commands=e["commands"],
                events=e["events"], decode_batches=e["decode_batches"],
                ticks_saved=a["roi"]["ticks"]-b["roi"]["ticks"],
                serial_over_cross=a["roi"]["ticks"]/b["roi"]["ticks"], **reports)


def collect(root):
    cfg, plan, manifest = open_bundle(root / "model")
    require(cfg == read(CONFIG), "model differs from Qwen-Tiny")
    bundle_hash = digest(root / "model/manifest.json")
    gem5_hash = digest(GEM5)
    results = {k: collect_case(root, k, cfg, plan, bundle_hash, gem5_hash) for k in workloads()}
    require(not results["one_slot"]["cross"]["paired_epochs"], "invalid negative control")
    configs = [r[m]["roi"].pop("config") for r in results.values() for m in ("serial", "cross")]
    require(all(c == configs[0] for c in configs), "different machines across runs")
    for k, row in results.items():
        print(k, row["serial"]["roi"]["ticks"], row["cross"]["roi"]["ticks"],
              f"{row['serial_over_cross']:.6f}x", flush=True)
    return dict(model=cfg, source=manifest["source"], bundle_sha256=bundle_hash,
                gem5_sha256=gem5_hash, se_sha256=digest(SE), config=configs[0], cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--audit", action="store_true", help="recheck an existing result against raw runs")
    args = parser.parse_args()
    root = args.out.resolve()
    if args.audit:
        require(collect(root) == read(root / "baseline.json"), "changed baseline")
        return
    require(args.jobs > 0, "jobs must be positive")
    root.mkdir(parents=True)
    build(CONFIG, None, root / "model")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda case: execute(root, case), workloads()))
    write(root / "baseline.json", collect(root))


if __name__ == "__main__":
    main()
