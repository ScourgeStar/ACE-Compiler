"""Run and audit an equal-capacity CPU/ACE and DIMM-PIM comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "python")]

import capacity
import train
from economics import evaluate, compare
from experiments.calibration.roi import measure
from ace_compiler.framework import (build, check_device, digest, open_bundle, prepare_batch,
                                    read, require, run, write)
from ace_compiler.placement import plan_placement
from ace_compiler.replay import _audit, _decode, metrics, replay, read_arrivals

BATCH = ROOT / "examples/framework/batch.json"
SLO = dict(ttft_ns=10_000_000, tpot_ns=5_000_000)
OPTIONS = dict(engine="gem5", slots=3, decode_batch=2, memory_gib=2, pim_detail=True,
               max_ticks=train.TICKS)
MODES = ("serial", "cross")


def cases(scores):
    full = plan_placement(read(train.CONFIG), "full")["projection_bytes"]
    for policy in ("cpu", "full", "shared", "grouped", "staggered"):
        yield policy, dict(placement=policy)
    for name, eighths in (("zero", 0), ("r125", 1), ("selective", 2), ("r500", 4),
                          ("r750", 6), ("r1000", 8)):
        yield name, dict(placement="selective", replica_budget_bytes=full*eighths//8)
    yield "profiled", dict(placement="selective", replica_budget_bytes=full//4, benefits=scores)


def execute(root, sim, case):
    name, kwargs = case
    d = root / name
    d.mkdir()
    build(train.CONFIG, None, d/"model", **kwargs)
    # Captures belong to the numerical gate, never to the timed replay.
    run(d/"model", BATCH, d/"gate", verify=True, simulator=sim, **OPTIONS)
    for policy in MODES:
        replay(d/"model", root/"input.json", d/policy, policy=policy, simulator=sim,
               stable_argv=True, **OPTIONS)


def ids(rows):
    return [(r["id"], r["token_ids"], r["valid_kv"], r["finish_reason"]) for r in rows]


def audit_case(root, sim_hash, name, kwargs):
    d = root/name
    cfg, plan, meta = open_bundle(d/"model")
    bundle = digest(d/"model/manifest.json")
    expected = plan_placement(cfg, kwargs["placement"], kwargs.get("replica_budget_bytes"),
                              kwargs.get("benefits"))
    require(plan["placement"] == expected, "wrong compiled placement")
    gate = read(d/"gate/result.json")
    require(gate["verified"] and gate["checks"] == ["sde-cross", "sde-serial", "gem5-cross"]
            and read(d/"gate/requests.json") == [dict(r, arrival_epoch=0, eos_token=None) for r in read(BATCH)]
            and read(d/"gate/oracle.json")["passed"] and gate["simulator_sha256"] == sim_hash
            and gate["bundle_sha256"] == bundle and
            all(digest(d/"gate"/k/"actual.bin") == gate["output_sha256"] for k in gate["checks"]),
            "logits, valid KV or token gate failed")
    rows = read_arrivals(root/"input.json", cfg)
    layout = prepare_batch(cfg, rows, 3, False, 2, 2, placement=expected)
    layout.update(doorbell_va=meta["doorbell_va"], pim_detail=True, stable_argv=True)
    results = {}
    for mode in MODES:
        job = d/mode
        raw = job/("gem5-"+mode)
        sim = raw/"gem5"
        report = read(job/"result.json")
        e = report["execution"]
        summary = read(sim/"summary.json")
        train.check_guest(sim)
        require(report["bundle_sha256"] == bundle and report["simulator_sha256"] == sim_hash
                and report["memory"] == layout and gate["memory"]["replica_masks"] == expected["masks"]
                and report["policy"] == mode
                and read(job/"requests.json") == rows and report["requests_sha256"] == digest(job/"requests.json")
                and report["output_sha256"] == digest(raw/"actual.bin")
                and summary["guest_args"] == ["--replay", "../../model/weights.bin", "batch.bin", "actual.bin"],
                "wrong inputs, placement or binary")
        events = dict(summary["guest_metrics"])
        trace, timeline = _decode(raw/"actual.bin", rows, e, layout, cfg, None)
        _audit(rows, trace, timeline, events, plan, layout, mode == "serial", False)
        require(events == e and trace == report["requests"] and ids(trace) == ids(gate["requests"])
                and metrics(trace, e["elapsed_ns"]) == report["metrics"], "corrupt replay")
        for key in ("epochs", "slots", "events", "decode_batches", "commands", "chunks",
                    "graph_events", "decode_steps", "publications", "plan_callbacks"):
            require(e[key] == gate["execution"][key], "work differs at " + key)
        dev = check_device(raw, cfg, trace, rows, e, layout)
        require(dev == report["device"], "different GEMV accounting")
        stat = measure(sim, 4)
        # Each run uses the same four capable controllers. The placement
        # may only dispatch to a subset, or may leave them all idle.
        economics = evaluate(report, roi=stat, pim_channels=4, **SLO)
        results[mode] = dict(roi=stat, metrics=report["metrics"], economics=economics,
                             device=dev, paired_ticks=e["paired_in_flight_ticks"],
                             host_blocked=int(summary["roi_metrics"]["host_pkts_blocked_by_pim"]),
                             logical_commands=e["commands"], requests=trace)
    a, b = results["serial"], results["cross"]
    require(a["device"]["roi_begin_tick"] == b["device"]["roi_begin_tick"]
            and a["device"]["detail_counters"] == b["device"]["detail_counters"]
            and not a["paired_ticks"] and bool(b["paired_ticks"]) == (name != "cpu"),
            "unmatched pair, work or timing start")
    return dict(placement=expected, channels=plan["layer_channels"], layer_skew=plan["layer_skew"],
                guest_sha256=meta["sha256"]["ace-gem5"],
                memory=layout, weights_sha256=meta["sha256"]["weights.bin"],
                output_sha256=gate["output_sha256"], reference=gate["reference"], **results)


def collect(root, sim):
    profile = train.collect(root/"training", sim)
    require(profile == read(root/"training/profile.json") and
            profile["benefits"] == read(root/"training/benefits.json"), "profile mismatch")
    require(read(root/"input.json") == [dict(r, arrival_ns=0) for r in read(BATCH)],
            "the evaluation input changed")
    sim_hash = digest(sim)
    data = {name: audit_case(root, sim_hash, name, opts) for name, opts in cases(profile["benefits"])}
    base = data["shared"]["serial"]
    require(all(data["staggered"][k] == data["zero"][k] for k in ("guest_sha256", *MODES)),
            "equivalent zero-replica plans diverged")
    for name, case in data.items():
        require(case["output_sha256"] == data["shared"]["output_sha256"] and
                case["weights_sha256"] == data["shared"]["weights_sha256"], "unequal outputs or weights")
        for mode in MODES:
            item = case[mode]
            dev = item["device"]
            require(item["roi"]["config"] == base["roi"]["config"] and
                    dev["matrix_ops"] == base["device"]["matrix_ops"] and
                    dev.get("cpu_decode_macs", dev["pim_macs"]) == base["device"]["pim_macs"],
                    "unequal machine or useful work")
            item["vs_shared_serial"] = compare(base["economics"], item["economics"])
    return dict(config=read(train.CONFIG), requests=read(BATCH), slo_ns=SLO,
                profile=profile, cases=data)


def table(report):
    lines = ["| 策略 | 副本 KiB | 串行 µs | 交错 µs | 耗时变化 | 交错时主机阻塞计数 | 平均 TTFT µs | 平均 TPOT µs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in report["cases"].items():
        copy = data["placement"]["replica_bytes"]/1024
        row = data["cross"]
        a, b = (data[mode]["roi"]["ticks"]/1e6 for mode in MODES)
        ttft = row["metrics"]["ttft_ns"]["mean"]/1000
        tpot = row["metrics"]["tpot_ns"]["mean"]/1000
        lines.append(f"| {name} | {copy:.0f} | {a:.4f} | {b:.4f} | {(b/a-1)*100:+.3f}% | "
                     f"{row['host_blocked']} | {ttft:.2f} | {tpot:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--audit", action="store_true", help="re-read raw results without rerunning")
    parser.add_argument("--simulator", type=Path, default=train.SIM)
    args = parser.parse_args()
    root, sim = args.out.resolve(), args.simulator.resolve()
    if not args.audit:
        root.mkdir(parents=True)
        write(root/"input.json", [dict(r, arrival_ns=0) for r in read(BATCH)])
        profile = train.execute(root/"training", sim, args.jobs)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda case: execute(root, sim, case), cases(profile["benefits"])))
    report = collect(root, sim)
    write(root/"report.json", report)
    write(root/"capacity.json", capacity.scan())
    print(table(report))


if __name__ == "__main__":
    main()
