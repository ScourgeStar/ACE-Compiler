"""Measure leave-one-in replica effects on an independent calibration batch."""
import argparse
from configparser import ConfigParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, digest, open_bundle, read, require, run, write
from ace_compiler.placement import MATRICES, plan_placement
from ace_compiler.replay import replay, read_arrivals

CONFIG = ROOT / "models/qwen-tiny-cross.json"
SIM = ROOT.parent / "gem5-placement/build/X86/gem5.fast"
TICKS = 90_000_000_000
# Different token sequences, slot count and batch size from the final replay.
TRAIN = [dict(id=10, prompt=[2, 4, 6, 8], max_new_tokens=3),
         dict(id=11, prompt=[11, 19], max_new_tokens=2),
         dict(id=12, prompt=[13, 29, 31], max_new_tokens=1)]


def check_guest(sim):
    cfg = ConfigParser(interpolation=None)
    cfg.read(sim/"config.ini")
    process = cfg["board.processor.cores.core.workload"]
    exe = Path(process["executable"])
    require(exe.match("/tmp/ace-replay-????????/ace-gem5") and
            process["cmd"] == "ace-gem5 --replay ../../model/weights.bin batch.bin actual.bin",
            "replay needs fixed executable path length and argv")


def probes():
    cfg = read(CONFIG)
    base = plan_placement(cfg, "staggered")
    yield "zero", 0, None
    for l in range(cfg["num_hidden_layers"]):
        for op, name in enumerate(MATRICES):
            profile = [[0]*7 for _ in base["masks"]]
            profile[l][op] = 1
            yield f"l{l}-{name}", base["matrix_bytes"][op], profile


def calibrate(root, sim, probe):
    tag, cost, profile = probe
    d = root / tag
    d.mkdir()
    build(CONFIG, None, d/"model", placement="selective", replica_budget_bytes=cost, benefits=profile)
    replay(d/"model", root/"input.json", d/"cross", engine="gem5", slots=2, decode_batch=1,
           policy="cross", memory_gib=2, pim_detail=True, stable_argv=True,
           max_ticks=TICKS, simulator=sim)


def collect(root, sim):
    rows = []
    reference = read(root/"gate"/"result.json")
    require(reference["verified"] and reference["checks"] == ["sde-cross", "sde-serial"],
            "calibration reference was not verified")
    simulator_hash = digest(sim)
    require(read(root/"batch.json") == TRAIN and
            read(root/"input.json") == [dict(r, arrival_ns=0) for r in TRAIN], "incorrect training inputs")
    for tag, cost, profile in probes():
        d = root/tag
        cfg, plan, meta = open_bundle(d/"model")
        info = read(d/"cross/result.json")
        p = plan["placement"]
        require(p["replica_bytes"] == cost and p["benefits"] == profile and
                read(d/"cross/requests.json") == read_arrivals(root/"input.json", cfg) and
                info["requests_sha256"] == digest(d/"cross/requests.json") and
                info["memory"]["replica_masks"] == p["masks"] and
                info["bundle_sha256"] == digest(d/"model/manifest.json") and
                info["simulator_sha256"] == simulator_hash and
                info["output_sha256"] == digest(d/"cross/gem5-cross/actual.bin"),
                "inconsistent training plan or binary")
        def eq(r):
            return [(x["id"], x["token_ids"], x["valid_kv"]) for x in r["requests"]]
        require(eq(info) == eq(reference), "training output mismatch")
        dev = info["device"]
        summary = read(d/"cross/gem5-cross/gem5/summary.json")
        check_guest(d/"cross/gem5-cross/gem5")
        require(summary["detail_counters"] == dev["detail_counters"] and
                summary["guest_args"] == ["--replay", "../../model/weights.bin", "batch.bin", "actual.bin"]
                and all(summary[k] == dev[k] for k in ("roi_begin_tick", "roi_end_tick")),
                "training timing or guest arguments disagree")
        work = [info["requests_sha256"], dev["matrix_ops"], dev["pim_macs"],
                meta["sha256"]["weights.bin"], info["execution"]["decode_batches"]]
        if not rows:
            baseline = work
        require(work == baseline, "different workload in training probe")
        ticks = dev["roi_end_tick"] - dev["roi_begin_tick"]
        rows.append(dict(probe=tag, masks=p["masks"], replica_bytes=cost, roi_ticks=ticks,
                         saved_ticks=rows[0]["roi_ticks"]-ticks if rows else 0))
    scores = [max(0, r["saved_ticks"]) for r in rows[1:]]
    return dict(model=read(CONFIG)["model_name"], inputs=TRAIN, simulator_sha256=simulator_hash,
                reference_sha256=reference["output_sha256"], work=baseline, measurements=rows,
                benefits=[scores[i:i+7] for i in range(0, len(scores), 7)])


def execute(root, sim, jobs):
    root.mkdir(parents=True)
    write(root/"batch.json", TRAIN)
    write(root/"input.json", [dict(r, arrival_ns=0) for r in TRAIN])
    build(CONFIG, None, root/"reference", placement="shared")
    run(root/"reference", root/"batch.json", root/"gate", engine="sde", verify=True, slots=2)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda probe: calibrate(root, sim, probe), probes()))
    report = collect(root, sim)
    write(root/"profile.json", report)
    write(root/"benefits.json", report["benefits"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=SIM)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    print(execute(args.out.resolve(), args.simulator.resolve(), args.jobs)["benefits"])
