"""Measure DDR host turns with identical guest command lines and full captures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"tests/framework")]
from ace_compiler.framework import (SE, build, check_device, digest, open_bundle, read, read_requests,
                                    require, run, write)
from ace_compiler.graph import execution_from_result
from p4_provenance import fingerprint
from test_p6_contention import TEST_CFG, TEST_REQUESTS

ARCHIVE = Path(__file__).with_suffix(".json")
OPTIONS = [(0, False), (200, True), (1200, False), (600, False), (200, False), (1200, True)]
ARGS = ["--prefill-threads", "4", "--decode-thread", "../../bundle/weights.bin", "batch.bin", "actual.bin"]
COUNTERS = {"host_turns":"pimHostTurns", "defers":"pimRankStaggerDefers",
            "blocked":"hostPktsBlockedByPim", "conflicts":"pimRowConflictsCaused"}


def measure(root, jobs):
    root.mkdir(parents=True)
    write(root/"cfg.json", TEST_CFG)
    write(root/"req.json", TEST_REQUESTS)
    build(root/"cfg.json", None, root/"bundle", placement="shared", fast_runtime=True,
          tail_tiles=True, tensor_parallel=4)
    def case(key):
        turn, stagger = key
        run(root/"bundle", root/"req.json", root/f"{turn}-{int(stagger)}", slots=3,
            decode_batch=2, policy="cross", engine="gem5", verify=True, prefill_threads=4,
            decode_thread=True, num_cores=5, private_l2=True, pim_detail=True,
            pim_quantum_divisor=8, pim_cacheable_io=True, pim_host_turn_ns=turn,
            pim_rank_stagger=stagger, stable_argv=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(case, OPTIONS))


def counters(sim):
    roi = (sim/"stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics")[0]
    result = {}
    for label, name in COUNTERS.items():
        hits = sorted(re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\."+name+r"\s+(\d+)\s", roi, re.M))
        require([ch for ch, _ in hits] == list("0123"), f"incomplete DDR counter {name}")
        result[label] = sum(int(v) for _,v in hits)
    return result


def audit(root):
    b = root/"bundle"
    cfg, plan, meta = open_bundle(b)
    require(read(root/"cfg.json") == TEST_CFG and read(root/"req.json") == TEST_REQUESTS
            and meta["source"] == "synthetic" and plan["placement"]["policy"] == "shared",
            "wrong input")
    requests = read_requests(root/"req.json", cfg, None)
    rows = []
    for turn, stagger in OPTIONS:
        d = root/f"{turn}-{int(stagger)}"
        case = d/"gem5-cross"
        sim = case/"gem5"
        rep = read(d/"result.json")
        raw = read(sim/"summary.json")
        layout = rep["memory"]
        require(rep["verified"] and rep["engine"] == "gem5" and rep["policy"] == "cross"
                and read(d/"requests.json") == requests and layout["stable_argv"]
                and layout.get("pim_host_turn_ns", 0) == turn and layout.get("pim_rank_stagger", False) is stagger
                and not layout.get("pim_dual_row_buffer") and raw["guest_args"] == ARGS
                and raw["num_cores"] == 5 and raw["private_l2"] and raw["pim_quantum_divisor"] == 8
                and raw["pim_cacheable_io"] and raw["pim_detail"], "changed experiment")
        execution_from_result(b, d/"result.json")
        dev = check_device(case, cfg, rep["requests"], requests, rep["execution"], layout)
        require(dev == rep["device"] and rep["output_sha256"] == digest(case/"actual.bin")
                == digest(d/"sde-cross/actual.bin") == digest(d/"sde-serial/actual.bin"), "capture mismatch")
        stat = counters(sim)
        require(list(stat.values()) == [raw["roi_metrics"][k] for k in
                ("pim_host_turns","pim_rank_stagger_defers","host_pkts_blocked_by_pim","pim_row_conflicts_caused")],
                "wrong DDR summary")
        rows.append(dict(turn_ns=turn, stagger=stagger, **stat, roi_ticks=dev["roi_end_tick"]-dev["roi_begin_tick"],
                    matrix_ops=dev["matrix_ops"], pim_macs=dev["pim_macs"], commands=rep["execution"]["commands"],
                    overlap_ticks=dev["ring_counters"]["pimPrefillOverlapTicks"],
                    refresh_misses=sum(ch["RefreshDeadlineMisses"] for ch in dev["channels"]),
                    max_quantum_ticks=max(ch["MaxQuantumTicks"] for ch in dev["channels"]),
                    simulator_sha256=rep["simulator_sha256"], output_sha256=rep["output_sha256"],
                    stats_sha256=digest(sim/"stats.txt"), config_sha256=digest(sim/"config.ini")))
    return dict(rows=rows, args=ARGS, model=TEST_CFG, trace_sha256=fingerprint(TEST_REQUESTS),
                weights_sha256=meta["sha256"]["weights.bin"], elf_sha256=meta["sha256"]["ace-gem5"],
                se_sha256=digest(SE), sha256=fingerprint(rows))


def check(data):
    rows = data["rows"]
    require(data["sha256"] == fingerprint(rows) and data["args"] == ARGS and data["model"] == TEST_CFG
            and data["trace_sha256"] == fingerprint(TEST_REQUESTS)
            and [(r["turn_ns"], r["stagger"]) for r in rows] == OPTIONS
            and len({(r["simulator_sha256"], r["output_sha256"]) for r in rows}) == 1,
            "sweep identity differs")
    for r in rows:
        require((r["matrix_ops"], r["pim_macs"], r["commands"]) == (122880, 2891264, 198)
                and 0 < r["overlap_ticks"] < r["roi_ticks"] and r["refresh_misses"] == 0
                and 0 < r["max_quantum_ticks"] < 3900000 and r["host_turns"] > 0
                and all(r[k] >= 0 for k in COUNTERS) and (r["stagger"] or not r["defers"]), "invalid work")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--measure", type=Path)
    group.add_argument("--raw", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.measure:
        measure(args.measure.resolve(), args.jobs)
    if args.measure or args.raw:
        report = audit((args.measure or args.raw).resolve())
        check(report)
        if args.out:
            require(not args.out.exists(), "output already exists")
            write(args.out, report)
        else:
            require(read(ARCHIVE) == report, "archive differs")
    else:
        require(not args.out, "provide --measure or --raw")
        check(read(ARCHIVE))
    print("Verified six P6.1 DDR controller settings")
