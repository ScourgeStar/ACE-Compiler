"""Verify retained gem5 directories and export the standalone 7B shape sweep.

Accept only explicit calibration/long result files. Never start a simulation.
The optional retained tail rows predate completion receipts and are bound to
the retained optimized ELF and the hashes of their raw files.
"""
import argparse
import json
from pathlib import Path

import bench_p4_7b_tp as bench
from ace_compiler.framework import digest, read, require
from ace_compiler.weights import normalize_config
from p4_deployment_profile import _verify_run


def collect(path):
    folder = path.parent
    matrix = folder.name
    require(matrix in ("calibration", "long"), "expected the benchmark matrix directory")
    cfg = dict(bench.QWEN7B_2L_CFG)
    if matrix == "long":
        cfg["max_position_embeddings"] = 8192
    provenance = read(folder / "provenance.json")
    require(provenance["runner"] == "bench_p4_7b_tp.py", "wrong driver")
    cfg_path = folder.parent / f"qwen2.5_7b_2l_{matrix}.json"
    require(read(cfg_path) == cfg, "unexpected model configuration")
    source = dict(timings_sha256=digest(path), provenance_sha256=digest(folder / "provenance.json"),
                  tools=provenance["tools"], revision=provenance["revision"], dirty=provenance["dirty"],
                  driver_sha256=provenance["files"]["experiments/placement/qwen7b_tp_driver.c"],
                  max_positions=cfg["max_position_embeddings"])
    cases = {t[1]: t for t in bench.cases(folder, matrix)}
    bundles = set()
    for row in read(path):
        if row["mode"] not in ("prefill", "decode"):
            continue
        task = cases[row["tag"]]
        name, elf = task[2], task[5]
        require(row["bundle"] == name and row["placement"] == task[3], "wrong bundle")
        if name not in bundles:
            spec = dict(bench.BUNDLES)[name]
            inputs = dict(provenance=source["provenance_sha256"], config=digest(cfg_path), build=spec)
            require(bench.cache.reuse(elf.parent, inputs,
                    ["manifest.json", "config.json", "plan.json", elf.name]), "missing build")
            bundles.add(name)
        _verify_run(folder, row, normalize_config(cfg))
        run = folder / "runs" / row["tag"]
        raw = read(run / "summary.json")
        # Recompute each field from the verified receipt. A missing folder must
        # never fall back to run_case's launch path.
        args = list(map(str, task[6:11] + task[12:] + (bench.WIN_BYTES,)))
        require(raw["guest_args"] == args and raw["num_cores"] == task[11]
                and raw["placement"] == ("shared_ddr" if task[3] == "shared" else "isolated_ch")
                and raw["pim_cacheable_io"] and raw["pim_detail"] and raw["pim_quantum_divisor"] == 8
                and raw["mem_bytes"] == bench.MEM_BYTES and raw["pim_window_bytes"] == bench.WIN_BYTES,
                "wrong hardware or argument list")
        require(bench.run_case(task, read_only=True) == row, "inconsistent timing row")
        count = (14 + 16 * row["b"]) if row["mode"] == "decode" else 0
        pubs = 2 * row["b"] if count else 0
        ctr = raw["detail_counters"]
        require(ctr["pimDetailedCommands"] == raw["ring_counters"]["pimRingCommands"]
                == bench.parse_tp_json(run / "guest.bin")["commands"] == count
                and ctr["pimKvPublications"] == pubs and ctr["pimKvVisibleBytes"] == 2048*pubs,
                "wrong operation count or KV visibility")
        yield dict(row, source=source, guest_args=args, roi_begin_tick=raw["roi_begin_tick"],
                   roi_end_tick=raw["roi_end_tick"], commands=count, kv_publications=pubs,
                   artifacts=read(run / "receipt.json")["sha256"])


def retained(path, runs):
    for row in read(path):
        require(row["m"] in (16, 32) and row["tag"] == f"cal_pre_1x4_m{row['m']}_pos0",
                "unexpected retained run")
        d = runs / row["tag"]
        raw = read(d / "summary.json")
        guest = bench.parse_tp_json(d / "guest.bin")
        extra = bench.parse_extra_stats(d / "stats.txt")
        require(all(digest(d / key) == value for key, value in row["artifacts"].items())
                and raw["guest_args"] == row["guest_args"] and raw["private_l2"]
                and raw["pim_quantum_divisor"] == 8 and raw["dram"] == "ddr5_4ch"
                and raw["roi_us"] == row["roi_2l_us"] and raw["num_cores"] == 4
                and guest["mode"] == "prefill" and guest["m"] == row["m"] and not guest["commands"]
                and extra["per_core_matrix_ops"] == row["matrix_ops"]
                and row["elf_sha256"] == row["source"]["sha256"]["qwen7b-tp-gem5"],
                "invalid retained tail")
        yield dict(row, commands=0, kv_publications=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("timings", type=Path, nargs="+")
    ap.add_argument("--retained-tail", nargs=2, type=Path, metavar=("JSON", "RUNS"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [row for path in args.timings for row in collect(path)]
    if args.retained_tail:
        rows.extend(retained(*args.retained_tail))
    expected = {f"cal_dec_{p}_t4_b{b}_s{s}" for p in ("shared", "full")
                for b in (1, 2, 3, 4) for s in (128, 512, 1024, 2048, 4096)}
    expected.update(("cal_pre_1x4_m16_pos0", "cal_pre_1x4_m32_pos0"))
    require(len(rows) == len(expected) and {r["tag"] for r in rows} == expected,
            "need two Prefill and forty distinct Decode anchors")
    require(all(r["roi_2l_us"] == (r["roi_end_tick"]-r["roi_begin_tick"])/1e6 and
                r["refresh_deadline_misses"] == 0 for r in rows), "invalid ROI or refresh counters")
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(sorted(rows, key=lambda r: r["tag"]), out, allow_nan=False, indent=2)
        out.write("\n")
    print(f"Verified {len(rows)} standalone gem5 shapes, maximum quantum {max(r['max_quantum_ns'] for r in rows)} ns")


if __name__ == "__main__":
    main()
