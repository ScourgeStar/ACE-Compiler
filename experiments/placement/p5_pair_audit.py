"""Verify the 11 controlled two-layer 7B measurements, without launching gem5."""
import argparse
import configparser
import json
from pathlib import Path
import re

import bench_p4_7b_tp as bench
from ace_compiler.framework import digest, read, require
from ace_compiler.weights import normalize_config
from p4_deployment_profile import _verify_run, convert

HERE = Path(__file__).resolve().parent
FILTER = r"cal_pair_(1x4|2x4)_b(1|3)_s128_(serial|cross)|cal_pair_2x4_b4_s128_(serial|cross)|cal_pre_2x4_m16_pos0"
DDR = dict(ranks_per_channel=2, banks_per_rank=32, bank_groups_per_rank=8,
           tREFI=3900000, tRFC=295000, pim_quantum_divisor=8)


def tasks(folder):
    return {t[1]: t for t in bench.cache.select(bench.cases(folder, "long"), FILTER)}


def check_config(path, args, cores, staged):
    cfg = configparser.RawConfigParser(strict=True)
    cfg.read(path)
    for i in range(cores):
        require(cfg[f"board.processor.cores{i}.core"]["type"] == "BaseO3CPU"
                and cfg.getint(f"board.cache_hierarchy.l2caches{i}", "size") == 512*1024,
                "wrong core type or L2")
    for i in range(4):
        dram = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(all(dram.getint(k) == v for k, v in DDR.items()), "wrong DDR geometry")
    programs = [(cfg[s]["executable"], cfg[s]["cmd"]) for s in cfg if "executable" in cfg[s]]
    require(len(programs) == 1, "missing guest program")
    guest, cmd = programs[0]
    if staged:
        require(re.fullmatch(r"/tmp/ace-tp-calibrated-[a-z0-9_]{8}/qwen7b-tp-gem5", guest)
                and len(guest.encode()) == 46, "uncontrolled executable path")
    require(cmd.split() == [guest, *args], "guest command differs from timing")
    return len(guest.encode())


def verify(folder, row, task, cfg, source, *, staged=True):
    _verify_run(folder, row, cfg)
    run = folder/"runs"/row["tag"]
    raw = read(run/"summary.json")
    args = list(map(str, task[6:11] + task[12:] + (bench.WIN_BYTES,)))
    require(raw["guest_args"] == args and raw["num_cores"] == task[11]
            and raw["addressed_pim"] and raw["wide_mmio"] and raw["wide_pim"]
            and raw["mem_bytes"] == bench.MEM_BYTES and raw["pim_window_bytes"] == bench.WIN_BYTES
            and raw["pim_window_pa"] == bench.MEM_BYTES-bench.WIN_BYTES,
            "wrong guest or physical window")
    path_bytes = check_config(run/"config.ini", args, task[11], staged)
    require(bench.run_case(task, read_only=True) == row, "timing summary does not match raw data")
    guest = bench.parse_tp_json(run/"guest.bin")
    ctr, ring, metrics = raw["detail_counters"], raw["ring_counters"], raw["roi_metrics"]
    batch = row["b"] if row["mode"] != "prefill" else 0
    commands = 14+16*batch if batch else 0
    require(ctr["pimDetailedCommands"] == ring["pimRingCommands"] == guest["commands"] == commands
            and ctr["pimKvPublications"] == 2*batch and ctr["pimKvVisibleBytes"] == 4096*batch
            and ctr["pimRankJobs"] == metrics["pim_ops_submitted"] == metrics["pim_chunks_completed"]
            and 0 <= guest["prefill_ovlp_ticks"] == ring["pimPrefillOverlapTicks"]
            <= ring["pimTrueOverlapTicks"] <= ring["pimActiveWindowTicks"]
            and (guest["prefill_ovlp_ticks"] > 0) == (row["mode"] == "cross")
            and (row["max_quantum_ns"] > 0) == bool(batch), "PIM counters or overlap mismatch")
    ops = bench.parse_extra_stats(run/"stats.txt")["per_core_matrix_ops"]
    active = min(row["prefill_threads"], 4*(row["m"]//16))
    # 2 layers of Q,K,V,O,Gate,Up,Down, 16*16*2 BF16 MACs per outer product.
    macs = 2*row["m"]*3584*(2*3584 + 2*512 + 3*18944)
    require(ops == [macs//512//active]*active + [0]*(task[11]-active), "wrong MatrixOP partition")
    for direction in ("read", "write"):
        counts = metrics[f"dram_{direction}_bytes_per_ch"]
        require(len(counts) == 4 and sum(counts) == metrics[f"dram_{direction}_bytes_total"],
                "DDR channel totals mismatch")
    return dict(row, source=source, guest_args=args, guest_path_bytes=path_bytes,
                roi_begin_tick=raw["roi_begin_tick"], roi_end_tick=raw["roi_end_tick"],
                matrix_ops=ops, commands=commands, kv_publications=2*batch,
                rank_jobs=ctr["pimRankJobs"], artifacts=read(run/"receipt.json")["sha256"])


def metadata(folder):
    cfg_path = folder.parent/"qwen2.5_7b_2l_long.json"
    cfg = dict(bench.QWEN7B_2L_CFG, max_position_embeddings=8192)
    prov = read(folder/"provenance.json")
    require(folder.name == "long" and prov["runner"] == "bench_p4_7b_tp.py"
            and prov["suite"] == "current" and read(cfg_path) == cfg, "wrong benchmark")
    source = dict(provenance_sha256=digest(folder/"provenance.json"), tools=prov["tools"],
                  revision=prov["revision"], dirty=prov["dirty"], max_positions=8192,
                  driver_sha256=prov["files"]["experiments/placement/qwen7b_tp_driver.c"],
                  runner_sha256=prov["files"]["experiments/placement/bench_p4_7b_tp.py"],
                  ddr=DDR)
    spec = dict(bench.BUNDLES)["shared_t4"]
    inputs = dict(provenance=source["provenance_sha256"], config=digest(cfg_path), build=spec)
    require(bench.cache.reuse(folder/"bundle_shared_t4", inputs,
                              ["manifest.json", "config.json", "plan.json", "qwen7b-tp-gem5"]),
            "missing shared TP4 driver")
    return normalize_config(cfg), source


def collect(path):
    folder = path.parent
    cfg, source = metadata(folder)
    source["timings_sha256"] = digest(path)
    matrix, rows = tasks(folder), read(path)
    require(len(matrix) == len(rows) and {r["tag"] for r in rows} == set(matrix),
            "require all 11 controlled runs")
    verified = [verify(folder, r, matrix[r["tag"]], cfg, source) for r in rows]
    model, profile = convert(path, cfg)
    require(len(profile["points"]) == 5 and model == cfg, "incomplete unsliced profile")
    return sorted(verified, key=lambda r: r["tag"]), model, profile


def initial_attempt(folder, controlled):
    """Archive the failures separately. Never fill gaps with a different launch."""
    cfg, source = metadata(folder)
    matrix, diagnostic = tasks(folder), []
    for fixed in controlled:
        tag = fixed["tag"]
        require(source["tools"] == fixed["source"]["tools"] and
                source["driver_sha256"] == fixed["source"]["driver_sha256"] and
                digest(matrix[tag][5]) == fixed["elf_sha256"], "different initial build")
        run = folder/"runs"/tag
        log = (run/"run.log").read_text(errors="replace")
        entry = dict(tag=tag, log_sha256=digest(run/"run.log"))
        if (run/"receipt.json").is_file():
            row = bench.run_case(matrix[tag], read_only=True)
            prior = verify(folder, row, matrix[tag], cfg, source, staged=False)
            entry.update(status="complete", path_bytes=prior["guest_path_bytes"],
                         receipt_sha256=row["receipt_sha256"], roi_2l_us=row["roi_2l_us"],
                         delta_pct=100*(fixed["roi_2l_us"]/row["roi_2l_us"]-1))
        else:
            status = next((key for word, key in (("op_class: MemWrite", "MemWrite panic"),
                           ("BaseCache", "BaseCache"), ("Rename", "Rename"),
                           ("segmentation fault", "segmentation fault")) if word in log), "incomplete")
            entry.update(status=status)
        diagnostic.append(entry)
    return dict(kind="excluded_initial_attempt", source=source, runs=diagnostic)


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("timings", type=Path)
    ap.add_argument("--initial", type=Path, help="optional first attempt long/ folder")
    ap.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args()
    rows, cfg, profile = collect(ns.timings)
    diagnostic = initial_attempt(ns.initial, rows) if ns.initial else None
    ns.out.mkdir(parents=True, exist_ok=False)
    save(ns.out/"p5_7b_pairs.json", rows)
    save(ns.out/"p5_7b_profile.json", profile)
    save(ns.out/"config.json", cfg)
    if diagnostic:
        save(ns.out/"p5_initial.json", diagnostic)
    print(f"Verified {len(rows)} timings and {len(profile['points'])} pairs")


if __name__ == "__main__":
    main()
