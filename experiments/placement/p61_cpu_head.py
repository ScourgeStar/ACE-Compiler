"""Read-only B1 full-vocabulary CPU 1/4/8-core and PIM output-head audit.

--configs ROOT checks the four config.ini files before the experiments finish.
--raw ROOT --out FILE needs all four receipts and the matching PIM audit.
Use --pim-reference FILE for an independent rerun of the PIM audit.
--check FILE replays portable evidence. Add --raw ROOT to compare raw files.
No command invokes the runner, compiles a guest, or starts a simulation.
"""
import argparse
import configparser
import json
import math
from pathlib import Path
import re

import p61_head as head
from p61_head import COUNTERS, D, DDR, EXTRA, FILES, V, bench, digest, extract, read, require, save

ARCHIVE = Path(__file__).with_suffix(".json")
CORES = (1, 4, 8)
PIM = head.tag(1)
WEIGHT_BYTES = 2*D*V
DRAM = dict(**DDR, devices_per_rank=4, device_bus_width=8, beats_per_clock=2,
            tCK=454, tBURST=3632, burst_length=16, pim_host_turn_window=0,
            pim_cmd_launch_lat=150000, pim_sync_reduce_lat=120000)
L1, L2 = 32768, 524288
PROFILE = dict(
    scope="one simulated B1 output head per arm, including embedding and final RMSNorm",
    weights="zero-timing", dtype="BF16", vocab=V, hidden=D, batch=1,
    cpu="BaseO3CPU", cpu_ghz=2, private_l1i_bytes=L1, private_l1d_bytes=L1, private_l2_bytes=L2,
    memory_bytes=bench.MEM_BYTES, placement="shared_ddr", dram="DDR5-4400", channels=4,
    channel_bits=32, dram_parameters=DRAM, tick_ps=1, interleave_bytes=64,
    nominal_external_GB_s=4*4*4400/1000, external_GB_s_from_tBURST=4*64*1000/DRAM["tBURST"],
    pim_internal_bw_mult=4.0, pim_gflops_per_rank=128.0, pim_granularity="rank",
    pim_dual_row_buffer=False, pim_rank_stagger=False,
    bandwidth_basis="Decimal GB/s. External peak uses four 64-byte bursts per tBURST. "
                    "The PIM model scales a channel's burst rate by pim_internal_bw_mult for rank service.",
    measurement_basis="Host bandwidth counts controller read and write bytes over the whole ROI. "
                      "PIM DQ transfers and internal matrix scans are listed separately.",
    comparison="CPU ROI divided by PIM ROI for the same B1 work. Cores and active PIM ranks differ.",
)


def tag(n):
    return f"lmhead_cpu_{n}c_b1"


def inputs(source, n):
    return dict(elf=source["elf_sha256"], provenance=source["provenance_sha256"],
                mode=f"cpu_{n}c", batch=1, threads=n, cores=n)


def suffixes(n):
    return [""] if n == 1 else [str(i) for i in range(n)]


def check_config(path, n, pim=False):
    cfg = configparser.RawConfigParser()
    require(cfg.read(path), "missing head config")
    cores = {f"board.processor.cores{i}.core" for i in suffixes(n)}
    require({s for s in cfg if re.fullmatch(r"board\.processor\.cores\d*\.core", s)} == cores
            and all(cfg[s]["type"] == "BaseO3CPU" for s in cores)
            and cfg["board"]["mem_mode"] == "timing" and cfg.getint("board", "cache_line_size") == 64
            and cfg.getint("board.clk_domain", "clock") == cfg.getint("board.processor.clk_domain", "clock") == 500,
            "wrong CPU topology or frequency")
    for i in suffixes(n):
        for cache, size in (("l1icaches", L1), ("l1dcaches", L1), ("l2caches", L2)):
            require(cfg.getint(f"board.cache_hierarchy.{cache}{i}", "size") == size, "wrong private caches")
    bell = cfg["board.cache_hierarchy.pim_doorbell"]
    require(bell.getint("pim_window_base") == (bench.MEM_BYTES-bench.WIN_BYTES if pim else 0)
            and bell.getint("pim_window_bytes") == bench.WIN_BYTES and bell.getboolean("pim_cacheable_io")
            and bell.getboolean("pim_detail") and bell.getint("pim_reduction_lanes") == 16
            and bell.getint("pim_reduction_stage") == 1000, "wrong PIM mapping")
    for i in range(4):
        d = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(d["range"] == f"0:{bench.MEM_BYTES}:{i}:64:128" and d["addr_mapping"] == "RoRaBaCoCh"
                and all(d.getint(k) == v for k, v in DRAM.items())
                and d.getboolean("enable_ddr_dimm_pim") and d["pim_granularity"] == "rank"
                and not d.getboolean("pim_dual_row_buffer") and not d.getboolean("pim_rank_stagger")
                and d.getfloat("pim_internal_bw_mult") == PROFILE["pim_internal_bw_mult"]
                and d.getfloat("pim_gflops_per_rank") == PROFILE["pim_gflops_per_rank"], "wrong DDR or PIM rate")
    programs = [cfg[k] for k in cfg if "executable" in cfg[k]]
    require(len(programs) == 1, "expected one guest")
    guest = programs[0]["executable"]
    mode = head.MODE if pim else f"cpu_{n}c"
    require(re.fullmatch(r"/tmp/ace-lmhead-[a-z0-9_]{8}/qwen7b-lmhead-gem5", guest)
            and programs[0]["cmd"].split() == [guest, mode, "1", str(n), str(bench.WIN_BYTES)],
            "wrong guest or launch arguments")


def preflight(root, reference):
    head.check(reference)
    source = reference["source"]
    require(digest(root/"provenance.json") == source["provenance_sha256"]
            and digest(root/"bundle/qwen7b-lmhead-gem5") == source["elf_sha256"], "different guest or sources")
    for n in CORES:
        check_config(root/"runs"/tag(n)/"config.ini", n)
    check_config(root/"runs"/PIM/"config.ini", 1, pim=True)


def completed(root, source, n):
    run = root/"runs"/tag(n)
    require((run/"receipt.json").is_file() and bench.cache.reuse(run, inputs(source, n), FILES),
            f"missing completed CPU {n}c receipt")
    raw = read(run/"summary.json")
    args = [f"cpu_{n}c", "1", str(n), str(bench.WIN_BYTES)]
    require(raw["guest_args"] == args and raw["num_cores"] == n and raw["cpu_only"]
            and raw["placement"] == "shared_ddr" and raw["pim_window_pa"] is None
            and raw["weight_alias_va"] is None and raw["mem_bytes"] == bench.MEM_BYTES
            and raw["pim_window_bytes"] == bench.WIN_BYTES and raw["pim_quantum_divisor"] == 8
            and all(raw[k] for k in ("private_l2", "addressed_pim", "pim_cacheable_io", "wide_pim", "wide_mmio")),
            "wrong CPU-only workload")
    c = extract(run/"receipt.json")
    roi = (run/"stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    for k, num in (("simTicks", c["ticks"]), ("simFreq", 10**12)):
        require(re.findall("^"+k+r"\s+(\d+)\s", roi, re.M) == [str(num)], "wrong ROI clock")
    ops = re.findall(r"^board\.processor\.cores(\d*)\.core\.commitStats0\.committedInstType::MatrixOP\s+(\d+)\s",
                     roi, re.M)
    require(sorted(ops) == [(i, "0") for i in suffixes(n)], "missing CPU or unexpected ACE operation")
    for k in EXTRA:
        pairs = sorted(re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\."+k+r"\s+(\d+)\s", roi, re.M))
        require([i for i, _ in pairs] == list("0123"), "missing or duplicate DDR counter")
        c[k] = [int(v) for _, v in pairs]
    metrics = raw["roi_metrics"]
    for direction, k in zip(("read", "write"), EXTRA):
        require(c[k] == metrics[f"dram_{direction}_bytes_per_ch"]
                and sum(c[k]) == metrics[f"dram_{direction}_bytes_total"], "DDR summary mismatch")
    require(raw["ring_counters"]["pimRingCommands"] == raw["detail_counters"]["pimDetailedCommands"] == 0
            and not any(raw["ring_counters"].values()) and not any(raw["detail_counters"].values())
            and metrics["pim_ops_submitted"] == metrics["pim_chunks_completed"] == 0, "unexpected PIM activity")
    lines = (run/"guest.bin").read_text().splitlines()
    require(len(lines) == 1 and lines[0].startswith("ACE_LMHEAD_JSON "), "unexpected guest output")
    return dict(artifacts=read(run/"receipt.json")["sha256"], channels=c,
                guest=json.loads(lines[0].split(" ", 1)[1]), roi_begin_tick=raw["roi_begin_tick"],
                roi_end_tick=raw["roi_end_tick"])


def cpu_timing(source, n, evidence):
    e = evidence
    require(set(e) == {"artifacts", "channels", "guest", "roi_begin_tick", "roi_end_tick"}, "bad CPU schema")
    c, g = e["channels"], e["guest"]
    require(c["receipt_sha256"] == head.receipt_hash(inputs(source, n), e["artifacts"], FILES),
            "wrong CPU receipt")
    expected = dict(mode=f"cpu_{n}c", vocab=V, d=D, batch=1, threads=n, sink=0, tokens=[0], argmax_us=0.)
    require(set(g) == {*expected, *head.PHASES, "total_us"} and all(g[k] == v for k, v in expected.items()),
            "wrong batch, vocabulary, argmax or CPU threads")
    ticks = c["ticks"]
    require(type(ticks) is int and ticks == e["roi_end_tick"]-e["roi_begin_tick"] > 0 and e["roi_begin_tick"] > 0
            and all(math.isfinite(g[k]) and g[k] > 0 for k in ("embed_us", "norm_us", "lm_head_us"))
            and abs(sum(g[k] for k in head.PHASES)-g["total_us"]) <= .002501
            and 0 < g["total_us"] <= ticks/1e6+.0005, "invalid CPU timing")
    require(set(c) == {*COUNTERS, *EXTRA, "receipt_sha256", "ticks"} and
            all(len(c[k]) == 4 and all(type(v) is int and v >= 0 for v in c[k]) for k in (*COUNTERS, *EXTRA)),
            "invalid channel data")
    active = {"pimRefreshCount", "pimMaxRefreshDelayTicks", "bytesRead::total", "bytesWritten::total"}
    require(not any(sum(c[k]) for k in set(COUNTERS+EXTRA)-active)
            and all(abs(v-ticks*2/DDR["tREFI"]) <= 4 for v in c["pimRefreshCount"]),
            "unexpected PIM traffic or refresh error")
    # Even with all private data caches initially full, a single pass must
    # read the remaining BF16 matrix from the four shared DDR channels.
    rd = sum(c["bytesRead::total"])
    require(all(c["bytesRead::total"]) and rd >= WEIGHT_BYTES-n*(L1+L2), "missing CPU weight stream")
    return dict(tag=tag(n), mode=g["mode"], batch=1, threads=n, cores=n, elf_sha256=source["elf_sha256"],
                provenance_sha256=source["provenance_sha256"], weights="zero-timing",
                refresh_deadline_misses=0, max_quantum_ns=0., roi_ms=ticks/1e6/1e3,
                embed_us=g["embed_us"], norm_us=g["norm_us"], lm_head_ms=g["lm_head_us"]/1e3,
                argmax_ms=0., dram_rd_mib=rd/2**20, pim_burst_mib=0.)


def describe(row, c):
    pim = row["tag"] == PIM
    rd, wr = sum(c["bytesRead::total"]), sum(c["bytesWritten::total"])
    argmax = ("separate FP32 scan on CPU" if pim else
              "inside CPU projection" if row["cores"] == 1 else
              "inside CPU projection, winner recomputation and global shard reduction")
    return dict(cpu_threads=row["threads"], cpu_projection_threads=0 if pim else row["threads"],
                cpu_argmax_threads=1 if pim else row["threads"], active_pim_ranks=8 if pim else 0,
                projection="DDR5-PIM panel32" if pim else "CPU AVX-512F row-major",
                argmax_in_lm_head_ms=not pim, argmax=argmax,
                winner_rows_recomputed=row["cores"] if row["cores"] > 1 else 0,
                host_read_bytes=rd, host_write_bytes=wr, host_read_GB_s=rd*1000/c["ticks"],
                host_read_write_GB_s=(rd+wr)*1000/c["ticks"], pim_matrix_bytes=sum(c["pimMatrixBytes"]),
                pim_dq_transfer_bytes=sum(c["pimDqTransferBytes"]), pim_macs=sum(c["pimMacOps"]))


def report(reference, evidence):
    head.check(reference)
    source = reference["source"]
    require(set(evidence) == {tag(n) for n in CORES} | {PIM}, "require three CPU arms and one PIM B1 arm")
    require(evidence[PIM] == reference["evidence"][PIM], "different B1 PIM control")
    rows = [cpu_timing(source, n, evidence[tag(n)]) for n in CORES] + [reference["rows"][0]]
    data = dict(version=1, profile=dict(PROFILE, dram_parameters=dict(DRAM)),
                pim_archive_sha256=reference["sha256"], rows=rows,
                measurements={r["tag"]: describe(r, evidence[r["tag"]]["channels"]) for r in rows},
                cpu_over_pim_roi={r["tag"]: r["roi_ms"]/rows[-1]["roi_ms"] for r in rows[:-1]},
                evidence=evidence)
    return dict(data, sha256=bench.cache.fingerprint(data))


def collect(root, reference):
    preflight(root, reference)
    source = reference["source"]
    evidence = {tag(n): completed(root, source, n) for n in CORES}
    evidence[PIM] = head.completed(root, source, 1)
    return report(reference, evidence)


def check(data, reference=None):
    if reference is None:
        reference = read(head.ARCHIVE)
    require(data == report(reference, data["evidence"])
            and data["sha256"] == bench.cache.fingerprint({k: v for k, v in data.items() if k != "sha256"}),
            "B1 comparison mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--pim-reference", type=Path, default=head.ARCHIVE)
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--configs", type=Path)
    option.add_argument("--check", type=Path)
    option.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and not args.raw or args.configs and args.raw:
        parser.error("use --raw with --out or --check, and --configs on its own")
    reference = read(args.pim_reference)
    if args.configs:
        preflight(args.configs, reference)
        print("Verified four B1 configurations and common guest identity. No timings audited.")
    else:
        data = collect(args.raw, reference) if args.out else read(args.check or ARCHIVE)
        check(data, reference)
        if args.out:
            save(args.out, data)
        elif args.raw:
            require(data == collect(args.raw, reference), "raw records differ from B1 comparison")
        print(f'Verified B1 CPU/PIM ROI ratios {data["cpu_over_pim_roi"]}, SHA256 {data["sha256"]}')
