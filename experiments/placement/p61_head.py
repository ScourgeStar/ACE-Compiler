"""Audit the four matched full-vocabulary PIM runs without launching gem5.

--raw ROOT reads completed receipts and reconstructs the original timing table.
With no raw directory, replay the portable archive beside this script.
"""
import argparse
import configparser
import hashlib
import json
import math
from pathlib import Path
import re

import bench_p6_lmhead as bench
from ace_compiler.framework import digest, read, require
from p5_channels import COUNTERS, extract
from p5_pair_audit import DDR, save
from p61_pairs import TOOLS, file_hash, hashes, receipt_hash

ARCHIVE = Path(__file__).with_suffix(".json")
FILES = ("summary.json", "stats.txt", "config.ini", "guest.bin")
V, D = 152064, 3584
MODE = "pim_4ch"
PHASES = ("embed_us", "norm_us", "lm_head_us", "argmax_us")
EXTRA = ("bytesRead::total", "bytesWritten::total", "pimMatrixBytes", "pimDqTransferBytes")
SOURCES = ("experiments/placement/bench_p6_lmhead.py", "experiments/placement/qwen7b_lmhead_driver.c",
           "experiments/placement/p4_provenance.py", "sim/se_ace_pim.py",
           *(f"runtime/ace_{m}.c" for m in ("addressed_pim", "nn_ops", "nn_ops_avx10", "kv_pool", "doorbell")))


def tag(b):
    return f"lmhead_pim_4ch_b{b}"


def inputs(source, b):
    return dict(elf=source["elf_sha256"], provenance=source["provenance_sha256"],
                mode=MODE, batch=b, threads=1, cores=1)


def machine(run, raw, b):
    args = [MODE, str(b), "1", str(bench.WIN_BYTES)]
    require(raw["guest_args"] == args and raw["num_cores"] == 1 and raw["placement"] == "shared_ddr"
            and raw["pim_quantum_divisor"] == 8 and not raw["cpu_only"]
            and raw["mem_bytes"] == bench.MEM_BYTES and raw["pim_window_bytes"] == bench.WIN_BYTES
            and raw["pim_window_pa"] == bench.MEM_BYTES-bench.WIN_BYTES
            and all(raw[k] for k in ("private_l2", "addressed_pim", "pim_cacheable_io", "wide_pim", "wide_mmio")),
            "wrong PIM machine or workload")
    cfg = configparser.RawConfigParser()
    cfg.read(run/"config.ini")
    require(cfg["board.processor.cores.core"]["type"] == "BaseO3CPU"
            and cfg.getint("board.cache_hierarchy.l2caches", "size") == 512*1024, "wrong core or L2")
    programs = [cfg[s] for s in cfg if "executable" in cfg[s]]
    require(len(programs) == 1, "expected one program")
    guest = programs[0]["executable"]
    require(re.fullmatch(r"/tmp/ace-lmhead-[a-z0-9_]{8}/qwen7b-lmhead-gem5", guest)
            and programs[0]["cmd"].split() == [guest, *args], "wrong guest command")
    for i in range(4):
        d = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(d.getboolean("enable_ddr_dimm_pim") and d["addr_mapping"] == "RoRaBaCoCh"
                and d["pim_granularity"] == "rank" and d.getint("pim_host_turn_window") == 0
                and not d.getboolean("pim_dual_row_buffer") and not d.getboolean("pim_rank_stagger"),
                "wrong controller mode")


def completed(root, source, b):
    run = root/"runs"/tag(b)
    require(bench.cache.reuse(run, inputs(source, b), FILES), "missing head receipt")
    c = extract(run/"receipt.json")
    raw = read(run/"summary.json")
    machine(run, raw, b)
    roi = (run/"stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    for k, n in (("simTicks", c["ticks"]), ("simFreq", 10**12),
                 ("board.processor.cores.core.commitStats0.committedInstType::MatrixOP", 0)):
        require(re.findall("^"+re.escape(k)+r"\s+(\d+)\s", roi, re.M) == [str(n)], "wrong ROI or ACE activity")
    for k in EXTRA:
        pairs = sorted(re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\."+k+r"\s+(\d+)\s", roi, re.M))
        require([i for i, _ in pairs] == list("0123"), "missing or repeated DDR counter")
        c[k] = [int(n) for _, n in pairs]
    metrics, ctr, ring = raw["roi_metrics"], raw["detail_counters"], raw["ring_counters"]
    for direction, k in zip(("read", "write"), EXTRA):
        require(c[k] == metrics[f"dram_{direction}_bytes_per_ch"]
                and sum(c[k]) == metrics[f"dram_{direction}_bytes_total"], "DDR summary mismatch")
    require(ctr["pimDetailedCommands"] == ring["pimRingCommands"] == 1
            and ctr["pimRankJobs"] == metrics["pim_ops_submitted"] == metrics["pim_chunks_completed"] == 8
            and ring["pimMultiVecOps"] == int(b > 1) and ring["pimPrefillOverlapTicks"] == 0
            and ctr["pimKvPublications"] == ctr["pimKvVisibleBytes"] == 0
            and sum(c["hostPktsBlockedByPim"]) == metrics["host_pkts_blocked_by_pim"], "wrong PIM work")
    guest = (run/"guest.bin").read_text().splitlines()
    require(len(guest) == 1 and guest[0].startswith("ACE_LMHEAD_JSON "), "unexpected guest output")
    return dict(artifacts=read(run/"receipt.json")["sha256"], channels=c,
                guest=json.loads(guest[0].split(" ", 1)[1]), roi_begin_tick=raw["roi_begin_tick"],
                roi_end_tick=raw["roi_end_tick"], active_ticks=ring["pimActiveWindowTicks"],
                burst_bytes=ctr["pimBurstBytes"], partial_outputs=ctr["pimPartialOutputs"],
                reduction_adds=ctr["pimReductionAdds"])


def timing(source, b, evidence):
    e = evidence
    require(set(e) == {"artifacts", "channels", "guest", "roi_begin_tick", "roi_end_tick", "active_ticks",
                       "burst_bytes", "partial_outputs", "reduction_adds"}, "wrong evidence schema")
    c, g = e["channels"], e["guest"]
    require(c["receipt_sha256"] == receipt_hash(inputs(source, b), e["artifacts"], FILES),
            "receipt or artifact mismatch")
    expected = dict(mode=MODE, vocab=V, d=D, batch=b, threads=1, sink=0, tokens=[0]*b)
    require(set(g) == {*expected, *PHASES, "total_us"} and all(g[k] == v for k, v in expected.items()),
            "wrong dimensions, mode or argmax")
    ticks = c["ticks"]
    # Four adjacent phase durations and their sum are rounded to 1 ns by printf.
    require(type(ticks) is int and ticks == e["roi_end_tick"]-e["roi_begin_tick"] > 0
            and e["roi_begin_tick"] > 0 and all(math.isfinite(g[k]) and g[k] > 0 for k in PHASES)
            and abs(sum(g[k] for k in PHASES)-g["total_us"]) <= .002501
            and 0 < g["total_us"] <= ticks/1e6+.0005
            and 0 < e["active_ticks"]/1e6 <= g["lm_head_us"]+.0005, "invalid phase timing or ROI")
    require(set(c) == {*COUNTERS, *EXTRA, "receipt_sha256", "ticks"} and
            all(len(c[k]) == 4 and all(type(n) is int and n >= 0 for n in c[k]) for k in (*COUNTERS, *EXTRA)),
            "invalid channel data")
    require(all(c["bytesRead::total"]) and all(c["pimMaxQuantumTicks"]) and not any(c["pimRefreshDeadlineMisses"])
            and all(abs(n-ticks*2/DDR["tREFI"]) <= 4 for n in c["pimRefreshCount"])
            and c["pimOpsSubmitted"] == c["pimChunksCompleted"] == [2]*4
            and min(c["pimQuantaCompleted"]) >= 2, "wrong refresh or rank counters")
    # One BF16 matrix scan shared by B vectors. Eight ranks receive each
    # input and send FP32 partials. Reductions leave B*V output logits.
    require(c["pimMacOps"] == [V*D*b//4]*4 and c["pimMatrixBytes"] == [2*V*D//4]*4
            and e["burst_bytes"] == 2*V*D and e["partial_outputs"] == e["reduction_adds"] + V*b
            and e["reduction_adds"] > 0 and c["pimDqTransferBytes"] == [4*D*b+e["partial_outputs"]]*4,
            "unexpected PIM MACs, matrix scan or reduction")
    return dict(tag=tag(b), mode=MODE, batch=b, threads=1, cores=1, elf_sha256=source["elf_sha256"],
                provenance_sha256=source["provenance_sha256"], weights="zero-timing",
                refresh_deadline_misses=sum(c["pimRefreshDeadlineMisses"]),
                max_quantum_ns=max(c["pimMaxQuantumTicks"])/1000, roi_ms=ticks/1e6/1e3,
                embed_us=g["embed_us"], norm_us=g["norm_us"], lm_head_ms=g["lm_head_us"]/1e3,
                argmax_ms=g["argmax_us"]/1e3, dram_rd_mib=sum(c["bytesRead::total"])/2**20,
                pim_burst_mib=e["burst_bytes"]/2**20)


def report(source, evidence):
    require(set(source) == {"elf_sha256", "provenance_sha256", "timings_sha256", "provenance"},
            "wrong source schema")
    prov = source["provenance"]
    required = {"runner", "suite", "version", "revision", "dirty", "tools", "files"}
    require(set(prov) in (required, required | {"fresh"})
            and ("fresh" not in prov or re.fullmatch("[a-f0-9]{32}", prov["fresh"]))
            and all(re.fullmatch(r"(experiments/placement|include|lib|python|runtime|tools|sim)/[\w./-]+", f)
                    and ".." not in Path(f).parts for f in prov["files"])
            and file_hash(prov) == source["provenance_sha256"] and re.fullmatch("[0-9a-f]{64}", source["elf_sha256"])
            and prov["runner"] == "bench_p6_lmhead.py" and prov["version"] == 1 and prov["suite"] == "current"
            and re.fullmatch("[a-f0-9]{40}", prov["revision"]) and type(prov["dirty"]) is bool
            and prov["tools"]["se"] == prov["files"]["sim/se_ace_pim.py"]
            and set(SOURCES) <= set(prov["files"]), "invalid source provenance")
    hashes(prov["tools"], TOOLS)
    hashes(prov["files"], prov["files"].keys())
    require(set(evidence) == {tag(b) for b in range(1, 5)}, "require all four matched PIM batches")
    rows = [timing(source, b, evidence[tag(b)]) for b in range(1, 5)]
    require(file_hash(rows) == source["timings_sha256"], "reconstructed table differs from runner output")
    data = dict(version=1, ddr=DDR, source=source, rows=rows, evidence=evidence)
    return dict(data, sha256=bench.cache.fingerprint(data))


def collect(root):
    prov = read(root/"provenance.json")
    for name in SOURCES:
        contents = (bench.ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(contents).hexdigest() == prov["files"][name], "driver or runtime changed")
    # The benchmark appends B2 and B3 after its two default PIM batches.
    cases = [(tag(b), MODE, b, 1, 1) for b in (1, 4, 2, 3)]
    path = root/f"p6_7b_lmhead_matched-{bench.cache.fingerprint(cases)[:12]}.json"
    source = dict(elf_sha256=digest(root/"bundle/qwen7b-lmhead-gem5"),
                  provenance_sha256=digest(root/"provenance.json"), timings_sha256=digest(path), provenance=prov)
    return report(source, {tag(b): completed(root, source, b) for b in range(1, 5)})


def check(data):
    require(data == report(data["source"], data["evidence"])
            and data["sha256"] == bench.cache.fingerprint({k: v for k, v in data.items() if k != "sha256"}),
            "archive mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="directory containing the four completed PIM runs")
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--check", type=Path, default=ARCHIVE)
    option.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and not args.raw:
        parser.error("--out needs --raw")
    data = collect(args.raw) if args.out else read(args.check)
    check(data)
    if args.out:
        save(args.out, data)
    elif args.raw:
        require(data == collect(args.raw), "raw experiment differs from the published archive")
    print(f'Verified B1-B4 PIM head, SHA256 {data["sha256"]}')
