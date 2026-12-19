"""Independently derive whole-row counts and tick bounds for the sweep."""
import configparser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re


def require(condition, error):
    if not condition:
        raise ValueError(error)


def ceildiv(a, b):
    return (a + b - 1) // b


def predict(case, dram):
    # Two striped channels. Every 8 KiB of contiguous weights covers one
    # 4 KiB page in *each* channel. Each 32 pages switches physical rank.
    size = 2 * case.k * case.n
    require(not (case.offset % 8192 or size % 8192 or case.n % 64), "unaligned fixture")
    first = case.offset // 8192
    last = first + size // 8192
    boundaries = [first, *range((first//32 + 1)*32, last, 32), last]
    pages = [0, 0]
    for start, end in zip(boundaries, boundaries[1:]):
        pages[(start//32) % 2] += end-start
        require((end-start)*8192 >= 2*case.n, "stripe too short for every column")
    # A given column stays in the same channel across rows. It therefore
    # contributes exactly one partial per rank used within that channel.
    used = [p for p in pages if p]
    adds = case.n * (len(used)-1)
    jobs = 2*len(used)
    burst = int(dram["tBURST"])
    setup = int(dram["tRP"]) + int(dram["tRCD"])
    memory = [p*64*burst//case.bw + ceildiv(p, 8)*setup for p in used]
    reduce = ceildiv(adds, case.lanes) * case.stage_ns*1000
    expected = dict(pimDetailedCommands=1, pimRankJobs=jobs, pimBurstBytes=size,
                    pimBankTouches=2*sum(min(32, p) for p in used),
                    pimBgTouches=2*sum(min(8, p) for p in used),
                    pimRowActivations=size//4096,
                    pimRowWaves=2*sum(ceildiv(p, 8) for p in used),
                    pimPartialOutputs=case.n+adds, pimReductionAdds=adds,
                    pimReductionTicks=reduce, pimKvPublications=0,
                    pimKvVisibleBytes=0, pimKvVisibilityTicks=0)
    # Per-rank lower bound before arbitration, refresh, CA and DQ costs.
    lower = int(dram["pim_cmd_launch_lat"]) + max(
        max(memory)-1, max(used)*4096*1000//case.gflops)
    return expected, 2*sum(memory), lower+reduce


COUNTERS = ("OpsSubmitted", "ChunksCompleted", "MacOps", "MatrixBytes",
            "QuantaCompleted", "MaxQuantumTicks", "BusyTicks",
            "DqTransferBytes", "DqBusTicks", "CaBusCmds", "WaitHostTicks",
            "WaitRefreshTicks", "RefreshYields", "RefreshCount", "RefreshDeadlineMisses")


def check(root, c):
    data = json.loads((root / "summary.json").read_text())
    guest, detail = data["guest_metrics"], data["detail_counters"]
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(root / "config.ini")
    roi = (root / "stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    stats = {k: int(v) for k, v in re.findall(r"^(\S+)\s+(\d+)\s", roi, re.M)}
    begin, end = data["roi_begin_tick"], data["roi_end_tick"]
    require(data["dram"] == "ddr5_4ch" and data["placement"] == "isolated_ch" and
            data["addressed_pim"] and data["pim_detail"] and data["pim_window_pa"] == 1<<30 and
            data["pim_window_bytes"] == 1<<28 and cfg["board.clk_domain"]["clock"] == "500",
            "unexpected platform")
    require(stats["simFreq"] == 10**12 and stats["finalTick"] == end and
            stats["simTicks"] == end-begin and begin < guest["start"] < guest["posted"]
            < guest["ready"] <= guest["returned"] < end, "ROI or clock mismatch")
    require((guest["k"], guest["n"], guest["offset"]) == (c.k, c.n, c.offset)
            and guest["checked_outputs"] == c.n and guest["nonzero_outputs"] > 0,
            "GEMV numeric check missing")
    bell = cfg["board.cache_hierarchy.pim_doorbell"]
    require(int(bell["pim_reduction_lanes"]) == c.lanes and
            int(bell["pim_reduction_stage"]) == c.stage_ns*1000 and
            int(bell["pim_kv_fence"]) == 20000 and int(bell["pio_latency"]) == 20000,
            "doorbell mismatch")
    channels = []
    geometry = dict(addr_mapping="RoRaBaCoCh", banks_per_rank=32, bank_groups_per_rank=8,
                    devices_per_rank=4, device_rowbuffer_size=1024, ranks_per_channel=2,
                    device_bus_width=8, burst_length=16, device_size=1<<26,
                    tRP=14545, tRCD=14545, tBURST=3632, tREFI=3900000, tRFC=295000,
                    pim_granularity="rank", pim_cmd_launch_lat=150000)
    for i in range(4):
        path = f"board.memory.mem_ctrl{i}.dram"
        d = cfg[path]
        require(all(d[key] == str(value) for key, value in geometry.items())
                and d["range"] == f"{(i//2)<<30}:{(1+i//2)<<30}:{i%2}:64"
                and float(d["pim_gflops_per_rank"]) == c.gflops
                and float(d["pim_internal_bw_mult"]) == c.bw, "DDR geometry mismatch")
        raw = {k: stats[f"{path}.pim{k}"] for k in COUNTERS}
        require(raw["RefreshDeadlineMisses"] == 0, "refresh deadline missed")
        if i < 2:
            require(not raw["OpsSubmitted"], "unexpected PIM on host channel")
        else:
            channels.append(raw)
    expected, bank, lower = predict(c, d)
    require(all(detail[k] == v for k, v in expected.items()), "DDR placement mismatch")
    require(0 <= bank-detail["pimBankServiceTicks"] <= expected["pimRankJobs"],
            "bank time exceeds per-rank float truncation bound")
    require(guest["ready"]-guest["start"] >= lower, "completion before service lower bound")
    for ch in channels:
        jobs = expected["pimRankJobs"]//2
        require(ch["OpsSubmitted"] == ch["ChunksCompleted"] == jobs and
                ch["MacOps"] == c.k*c.n//2 and ch["MatrixBytes"] == c.k*c.n and
                ch["DqTransferBytes"] == jobs * (2*c.k+2*c.n)
                and ch["QuantaCompleted"] >= jobs and ch["MaxQuantumTicks"] > 0
                and ch["DqBusTicks"] > 0 and ch["CaBusCmds"] > 0,
                "rank payload or completion mismatch")
    return geometry, dict(case=asdict(c), guest=guest, roi_ticks=end-begin,
                          roi_begin=begin, roi_end=end, post_to_ready=guest["ready"]-guest["posted"],
                          ready_to_return=guest["returned"]-guest["ready"], channels_2_3=channels,
                          bank_integer_prediction=bank, service_lower_bound=lower,
                          reduction_prediction=expected["pimReductionTicks"], detail=detail)


def verify(out, cases):
    records = {}
    for c in cases:
        geometry, records[c.name] = check(out / c.name, c)
    base, slow = (records[k] for k in ("qwen7_k", "qwen7_k_reduce"))
    predicted = slow["reduction_prediction"]-base["reduction_prediction"]
    observed = slow["post_to_ready"]-base["post_to_ready"]
    require(observed == predicted and base["guest"]["posted"] == slow["guest"]["posted"],
            "unexpected independent MMIO reduction delta")
    report = dict(sha256=json.loads((out / "provenance.json").read_text()),
                  tick_ps=1, channels=4, placement="isolated_ch", pim_mask=12,
                  cpu="X86 O3 2 GHz", dram="DDR5-4400", geometry=geometry,
                  operands="BF16 x BF16, sequential FP32 accumulation",
                  kv_fence_ns=20, pio_ns=20, measured_reduction_delta=observed,
                  expected_reduction_delta=predicted, runs=list(records.values()))
    report["sha256"]["verify.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / "result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"PASS {len(records)} GEMVs, reduction delta {observed} ps")
