"""Read exact ROI ticks, CPU work and separated memory traffic from gem5."""
from configparser import ConfigParser
from pathlib import Path
import re


def counters(path):
    """Use only the complete statistics dump immediately following workend."""
    raw = Path(path).read_text().split("---------- Begin Simulation Statistics ----------")
    if len(raw) < 2 or "---------- End Simulation Statistics" not in raw[1]:
        raise ValueError("incomplete gem5 ROI")
    block = raw[1].split("---------- End Simulation Statistics", 1)[0]
    return {k: int(v) for k, v in re.findall(r"^(\S+)\s+([0-9]+)\s", block, re.M)}


def measure(directory, channels):
    cfg = ConfigParser(interpolation=None)
    cfg.optionxform = str
    cfg.read(directory / "config.ini")
    s = counters(directory / "stats.txt")
    single_core = "board.processor.cores.core" in cfg
    cpu = "board.processor.cores.core" if single_core else "board.processor.cores0.core"
    core = cfg[cpu]
    clock = int(cfg[core["clk_domain"]]["clock"])
    ticks = s["simTicks"]
    if single_core:
        cycles = s[cpu+".numCycles"]
        bad_cycles = abs(ticks - cycles*clock) >= clock
    else:
        core_cycles = [v for k, v in s.items() if k.endswith(".core.numCycles")]
        cycles = max(core_cycles) if core_cycles else 0
        bad_cycles = not (0 < cycles*clock <= ticks + clock)
    if (not ticks or s["simFreq"] != 10**12 or bad_cycles
            or core["type"] != "BaseO3CPU"):
        raise ValueError("inconsistent ROI cycles, timebase or processor")
    fu = next(key for key in cfg if cfg[key].get("opClass") == "MatrixOP")
    matrix = dict(units=int(cfg[fu.rsplit(".", 1)[0]]["count"]),
                  op_latency=int(cfg[fu]["opLat"]), issue_interval=int(cfg[fu]["issueLat"]),
                  pipelined=cfg[fu].getboolean("pipelined"))
    def _cache_sz(base):
        if "board.cache_hierarchy."+base in cfg:
            return int(cfg["board.cache_hierarchy."+base]["size"])
        alt = base + ("0" if base.endswith("s") else "s0")
        return int(cfg["board.cache_hierarchy."+alt]["size"])
    config = dict(ticks_per_s=s["simFreq"], cycle_ticks=clock, cpu=core["type"],
                  ROB=int(core["numROBEntries"]), issue=int(core["issueWidth"]),
                  commit=int(core["commitWidth"]), matrix=matrix, channels=channels,
                  cache_bytes={k: _cache_sz(k)
                               for k in ("l1dcaches", "l1icaches", "l2cache")})
    traffic = []
    for i in range(channels):
        ctrl = f"board.memory.mem_ctrl{i}."
        dram = ctrl+"dram."
        c = cfg[dram[:-1]]
        params = {k: c[k] for k in ("tCK", "tBURST", "tREFI", "tRFC", "tRCD", "tRP", "addr_mapping",
                                      "device_bus_width", "device_rowbuffer_size", "burst_length",
                                      "devices_per_rank", "ranks_per_channel", "banks_per_rank",
                                      "bank_groups_per_rank", "pim_cmd_launch_lat", "pim_granularity",
                                      "pim_internal_bw_mult", "pim_gflops_per_rank")}
        if params != config.setdefault("dram", params):
            raise ValueError("different DRAM geometries")
        burst = int(c["device_bus_width"])*int(c["devices_per_rank"])*int(c["burst_length"])//8
        rd, wr = s[dram+"dramBytesRead"], s[dram+"dramBytesWritten"]
        if rd != burst*s[dram+"readBursts"] or wr != burst*s[dram+"writeBursts"]:
            raise ValueError("physical transfer disagrees with burst counts")
        traffic.append(dict(system_read_B=s[ctrl+"bytesReadSys"], system_write_B=s[ctrl+"bytesWrittenSys"],
                            dram_read_B=rd, dram_write_B=wr))
    matrix_ops = sum(v for k, v in s.items()
                     if k.endswith(".commitStats0.committedInstType::MatrixOP"))
    return dict(config=config, ticks=ticks, cycles=cycles, instructions=s["simInsts"],
                matrix_ops=matrix_ops, traffic=traffic)
