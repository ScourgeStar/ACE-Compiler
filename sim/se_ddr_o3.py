"""Multi-channel DDR4/DDR5 gem5 SE O3 ROI runner for Exp 1 ACE + DDR DIMM-PIM calibration."""

import argparse
import inspect
import json
import re
from pathlib import Path

import m5
from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_shared_l2_cache_hierarchy import (
    PrivateL1SharedL2CacheHierarchy,
)
from gem5.components.memory.dram_interfaces.ddr4 import DDR4_2400_16x4
from gem5.components.memory.dram_interfaces.ddr5 import DDR5_4400_4x8
from gem5.components.memory.memory import ChanneledMemory
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import BinaryResource
from gem5.simulate.exit_event import ExitEvent
from gem5.simulate.simulator import Simulator
from m5.objects import FUDesc, FUPool, OpDesc
from m5.params import NULL


class NoPrefetchCache(PrivateL1SharedL2CacheHierarchy):
    def incorporate_cache(self, board):
        super().incorporate_cache(board)
        for cache in [*self.l1icaches, *self.l1dcaches, self.l2cache]:
            cache.prefetcher = NULL


class DDR5_4400_ServerDIMM(DDR5_4400_4x8):
    """Dual-rank DDR5-4400 32-bit sub-channel with open_adaptive policy & 4 KiB page."""
    ranks_per_channel = 2
    device_rowbuffer_size = "1KiB"
    page_policy = "open_adaptive"


def build_ddr_memory(dram_profile: str, size: str):
    if dram_profile == "ddr4_1ch":
        return ChanneledMemory(DDR4_2400_16x4, 1, 64, size=size)
    if dram_profile == "ddr4_2ch":
        return ChanneledMemory(DDR4_2400_16x4, 2, 64, size=size)
    if dram_profile == "ddr5_2ch":
        # 1 DDR5 DIMM = 2x32-bit sub-channels, dual-rank
        return ChanneledMemory(DDR5_4400_ServerDIMM, 2, 64, size=size)
    if dram_profile == "ddr5_4ch":
        # 2 DDR5 DIMMs = 4x32-bit sub-channels, dual-rank (70.4 GB/s peak)
        return ChanneledMemory(DDR5_4400_ServerDIMM, 4, 64, size=size)
    raise ValueError(f"Unsupported dram_profile: {dram_profile}")


def enable_o3_ace(core, args):
    decoder = core.decoder[0]
    isa = core.isa[0]
    if not hasattr(decoder, "enable_ace_o3") or not hasattr(isa, "enable_ace_o3"):
        raise RuntimeError("This gem5 build does not expose the ACE O3 opt-in")
    decoder.enable_ace_o3 = True
    isa.enable_ace_o3 = True
    core.numPhysMatRegs = args.physical_tile_registers

    operations = {"MatrixOP", "MatrixMov"}
    queue = core.instQueues[0]
    remaining = []
    for fu in queue.fuPool.FUList:
        retained = [
            OpDesc(opClass=op.opClass, opLat=op.opLat, issueLat=op.issueLat, pipelined=op.pipelined)
            for op in fu.opList
            if str(op.opClass) not in operations
        ]
        if retained:
            remaining.append(FUDesc(count=fu.count, opList=retained))
    remaining.extend(
        (
            FUDesc(
                count=args.num_ace_units,
                opList=[
                    OpDesc(
                        opClass="MatrixOP",
                        opLat=args.ace_top_latency,
                        issueLat=args.ace_top_issue_interval,
                        pipelined=True,
                    )
                ],
            ),
            FUDesc(
                count=args.num_ace_move_units,
                opList=[OpDesc(opClass="MatrixMov", opLat=args.ace_move_latency, pipelined=True)],
            ),
        )
    )
    queue.fuPool = FUPool(FUList=remaining)


def parse_first_stats_block(stats_path: Path) -> dict:
    """Parse first ROI stats dump (between first Begin/End Simulation Statistics)."""
    if not stats_path.exists():
        return {}
    text = stats_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    if len(blocks) < 2:
        return {}
    roi_block = blocks[1].split("---------- End Simulation Statistics   ----------")[0]

    def get_num(pattern: str):
        m = re.search(pattern, roi_block, re.MULTILINE)
        return float(m.group(1)) if m else None

    def sum_matches(pattern: str):
        vals = [float(x) for x in re.findall(pattern, roi_block, re.MULTILINE)]
        return sum(vals) if vals else 0.0

    def avg_matches(pattern: str):
        vals = [float(x) for x in re.findall(pattern, roi_block, re.MULTILINE)]
        return (sum(vals) / len(vals)) if vals else None

    sim_ticks = get_num(r"^simTicks\s+([0-9eE.+-]+)")
    sim_seconds = get_num(r"^simSeconds\s+([0-9eE.+-]+)")
    num_cycles = get_num(r"^board\.processor\.cores\.core\.numCycles\s+([0-9eE.+-]+)")
    ipc = get_num(r"^board\.processor\.cores\.core\.ipc\s+([0-9eE.+-]+)")
    committed_insts = get_num(r"^board\.processor\.cores\.core\.committedInsts\s+([0-9eE.+-]+)")
    l1d_misses = get_num(r"^board\.cache_hierarchy\.l1dcaches\.overallMisses::total\s+([0-9eE.+-]+)")
    l2_misses = get_num(r"^board\.cache_hierarchy\.l2cache\.overallMisses::total\s+([0-9eE.+-]+)")
    dram_rd_bytes = sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesRead::total\s+([0-9eE.+-]+)")
    dram_wr_bytes = sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesWritten::total\s+([0-9eE.+-]+)")
    row_hit_rate = avg_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.readRowHitRate\s+([0-9eE.+-]+)")
    avg_rd_lat_ticks = avg_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.avgMemAccLat\s+([0-9eE.+-]+)")

    return {
        "sim_ticks": sim_ticks,
        "roi_ns": (sim_seconds * 1e9) if sim_seconds is not None else None,
        "num_cycles": num_cycles,
        "ipc": ipc,
        "committed_insts": committed_insts,
        "l1d_misses": l1d_misses,
        "l2_misses": l2_misses,
        "dram_read_bytes": dram_rd_bytes,
        "dram_write_bytes": dram_wr_bytes,
        "dram_read_row_hit_rate": row_hit_rate,
        "dram_avg_acc_lat_ns": (avg_rd_lat_ticks / 1000.0) if avg_rd_lat_ticks is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("roi", "whole"), default="roi")
    parser.add_argument("--cpu", choices=("o3", "atomic"), default="o3")
    parser.add_argument("--dram", choices=("ddr4_1ch", "ddr4_2ch", "ddr5_2ch", "ddr5_4ch"), default="ddr4_2ch")
    parser.add_argument("--mem-size", default="2GiB")
    parser.add_argument("--clk-freq", default="2GHz")
    parser.add_argument("--l2-size", default="512KiB")
    parser.add_argument("--ace-top-latency", type=int, default=8)
    parser.add_argument("--ace-top-issue-interval", type=int, default=2)
    parser.add_argument("--num-ace-units", type=int, default=1)
    parser.add_argument("--ace-move-latency", type=int, default=1)
    parser.add_argument("--num-ace-move-units", type=int, default=1)
    parser.add_argument("--physical-tile-registers", type=int, default=64)
    parser.add_argument("--max-ticks", type=int, default=500_000_000_000)
    parser.add_argument("--guest-cwd", type=Path,
                        help="Use guest basename as argv[0] and resolve relative inputs here")
    parser.add_argument("guest", type=Path)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cache = NoPrefetchCache(
        l1i_size="32KiB",
        l1d_size="32KiB",
        l2_size=args.l2_size,
        l1i_assoc=8,
        l1d_assoc=8,
        l2_assoc=16,
    )
    cpu_type = {"o3": CPUTypes.O3, "atomic": CPUTypes.ATOMIC}[args.cpu]
    processor_opts = {"cpu_type": cpu_type, "num_cores": 1, "isa": ISA.X86}
    if "clk_freq" in inspect.signature(SimpleProcessor).parameters:
        processor_opts["clk_freq"] = args.clk_freq
    processor = SimpleProcessor(**processor_opts)
    core = processor.get_cores()[0].get_simobject()
    if args.cpu == "o3":
        enable_o3_ace(core, args)
    elif hasattr(core.decoder[0], "enable_ace"):
        core.decoder[0].enable_ace = True

    memory = build_ddr_memory(args.dram, args.mem_size)
    board = SimpleBoard(
        clk_freq=args.clk_freq,
        processor=processor,
        memory=memory,
        cache_hierarchy=cache,
    )
    board.cache_line_size = 64
    outdir = Path(m5.options.outdir).resolve()
    board.set_se_binary_workload(
        BinaryResource(local_path=str(args.guest.resolve())),
        arguments=args.guest_args,
        exit_on_work_items=True,
        stdout_file=outdir / "guest.bin",
        stderr_file=outdir / "guest.stderr",
    )
    if args.guest_cwd is not None:
        proc = core.workload[0]
        proc.cwd = str(args.guest_cwd.resolve(strict=True))
        proc.cmd = [args.guest.name, *args.guest_args]
    events = []

    def work_begin():
        if events or args.scope != "roi":
            raise RuntimeError("Unexpected WORKBEGIN marker")
        events.append(("work_begin", m5.curTick()))
        m5.stats.reset()
        return False

    def work_end():
        if len(events) != 1 or args.scope != "roi":
            raise RuntimeError("Unexpected WORKEND marker")
        events.append(("work_end", m5.curTick()))
        m5.stats.dump()
        return False

    sim = Simulator(
        board=board,
        on_exit_event={ExitEvent.WORKBEGIN: work_begin, ExitEvent.WORKEND: work_end},
    )
    sim.run(max_ticks=args.max_ticks)
    cause, code = sim.get_last_exit_event_cause(), sim.get_last_exit_event_code()
    if code != 0 or cause != "exiting with last active thread context":
        raise RuntimeError(f"Guest failed to exit cleanly ({cause}, {code})")
    if args.scope == "roi" and len(events) != 2:
        raise RuntimeError(f"Missing ROI markers, observed {events}")

    roi_metrics = parse_first_stats_block(outdir / "stats.txt")
    settings = {k: v for k, v in vars(args).items() if k not in {"guest", "guest_args", "guest_cwd"}}
    result = {
        "settings": settings,
        "guest_args": args.guest_args,
        "events": events,
        "exit_tick": m5.curTick(),
        "roi_metrics": roi_metrics,
    }
    (outdir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"ROI_DONE dram={args.dram} cycles={roi_metrics.get('num_cycles')} roi_ns={roi_metrics.get('roi_ns')}")


if __name__ == "__m5_main__":
    main()
