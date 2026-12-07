"""Closed-loop x86 ACE O3 + Native DDR DIMM-PIM Co-Simulation Runner (Exp 1B & Exp 2)."""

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
    """Dual-rank server DDR5-4400 sub-channel with open_adaptive policy & 4 KiB page."""
    ranks_per_channel = 2
    device_rowbuffer_size = "1KiB"
    page_policy = "open_adaptive"


def build_ddr_pim_memory(args):
    if args.dram == "ddr4_2ch":
        mem = ChanneledMemory(DDR4_2400_16x4, 2, 64, size=args.mem_size)
    elif args.dram == "ddr4_1ch":
        mem = ChanneledMemory(DDR4_2400_16x4, 1, 64, size=args.mem_size)
    elif args.dram == "ddr5_2ch":
        mem = ChanneledMemory(DDR5_4400_ServerDIMM, 2, 64, size=args.mem_size)
    elif args.dram == "ddr5_4ch":
        mem = ChanneledMemory(DDR5_4400_ServerDIMM, 4, 64, size=args.mem_size)
    else:
        raise ValueError(f"Unsupported dram: {args.dram}")

    # Configure DDR DIMM-PIM parameters on every DRAMInterface channel
    for ctrl in mem.mem_ctrl:
        dram = ctrl.dram
        if hasattr(dram, "enable_ddr_dimm_pim"):
            dram.enable_ddr_dimm_pim = args.pim_mode != "none"
            dram.pim_granularity = args.pim_granularity
            dram.pim_internal_bw_mult = args.pim_bw_mult
            dram.pim_gflops_per_rank = args.pim_gflops_per_rank
            dram.pim_cmd_launch_lat = args.pim_launch_lat
            dram.pim_sync_reduce_lat = args.pim_sync_lat
            dram.pim_dual_row_buffer = args.pim_mode == "dual_row_buffer"
    return mem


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


def parse_stats_block(stats_path: Path, block_idx: int = 1) -> dict:
    if not stats_path.exists():
        return {}
    text = stats_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    if len(blocks) <= block_idx:
        return {}
    blk = blocks[block_idx].split("---------- End Simulation Statistics   ----------")[0]

    def get_num(pat: str):
        m = re.search(pat, blk, re.MULTILINE)
        return float(m.group(1)) if m else None

    def sum_matches(pat: str):
        vals = [float(x) for x in re.findall(pat, blk, re.MULTILINE)]
        return sum(vals) if vals else 0.0

    def avg_matches(pat: str):
        vals = [float(x) for x in re.findall(pat, blk, re.MULTILINE)]
        return (sum(vals) / len(vals)) if vals else None

    sim_seconds = get_num(r"^simSeconds\s+([0-9eE.+-]+)")
    avg_lat_ticks = avg_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.avgMemAccLat\s+([0-9eE.+-]+)")
    return {
        "sim_ticks": get_num(r"^simTicks\s+([0-9eE.+-]+)"),
        "roi_ns": (sim_seconds * 1e9) if sim_seconds is not None else None,
        "num_cycles": get_num(r"^board\.processor\.cores\.core\.numCycles\s+([0-9eE.+-]+)"),
        "ipc": get_num(r"^board\.processor\.cores\.core\.ipc\s+([0-9eE.+-]+)"),
        "l1d_misses": get_num(r"^board\.cache_hierarchy\.l1dcaches\.overallMisses::total\s+([0-9eE.+-]+)"),
        "l2_misses": get_num(r"^board\.cache_hierarchy\.l2cache\.overallMisses::total\s+([0-9eE.+-]+)"),
        "dram_read_bytes": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesRead::total\s+([0-9eE.+-]+)"),
        "dram_write_bytes": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesWritten::total\s+([0-9eE.+-]+)"),
        "dram_read_row_hit_rate": avg_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.readRowHitRate\s+([0-9eE.+-]+)"),
        "dram_avg_acc_lat_ns": (avg_lat_ticks / 1000.0) if avg_lat_ticks is not None else None,
        "pim_ops_submitted": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimOpsSubmitted\s+([0-9eE.+-]+)"),
        "pim_chunks_completed": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimChunksCompleted\s+([0-9eE.+-]+)"),
        "pim_mac_ops": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimMacOps\s+([0-9eE.+-]+)"),
        "pim_matrix_bytes": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimMatrixBytes\s+([0-9eE.+-]+)"),
        "pim_busy_ticks": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimBusyTicks\s+([0-9eE.+-]+)"),
        "pim_wait_host_ticks": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimWaitHostTicks\s+([0-9eE.+-]+)"),
        "pim_row_conflicts_caused": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimRowConflictsCaused\s+([0-9eE.+-]+)"),
        "host_pkts_blocked_by_pim": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.hostPktsBlockedByPim\s+([0-9eE.+-]+)"),
        "pim_ca_bus_cmds": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimCaBusCmds\s+([0-9eE.+-]+)"),
        "pim_dq_transfer_bytes": sum_matches(r"^board\.memory\.mem_ctrl\d*\.dram\.pimDqTransferBytes\s+([0-9eE.+-]+)"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    # DDR DIMM-PIM configuration
    parser.add_argument(
        "--pim-mode",
        choices=("none", "solo", "same_rank", "cross_rank", "cross_channel", "dual_row_buffer"),
        default="none",
    )
    parser.add_argument("--pim-granularity", choices=("rank", "bank_group", "all_bank"), default="rank")
    parser.add_argument("--pim-bw-mult", type=float, default=4.0)
    parser.add_argument("--pim-gflops-per-rank", type=float, default=128.0)
    parser.add_argument("--pim-launch-lat", default="150ns")
    parser.add_argument("--pim-sync-lat", default="120ns")
    # Ready Request B PIM Decode GEMV workload shape (M_eff x N_dim x K_dim, BF16=2B)
    parser.add_argument("--pim-m", type=int, default=1)
    parser.add_argument("--pim-n", type=int, default=4096)
    parser.add_argument("--pim-k", type=int, default=512)
    parser.add_argument("--pim-elem-bytes", type=int, default=2)
    parser.add_argument("--pim-chunks", type=int, default=64)
    parser.add_argument("--pim-gap-ns", type=int, default=500)
    parser.add_argument("--max-ticks", type=int, default=500_000_000_000)
    parser.add_argument("guest", type=Path)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cache = NoPrefetchCache(
        l1i_size="32KiB", l1d_size="32KiB", l2_size=args.l2_size,
        l1i_assoc=8, l1d_assoc=8, l2_assoc=16,
    )
    processor_opts = {"cpu_type": CPUTypes.O3, "num_cores": 1, "isa": ISA.X86}
    if "clk_freq" in inspect.signature(SimpleProcessor).parameters:
        processor_opts["clk_freq"] = args.clk_freq
    processor = SimpleProcessor(**processor_opts)
    core = processor.get_cores()[0].get_simobject()
    enable_o3_ace(core, args)

    memory = build_ddr_pim_memory(args)
    board = SimpleBoard(
        clk_freq=args.clk_freq, processor=processor, memory=memory, cache_hierarchy=cache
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

    events = []
    pim_launch_info = {}

    def launch_pim_decode():
        if args.pim_mode == "none":
            return
        ctrls = list(memory.mem_ctrl)
        n_ch = len(ctrls)
        if args.pim_mode == "cross_channel" and n_ch >= 2:
            # Unisolated host striping: PIM runs on upper half while CPU still stripes across all channels
            target_ctrls = ctrls[n_ch // 2 :]
            rank_mask = 0x3
        elif args.pim_mode == "cross_rank":
            # Unisolated host striping: PIM runs on Rank 1 while CPU still stripes across Rank 0 & Rank 1
            target_ctrls = ctrls
            rank_mask = 0x2
        else:
            # solo, same_rank, dual_row_buffer: stripe across all channels & ranks
            target_ctrls = ctrls
            rank_mask = 0x3

        n_tgt = len(target_ctrls)
        total_macs = args.pim_m * args.pim_n * args.pim_k
        total_mat_bytes = args.pim_n * args.pim_k * args.pim_elem_bytes
        in_bytes = args.pim_m * args.pim_k * args.pim_elem_bytes
        out_bytes = args.pim_m * args.pim_n * args.pim_elem_bytes

        per_ch_macs = (total_macs + n_tgt - 1) // n_tgt
        per_ch_bytes = (total_mat_bytes + n_tgt - 1) // n_tgt
        per_ch_out = (out_bytes + n_tgt - 1) // n_tgt
        gap_ticks = args.pim_gap_ns * 1000  # 1ns = 1000 ticks

        for ctrl in target_ctrls:
            ctrl.dram.submitPimGemv(
                rank_mask,
                per_ch_macs,
                per_ch_bytes,
                in_bytes,
                per_ch_out,
                args.pim_chunks,
                gap_ticks,
                0,
            )
        pim_launch_info.update(
            {
                "target_channels": n_tgt,
                "rank_mask": rank_mask,
                "total_macs": total_macs,
                "total_matrix_bytes": total_mat_bytes,
                "start_tick": m5.curTick(),
            }
        )

    def work_begin():
        if events:
            raise RuntimeError("Unexpected duplicate WORKBEGIN")
        events.append(("work_begin", m5.curTick()))
        m5.stats.reset()
        launch_pim_decode()
        return False

    def work_end():
        if len(events) != 1:
            raise RuntimeError("Unexpected WORKEND")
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
    if len(events) != 2:
        raise RuntimeError(f"Missing ROI markers: {events}")

    # Collect exact PIM completion tick across all channels
    pim_complete_tick = 0
    pim_all_idle = True
    for ctrl in memory.mem_ctrl:
        if hasattr(ctrl.dram, "getPimCompleteTick"):
            pim_complete_tick = max(pim_complete_tick, int(ctrl.dram.getPimCompleteTick()))
            pim_all_idle = pim_all_idle and bool(ctrl.dram.isPimIdle())

    # If PIM was still running when guest exited, drain remaining PIM events to capture exact completion
    if args.pim_mode != "none" and not pim_all_idle:
        while not pim_all_idle:
            m5.simulate(50_000_000)  # 50 us step
            pim_all_idle = True
            for ctrl in memory.mem_ctrl:
                pim_complete_tick = max(pim_complete_tick, int(ctrl.dram.getPimCompleteTick()))
                pim_all_idle = pim_all_idle and bool(ctrl.dram.isPimIdle())
        m5.stats.dump()

    wb_tick = events[0][1]
    we_tick = events[1][1]
    ace_roi_ns = (we_tick - wb_tick) / 1000.0
    pim_roi_ns = ((pim_complete_tick - wb_tick) / 1000.0) if pim_complete_tick > wb_tick else 0.0
    makespan_ns = max(ace_roi_ns, pim_roi_ns) if args.pim_mode != "solo" else pim_roi_ns

    roi_metrics = parse_stats_block(outdir / "stats.txt", block_idx=1)
    result = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "guest_args"},
        "guest_args": args.guest_args,
        "events": events,
        "pim_launch_info": pim_launch_info,
        "pim_complete_tick": pim_complete_tick,
        "pim_all_idle": pim_all_idle,
        "ace_roi_ns": ace_roi_ns,
        "pim_roi_ns": pim_roi_ns,
        "combined_makespan_ns": makespan_ns,
        "roi_metrics": roi_metrics,
    }
    (outdir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"EXP1B_DONE mode={args.pim_mode} dram={args.dram} "
        f"ace_us={ace_roi_ns/1e3:.2f} pim_us={pim_roi_ns/1e3:.2f} makespan_us={makespan_ns/1e3:.2f} "
        f"row_conflicts={roi_metrics.get('pim_row_conflicts_caused', 0):.0f} "
        f"host_blocked={roi_metrics.get('host_pkts_blocked_by_pim', 0):.0f}"
    )


if __name__ == "__m5_main__":
    main()
