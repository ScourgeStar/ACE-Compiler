"""Exp 2 Closed-Loop x86 ACE O3 + Native DDR DIMM-PIM Pipeline Co-Simulator.

Supports:
  1) Real uncacheable MMIO Doorbell (`AcePimDoorbell` at PA=VA=0x80000000) attached
     to the memory bus so guest C code asynchronously submits DDR DIMM-PIM Decode GEMV
     jobs into per-rank FIFO queues, polls completion, records hardware timestamps,
     and fires KV publish fences.
  2) TRUE Single-Simulation Physical DDR Channel Isolation (`--placement isolated_ch`):
       - Identical total DRAM capacity (2 GiB) & identical channel count (4ch DDR5 or 2ch DDR4)
       - Pool 0 [0, 1GiB)       -> Channels 0..N/2-1 (Prefill weights/activations/stack, mask 0x3 / 0x1)
       - Pool 1 [1GiB, 2GiB)    -> Channels N/2..N-1 (PIM Decode + fused KV target, mask 0xC / 0x2)
       - Maps guest VA=0x50000000 (64 MiB, cacheable) -> PA=0x40000000 (Pool 1 / PIM channels!)
         so MLIR-compiled `TCVTROWPS2BF16L/H + VORPS` stores physically write straight into PIM channels!
  3) Unisolated shared DDR (`--placement shared_ddr`) and hardware Dual Row Buffer upper bound
     (`--placement dual_row_buffer`) under the exact same guest binary and hardware budget.
"""

import argparse
import inspect
import json
import math
import re
from pathlib import Path
from typing import List, Tuple

import m5
from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_shared_l2_cache_hierarchy import (
    PrivateL1SharedL2CacheHierarchy,
)
from gem5.components.memory.abstract_memory_system import AbstractMemorySystem
from gem5.components.memory.dram_interfaces.ddr4 import DDR4_2400_16x4
from gem5.components.memory.dram_interfaces.ddr5 import DDR5_4400_4x8
from gem5.components.memory.memory import ChanneledMemory
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import BinaryResource
from gem5.simulate.exit_event import ExitEvent
from gem5.simulate.simulator import Simulator
from gem5.utils.override import overrides
from m5.objects import (
    AcePimDoorbell,
    AddrRange,
    FUDesc,
    FUPool,
    MemCtrl,
    OpDesc,
)
from m5.params import NULL
from m5.util.convert import toMemorySize

DOORBELL_VA = 0x80000000
DOORBELL_SIZE = 4096
PIM_KV_VA = 0x50000000
PIM_KV_SIZE = 64 * 1024 * 1024  # 64 MiB


class DDR5_4400_ServerDIMM(DDR5_4400_4x8):
    """Dual-rank server DDR5-4400 32-bit sub-channel with open_adaptive policy & 4 KiB page."""
    ranks_per_channel = 2
    device_rowbuffer_size = "1KiB"
    page_policy = "open_adaptive"


class PartitionedChanneledMemory(AbstractMemorySystem):
    """Single-simulation physically channel-isolated DDR memory system.

    Partitions N channels (same hardware budget as ChanneledMemory) into two
    disjoint physical address pools:
      - Pool 0 [0, size/2):      channels 0 .. N/2-1 (host CPU ACE Prefill)
      - Pool 1 [size/2, size):   channels N/2 .. N-1 (DDR DIMM-PIM Decode & KV)
    """

    def __init__(self, dram_interface_class, num_channels: int, interleave_size: int, size: str, prefill_channels: int = 0):
        super().__init__()
        assert num_channels >= 2
        self._dram_cls = dram_interface_class
        self._num_channels = num_channels
        self._prefill_ch = prefill_channels if (0 < prefill_channels < num_channels) else (num_channels // 2)
        self._pim_ch = num_channels - self._prefill_ch
        self._interleave_size = interleave_size
        self._size = toMemorySize(size)
        self._mem_ranges = []

        self.mem_ctrl = [MemCtrl(dram=dram_interface_class()) for _ in range(num_channels)]
        for ctrl in self.mem_ctrl:
            ctrl.dram.device_size = "4GiB"

    @overrides(AbstractMemorySystem)
    def incorporate_memory(self, board) -> None:
        pass

    @overrides(AbstractMemorySystem)
    def get_mem_ports(self) -> List[Tuple[AddrRange, object]]:
        return [(ctrl.dram.range, ctrl.port) for ctrl in self.mem_ctrl]

    @overrides(AbstractMemorySystem)
    def get_memory_controllers(self) -> List[MemCtrl]:
        return self.mem_ctrl

    @overrides(AbstractMemorySystem)
    def get_size(self) -> int:
        return self._size

    @overrides(AbstractMemorySystem)
    def set_memory_range(self, ranges: List[AddrRange]) -> None:
        assert len(ranges) == 1 and ranges[0].size() == self._size
        base0 = int(ranges[0].start)
        per_ch_size = self._size // self._num_channels
        prefill_size = per_ch_size * self._prefill_ch
        intlv_low_bit = int(math.log2(self._interleave_size))

        # Pool 0: Prefill channels 0 .. prefill_ch-1 -> [base0, base0 + prefill_size)
        if self._prefill_ch > 1 and (self._prefill_ch & (self._prefill_ch - 1)) == 0:
            bits0 = int(math.log2(self._prefill_ch))
            for i in range(self._prefill_ch):
                self.mem_ctrl[i].dram.range = AddrRange(
                    start=base0, size=prefill_size,
                    intlvHighBit=intlv_low_bit + bits0 - 1, intlvBits=bits0, intlvMatch=i,
                )
        else:
            for i in range(self._prefill_ch):
                self.mem_ctrl[i].dram.range = AddrRange(start=base0 + i * per_ch_size, size=per_ch_size)

        # Pool 1: PIM/KV channels prefill_ch .. N-1 -> [base0 + prefill_size, base0 + size)
        base1 = base0 + prefill_size
        pim_size = self._size - prefill_size
        if self._pim_ch > 1 and (self._pim_ch & (self._pim_ch - 1)) == 0:
            bits1 = int(math.log2(self._pim_ch))
            for i in range(self._pim_ch):
                self.mem_ctrl[self._prefill_ch + i].dram.range = AddrRange(
                    start=base1, size=pim_size,
                    intlvHighBit=intlv_low_bit + bits1 - 1, intlvBits=bits1, intlvMatch=i,
                )
        else:
            # Supports asymmetric splits like 1ch Prefill (0x1) + 3ch PIM (0xE) on DDR5-4ch!
            for i in range(self._pim_ch):
                self.mem_ctrl[self._prefill_ch + i].dram.range = AddrRange(
                    start=base1 + i * per_ch_size, size=per_ch_size
                )

        self._mem_ranges = [AddrRange(base0, size=self._size)]

    @overrides(AbstractMemorySystem)
    def get_uninterleaved_range(self) -> List[AddrRange]:
        return self._mem_ranges


class AceDoorbellCacheHierarchy(PrivateL1SharedL2CacheHierarchy):
    """NoPrefetch Private L1 + Shared L2 cache hierarchy with AcePimDoorbell MMIO BAR on membus."""

    def incorporate_cache(self, board):
        super().incorporate_cache(board)
        for cache in [*self.l1icaches, *self.l1dcaches, self.l2cache]:
            cache.prefetcher = NULL

        drams = [ctrl.dram for ctrl in board.get_memory().get_memory_controllers()]
        doorbell_pa = int(board.get_memory().get_size())
        self.pim_doorbell = AcePimDoorbell(
            pio_addr=doorbell_pa,
            pio_size=DOORBELL_SIZE,
            pio_latency="20ns",
            drams=drams,
        )
        self.pim_doorbell.pio = self.membus.mem_side_ports


def build_memory(args):
    if args.dram == "ddr5_4ch":
        cls, n_ch = DDR5_4400_ServerDIMM, 4
    elif args.dram == "ddr5_8ch":
        cls, n_ch = DDR5_4400_ServerDIMM, 8
    elif args.dram == "ddr4_4ch":
        cls, n_ch = DDR4_2400_16x4, 4
    elif args.dram == "ddr4_2ch":
        cls, n_ch = DDR4_2400_16x4, 2
    else:
        raise ValueError(f"Unsupported dram: {args.dram}")

    if args.placement == "isolated_ch":
        mem = PartitionedChanneledMemory(cls, n_ch, 64, size=args.mem_size, prefill_channels=args.prefill_channels)
    else:
        mem = ChanneledMemory(cls, n_ch, 64, size=args.mem_size)

    for ctrl in mem.mem_ctrl:
        dram = ctrl.dram
        if hasattr(dram, "enable_ddr_dimm_pim"):
            dram.enable_ddr_dimm_pim = args.enable_pim
            dram.pim_granularity = args.pim_granularity
            dram.pim_internal_bw_mult = args.pim_bw_mult
            dram.pim_gflops_per_rank = args.pim_gflops_per_rank
            dram.pim_cmd_launch_lat = args.pim_launch_lat
            dram.pim_sync_reduce_lat = args.pim_sync_lat
            dram.pim_dual_row_buffer = args.placement == "dual_row_buffer"
    return mem


def enable_o3_ace(core, args):
    decoder = core.decoder[0]
    isa = core.isa[0]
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


def parse_stats_block(stats_path: Path, n_ch: int = 4, block_idx: int = 1) -> dict:
    if not stats_path.exists():
        return {}
    text = stats_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    if len(blocks) <= block_idx:
        return {}
    blk = blocks[block_idx].split("---------- End Simulation Statistics   ----------")[0]

    def g(pat: str):
        m = re.search(pat, blk, re.MULTILINE)
        return float(m.group(1)) if m else 0.0

    def s(pat: str):
        return sum(float(x) for x in re.findall(pat, blk, re.MULTILINE))

    def per_ch(stat_suffix: str):
        return [g(rf"^board\.memory\.mem_ctrl{i}\.dram\.{stat_suffix}\s+([0-9eE.+-]+)") for i in range(n_ch)]

    l1h = g(r"^board\.cache_hierarchy\.l1dcaches\.overallHits::total\s+([0-9eE.+-]+)")
    l1m = g(r"^board\.cache_hierarchy\.l1dcaches\.overallMisses::total\s+([0-9eE.+-]+)")
    l2h = g(r"^board\.cache_hierarchy\.l2cache\.overallHits::total\s+([0-9eE.+-]+)")
    l2m = g(r"^board\.cache_hierarchy\.l2cache\.overallMisses::total\s+([0-9eE.+-]+)")
    return {
        "sim_seconds": g(r"^simSeconds\s+([0-9eE.+-]+)"),
        "num_cycles": g(r"^board\.processor\.cores\.core\.numCycles\s+([0-9eE.+-]+)"),
        "ipc": g(r"^board\.processor\.cores\.core\.ipc\s+([0-9eE.+-]+)"),
        "committed_insts": g(r"^board\.processor\.cores\.core\.commitStats0\.numInsts\s+([0-9eE.+-]+)"),
        "l1d_hit_rate": (100.0 * l1h / (l1h + l1m)) if (l1h + l1m) > 0 else 0.0,
        "l2_hit_rate": (100.0 * l2h / (l2h + l2m)) if (l2h + l2m) > 0 else 0.0,
        "dram_read_bytes_total": s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesRead::total\s+([0-9eE.+-]+)"),
        "dram_write_bytes_total": s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesWritten::total\s+([0-9eE.+-]+)"),
        "dram_read_bytes_per_ch": per_ch(r"bytesRead::total"),
        "dram_write_bytes_per_ch": per_ch(r"bytesWritten::total"),
        "pim_ops_submitted": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimOpsSubmitted\s+([0-9eE.+-]+)"),
        "pim_chunks_completed": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimChunksCompleted\s+([0-9eE.+-]+)"),
        "pim_busy_ticks": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimBusyTicks\s+([0-9eE.+-]+)"),
        "pim_wait_host_ticks": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimWaitHostTicks\s+([0-9eE.+-]+)"),
        "pim_row_conflicts_caused": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimRowConflictsCaused\s+([0-9eE.+-]+)"),
        "host_pkts_blocked_by_pim": s(r"^board\.memory\.mem_ctrl\d*\.dram\.hostPktsBlockedByPim\s+([0-9eE.+-]+)"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dram", choices=("ddr5_4ch", "ddr5_8ch", "ddr4_4ch", "ddr4_2ch"), default="ddr5_4ch")
    parser.add_argument(
        "--placement",
        choices=("shared_ddr", "isolated_ch", "dual_row_buffer"),
        default="isolated_ch",
    )
    parser.add_argument("--prefill-channels", type=int, default=0, help="Prefill channel count in isolated_ch (0=half, 1=asymmetric 1+3 on DDR5-4ch)")
    parser.add_argument("--enable-pim", action="store_true", default=True)
    parser.add_argument("--no-pim", dest="enable_pim", action="store_false")
    parser.add_argument("--mem-size", default="2GiB")
    parser.add_argument("--clk-freq", default="2GHz")
    parser.add_argument("--l2-size", default="512KiB")
    parser.add_argument("--ace-top-latency", type=int, default=8)
    parser.add_argument("--ace-top-issue-interval", type=int, default=2)
    parser.add_argument("--num-ace-units", type=int, default=1)
    parser.add_argument("--ace-move-latency", type=int, default=1)
    parser.add_argument("--num-ace-move-units", type=int, default=1)
    parser.add_argument("--physical-tile-registers", type=int, default=64)
    parser.add_argument("--pim-granularity", choices=("rank", "bank_group", "all_bank"), default="rank")
    parser.add_argument("--pim-bw-mult", type=float, default=4.0)
    parser.add_argument("--pim-gflops-per-rank", type=float, default=128.0)
    parser.add_argument("--pim-launch-lat", default="150ns")
    parser.add_argument("--pim-sync-lat", default="120ns")
    parser.add_argument("--max-ticks", type=int, default=500_000_000_000)
    parser.add_argument("guest", type=Path)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cache = AceDoorbellCacheHierarchy(
        l1i_size="32KiB", l1d_size="32KiB", l2_size=args.l2_size,
        l1i_assoc=8, l1d_assoc=8, l2_assoc=16,
    )
    processor_opts = {"cpu_type": CPUTypes.O3, "num_cores": 1, "isa": ISA.X86}
    if "clk_freq" in inspect.signature(SimpleProcessor).parameters:
        processor_opts["clk_freq"] = args.clk_freq
    processor = SimpleProcessor(**processor_opts)
    core = processor.get_cores()[0].get_simobject()
    enable_o3_ace(core, args)

    memory = build_memory(args)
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

    def work_begin():
        events.append(("work_begin", m5.curTick()))
        m5.stats.reset()
        return False

    def work_end():
        events.append(("work_end", m5.curTick()))
        m5.stats.dump()
        return False

    sim = Simulator(
        board=board,
        on_exit_event={ExitEvent.WORKBEGIN: work_begin, ExitEvent.WORKEND: work_end},
    )

    # Instantiate first so SE process object exists, then map MMIO Doorbell & PIM KV Window!
    sim._instantiate()
    proc = core.workload[0]
    mem_bytes = int(memory.get_size())
    doorbell_pa = mem_bytes
    if args.placement == "isolated_ch":
        pre_ch = args.prefill_channels if args.prefill_channels > 0 else (len(memory.get_memory_controllers()) // 2)
        pim_kv_pa = (mem_bytes // len(memory.get_memory_controllers())) * pre_ch
    else:
        pim_kv_pa = mem_bytes // 2
    proc.map(DOORBELL_VA, doorbell_pa, DOORBELL_SIZE, cacheable=False)
    proc.map(PIM_KV_VA, pim_kv_pa, PIM_KV_SIZE, cacheable=True)

    sim.run(max_ticks=args.max_ticks)
    cause, code = sim.get_last_exit_event_cause(), sim.get_last_exit_event_code()
    if code != 0 or cause != "exiting with last active thread context":
        raise RuntimeError(f"Guest failed ({cause}, {code})")
    if len(events) < 2:
        raise RuntimeError(f"Missing ROI markers: {events}")

    roi_us = (events[1][1] - events[0][1]) / 1e6
    n_ch = len(memory.get_memory_controllers())
    roi_metrics = parse_stats_block(outdir / "stats.txt", n_ch=n_ch, block_idx=1)

    # Parse structured JSON line emitted by guest into guest.bin
    guest_metrics = {}
    guest_out = outdir / "guest.bin"
    if guest_out.exists():
        for ln in guest_out.read_text(encoding="utf-8", errors="replace").splitlines():
            for prefix in ("EXP2_JSON ", "EXP3_JSON "):
                if ln.startswith(prefix):
                    guest_metrics = json.loads(ln[len(prefix):])

    summary = {
        "dram": args.dram,
        "placement": args.placement,
        "guest_args": args.guest_args,
        "roi_us": roi_us,
        "roi_metrics": roi_metrics,
        "guest_metrics": guest_metrics,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"EXP2_DONE dram={args.dram} place={args.placement} roi_us={roi_us:.1f} "
        f"row_conf={roi_metrics.get('pim_row_conflicts_caused', 0):.0f} "
        f"host_blk={roi_metrics.get('host_pkts_blocked_by_pim', 0):.0f} "
        f"ch_rd={[round(x/1024) for x in roi_metrics.get('dram_read_bytes_per_ch', [])]}"
    )


if __name__ == "__m5_main__":
    main()
