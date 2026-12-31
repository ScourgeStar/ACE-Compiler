"""Exp 2 Closed-Loop x86 ACE O3 + Native DDR DIMM-PIM Pipeline Co-Simulator.

Supports:
  1) Real uncacheable MMIO Doorbell (default VA=0x80000000, PA=DRAM size) attached
     to the memory bus so guest C code asynchronously submits DDR DIMM-PIM Decode GEMV
     jobs into per-rank FIFO queues, polls completion, records hardware timestamps,
     and fires KV publish fences.
  2) TRUE Single-Simulation Physical DDR Channel Isolation (`--placement isolated_ch`):
       - Default total DRAM capacity 2 GiB. The example below uses equal halves.
       - Pool 0 [0, 1GiB)       -> Channels 0..N/2-1 (Prefill weights/activations/stack, mask 0x3 / 0x1)
       - Pool 1 [1GiB, 2GiB)    -> Channels N/2..N-1 (PIM Decode + fused KV target, mask 0xC / 0x2)
       - Default map VA=0x50000000 (64 MiB) -> PA=0x40000000.
       - Addressed GEMV uses uncached operands. DDR5 2+2 accepts 2..64 GiB
         of DRAM and a page-aligned operand window starting at half of DRAM.
         --wide-pim moves the operand VA to 0x1000000000.
         --wide-mmio moves the doorbell VA to 0x2000000000.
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
from gem5.components.cachehierarchies.classic.caches.l1dcache import L1DCache
from gem5.components.cachehierarchies.classic.caches.l1icache import L1ICache
from gem5.components.cachehierarchies.classic.caches.l2cache import L2Cache
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy,
)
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
    L2XBar,
    MemCtrl,
    OpDesc,
)
from m5.params import NULL
from m5.util.convert import toLatency, toMemorySize

DOORBELL_VA = 0x80000000
WIDE_DOORBELL_VA = 0x2000000000
DOORBELL_SIZE = 4096
PIM_KV_VA = 0x50000000
PIM_KV_SIZE = 64 * 1024 * 1024  # 64 MiB
WIDE_PIM_VA = 0x1000000000
GIB = 1 << 30
DETAIL_COUNTERS = (
    "pimDetailedCommands", "pimRankJobs", "pimBankTouches", "pimBgTouches",
    "pimRowActivations", "pimRowWaves", "pimBurstBytes", "pimBankServiceTicks",
    "pimPartialOutputs", "pimReductionAdds", "pimReductionTicks",
    "pimKvPublications", "pimKvVisibleBytes", "pimKvVisibilityTicks",
)
RING_COUNTERS = (
    "pimRingCommands", "pimMultiVecOps", "pimCoherenceTicks",
    "pimActiveWindowTicks", "pimHostWaitTicks", "pimTrueOverlapTicks",
    "pimPrefillOverlapTicks",
)


def detail_options(parser, args):
    if not args.pim_detail:
        return {}
    if not args.addressed_pim:
        parser.error("--pim-detail requires --addressed-pim")
    if not 1 <= args.pim_reduction_lanes < 2**32:
        parser.error("PIM reduction width must be a positive 32-bit integer")
    try:
        stage = toLatency(args.pim_reduction_stage)
        fence = toLatency(args.pim_kv_fence)
    except (TypeError, ValueError, OverflowError) as exc:
        parser.error(f"invalid detailed PIM latency: {exc}")
    if (not math.isfinite(stage) or not math.isfinite(fence)
            or stage < 1e-12 or fence < 0):
        parser.error("reduction stage must be at least 1ps and KV fence must be nonnegative")
    return dict(pim_detail=True, pim_reduction_lanes=args.pim_reduction_lanes,
                pim_reduction_stage=args.pim_reduction_stage, pim_kv_fence=args.pim_kv_fence)


def read_detail_stats(path):
    roi = path.read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    counters = dict(re.findall(
        r"^board\.cache_hierarchy\.pim_doorbell\.(pim\w+)\s+(\d+)\s", roi, re.M))
    missing = set(DETAIL_COUNTERS) - counters.keys()
    if missing:
        raise RuntimeError(f"missing detailed PIM counters: {sorted(missing)}")
    return {key: int(counters[key]) for key in DETAIL_COUNTERS}


def read_ring_stats(path):
    text = path.read_text()
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    if len(blocks) < 2:
        return {}
    roi = blocks[1].split("---------- End Simulation Statistics", 1)[0]
    counters = dict(re.findall(
        r"^board\.cache_hierarchy\.pim_doorbell\.(pim\w+)\s+(\d+)\s", roi, re.M))
    return {key: int(counters[key]) for key in RING_COUNTERS if key in counters}


def validate_window(parser, args):
    size = args.pim_window_bytes
    if args.wide_mmio and not args.wide_pim:
        parser.error("--wide-mmio requires --wide-pim")
    if not args.addressed_pim:
        if args.wide_pim or size != PIM_KV_SIZE or args.pim_window_base is not None:
            parser.error("custom PIM windows require --addressed-pim")
        return
    if (not args.enable_pim or args.dram != "ddr5_4ch"
            or args.placement == "dual_row_buffer" or args.prefill_channels not in (0, 2)):
        parser.error("addressed PIM requires DDR5 4ch, shared or 2+2")
    try:
        memory = toMemorySize(args.mem_size)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(f"invalid --mem-size {args.mem_size}: {exc}")
    if not 2 * GIB <= memory <= 64 * GIB or memory & (memory - 1):
        parser.error("addressed PIM requires power-of-two DRAM from 2GiB through 64GiB")
    if args.cpu_only:
        if (not args.wide_mmio or args.pim_window_base is not None or args.placement != "shared_ddr"
                or size <= 0 or size % 4096 or size >= memory):
            parser.error("CPU baseline requires shared DDR and a cacheable guest arena")
        return
    if args.pim_window_base is not None:
        base = args.pim_window_base
        if (not args.wide_mmio or base <= 0 or base % 4096 or size <= 0
                or size % 4096 or base + size > memory):
            parser.error("reserved PIM window requires wide MMIO and page-aligned bounds within DRAM")
        return
    if size <= 0 or size % 4096 or size > memory // 2:
        parser.error("PIM window must be a positive multiple of 4096 within half of DRAM")
    if not args.wide_pim and size > DOORBELL_VA - PIM_KV_VA:
        parser.error("PIM window overlaps the MMIO doorbell, use --wide-pim")
    # SE allocates host pages from pool 0. Only isolated_ch has a separate
    # physical pool 1 that protects a large operand window from host allocations.
    if args.placement == "shared_ddr" and (
        memory != 2 * GIB or size != PIM_KV_SIZE or args.wide_pim
    ):
        parser.error("custom addressed PIM windows require isolated_ch 2+2")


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


def _attach_doorbell(hierarchy, board):
    drams = [ctrl.dram for ctrl in board.get_memory().get_memory_controllers()]
    doorbell_pa = int(board.get_memory().get_size())
    hierarchy.pim_doorbell = AcePimDoorbell(
        pio_addr=doorbell_pa,
        pio_size=DOORBELL_SIZE,
        pio_latency="20ns",
        drams=drams,
    )
    if hierarchy._pim_window_base is not None:
        if not hasattr(hierarchy.pim_doorbell, "pim_window_base"):
            raise RuntimeError("physical operand placement requires gem5 patch 0015")
        hierarchy.pim_doorbell.pim_window_base = hierarchy._pim_window_base
    if hierarchy._pim_window_bytes != PIM_KV_SIZE:
        if not hasattr(hierarchy.pim_doorbell, "pim_window_bytes"):
            raise RuntimeError("custom PIM windows require gem5 patch 0013")
        hierarchy.pim_doorbell.pim_window_bytes = hierarchy._pim_window_bytes
    if hierarchy._detail:
        if not hasattr(hierarchy.pim_doorbell, "pim_detail"):
            raise RuntimeError("detailed PIM timing requires gem5 patch 0014")
        for option, value in hierarchy._detail.items():
            setattr(hierarchy.pim_doorbell, option, value)
    hierarchy.pim_doorbell.pio = hierarchy.membus.mem_side_ports


class AceDoorbellCacheHierarchy(PrivateL1SharedL2CacheHierarchy):
    """NoPrefetch Private L1 + Shared L2 cache hierarchy with AcePimDoorbell MMIO BAR on membus."""

    def __init__(self, *, pim_window_bytes=PIM_KV_SIZE, pim_window_base=None, detail=None, **kwargs):
        super().__init__(**kwargs)
        self._pim_window_bytes = pim_window_bytes
        self._pim_window_base = pim_window_base
        self._detail = detail or {}

    def incorporate_cache(self, board):
        super().incorporate_cache(board)
        for cache in [*self.l1icaches, *self.l1dcaches, self.l2cache]:
            cache.prefetcher = NULL
        _attach_doorbell(self, board)


class AcePrivateL2DoorbellCacheHierarchy(PrivateL1PrivateL2CacheHierarchy):
    """NoPrefetch Private L1 + Private L2 per core with coherent membus and AcePimDoorbell.

    Eliminates cross-core L2 dirty-line eviction between ACE Prefill core(s) and a
    dedicated PIM-Decode orchestration core while maintaining identical per-core L1/L2
    geometry (32 KiB 8-way L1I/L1D, configurable 16-way private L2).
    """

    def __init__(self, *, l1i_size="32KiB", l1d_size="32KiB", l2_size="512KiB",
                 l1i_assoc=8, l1d_assoc=8, l2_assoc=16,
                 l1d_mshrs=16, l2_mshrs=20, l2_write_buffers=8,
                 l2_replacement_cls=None, l2_replacement_kwargs=None,
                 pim_window_bytes=PIM_KV_SIZE, pim_window_base=None, detail=None):
        super().__init__(l1d_size=l1d_size, l1i_size=l1i_size, l2_size=l2_size)
        self._l1i_assoc = l1i_assoc
        self._l1d_assoc = l1d_assoc
        self._l2_assoc = l2_assoc
        self._l1d_mshrs = l1d_mshrs
        self._l2_mshrs = l2_mshrs
        self._l2_write_buffers = l2_write_buffers
        self._l2_rep_cls = l2_replacement_cls
        self._l2_rep_kw = l2_replacement_kwargs or {}
        self._pim_window_bytes = pim_window_bytes
        self._pim_window_base = pim_window_base
        self._detail = detail or {}

    def incorporate_cache(self, board):
        board.connect_system_port(self.membus.cpu_side_ports)
        for _, port in board.get_mem_ports():
            self.membus.mem_side_ports = port

        num_cores = board.get_processor().get_num_cores()
        self.l2buses = [L2XBar() for _ in range(num_cores)]
        self.l1icaches = [
            L1ICache(size=self._l1i_size, assoc=self._l1i_assoc)
            for _ in range(num_cores)
        ]
        self.l1dcaches = [
            L1DCache(size=self._l1d_size, assoc=self._l1d_assoc, mshrs=self._l1d_mshrs)
            for _ in range(num_cores)
        ]
        self.l2caches = [
            L2Cache(size=self._l2_size, assoc=self._l2_assoc, mshrs=self._l2_mshrs)
            for _ in range(num_cores)
        ]
        for l2c in self.l2caches:
            l2c.write_buffers = self._l2_write_buffers
            if self._l2_rep_cls is not None:
                l2c.replacement_policy = self._l2_rep_cls(**self._l2_rep_kw)
        for cache in [*self.l1icaches, *self.l1dcaches, *self.l2caches]:
            cache.prefetcher = NULL
        for i, cpu in enumerate(board.get_processor().get_cores()):
            self.l1icaches[i].mem_side = self.l2buses[i].cpu_side_ports
            self.l1dcaches[i].mem_side = self.l2buses[i].cpu_side_ports
            self.l2buses[i].mem_side_ports = self.l2caches[i].cpu_side
            self.membus.cpu_side_ports = self.l2caches[i].mem_side
            cpu.connect_icache(self.l1icaches[i].cpu_side)
            cpu.connect_dcache(self.l1dcaches[i].cpu_side)
            cpu.connect_walker_ports(
                self.l2buses[i].cpu_side_ports,
                self.l2buses[i].cpu_side_ports,
            )
            if board.get_processor().get_isa() == ISA.X86:
                cpu.connect_interrupt(self.membus.mem_side_ports, self.membus.cpu_side_ports)
            else:
                cpu.connect_interrupt()

        if board.has_coherent_io():
            self._setup_io_cache(board)
        _attach_doorbell(self, board)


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
        if args.addressed_pim:
            # Scale capacity only, retaining four devices per rank, two ranks
            # per channel and the same modeled DDR5-4400 timings.
            devices = n_ch * int(dram.ranks_per_channel) * int(dram.devices_per_rank)
            dram.device_size = f"{mem.get_size() // devices}B"
        if hasattr(dram, "enable_ddr_dimm_pim"):
            dram.enable_ddr_dimm_pim = args.enable_pim
            dram.pim_granularity = args.pim_granularity
            dram.pim_internal_bw_mult = args.pim_bw_mult
            dram.pim_gflops_per_rank = args.pim_gflops_per_rank
            dram.pim_cmd_launch_lat = args.pim_launch_lat
            dram.pim_sync_reduce_lat = args.pim_sync_lat
            dram.pim_dual_row_buffer = (args.placement == "dual_row_buffer") or args.pim_dual_row_buffer
            if args.pim_quantum_divisor != 2:
                if not hasattr(dram, "pim_quantum_divisor"):
                    raise RuntimeError("--pim-quantum-divisor requires gem5 patch 0016")
                dram.pim_quantum_divisor = args.pim_quantum_divisor
            if args.pim_host_turn_ns > 0:
                if not hasattr(dram, "pim_host_turn_window"):
                    raise RuntimeError("--pim-host-turn-ns requires gem5 patch 0018")
                dram.pim_host_turn_window = f"{args.pim_host_turn_ns:g}ns"
            if args.pim_rank_stagger:
                if not hasattr(dram, "pim_rank_stagger"):
                    raise RuntimeError("--pim-rank-stagger requires gem5 patch 0018")
                dram.pim_rank_stagger = True
    return mem


def enable_o3_ace(core, args):
    decoder = core.decoder[0]
    isa = core.isa[0]
    decoder.enable_ace_o3 = True
    isa.enable_ace_o3 = True
    core.numPhysMatRegs = args.physical_tile_registers
    if getattr(args, "uop_cache_entries", 0) > 0:
        if not hasattr(core, "uopCacheEntries"):
            raise RuntimeError("--uop-cache-entries requires gem5 P94 microarch patch 0019")
        core.uopCacheEntries = args.uop_cache_entries
        core.uopCacheAssoc = args.uop_cache_assoc
    if getattr(args, "o3_wide_lsu", False):
        core.LQEntries = 64
        core.SQEntries = 64
        core.instQueues[0].numEntries = 96
        core.numROBEntries = 256
        core.fetchWidth = 12
        core.decodeWidth = 12
        core.renameWidth = 12
        core.dispatchWidth = 12
        core.issueWidth = 12
        core.wbWidth = 12
        core.commitWidth = 12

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

    l1h = s(r"^board\.cache_hierarchy\.l1dcaches\d*\.overallHits::total\s+([0-9eE.+-]+)")
    l1m = s(r"^board\.cache_hierarchy\.l1dcaches\d*\.overallMisses::total\s+([0-9eE.+-]+)")
    l2h = s(r"^board\.cache_hierarchy\.l2caches?\d*\.overallHits::total\s+([0-9eE.+-]+)")
    l2m = s(r"^board\.cache_hierarchy\.l2caches?\d*\.overallMisses::total\s+([0-9eE.+-]+)")
    core_cycles = [float(x) for x in re.findall(
        r"^board\.processor\.cores\d*\.core\.numCycles\s+([0-9eE.+-]+)", blk, re.MULTILINE)]
    committed = s(r"^board\.processor\.cores\d*\.core\.commitStats0\.numInsts\s+([0-9eE.+-]+)")
    max_cycles = max(core_cycles) if core_cycles else 0.0
    return {
        "sim_seconds": g(r"^simSeconds\s+([0-9eE.+-]+)"),
        "num_cycles": max_cycles,
        "per_core_cycles": core_cycles,
        "ipc": (committed / max_cycles) if max_cycles > 0 else 0.0,
        "committed_insts": committed,
        "l1d_hit_rate": (100.0 * l1h / (l1h + l1m)) if (l1h + l1m) > 0 else 0.0,
        "l2_hit_rate": (100.0 * l2h / (l2h + l2m)) if (l2h + l2m) > 0 else 0.0,
        "l2_misses": l2m,
        "l2_writebacks": s(r"^board\.cache_hierarchy\.l2caches?\d*\.writebacks::total\s+([0-9eE.+-]+)"),
        "uop_cache_hits": s(r"^board\.processor\.cores\d*\.core\.fetch\.uopCacheHits\s+([0-9eE.+-]+)"),
        "uop_cache_misses": s(r"^board\.processor\.cores\d*\.core\.fetch\.uopCacheMisses\s+([0-9eE.+-]+)"),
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
        "pim_host_turns": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimHostTurns\s+([0-9eE.+-]+)"),
        "pim_rank_stagger_defers": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimRankStaggerDefers\s+([0-9eE.+-]+)"),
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
    parser.add_argument("--addressed-pim", action="store_true",
                        help="Uncached operand window for numerical GEMV (patch 0011)")
    parser.add_argument("--cpu-only", action="store_true", help="Guest allocates its own cacheable arena")
    parser.add_argument("--pim-window-base", type=int,
                        help="Reserve a physical PIM window outside the SE allocator (patch 0015)")
    parser.add_argument("--pim-window-bytes", type=int, default=PIM_KV_SIZE,
                        help="Page-aligned addressed operand capacity in bytes (default 64 MiB)")
    parser.add_argument("--wide-pim", action="store_true",
                        help="Map addressed operands at guest VA 0x1000000000 (64 GiB)")
    parser.add_argument("--wide-mmio", action="store_true",
                        help="Map the doorbell at guest VA 0x2000000000 (128 GiB), requires --wide-pim")
    parser.add_argument("--pim-detail", action="store_true",
                        help="Enable uncalibrated physical bank, reduction and KV fence timing")
    parser.add_argument("--pim-reduction-lanes", type=int, default=16,
                        help="FP32 adds in one detailed reduction stage")
    parser.add_argument("--pim-reduction-stage", default="1ns")
    parser.add_argument("--pim-kv-fence", default="20ns",
                        help="Additional latency per addressed KV publication acknowledgement")
    parser.add_argument("--pim-quantum-divisor", type=int, default=2,
                        help="Sub-quanta per tREFI window (2=legacy, 6-8=packed sub-quanta, patch 0016)")
    parser.add_argument("--pim-host-turn-ns", type=float, default=0.0,
                        help="Row-amortized host turn window (ns) between PIM quanta when host waits (0=legacy, patch 0018)")
    parser.add_argument("--pim-rank-stagger", action="store_true",
                        help="Alternate dual-rank PIM execution when host packets wait on a channel (patch 0018)")
    parser.add_argument("--pim-dual-row-buffer", action="store_true",
                        help="Enable NeuPIMs-style shadow row buffer on DDR5 PIM ranks (zero PREA row conflicts)")
    parser.add_argument("--pim-cacheable-io", action="store_true",
                        help="Enable cacheable x/y/KV I/O with explicit CLWB/CLINV latency (patch 0016)")
    parser.add_argument("--pim-clwb-lat", default="4ns",
                        help="Per-64B-line coherence latency in cacheable-IO mode (patch 0016)")
    parser.add_argument("--num-cores", type=int, default=1,
                        help="Number of X86 O3 ACE cores (default 1)")
    parser.add_argument("--private-l2", action="store_true",
                        help="Give each core a private L2 cache (eliminates cross-core L2 pollution)")
    parser.add_argument("--mem-size", default="2GiB")
    parser.add_argument("--clk-freq", default="2GHz")
    parser.add_argument("--l2-size", default="512KiB")
    parser.add_argument("--ace-top-latency", type=int, default=8)
    parser.add_argument("--ace-top-issue-interval", type=int, default=2)
    parser.add_argument("--num-ace-units", type=int, default=1)
    parser.add_argument("--ace-move-latency", type=int, default=1)
    parser.add_argument("--num-ace-move-units", type=int, default=1)
    parser.add_argument("--physical-tile-registers", type=int, default=64)
    parser.add_argument("--uop-cache-entries", type=int, default=0,
                        help="O3 frontend Decoded Uop-Cache (DSB) capacity in decoded instructions (0=off)")
    parser.add_argument("--uop-cache-assoc", type=int, default=8,
                        help="O3 frontend Decoded Uop-Cache associativity")
    parser.add_argument("--o3-wide-lsu", action="store_true",
                        help="Enable wide EVEX streaming O3 frontend/LSU/MSHR window (12-wide, 64 LQ/SQ, 32 MSHRs)")
    parser.add_argument("--l2-hint-brrip", action="store_true",
                        help="Enable compiler-hinted streaming-weight non-polluting BRRIP replacement on private L2")
    parser.add_argument("--l2-weight-reuse", action="store_true",
                        help="Promote multi-touch weight sub-panels to RRPV=0 on hit (for M>=128 stationary reuse)")
    parser.add_argument("--pim-granularity", choices=("rank", "bank_group", "all_bank"), default="rank")
    parser.add_argument("--pim-bw-mult", type=float, default=4.0)
    parser.add_argument("--pim-gflops-per-rank", type=float, default=128.0)
    parser.add_argument("--pim-launch-lat", default="150ns")
    parser.add_argument("--pim-sync-lat", default="120ns")
    parser.add_argument("--max-ticks", type=int, default=500_000_000_000)
    parser.add_argument("--guest-cwd", type=Path,
                        help="Use guest basename as argv[0] and resolve relative inputs here")
    parser.add_argument("guest", type=Path)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    validate_window(parser, args)
    detail = detail_options(parser, args)
    if args.pim_cacheable_io:
        detail = dict(detail, pim_cacheable_io=True, pim_clwb_lat_per_line=args.pim_clwb_lat)

    cache_cls = AcePrivateL2DoorbellCacheHierarchy if args.private_l2 else AceDoorbellCacheHierarchy
    cache_extra = {}
    if args.private_l2:
        if args.o3_wide_lsu:
            cache_extra.update(l1d_mshrs=32, l2_mshrs=32, l2_write_buffers=24)
        if args.l2_hint_brrip:
            from m5.objects import BRRIPRP
            stream_pa = args.pim_window_base if args.pim_window_base is not None else 0
            stream_sz = f"{args.pim_window_bytes}B" if stream_pa > 0 else "0B"
            cache_extra.update(
                l2_replacement_cls=BRRIPRP,
                l2_replacement_kwargs=dict(
                    num_bits=2,
                    btp=0,
                    hit_priority=bool(args.l2_weight_reuse),
                    streaming_paddr_base=stream_pa,
                    streaming_paddr_size=stream_sz,
                ),
            )
    cache = cache_cls(
        l1i_size="32KiB", l1d_size="32KiB", l2_size=args.l2_size,
        l1i_assoc=8, l1d_assoc=8, l2_assoc=16,
        pim_window_bytes=args.pim_window_bytes,
        pim_window_base=args.pim_window_base,
        detail=detail,
        **cache_extra,
    )
    processor_opts = {"cpu_type": CPUTypes.O3, "num_cores": args.num_cores, "isa": ISA.X86}
    if "clk_freq" in inspect.signature(SimpleProcessor).parameters:
        processor_opts["clk_freq"] = args.clk_freq
    processor = SimpleProcessor(**processor_opts)
    for c in processor.get_cores():
        enable_o3_ace(c.get_simobject(), args)
    core = processor.get_cores()[0].get_simobject()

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
    if args.pim_window_base is not None:
        # Exclude this range before SE constructs the physical page pools.
        board.workload.reserved_start = args.pim_window_base
        board.workload.reserved_size = args.pim_window_bytes
    if args.guest_cwd is not None:
        # x86 SE places the argv strings on the simulated stack. Host
        # directory lengths must not change its alignment across baselines.
        proc = core.workload[0]
        proc.cwd = str(args.guest_cwd.resolve(strict=True))
        proc.cmd = [args.guest.name, *args.guest_args]
    # SE normally places its 64 KiB memory-mapped m5ops range immediately
    # after DRAM on larger systems. Keep the doorbell BAR at that address.
    if args.addressed_pim and int(board.m5ops_base) == memory.get_size():
        board.m5ops_base = memory.get_size() + 0x10000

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
    if args.pim_window_base is not None:
        pim_kv_pa = args.pim_window_base
    elif args.placement == "isolated_ch":
        pre_ch = args.prefill_channels if args.prefill_channels > 0 else (len(memory.get_memory_controllers()) // 2)
        pim_kv_pa = (mem_bytes // len(memory.get_memory_controllers())) * pre_ch
    else:
        pim_kv_pa = mem_bytes // 2
    doorbell_va = WIDE_DOORBELL_VA if args.wide_mmio else DOORBELL_VA
    proc.map(doorbell_va, doorbell_pa, DOORBELL_SIZE, cacheable=False)
    pim_va = WIDE_PIM_VA if args.wide_pim else PIM_KV_VA
    if not args.cpu_only:
        proc.map(pim_va, pim_kv_pa, args.pim_window_bytes,
                 cacheable=(not args.addressed_pim) or args.pim_cacheable_io)
    alias = None
    if args.pim_window_base is not None:
        # Only immutable projection tensors are read through this alias.
        # Initialization, KV and the command vectors use the uncached VA.
        alias = 0x3000000000
        proc.map(alias, pim_kv_pa, args.pim_window_bytes, cacheable=True)

    sim.run(max_ticks=args.max_ticks)
    cause, code = sim.get_last_exit_event_cause(), sim.get_last_exit_event_code()
    if code != 0 or cause != "exiting with last active thread context":
        raise RuntimeError(f"Guest failed ({cause}, {code})")
    if ([name for name, _ in events] != ["work_begin", "work_end"]
            or events[0][1] >= events[1][1]):
        raise RuntimeError(f"Expected exactly one ordered WORKBEGIN/WORKEND pair, got {events}")
    roi_begin_tick, roi_end_tick = events[0][1], events[1][1]
    roi_us = (roi_end_tick - roi_begin_tick) / 1e6
    n_ch = len(memory.get_memory_controllers())
    roi_metrics = parse_stats_block(outdir / "stats.txt", n_ch=n_ch, block_idx=1)

    # Parse structured JSON line emitted by guest into guest.bin
    guest_metrics = {}
    guest_out = outdir / "guest.bin"
    if guest_out.exists():
        for ln in guest_out.read_text(encoding="utf-8", errors="replace").splitlines():
            for prefix in ("EXP2_JSON ", "EXP3_JSON ", "CROSS_JSON ", "ACE_RUN_JSON "):
                if ln.startswith(prefix):
                    guest_metrics = json.loads(ln[len(prefix):])

    summary = {
        "addressed_pim": args.addressed_pim,
        "pim_detail": args.pim_detail,
        "detail_parameters": {k: v for k, v in detail.items()
                              if k not in ("pim_cacheable_io", "pim_clwb_lat_per_line")}
                             if args.pim_detail else {},
        "detail_counters": read_detail_stats(outdir / "stats.txt") if args.pim_detail else {},
        "ring_counters": read_ring_stats(outdir / "stats.txt"),
        "pim_quantum_divisor": args.pim_quantum_divisor,
        "pim_cacheable_io": args.pim_cacheable_io,
        "num_cores": args.num_cores,
        "private_l2": bool(args.private_l2),
        "mem_bytes": mem_bytes,
        "pim_window_bytes": args.pim_window_bytes,
        "wide_pim": args.wide_pim,
        "pim_window_va": pim_va,
        "pim_window_pa": None if args.cpu_only else pim_kv_pa,
        "weight_alias_va": alias,
        "cpu_only": args.cpu_only,
        "wide_mmio": args.wide_mmio,
        "doorbell_va": doorbell_va,
        "doorbell_pa": doorbell_pa,
        "dram": args.dram,
        "placement": args.placement,
        "guest_args": args.guest_args,
        "roi_begin_tick": roi_begin_tick,
        "roi_end_tick": roi_end_tick,
        "roi_us": roi_us,
        "roi_metrics": roi_metrics,
        "guest_metrics": guest_metrics,
    }
    if args.pim_host_turn_ns > 0:
        summary["pim_host_turn_ns"] = args.pim_host_turn_ns
    if args.pim_rank_stagger:
        summary["pim_rank_stagger"] = True
    if args.pim_dual_row_buffer:
        summary["pim_dual_row_buffer"] = True
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"EXP2_DONE dram={args.dram} place={args.placement} roi_us={roi_us:.1f} "
        f"row_conf={roi_metrics.get('pim_row_conflicts_caused', 0):.0f} "
        f"host_blk={roi_metrics.get('host_pkts_blocked_by_pim', 0):.0f} "
        f"ch_rd={[round(x/1024) for x in roi_metrics.get('dram_read_bytes_per_ch', [])]}"
    )


if __name__ == "__m5_main__":
    main()
