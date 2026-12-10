"""Exp 5 Cycle-Accurate 3-Engine x86 CPU (AVX10.2) + NPU (Integrated / PCIe-CXL DmaDevice)
+ DDR5 / DDR4 / LPDDR5X-8ch PIM Co-Simulator.

Extends our Exp 2-4 single-simulation physical channel isolation (`PartitionedChanneledMemory`)
and native `AcePimDoorbell` with Patch 0009's `AceNpuAccelerator` (real `DmaDevice` injecting
non-coherent ReadReq/WriteReq DMA bursts directly onto `membus` -> `MemCtrl` -> `DRAMInterface`)
and narrow 16-bit `LPDDR5_6400_1x16_BG_BL32` 8-channel (128-bit AI PC / SoC) memory modeling.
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
from gem5.components.memory.dram_interfaces.lpddr5 import LPDDR5_6400_1x16_BG_BL32
from gem5.components.memory.memory import ChanneledMemory
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import BinaryResource
from gem5.simulate.exit_event import ExitEvent
from gem5.simulate.simulator import Simulator
from gem5.utils.override import overrides
from m5.objects import (
    AceNpuAccelerator,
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
NPU_BAR_VA  = 0x80001000
CPU_WS_VA   = 0x40000000
CPU_WS_SIZE = 64 * 1024 * 1024  # 64 MiB strictly inside Pool 0!
PIM_KV_VA   = 0x50000000
PIM_KV_SIZE = 32 * 1024 * 1024  # 32 MiB strictly inside Pool 1!


class DDR5_4400_ServerDIMM(DDR5_4400_4x8):
    ranks_per_channel = 2
    device_rowbuffer_size = "1KiB"
    page_policy = "open_adaptive"


class LPDDR5_6400_SoCChannel(LPDDR5_6400_1x16_BG_BL32):
    """Single 16-bit LPDDR5X-6400 channel (8 channels = 128-bit 102.4 GB/s AI PC / SoC bus)."""
    ranks_per_channel = 1
    page_policy = "open_adaptive"


class PartitionedChanneledMemory(AbstractMemorySystem):
    def __init__(self, dram_interface_class, num_channels: int, interleave_size: int,
                 size: str, prefill_channels: int = 0, dev_size: str = "4GiB"):
        super().__init__()
        assert num_channels >= 2
        self._dram_cls = dram_interface_class
        self._num_channels = num_channels
        self._prefill_ch = prefill_channels if (0 < prefill_channels < num_channels) else (num_channels // 2)
        self._pim_ch = num_channels - self._prefill_ch
        self._interleave_size = interleave_size
        self._size = toMemorySize(size)
        self.mem_ctrl = [MemCtrl(dram=dram_interface_class()) for _ in range(num_channels)]
        for ctrl in self.mem_ctrl:
            ctrl.dram.device_size = dev_size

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

        # Pool 0: NPU/Prefill channels 0 .. prefill_ch-1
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

        # Pool 1: PIM/Decode channels prefill_ch .. N-1 (supports arbitrary asymmetric counts: 3, 6, 7!)
        # Keep power-of-2 sub-interleaving (e.g. 6ch = 4ch + 2ch) so ALL memory ranges share
        # identical interleaving priority and gem5 SE always places ELF/stack in Pool 0 [0, prefill_size)!
        base1 = base0 + prefill_size
        rem_ch = self._pim_ch
        ch_idx = self._prefill_ch
        cur_base = base1
        while rem_ch > 0:
            # Largest power-of-2 chunk <= rem_ch
            grp = 1 << (rem_ch.bit_length() - 1)
            grp_size = per_ch_size * grp
            if grp > 1:
                bits_g = int(math.log2(grp))
                for i in range(grp):
                    self.mem_ctrl[ch_idx + i].dram.range = AddrRange(
                        start=cur_base, size=grp_size,
                        intlvHighBit=intlv_low_bit + bits_g - 1, intlvBits=bits_g, intlvMatch=i,
                    )
            else:
                self.mem_ctrl[ch_idx].dram.range = AddrRange(start=cur_base, size=grp_size)
            cur_base += grp_size
            ch_idx += grp
            rem_ch -= grp


class ThreeEngineCacheHierarchy(PrivateL1SharedL2CacheHierarchy):
    """Attaches both `AcePimDoorbell` (PIO) and `AceNpuAccelerator` (PIO + real DMA Master) to membus."""

    def __init__(self, args, **kwargs):
        super().__init__(**kwargs)
        self._args = args

    @overrides(PrivateL1SharedL2CacheHierarchy)
    def incorporate_cache(self, board) -> None:
        super().incorporate_cache(board)
        for cache in [*self.l1icaches, *self.l1dcaches, self.l2cache]:
            cache.prefetcher = NULL
        mem = board.get_memory()
        ctrls = mem.get_memory_controllers()
        drams = [c.dram for c in ctrls]
        mem_bytes = int(mem.get_size())
        n_ch = len(ctrls)

        if self._args.placement == "isolated_ch":
            pre_ch = self._args.prefill_channels if self._args.prefill_channels > 0 else (n_ch // 2)
            pool1_pa = (mem_bytes // n_ch) * pre_ch
        else:
            pool1_pa = mem_bytes // 2
        pool0_pa = 0x08000000  # 128 MiB: safely inside Pool 0 even for 1ch/8ch on 2 GiB!

        self.pim_doorbell = AcePimDoorbell(
            pio_addr=mem_bytes,
            pio_size=4096,
            pio_latency="20ns",
            drams=drams,
        )
        self.pim_doorbell.pio = self.membus.mem_side_ports

        is_pcie = self._args.npu_mode in ("pcie_gen5", "cxl3")
        pcie_bw = 64.0 if self._args.npu_mode == "cxl3" else self._args.pcie_bw_gbps
        pcie_lat = 900 if self._args.npu_mode == "cxl3" else self._args.pcie_lat_ns
        self.npu_accel = AceNpuAccelerator(
            pio_addr=mem_bytes + 4096,
            pio_size=4096,
            pio_latency="20ns",
            systolic_tflops=self._args.npu_tflops,
            sram_bytes=self._args.npu_sram_bytes,
            dma_burst_bytes=256,
            dma_sample_div=self._args.dma_sample_div,
            dma_max_inflight=16,
            is_discrete_pcie=is_pcie,
            priv_hbm_gbps=400.0,
            pcie_bw_gbps=pcie_bw,
            pcie_lat_ns=pcie_lat,
            cmd_launch_ns=500,
            pool0_pa=pool0_pa,
            pool1_pa=pool1_pa,
            pool_span_bytes=32 * 1024 * 1024,
        )
        self.npu_accel.pio = self.membus.mem_side_ports
        self.npu_accel.dma = self.membus.cpu_side_ports


def build_memory(args):
    if args.dram == "lpddr5_8ch":
        dram_cls, n_ch, dev_sz = LPDDR5_6400_SoCChannel, 8, "512MiB"
    elif args.dram == "ddr4_4ch":
        dram_cls, n_ch, dev_sz = DDR4_2400_16x4, 4, "4GiB"
    else:
        dram_cls, n_ch, dev_sz = DDR5_4400_ServerDIMM, 4, "4GiB"

    if args.placement == "isolated_ch":
        mem = PartitionedChanneledMemory(
            dram_cls, n_ch, 64, size=args.mem_size,
            prefill_channels=args.prefill_channels, dev_size=dev_sz,
        )
    else:
        mem = ChanneledMemory(dram_cls, n_ch, 64, size=args.mem_size)

    for ctrl in mem.get_memory_controllers():
        d = ctrl.dram
        d.enable_ddr_dimm_pim = True
        d.pim_granularity = args.pim_granularity
        d.pim_internal_bw_mult = args.pim_bw_mult
        d.pim_gflops_per_rank = args.pim_gflops_per_rank
        d.pim_cmd_launch_lat = "150ns"
        d.pim_sync_reduce_lat = "120ns"
        d.pim_dual_row_buffer = (args.placement == "dual_row_buffer")
    return mem


def enable_o3_ace(core):
    core.decoder[0].enable_ace_o3 = True
    core.isa[0].enable_ace_o3 = True
    core.numPhysMatRegs = 64
    queue = core.instQueues[0]
    remaining = []
    for fu in queue.fuPool.FUList:
        retained = [
            OpDesc(opClass=op.opClass, opLat=op.opLat, issueLat=op.issueLat, pipelined=op.pipelined)
            for op in fu.opList
            if str(op.opClass) not in ("MatrixOP", "MatrixMov")
        ]
        if retained:
            remaining.append(FUDesc(count=fu.count, opList=retained))
    remaining.extend((
        FUDesc(count=1, opList=[OpDesc(opClass="MatrixOP", opLat=8, issueLat=2, pipelined=True)]),
        FUDesc(count=1, opList=[OpDesc(opClass="MatrixMov", opLat=1, pipelined=True)]),
    ))
    queue.fuPool = FUPool(FUList=remaining)


def parse_stats_block(stats_path: Path, n_ch: int, block_idx: int = 1) -> dict:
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

    return {
        "sim_seconds": g(r"^simSeconds\s+([0-9eE.+-]+)"),
        "num_cycles": g(r"^board\.processor\.cores\.core\.numCycles\s+([0-9eE.+-]+)"),
        "ipc": g(r"^board\.processor\.cores\.core\.ipc\s+([0-9eE.+-]+)"),
        "committed_insts": g(r"^board\.processor\.cores\.core\.commitStats0\.numInsts\s+([0-9eE.+-]+)"),
        "dram_read_bytes_total": s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesRead::total\s+([0-9eE.+-]+)"),
        "dram_write_bytes_total": s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesWritten::total\s+([0-9eE.+-]+)"),
        "dram_read_bytes_per_ch": per_ch(r"bytesRead::total"),
        "dram_write_bytes_per_ch": per_ch(r"bytesWritten::total"),
        "pim_ops_submitted": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimOpsSubmitted\s+([0-9eE.+-]+)"),
        "pim_busy_ticks": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimBusyTicks\s+([0-9eE.+-]+)"),
        "pim_row_conflicts_caused": s(r"^board\.memory\.mem_ctrl\d*\.dram\.pimRowConflictsCaused\s+([0-9eE.+-]+)"),
        "host_pkts_blocked_by_pim": s(r"^board\.memory\.mem_ctrl\d*\.dram\.hostPktsBlockedByPim\s+([0-9eE.+-]+)"),
        "npu_jobs_submitted": g(r"^board\.cache_hierarchy\.npu_accel\.npuJobsSubmitted\s+([0-9eE.+-]+)"),
        "npu_dma_read_bytes": g(r"^board\.cache_hierarchy\.npu_accel\.npuDmaReadBytes\s+([0-9eE.+-]+)"),
        "npu_dma_write_bytes": g(r"^board\.cache_hierarchy\.npu_accel\.npuDmaWriteBytes\s+([0-9eE.+-]+)"),
        "npu_busy_ticks": g(r"^board\.cache_hierarchy\.npu_accel\.npuBusyTicks\s+([0-9eE.+-]+)"),
        "npu_dma_stall_ticks": g(r"^board\.cache_hierarchy\.npu_accel\.npuDmaStallTicks\s+([0-9eE.+-]+)"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dram", choices=("ddr5_4ch", "ddr4_4ch", "lpddr5_8ch"), default="lpddr5_8ch")
    parser.add_argument("--placement", choices=("shared_ddr", "isolated_ch", "dual_row_buffer"), default="isolated_ch")
    parser.add_argument("--prefill-channels", type=int, default=0)
    parser.add_argument("--npu-mode", choices=("integrated", "pcie_gen5", "cxl3"), default="integrated")
    parser.add_argument("--npu-tflops", type=float, default=8.0)
    parser.add_argument("--npu-sram-bytes", type=int, default=4194304)
    parser.add_argument("--pcie-bw-gbps", type=float, default=32.0)
    parser.add_argument("--pcie-lat-ns", type=int, default=1500)
    parser.add_argument("--dma-sample-div", type=int, default=64)
    parser.add_argument("--pim-granularity", choices=("rank", "bank_group", "all_bank"), default="rank")
    parser.add_argument("--pim-bw-mult", type=float, default=4.0)
    parser.add_argument("--pim-gflops-per-rank", type=float, default=128.0)
    parser.add_argument("--mem-size", default="2GiB")
    parser.add_argument("--clk-freq", default="2GHz")
    parser.add_argument("--max-ticks", type=int, default=500_000_000_000)
    parser.add_argument("guest", type=Path)
    parser.add_argument("guest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cache = ThreeEngineCacheHierarchy(
        args, l1i_size="32KiB", l1d_size="32KiB", l2_size="512KiB",
        l1i_assoc=8, l1d_assoc=8, l2_assoc=16,
    )
    processor_opts = {"cpu_type": CPUTypes.O3, "num_cores": 1, "isa": ISA.X86}
    if "clk_freq" in inspect.signature(SimpleProcessor).parameters:
        processor_opts["clk_freq"] = args.clk_freq
    processor = SimpleProcessor(**processor_opts)
    core = processor.get_cores()[0].get_simobject()
    enable_o3_ace(core)

    memory = build_memory(args)
    board = SimpleBoard(clk_freq=args.clk_freq, processor=processor, memory=memory, cache_hierarchy=cache)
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

    sim = Simulator(board=board, on_exit_event={ExitEvent.WORKBEGIN: work_begin, ExitEvent.WORKEND: work_end})
    sim._instantiate()

    proc = core.workload[0]
    mem_bytes = int(memory.get_size())
    n_ch = len(memory.get_memory_controllers())
    if args.placement == "isolated_ch":
        pre_ch = args.prefill_channels if args.prefill_channels > 0 else (n_ch // 2)
        pim_kv_pa = (mem_bytes // n_ch) * pre_ch
    else:
        pim_kv_pa = mem_bytes // 2

    # Map uncacheable PIM Doorbell BAR, NPU Control BAR, Pool 0 CPU Workspace, and Pool 1 PIM KV window
    proc.map(DOORBELL_VA, mem_bytes, 4096, cacheable=False)
    proc.map(NPU_BAR_VA, mem_bytes + 4096, 4096, cacheable=False)
    proc.map(CPU_WS_VA, 0x02000000, CPU_WS_SIZE, cacheable=True)
    proc.map(PIM_KV_VA, pim_kv_pa, PIM_KV_SIZE, cacheable=True)

    sim.run(max_ticks=args.max_ticks)

    roi_us = 0.0
    for idx in range(len(events) - 1):
        if events[idx][0] == "work_begin" and events[idx + 1][0] == "work_end":
            roi_us = (events[idx + 1][1] - events[idx][1]) / 1e6
            break

    guest_out = (outdir / "guest.bin").read_text(encoding="utf-8", errors="replace") if (outdir / "guest.bin").exists() else ""
    guest_json = {}
    for line in guest_out.splitlines():
        if line.startswith("EXP5_JSON "):
            try:
                guest_json = json.loads(line[len("EXP5_JSON "):])
            except Exception:
                pass

    roi_metrics = parse_stats_block(outdir / "stats.txt", n_ch=n_ch, block_idx=1)
    summary = {
        "dram": args.dram,
        "placement": args.placement,
        "prefill_channels": args.prefill_channels,
        "npu_mode": args.npu_mode,
        "npu_tflops": args.npu_tflops,
        "guest_args": args.guest_args,
        "roi_us": roi_us,
        "roi_metrics": roi_metrics,
        "guest_metrics": guest_json,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"EXP5_GEM5_DONE dram={args.dram} place={args.placement} npu={args.npu_mode} roi_us={roi_us:.2f}")


if __name__ in ("__main__", "__m5_main__"):
    main()
