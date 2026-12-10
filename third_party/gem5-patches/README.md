# gem5 ACE v1.15 O3 Patches & Planned DDR DIMM-PIM Extension

## 1. Validated CPU ACE Baseline Branch (`ace-v1-o3`)

On `ssh 13950hx`, `~/workspace/gem5` integrates these three patches cleanly on branch `ace-v1-o3` (forked from upstream `stable` commit `9d368896ce119c17e1289dcbb18f33624724b843`, `gem5 v26.0.0.0`):

1. `0001-build-cast-SCons-TryCompile-results-to-bool-for-Kcon.patch`
   - Fixes SCons/Kconfig `int` vs `bool` check on Ubuntu with Python 3.14 / GCC 15.2.
2. `0002-arch-x86-cpu-o3-add-ACE-v1.15-ISA-XSTATE-XFD-and-O3-.patch`
   - Full ACE v1.15 Palette 2 ISA decode, XSTATE/XFD state management, O3 physical tile register renaming (`TMM0..7` -> `numPhysMatRegs=64`, `BSR`, `TileCfg`), pipelined `MatrixOP` (`opLat=8`, `issueLat=2`) & `MatrixMov` (`opLat=1`), AVX10.2/512 vector memory & `vextracti32x4` support, and O3 checkpointing.
3. `0003-configs-add-ACE-v1.15-SE-O3-Atomic-ROI-evaluation-sc.patch`
   - Adds `configs/ace/se_o3.py` supporting `WORKBEGIN` / `WORKEND` ROI statistics reset/dump and configurable `MatrixOP` latency/throughput sweeps.

### Reproducing from Clean `gem5` (`9d368896ce11`)

```bash
cd ~/workspace/gem5
git checkout -B ace-v1-o3 9d368896ce119c17e1289dcbb18f33624724b843
git am /path/to/ACE-Compiler/third_party/gem5-patches/000*.patch

scons defconfig build/X86 build_opts/X86
scons setconfig build/X86 RUBY=n
taskset -c 16-31 scons -j12 build/X86/gem5.fast
```

## 2. Validated DDR DIMM-PIM, ACE Epilogue ISA & Async Doorbell Extensions (`ace-v1-ddr-pim` branch)

On `ssh 13950hx`, branch `ace-v1-ddr-pim` (forked cleanly from `ace-v1-o3`) adds patches #4–#8:

4. `0004-mem-dram-add-ddr-dimm-pim-rank-bankgroup-model.patch`
   - Extends `DRAMInterface` (`src/mem/DRAMInterface.py`, `src/mem/dram_interface.{hh,cc}`) with a cycle-accurate JEDEC DDR4/DDR5 DIMM-level PIM engine (`rank` / `bank_group` / `all_bank` granularity) sharing host DDR channels, ranks, row buffers, Command/Address (CA) bus (`verifySingleCmd`), and DQ data bus.
   - Models single-row-buffer rank exclusion & open-row precharge eviction (`pimRowConflictsCaused`, `hostPktsBlockedByPim`), non-preemptible PIM quanta with host wake-up (`restartScheduler`), periodic refresh deferral safety, and optional dual-row-buffer upper bound (`pim_dual_row_buffer=True`).
   - Exposes PyBind APIs (`submitPimGemv`, `getPimCompleteTick`, `isPimIdle`) and 10 native `DRAMStats` counters for closed-loop x86 ACE O3 + DDR DIMM-PIM co-simulation.
5. `0005-arch-x86-ace-o3-add-tcvtrowps2bf16-and-vpord.patch`
   - Implements EVEX ACE v1.15 `TCVTROWPS2BF16L/H` (in-register FP32→BF16 RNE conversion + even/odd lane formatting) and AVX-512 `VPORD`/`VORPS` vector bit-merge in gem5 x86 O3, enabling zero-repack fused KV-PIM epilogue simulation.
6. `0006-arch-x86-ace-o3-add-tilemovcol-and-evex-fp32-alu.patch`
   - Implements `TILEMOVCOL` (in-register 16×16 hardware transpose packing) and EVEX 512-bit FP32 ALU instructions (`VADDPS`, `VMINMAXPS`/`VMAXPS`) for Pillar 1 fused Linear+Bias+Residual+ReLU epilogues.
7. `0007-mem-pim-add-ace-pim-doorbell-and-fifo-queue.patch`
   - Adds an uncacheable MMIO Doorbell BAR device (`AcePimDoorbell` at `PA=0x80000000`, `20ns` PIO latency) attached to `membus` so guest x86-64 binaries asynchronously dispatch multi-layer DDR DIMM-PIM GEMV descriptors, poll per-channel busy masks, read hardware timestamps, and issue KV publish fences inside a single gem5 O3 simulation.
   - Adds per-rank FIFO job queuing (`DRAMInterface::Rank::pimQueue`) so back-to-back async multi-layer PIM submissions queue cleanly without overwriting in-flight chunk schedules.
8. `0008-arch-x86-ace-o3-avx512-bf16-vector-compute.patch`
   - Implements full EVEX.512 AVX-512F / AVX-512BF16 / AVX10.2 vector compute in gem5 O3 (`VFMADD/VFMSUB/VFNMADD/VFNMSUB{132,213,231}PS` reg/mem/`{1to16}` broadcast, `VDIVPS`/`VSQRTPS`, `VPADDD`/`VPSUBD`/`VPANDD`/`VPXORD`, `VPSLLD`/`VPSRLD`/`VPSRAD` imm8, `VPTERNLOGD`, `VBROADCASTSS`/`VPBROADCASTD`, `VCVTNEPS2BF16`, `VEXTRACTI64X4`/`VEXTRACTF32X8`, plus VEX/EVEX scalar `*SS` & lane extract/shuffle ops) with authentic O3 functional-unit `OpClass` mapping (`SimdFloatMultAccOp`, `SimdFloatDivOp`, `SimdFloatCvtOp`, etc.) for Phase 2 vectorized `SwiGLU`, `Prefill GQA Causal Attention`, `RMSNorm`, `RoPE`, and `VNNI-2 K-pack` evaluation.
9. `0009-mem-npu-add-ace-npu-accelerator-dma-device.patch`
   - Adds `AceNpuAccelerator` (`src/mem/AceNpuAccelerator.py`, `src/mem/ace_npu_accelerator.{hh,cc}`), a cycle-accurate MMIO + real `DmaDevice` NPU systolic accelerator attached to `membus` (`PA=0x80001000` PIO + `dma` RequestPort) for 3-engine **CPU (AVX10.2) + NPU (Integrated / Discrete PCIe Gen5 / CXL 3.0) + DDR5 / LPDDR5X-8ch PIM** co-simulation.
   - Injects real non-coherent `ReadReq`/`WriteReq` DMA bursts into `MemCtrl`/`DRAMInterface` (100% exact KV writeback bursts + bandwidth-scaled weight streaming) and exports native `npuJobsSubmitted`, `npuDmaReadBytes`, `npuDmaWriteBytes`, `npuBusyTicks`, and `npuDmaStallTicks` counters.

*(Earlier `AceSGPrefetcher` skeleton from the legacy sparse-prefetch direction is archived under `archive/legacy-moe-sparse-prefetch/`.)*
