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

## 2. Validated DDR DIMM-PIM & Shared-Controller Extension (`ace-v1-ddr-pim` branch)

On `ssh 13950hx`, branch `ace-v1-ddr-pim` (forked cleanly from `ace-v1-o3`) adds patch #4:

4. `0004-mem-dram-add-ddr-dimm-pim-rank-bankgroup-model.patch`
   - Extends `DRAMInterface` (`src/mem/DRAMInterface.py`, `src/mem/dram_interface.{hh,cc}`) with a cycle-accurate JEDEC DDR4/DDR5 DIMM-level PIM engine (`rank` / `bank_group` / `all_bank` granularity) sharing host DDR channels, ranks, row buffers, Command/Address (CA) bus (`verifySingleCmd`), and DQ data bus.
   - Models single-row-buffer rank exclusion & open-row precharge eviction (`pimRowConflictsCaused`, `hostPktsBlockedByPim`), non-preemptible PIM quanta with host wake-up (`restartScheduler`), periodic refresh deferral safety, and optional dual-row-buffer upper bound (`pim_dual_row_buffer=True`).
   - Exposes PyBind APIs (`submitPimGemv`, `getPimCompleteTick`, `isPimIdle`) and 10 native `DRAMStats` counters for closed-loop x86 ACE O3 + DDR DIMM-PIM co-simulation.

*(Earlier `AceSGPrefetcher` skeleton from the legacy sparse-prefetch direction is archived under `archive/legacy-moe-sparse-prefetch/`.)*
