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

## 2. Planned DDR DIMM-PIM & Shared-Controller Extension (`0004-*`)

Next simulator work extends the DDR4/DDR5 memory subsystem (`src/mem/mem_ctrl.*`, `src/mem/dram_interface.*`, and multi-channel `configs/ace/`) or couples with calibrated Ramulator2 DDR-PIM timing to model:
- Rank / bank-group DDR DIMM-PIM GEMV commands sharing DDR channels and controllers with host CPU ACE Prefill streams;
- Same-rank/bank exclusion vs cross-rank/channel interleaving, row-buffer conflicts, and non-preemptible PIM windows;
- KV publication writeback (`CLWB`) and visibility handshake latencies.

*(Earlier `AceSGPrefetcher` skeleton from the legacy sparse-prefetch direction is archived under `archive/legacy-moe-sparse-prefetch/`.)*
