# gem5 ACE v1.15 O3 Patches & SG-Prefetcher Microarchitecture Extension

## 1. Validated Baseline Branch (`ace-v1-o3`)

On `13950hx_Tailscale`, `~/workspace/gem5` already integrates these three patches cleanly on branch `ace-v1-o3` (forked from upstream `stable` commit `9d368896ce119c17e1289dcbb18f33624724b843`, `gem5 v26.0.0.0`):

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

## 2. Microarchitecture Innovation Target (`Milestone M3`): `AceSGPrefetcher`

See `sg_prefetcher_skeleton/` for the `Queued` prefetcher subclass specification (`src/mem/cache/prefetch/ace_sg_prefetcher.{hh,cc}`) implementing descriptor-driven indirect sub-block prefetching with L1D MSHR watermark throttling (`PF_L2_ONLY` overflow routing).
