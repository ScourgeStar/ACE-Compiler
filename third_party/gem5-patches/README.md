# gem5 ACE v1.15 O3 and DDR DIMM-PIM patches

## 1. Validated CPU ACE Baseline Branch (`ace-v1-o3`)

On `ssh 13950hx`, `~/workspace/gem5` integrates these three patches cleanly on branch `ace-v1-o3` (forked from upstream `stable` commit `9d368896ce119c17e1289dcbb18f33624724b843`, `gem5 v26.0.0.0`):

1. `0001-build-cast-SCons-TryCompile-results-to-bool-for-Kcon.patch`
   - Fixes SCons/Kconfig `int` vs `bool` check on Ubuntu with Python 3.14 / GCC 15.2.
2. `0002-arch-x86-cpu-o3-add-ACE-v1.15-ISA-XSTATE-XFD-and-O3-.patch`
   - Full ACE v1.15 Palette 2 ISA decode, XSTATE/XFD state management, O3 physical tile register renaming (`TMM0..7` -> `numPhysMatRegs=64`, `BSR`, `TileCfg`), pipelined `MatrixOP` (`opLat=8`, `issueLat=2`) & `MatrixMov` (`opLat=1`), AVX10.2/512 vector memory & `vextracti32x4` support, and O3 checkpointing.
3. `0003-configs-add-ACE-v1.15-SE-O3-Atomic-ROI-evaluation-sc.patch`
   - Adds `configs/ace/se_o3.py` supporting `WORKBEGIN` / `WORKEND` ROI statistics reset/dump and configurable `MatrixOP` latency/throughput sweeps.

### Reproducing all eighteen patches from clean gem5

Use a new worktree in a sibling directory. Run the following from the ACE-Compiler root. The first three patches supply the CPU baseline. Patches 0004–0009 complete the original simulator. Patches 0010–0018 are plain diffs applied in order. A checkout that already has patches 0001–0009 at commit `601bdb9efe7e` only needs the last nine.

[Patch 0018](0018-mem-pim-shared-ddr-contention-control.patch) extends a single-buffer host turn when reads wait and optionally staggers ranks on read demand. The default turn extension is zero and staggering is off. The separate dual-row-buffer model bypasses both controls and represents an optimistic hardware sensitivity. The updated overlap counter credits an active Prefill thread even when the Decode worker waits. It measures time inside marked Prefill windows while PIM is active. It cannot establish time saved without a serial control.

Run `python3 -B scripts/check_gem5_sources.py --gem5 ../gem5` to verify a checkout. The script reconstructs all 51 touched files in a temporary directory and compares their contents. The O3 validation also checks the simulator executable against the recorded SHA-256.

[Patch 0015](0015-mem-allow-shared-panel-weights-and-reserve-SE-window.patch) adds opcode 4 for immutable BF16 VNNI2 weights, channel mask 3, a relocatable operand window and reservation of its physical pages from the SE allocator. The legacy default base remains half of physical memory. The [placement study](../../experiments/placement/README.md) uses a separate simulator tree and checks both channel groups, panel indexing and address bounds.

[Patch 0016](0016-mem-pim-subquantum-async-ring-gqa-cacheable.patch) adds refresh-aligned sub-quantum packing (`DRAMInterface.pim_quantum_divisor`), per-rank completion callbacks, a Depth-64 asynchronous command ring (`0xA0..0xD0`), multi-vector batched linear (`m_eff=1..64`) and GQA multi-vector attention (`op=5, 6`), cacheable-IO coherence accounting (`pim_cacheable_io`, `pim_clwb_lat_per_line`), and exact picosecond overlap stats (`pimActiveWindowTicks`, `pimHostWaitTicks`, `pimTrueOverlapTicks`, plus Prefill-window markers `0xD8..0xE8` and pure cross-request `pimPrefillOverlapTicks`). Verify with `python3 -B tests/framework/check_pim_ring.py` and `python3 -B -m unittest tests/framework/test_p0_fixes.py`.

[Patch 0017](0017-mem-ignore-software-prefetch-acks-on-functional-reads.patch) excludes queued software prefetch acknowledgements when servicing functional reads. A miss can acknowledge a prefetch hint before the line is filled. Its response has the HasData flag but can overwrite a correct PIM operand with an uninitialized byte. The patch leaves normal data responses, writes and timing arbitration intact. Rebuild gem5 and run `python3 -B -m unittest tests.framework.test_p0_fixes.P0FixesTest.test_4_ring_depth_64_backpressure_gem5`. Two fixed guest executables that previously differed from SDE in 538 and 1,235 bytes respectively matched all 55,540 bytes after the fix, with identical ROI durations and memory counters for each before/after pair.

```bash
set -e
patches="$PWD/third_party/gem5-patches"
git -C ../gem5 worktree add --detach ../gem5-cross 9d368896ce119c17e1289dcbb18f33624724b843
cd ../gem5-cross
for patch in "$patches"/00*.patch; do
    git apply "$patch"
done

scons defconfig build/X86 build_opts/X86
scons setconfig build/X86 RUBY=n
scons -j10 build/X86/gem5.fast
```

## 2. Validated DDR DIMM-PIM, ACE Epilogue ISA & Async Doorbell Extensions (`ace-v1-ddr-pim` branch)

On `ssh 13950hx`, branch `ace-v1-ddr-pim` (forked from `ace-v1-o3`) includes patches 0004–0009.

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

## 3. Cross-request simulation

10. `0010-mem-dram-enforce-pim-refresh-and-arbitration.patch` subdivides long rank commands, retains nominal refresh deadlines, and gives pending CPU packets service opportunities. [Refresh and capacity tests](../../tests/refresh/README.md) exercise shape-based timing.
11. `0011-mem-pim-addressed-gemv.patch` adds single-outstanding BF16 GEMV, QK and PV, FP32 return values and request/layer KV publications. It uses a 64 MiB uncached operand window at half the guest memory size. The initial implementation divides timing work uniformly.
12. `0012-mem-pim-route-matrix-by-physical-rank.patch` maps the same matrix addresses used by numerical execution to participating channels and ranks. It charges each rank one broadcast of the full input and one FP32 partial for each output it touches. This path assumes four DDR5 channels, two ranks each and RoRaBaCoCh mapping. The older shape-only interface keeps its uniform partitioning.
13. `0013-mem-pim-configurable-address-window.patch` adds the 64-bit `AcePimDoorbell.pim_window_bytes` parameter. The device checks linear matrices, input and output vectors, and both full KV planes against the requested window before issuing addressed work. It retains the per-rank routing from patch 0012 and the existing register layout. Each command processes a single input vector.
14. `0014-mem-pim-bank-reduction-visibility.patch` adds optional address-based bank and burst accounting, a finite-width reduction delay and an uncached KV publication delay. The default timing path remains available without `--pim-detail`.

Run [the numerical fixture](../../tests/cross_request/README.md) with `--gem5 --simulator ../gem5-cross/build/X86/gem5.fast` when using this worktree. The host writes uncached operands and reads results. The device uses functional accesses when a status poll acknowledges the completed command.

### Configuring addressed memory

The [SE runner](../../sim/se_ace_pim.py) maps the doorbell at physical address equal to the DRAM size. The default guest VA is `0x80000000`. The runner moves the SE memory-mapped m5ops range beyond the doorbell when their addresses would coincide. Addressed operand offsets are relative to physical address `DRAM size / 2`.

| Option | Meaning |
| --- | --- |
| `--addressed-pim` | Uncached operand window with numerical BF16 GEMV and FP32 outputs. The default 2 GiB configuration retains the 64 MiB window at VA `0x50000000` and supports the legacy shared DDR case. |
| `--mem-size 16GiB` | For DDR5 four-channel `isolated_ch` with two Prefill and two PIM channels, select a power of two from 2 GiB through 64 GiB. Each channel has two ranks of four devices. Device capacity scales with the budget. Timings stay at DDR5-4400. |
| `--pim-window-bytes 5368709120` | Example 5 GiB window. Supply a positive integer multiple of 4096 bytes up to half the configured DRAM. Host SE allocations use the separate first pool. |
| `--wide-pim` | Use guest VA `0x1000000000` (64 GiB). Required for windows above 768 MiB to keep the default VA range clear of the doorbell. The guest and runner must use the same VA. |
| `--wide-mmio` | Requires `--wide-pim`. Move the doorbell to guest VA `0x2000000000` (128 GiB) so that heap growth past 2 GiB leaves the MMIO page alone. Compile all guest runtime sources with `-DACE_DOORBELL_VA=0x2000000000ULL`. Existing guests built with the default address must omit this flag. |

Each guest must emit exactly one `WORKBEGIN` followed by one `WORKEND`. The runner records `roi_begin_tick`, `roi_end_tick` and the MMIO and operand mappings in `summary.json`. The difference between these ticks should equal `simTicks` in the first statistics block. A later block may include cleanup and output.

Run the [standalone window checks](../../tests/framework/check_pim_window.py) from the ACE-Compiler root with a static x86-64 GCC toolchain and the rebuilt simulator.

```bash
python3 tests/framework/check_pim_window.py --simulator ../gem5-cross/build/X86/gem5.fast
```

The checks cover legacy configurations, a single page, a sparse GEMV ending at the last byte of a 32 GiB window, QK and PV with both KV planes above offset 4 GiB, and a 3584 × 18944 BF16 projection with a 135,790,592-byte matrix. The high-MMIO case grows the guest heap through the old doorbell address and checks that a value stored there survives a GEMV using the relocated BAR. Other cases check ROI markers, rank job counts and failures for invalid geometry, wrapped output offsets, and out-of-bounds matrices or KV. The guest initializes a few entries in fresh zero-filled DRAM. These tests establish addressability and arithmetic for selected operands. Full-model residency and inference require a separate run with the actual host allocations, weights and KV histories.

### Detailed addressed timing (0014)

Pass `--addressed-pim --pim-detail` to the SE runner to enable this **uncalibrated timing model**. It uses the same single-outstanding BF16 GEMV, QK and PV descriptors and FP32 output buffer as 0013. The defaults below are sensitivity parameters. Record them with the placement, capacity, granularity and rank bandwidth/compute settings for each run.

| Runner option | Default | Effect in detailed mode |
| --- | --- | --- |
| `--pim-granularity` | `rank` | Both `rank` and `bank_group` use the busiest group for row setup. `all_bank` uses the busiest bank. All three keep rank-level arbitration. |
| `--pim-reduction-lanes` | `16` | Positive 32-bit number of FP32 additions per stage. |
| `--pim-reduction-stage` | `1ns` | Duration of each stage, at least 1 ps. Replaces the fixed `--pim-sync-lat` cost for detailed commands. |
| `--pim-kv-fence` | `20ns` | Nonnegative extra delay on each addressed KV publication, in addition to the ordinary PIO response. |

**Address and service model.** The supported DDR5-4400 configuration has four channels with two ranks per channel, 32 banks in eight groups per rank, 4 KiB rows and 64-byte bursts. A matrix uses two PIM channels in `isolated_ch` or four in `shared_ddr`. In the RoRaBaCoCh mapping, remove the channel interleave bits and divide the channel-local byte address by 4096 to obtain the page. The bank is `page % 32`, the group is `bank % 8`, and the rank is `(page // 32) % 2`. The device visits the physical addresses of the actual BF16 elements, including the selected panel columns for QK/PV. It assumes a closed start and row-ordered internal service. Repeat accesses to the same row or burst count once within a command.

For each participating rank, let `waves` be the largest distinct row count on one group or bank. Memory service takes `floor(burst_bytes / internal_bytes_per_tick) + waves * (tRP + tRCD_RD)` ticks. Internal bandwidth is the channel burst rate times `max(0.5, --pim-bw-mult)`. The rank overlaps this service with compute at two FLOPs per MAC. It adds launch latency and schedules the full input broadcast and FP32 partial outputs on DQ. The existing refresh-aware scheduler subdivides work into non-preemptible quanta and arbitrates CA/DQ with the host. Row counts feed its bounded CA command estimate. The model has no per-bank command queue, row reuse across commands or detailed ACT/PRE trace.

**Completion and visibility.** Each output receives one partial per contributing channel/rank pair. Pairwise reductions carry odd terms to the next level. At each tree level the device sums all additions across outputs and charges `ceil(additions / lanes) * stage_latency`. The sum of these delays starts at the latest selected rank completion. The status register remains busy until that deadline. After acknowledgement the completion register gives the modeled ready tick, even if the host polls late. Numerical execution still accumulates in the original sequential FP32 order. The timing tree omits interconnect routing, queueing and changes in FP32 rounding order.

An addressed publication at offset `0x88` makes the new rows readable after base PIO latency plus the configured fence. QK and PV reject premature reads. The extra delay is constant per publication. Uncached stores already traverse the memory system, so the model adds no second copy, cache writeback or coherence protocol. The legacy `0x40` fence uses its original behavior.

**ROI counters.** The runner copies the first statistics block under `board.cache_hierarchy.pim_doorbell` to `summary.json` as `detail_counters`. It also records `pim_detail` and `detail_parameters`. The two dictionaries are empty when detail is off. Ticks are 1 ps in this configuration.

| Counter | Meaning within the ROI |
| --- | --- |
| `pimDetailedCommands`, `pimRankJobs` | Addressed commands and sum of participating channel/rank pairs. |
| `pimBankTouches`, `pimBgTouches` | Distinct physical banks and groups per command, summed over commands. |
| `pimRowActivations`, `pimRowWaves` | Distinct physical rows per command and sum of critical row depths over rank jobs. |
| `pimBurstBytes`, `pimBankServiceTicks` | Burst-rounded internal matrix bytes and summed rank memory service before compute overlap. These totals exclude host DQ traffic and cannot be used as elapsed ROI time. |
| `pimPartialOutputs`, `pimReductionAdds`, `pimReductionTicks` | FP32 contributions, tree additions and post-rank delay summed over commands. |
| `pimKvPublications`, `pimKvVisibleBytes`, `pimKvVisibilityTicks` | Initial and incremental publications, newly committed useful bytes (`delta_rows * width * 4` for BF16 K and V), and additional fence delay beyond base PIO. |

Run the [standalone detailed checks](../../tests/framework/check_pim_detail.py) with the rebuilt simulator and static x86-64 GCC.

```bash
python3 tests/framework/check_pim_detail.py --simulator ../gem5-cross/build/X86/gem5.fast
```

The guest runs a 1 MiB BF16 projection followed by QK and PV with two successive publications. The checks cover four and eight participating ranks, both row-depth rules, burst rounding, all 14 counters, completion and publication timing, numerical outputs, the default path and invalid arguments. They test the stated assumptions. Hardware calibration requires independent measurements.
