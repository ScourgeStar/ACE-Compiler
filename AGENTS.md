# AGENTS.md — Operational Guide for Coding & Research Agents

Read this file in full before modifying any `ACE-Compiler` pass, runtime ABI, benchmark, or `gem5` simulator component.

---

## 1. Mission & Scope

- **Core Research Thesis**: Design an MLIR/LLVM compiler and heterogeneous execution pipeline for **x86 ACE (CPU matrix engine) Prefill GEMM + DDR DIMM-level PIM Decode GEMV** on a shared DDR memory system.
- **Primary PIM Platform**: **DDR DIMM-based PIM** (DDR4/DDR5 DIMMs with rank / bank-group PIM units sharing host DDR channels and controllers), matching our x86 DDR experimental environment. (LPDDR chip-level PIM is treated only as an optional sensitivity discussion.)
- **Paper direction**. Cross-request chunked ACE Prefill and DIMM-PIM Decode are the main pipeline. A ready request may Decode while a different request prefills. Keep the serial and immediate concurrent controls. Sub-batch interleaving is an alternative control. Single-prompt KV handoff measures a different effect and never licenses early sampling.
- **AMX-Inspired Compiler Path**: Follow proven Intel AMX compiler/LLM design patterns (MLIR/LLVM progressive lowering, `tilecfg` hoisting, `4×2` / `2×4` register blocking across `T0..T7`, fused epilogue layout conversion à la HiNa-MoE/PIMnast, and shape/contention-aware dispatch à la KTransformers/InfAMAX/Cinm/ComPASS).
- **Precision**: Start with **BF16 inputs + FP32 accumulation** on the CPU ACE path (`TOP2BF16PS`), with **INT8 (`TOP4BSSD`)** as generality check. Document DDR DIMM-PIM arithmetic precision and command granularity explicitly in every configuration.
- **Archived Legacy Work**: Earlier MoE route-prefetching, `ACE-BSR` sparse sub-block, `ACE-SMS`, and `AceSGPrefetcher` artifacts are archived under `archive/legacy-moe-sparse-prefetch/`. Do **not** build new main-path features on those legacy files.
- **Target publication window**. Aim for ACM TACO or IEEE TC (CCF A). The internal freeze is May 31, 2027 and the internal submission target is June 30, 2027. An external fixed journal deadline is still unconfirmed. The [2027 CASES track](https://esweek.org/cases_cfp/) leads to TECS (CCF B).

See [the research plan](docs/RESEARCH_PLAN.md) for causal boundaries. Start framework and optimization work from [P8](experiments/placement/P8_HANDOFF.md). Codex maintains the baseline, experimental design, verification and analysis. Antigravity works in a separate checkout and captures new candidates in new directories.

---

## 2. Verified Remote Server & Toolchain Map (`ssh 13950hx`)

Compilation, functional emulation and O3 simulations run on SSH host **`13950hx`** (8 P + 16 E cores, 32 logical CPUs, 30 GiB RAM). Source `scripts/framework_env.sh`. The P8 launcher detects physical cores and available memory, with a maximum of one gem5 process per physical core in a campaign. Check other campaigns before choosing concurrency. The host topology is independent of the nine simulated O3 cores.

| Component | Verified Path on `13950hx` | Notes / Required Flags |
| :--- | :--- | :--- |
| **ACE-Compiler Repo** | `/home/scourgestar/workspace/ACE-Compiler` | Git repo synced with `ScourgeStar/ACE-Compiler` |
| **Active gem5 tree** | `~/workspace/gem5` | Local changes on `ace-v1-lscd` at P7.1 verification. Check against base `9d368896ce11` and patches 0001–0018 with `scripts/check_gem5_sources.py`. Preserve the working tree. |
| **Current O3 runner** | `~/workspace/gem5/build/X86/gem5.fast` | Use `sim/se_ace_pim.py` for addressed DDR5-PIM. Record binary identity. The previous E-core restriction applies only when reproducing historical host placement. |
| **Prebuilt `gem5` O3** | `/home/scourgestar/workspace/gem5_ace_bf16_o3/build/X86/gem5.fast` | Reference `build21` binary (do **not** delete or modify) |
| **SE O3 ROI Runner** | `/home/scourgestar/workspace/gem5/configs/ace/se_o3.py` | Supports `--scope roi\|whole --cpu o3\|atomic` |
| **LLVM 24 + MLIR Src** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/src` | Patched with LLVM PR #208408 (`acev1` X86 backend) + full `mlir/` |
| **`llc` (ACEv1)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/build/bin/llc` | Flags: `-O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 -verify-machineinstrs` |
| **`cmake` (4.4.5)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/tools/cmake/data/bin/cmake` | Use instead of system cmake |
| **`ninja` (1.13.2)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/tools/ninja-1.13.2.data/scripts/ninja` | Parallel builder |
| **Intel SDE** | `/home/scourgestar/workspace/ace_six_baselines_20261124/tools/sde/sde64` | Invoke as: `sde64 -future-ag -- ./binary` |
| **LIBXSMM 2.0.0** | `/home/scourgestar/workspace/ace_six_baselines_20261124/tools/libxsmm` | CPU matrix baseline #1 |
| **oneDNN 3.14** | `/home/scourgestar/workspace/ace-onednn-v314.BlcNeP` | CPU matrix baseline #2 (`ONEDNN_MAX_CPU_ISA=AVX10_2_ACE`) |

---

## 3. Critical Hardware & Host Constraints

1. **ACE Palette 2 Has NO `TILELOADD` or `TILESTORED`**:
   - Under ACE v1.15 (`MAX_PALETTE=2`), AMX memory-tile instructions (`TILELOADD`, `TILELOADDT1`, `TILESTORED`) raise `#UD`.
   - All tile inputs MUST arrive in 512-bit `ZMM` registers (`vmovdqa64` / `vmovdqu16`) and feed outer-product instructions (`TOP2BF16PS`, `TOP4BSSD`).
   - All tile outputs MUST be extracted row-by-row into `ZMM` via `TILEMOVROW` or `TCVTROWPS2BF16H` / `TCVTROWPS2BF16L` before vector epilogue ops and `ZMM` stores.
2. **Exact LLVM 24 ACEv1 Intrinsic Signatures**:
   - Zero tile: `call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)` (LLVM synthesizes `LDTILECFG` for Palette 2 and `TILERELEASE`).
   - BF16 outer product: `call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %acc, <32 x bfloat> %lhs, <32 x bfloat> %rhs)`.
   - INT8 outer product: `call x86_amx @llvm.x86.acev1.top4bssd.internal(i16 16, i16 64, x86_amx %acc, <64 x i8> %lhs, <64 x i8> %rhs)`.
   - Row extract (FP32/INT32): `call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %tile, i32 %row)` (bitcast `<16 x i32>` to `<16 x float>`).
   - Row convert to BF16: `@llvm.x86.acev1.tcvtrowps2bf16h.internal` and `@llvm.x86.acev1.tcvtrowps2bf16l.internal`.
3. **GCC 15.2.0 `-O3` ICE Workaround**:
   - Host `gcc 15.2.0` hits an ICE on certain C++ files at `-O3`. Keep `-O2 -DNDEBUG` in `scripts/build_mlir_acev1.sh`.
4. **Mandatory Verification Gates**:
   - **Gate 1 (Functional)**: Every generated ACE kernel MUST pass `sde64 -future-ag` against an FP32/pair-rounded reference (`max_abs_err < 1e-4` for single GEMM against BF16-pair reference, `< 1e-2` for end-to-end BF16 layers).
   - **Gate 2 (Cycle-Accurate Timing)**: Measure CPU/DDR behavior inside `m5_work_begin()` / `m5_work_end()` ROI markers using `sim/se_ace_pim.py` for joint experiments or `~/workspace/gem5/configs/ace/se_o3.py --scope roi --cpu o3` for CPU probes. Exclude weight allocation, initialization, and `printf` syscalls from the timed ROI.
   - **Gate 3 (DDR DIMM-PIM Consistency)**: Record exact DDR channel/rank/bank-group geometry, PIM command granularity, non-preemptible duration, KV cache visibility/flush cost, and bus-contention accounting in every heterogeneous experiment.

---

## 4. Research milestones

1. **Dense ACE Prefill Baseline & DDR Calibration**: Verify multi-tile (`4×2` / `2×4`) dense ACE Prefill BF16 GEMM kernels on SDE and gem5 O3 over DDR4/DDR5; calibrate CPU compute throughput, cache reuse, and DDR bandwidth against LIBXSMM / oneDNN.
2. **DDR DIMM-PIM Timing & Shared-Controller Contention Model**: Implement/integrate a DDR DIMM-level PIM timing model (rank / bank-group GEMV execution + shared DDR command/data bus contention + KV visibility/flush cost) calibrated with gem5 DDR traces / Ramulator2.
3. **Compiler Passes (MLIR `ace` Dialect & Lowering)**: Build `build-mlir-acev1`, implement `ACEPrefillTileBlocking`, `ACEKVLayoutEpilogueFusion`, `ACEDDRPIMPartition`, `ACEAccessProfileEmission`, and `LowerACEToLLVM`.
4. **Cross-request co-scheduling**. Verify asymmetric windows at actual layer depths, compare against serial and immediate dispatch, then evaluate the independent contribution of compiler features. Preserve the frozen P8 stage C evaluation set.
5. **Full-Model & Serving-Scale Evaluation**: Validate on Qwen2.5-7B dense (and MoE generalization) with real serving traces (TTFT, TPOT, p95/p99 ITL, SLO goodput) and prepare paper figures before May 31, 2027.
