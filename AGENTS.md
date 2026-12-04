# AGENTS.md — Operational Guide for Coding & Research Agents

Welcome to **`ACE-Compiler`**. Read this file **in full** before modifying any compiler pass, runtime ABI, benchmark, or `gem5` simulator component. Every path, hardware constraint, and verification gate below has been audited on the live experimental server.

---

## 1. Mission & Scope Boundaries

- **Core Research Thesis**: Co-designing **(1) an MLIR/LLVM compiler (`ACE-Compiler`)** featuring operator fusion, `64-Byte` (`16×2` BF16) structured-sparse layout (`ACE-BSR`), and 4-stage Swing Modulo Software Pipelining (`ACE-SMS`) over non-zero sub-blocks with **(2) a descriptor-driven microarchitectural Scatter-Gather Cache Prefetcher (`AceSGPrefetcher`)** with MSHR watermark throttling in `gem5` O3 for mainstream Dense Transformer and Sparse MoE inference.
- **Target Submission Window**: CCF Architecture / Microarchitecture venue with deadline **no later than May 31, 2027** (Primary targets: **MICRO 2027**, **ASPLOS 2028**, **PACT 2027**, **IEEE TC**, **ACM TACO**).
- **Strict Scope Rules**:
  1. **Compiler Architecture**: Option B — **C++20 Out-of-Tree MLIR Dialect (`ace`) + LLVM 24 ACEv1 Lowering + Thin Python Importer**. Do **not** revert to string-templated Python C/ASM emitters.
  2. **Datatypes**: Primary datatype is **`BF16` (`TOP2BF16PS` + `FP32` accumulation + `TILEMOVROW` / `TCVTROWPS2BF16[H,L]`)**, with **`INT8` (`TOP4BSSD`)** as a lightweight generality check. Do **not** spend engineering cycles on sub-byte (`W4A16` / `MXFP4`) bit-unpacking tricks — low-bit quantization arithmetic is outside our microarchitectural thesis.
  3. **DRAM-PIM (`Milestone M5-PIM`)**: Strictly an **optional extension** (`-DACE_ENABLE_PIM_EXT=OFF` by default). Never block or complicate `M1`–`M4` for PIM; keep PIM isolated behind `ace.pim_offload_region` and trace-driven offloading hooks.

---

## 2. Verified Remote Server & Toolchain Map (`13950hx_Tailscale`)

All compilation, functional emulation, and cycle-accurate O3 simulations run on SSH host `13950hx_Tailscale` (24-core / 32-thread Intel i9-13950HX, 30 GiB RAM, Ubuntu Linux, `gcc 15.2.0`). Source `scripts/env_13950hx.sh` to load all paths:

| Component | Verified Path on `13950hx_Tailscale` | Notes / Required Flags |
| :--- | :--- | :--- |
| **ACE-Compiler Repo** | `/home/scourgestar/workspace/ACE-Compiler` | Git repo synced with `ScourgeStar/ACE-Compiler` |
| **Clean `gem5` Repo** | `/home/scourgestar/workspace/gem5` | Checkout branch **`ace-v1-o3`** (base `stable` `9d368896ce11`) |
| **Prebuilt `gem5` O3** | `/home/scourgestar/workspace/gem5_ace_bf16_o3/build/X86/` | Reference build21 tree (do **not** delete or dirty) |
| **SE O3 ROI Runner** | `/home/scourgestar/workspace/gem5/configs/ace/se_o3.py` | Supports `--scope roi\|whole --cpu o3\|atomic` |
| **LLVM 24 + MLIR Src** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/src` | Pre-patched with LLVM PR #208408 (`acev1` X86 backend) + full `mlir/` |
| **`llc` (ACEv1)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/build/bin/llc` | Flags: `-O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 -verify-machineinstrs` |
| **`cmake` (4.4.5)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/tools/cmake/data/bin/cmake` | Use instead of `/usr/bin/cmake` (not installed system-wide) |
| **`ninja` (1.13.2)** | `/home/scourgestar/workspace/ace_six_baselines_20261124/llvm/tools/ninja-1.13.2.data/scripts/ninja` | Fast parallel builder |
| **Intel SDE** | `/home/scourgestar/workspace/ace_six_baselines_20261124/tools/sde/sde64` | Invoke as: `sde64 -future-ag -- ./binary` |
| **LIBXSMM 2.0.0** | `/home/scourgestar/workspace/ace_six_baselines_20261124/tools/libxsmm` | Industry JIT ACE baseline #1 |
| **oneDNN 3.14** | `/home/scourgestar/workspace/ace-onednn-v314.BlcNeP` | Industry JIT ACE baseline #2 (`ONEDNN_MAX_CPU_ISA=AVX10_2_ACE`) |

---

## 3. Critical Hardware & Host Constraints (Read Carefully!)

1. **ACE Palette 2 Has NO `TILELOADD` or `TILESTORED`**:
   - Under ACE v1.15 (`MAX_PALETTE=2`), AMX memory-tile instructions (`TILELOADD`, `TILELOADDT1`, `TILESTORED`) raise `#UD`!
   - All tile inputs MUST arrive in 512-bit `ZMM` registers (`vmovdqa64` / `vmovdqu16`) and feed outer-product instructions (`TOP2BF16PS`, `TOP4BSSD`, etc.).
   - All tile outputs MUST be extracted row-by-row into `ZMM` via `TILEMOVROW` or `TCVTROWPS2BF16H` / `TCVTROWPS2BF16L` before vector epilogue ops and `ZMM` stores.
2. **Exact LLVM 24 ACEv1 Intrinsic Signatures**:
   - Zero tile: `call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)` (LLVM automatically synthesizes `LDTILECFG` with Palette 2 and `TILERELEASE`!).
   - BF16 outer product: `call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %acc, <32 x bfloat> %lhs, <32 x bfloat> %rhs)`
   - INT8 outer product: `call x86_amx @llvm.x86.acev1.top4bssd.internal(i16 16, i16 64, x86_amx %acc, <64 x i8> %lhs, <64 x i8> %rhs)`
   - Row extract (FP32/INT32): `call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %tile, i32 %row)` (bitcast `<16 x i32>` to `<16 x float>`).
   - Row convert to BF16: `@llvm.x86.acev1.tcvtrowps2bf16h.internal` and `@llvm.x86.acev1.tcvtrowps2bf16l.internal`.
3. **GCC 15.2.0 `-O3` ICE Workaround**:
   - Host `gcc 15.2.0` has an internal compiler error on certain C++ files at `-O3`. When building LLVM/MLIR (`scripts/build_mlir_acev1.sh`), keep `-O2 -DNDEBUG`. When building `oneDNN 3.14`, see `~/workspace/ace-onednn-v314.BlcNeP/reproduce.sh` (overrides `ref_rnn.cpp.o` and `jit_uni_softmax.cpp.o` to `-O0`).
4. **Two-Stage Verification Gate (Mandatory for Every Milestone)**:
   - **Gate 1 (Functional)**: Every generated kernel MUST pass `sde64 -future-ag` against an FP32/PyTorch reference (`max_abs_err < 1e-2` for BF16 end-to-end layers, `< 1e-4` for single GEMM against BF16-rounded FP32 reference).
   - **Gate 2 (Cycle-Accurate Timing)**: Measure inside `m5_work_begin()` / `m5_work_end()` ROI markers using `~/workspace/gem5/configs/ace/se_o3.py --scope roi --cpu o3`. Never include weight loading, `mmap`, or `printf` syscalls inside the timed ROI.

---

## 4. Sequential Milestone Roadmap for Downstream Agents

Detailed algorithms, equations, and schemas for each task pack are specified in [`docs/FRAMEWORK_SPEC.md`](docs/FRAMEWORK_SPEC.md):

- **Milestone M0 (Completed in Initial Commit)**:
  - Clean `gem5` branch `ace-v1-o3` (`0001`–`0003` patches), `ACE-Compiler` C++/MLIR scaffold, `ace_bsr.h` & `ace_sg_prefetch_abi.h` ABIs, and Day-0 `tests/smoke/` passing `llc` + `sde64` + `gem5` O3.
- **Milestone M1 — MLIR `ace` Dialect, Dense Fusion & Multi-Tile Codegen (Weeks 1–4)**:
  - Build `build-mlir-acev1` via `scripts/build_mlir_acev1.sh`; complete `LowerACEToLLVM.cpp`, `ACEMultiTileBlockingPass` (`T0..T7` `2×4` / `4×2` / `1×8`), and `ACELinalgFusionPass` (`RMSNorm+QKV`, `SwiGLU`, `Residual`). Beat/match `LIBXSMM 2.0.0` and `oneDNN 3.14` on dense Transformer layers.
- **Milestone M2 — `ACE-BSR` (64B Sub-Blocks), MoE Dynamic Bucketing & `ACE-SMS` Software Pipelining (Weeks 5–8)**:
  - Complete `ACEBSRSparsifyAndPackPass` (`16×2` BF16 64B sub-blocks), `ACESwingModuloPipeliningPass` (4-stage modulo scheduling hiding `8`-cycle `TOP2BF16PS` latency + indirect `k_pair_idx` loads), and dynamic `M_e` bucketed MoE dispatch (`Mixtral-8x7B`, `Qwen3-30B-A3B`).
- **Milestone M3 — `AceSGPrefetcher` Hardware-Compiler Co-Design in `gem5` (Weeks 9–12)**:
  - Implement `src/mem/cache/prefetch/ace_sg_prefetcher.{hh,cc}` on `gem5` branch `ace-v1-o3` + `ACESGPrefetchInsertionPass`, including L1D MSHR watermark throttling (`watermark=10/16` $\rightarrow$ `PF_L2_ONLY`). Export as `0004-mem-cache-add-ace-sg-prefetcher.patch`.
- **Milestone M4 — Full LLM Evaluation, Baselines & Paper Figures (Weeks 13–17)**:
  - Execute full ablation & sensitivity matrices across `Llama-3.2-1B / 3.1-8B`, `Qwen2.5-7B`, `Mixtral-8x7B`, and `Qwen3-30B-A3B` against `AVX-512`, `LIBXSMM 2.0`, `oneDNN 3.14`, `Stride`, `IMP`, and `FDP`.
- **Milestone M5-PIM (Optional Extension, Only If Ahead of Schedule)**:
  - Enable `ACE_ENABLE_PIM_EXT` + DRAMSim3/Ramulator2 PIM trace model for `M < 8` Decode cold experts.
