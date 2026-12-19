# ACE-Compiler

**An MLIR/LLVM compiler and microarchitecture co-design framework for heterogeneous x86 ACE Prefill and DDR DIMM-PIM Decode in LLM inference.**

## Research Overview

Modern x86 processors introduce **AI Compute Extensions (ACE v1.15)**—an outer-product matrix engine tightly coupled with AVX10 512-bit vector registers—that excels at compute-bound **Prefill GEMM**, while suffering severe tile underutilization (1/16 active rows at M = 1) and DRAM bandwidth bottlenecks during memory-bound **Decode GEMV**.

`ACE-Compiler` targets a heterogeneous **x86 CPU (ACE) + DDR DIMM-PIM** server architecture sharing the DDR memory subsystem:

- **Pillar 1 — ACE-Specialized Codegen, Operator Fusion & Instruction Scheduling (Prefill)**: Generates high-reuse multi-tile (`4×2` / `2×4` / `1×8` across `T0..T7`) L2 K-blocked BF16/INT8 GEMM kernels via an out-of-tree MLIR `ace` dialect and LLVM 24 `acev1` backend. Replaces scalar packing and separate epilogue passes with **AVX10 vectorized on-demand packing** (with cache-set anti-aliasing padding & snake traversal), **ACE-specific fused epilogues** (`TCVTROWPS2BF16L/H + VORPS` direct VNNI-2 PIM KV writes and in-register `Bias/Residual/Activation + TCVTROWPS2BF16` fusion), and **explicit instruction scheduling (`ACEScheduleAndPrefetch`)** using K-unrolled double-buffered ZMM software pipelining, load/compute port interleaving, and distance-aware software prefetching to maximize IPC and L1/L2 cache hit rates.
- **Pillar 2 — Heterogeneous DDR DIMM-PIM Decode & Async Pipelining**: Offloads memory-bound Decode GEMV (KV-cache attention and low-batch projections) from the host CPU to DDR DIMM-level PIM units (rank / bank-group / all-bank PIM on DDR4/DDR5 DIMMs), enforces compiler-assigned complementary physical DDR channel isolation (`0x3` vs `0xC`), and overlaps completed Prefill KV handoff / PIM Decode with subsequent Prefill execution across three experimentally evaluated, causally legal pipelining modes:
  1. **Cross-Request Chunked-Prefill + PIM-Decode Pipelining**
  2. **Sub-Batch Layer-Interleaved Pipelining**
  3. **Single-Prompt Chunked-Prefill + Online PIM-Layout KV Handoff**
- **Compiler–Runtime Co-Scheduling**: Emits per-chunk memory access profiles, KV publication boundaries, and preemption points to guide latency-aware placement, chunk sizing, and CPU/PIM arbitration on shared DDR controllers.

## Key Documents

- [Consolidated Research Achievement Summary (`RESEARCH_SUMMARY.md`)](docs/RESEARCH_SUMMARY.md)
- [Research Architecture & Mechanism Design Diagrams (`docs/figures/fig1..fig5.svg`)](docs/figures/fig1_research_overview.svg)
- [Research Plan & Experimental Methodology](docs/RESEARCH_PLAN.md)
- [Pillar 1 ACE Codegen & Scheduling Ablation Report (`Exp 1`)](experiments/exp1_pillar1_codegen/results/PILLAR1_ABLATION_REPORT.md)
- [Heterogeneous Pipeline Modes & Adaptive Channel-Isolation Report (`Exp 2`)](experiments/exp2_pipeline_modes/results/EXP2_PIPELINE_MODES_REPORT.md)
- [2x2 Compiler Mechanism Ablation & Cost-Model Residual Audit (`Exp 3`)](experiments/exp3_compiler_ablation/results/EXP3_ABLATION_REPORT.md)
- [Full-Graph Qwen2.5-7B Breakdown & Phase-2 AVX10.2 Optimization Report (`Exp 4 Phase 1–2A`)](experiments/exp4_full_graph/results/FULL_GRAPH_BREAKDOWN_REPORT.md)
- [10K+ Official Azure Trace Replay, Mixtral-8x7B MoE Generalization & DDR/PIM Sensitivity Report (`Exp 4 Final`)](experiments/exp4_full_graph/results/EXP4_TRACE_MOE_SENSITIVITY_REPORT.md)
- [CPU/NPU + DDR/LPDDR-PIM 3-Engine Heterogeneous Parallelism Report (`Exp 5`)](experiments/exp5_npu_pim/results/EXP5_NPU_PIM_REPORT.md)
- [Operational & Verification Guide (`AGENTS.md`)](AGENTS.md)
- [gem5 ACE v1.15 O3 & DDR DIMM-PIM Patches](third_party/gem5-patches/README.md)
- [Toolchain Verification Baseline (2026-12-06)](docs/baselines/2026-12-06-bf16-smoke/README.md)
- [Archived Legacy Research (`archive/`)](archive/README.md)

## Repository Structure

```text
ACE-Compiler/
├── AGENTS.md                        # Environment map, hardware constraints, and verification gates
├── CMakeLists.txt                   # Out-of-tree C++20 MLIR/LLVM build configuration
├── docs/
│   ├── RESEARCH_SUMMARY.md          # Consolidated Exp 1–5 research summary & paper contributions
│   ├── RESEARCH_PLAN.md             # ACE Prefill + DDR DIMM-PIM Decode research plan & milestones
│   ├── figures/                     # 5 publication-grade vector SVG design diagrams (fig1–fig5)
│   └── baselines/                   # Verified toolchain & kernel calibration records
├── models/                          # HuggingFace model configs (Qwen2.5-7B, Qwen2.5-Tiny, Mixtral-8x7B)
├── include/ace/
│   ├── Dialect/ACE/                 # MLIR `ace` dialect (`!ace.tile`, outer products, KV publish, PIM GEMV, schedule_plan)
│   ├── Transforms/                  # AMX-inspired tiling, KV layout epilogue fusion, PIM partitioning, profiling
│   ├── Conversion/ACEToLLVM/        # Lowering to LLVM 24 `@llvm.x86.acev1.*.internal`
│   └── Runtime/                     # Shared C/C++ ABI (`ace_ddr_pim_abi.h`, `ace_hetero_runtime.h`)
├── lib/                             # C++20 MLIR dialect, heterogeneous transform, and lowering passes
├── runtime/                         # Unified C11 heterogeneous runtime (`libace_hetero_rt.a`: doorbell, Ping-Pong KV, Transformer layer)
├── tools/ace-opt/                   # Modular MLIR optimizer driver
├── python/ace_compiler/             # Analytical Roofline/PIM cost model & HF-config -> MLIR/LIBXSMM kernel emitter
├── experiments/                     # Exp 1–5 benchmarks, scripts, and verified gem5 O3 / SDE reports
├── third_party/gem5-patches/        # Clean `gem5 v26.0` ACE v1.15 O3 + DDR DIMM-PIM patches (`ace-v1-ddr-pim`)
├── scripts/                         # `13950hx` environment, MLIR builder, and SDE + gem5 smoke runners
├── tests/                           # Smoke, E2E MLIR pipeline, and bit-exact 2-layer full-graph SDE verification
└── archive/                         # Archived legacy MoE/BSR/SG-Prefetcher code and specs
```

## Quickstart Verification (on `ssh 13950hx`)

```bash
# 1. Verify dense 4x2 multi-tile ACE Prefill BF16 kernel (LLVM 24 -> Intel SDE -> gem5 O3)
bash scripts/run_dense_prefill_smoke.sh --with-gem5

# 2. Build out-of-tree MLIR + LLVM 24 ACEv1 toolchain (if build-mlir-acev1 does not exist yet)
bash scripts/build_mlir_acev1.sh
```

See [AGENTS.md](AGENTS.md) for verified server paths, ACE Palette 2 ISA constraints, and acceptance checks.
