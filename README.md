# ACE-Compiler

**An MLIR/LLVM compiler and microarchitecture co-design framework for heterogeneous x86 ACE Prefill and DDR DIMM-PIM Decode in LLM inference.**

## Research Overview

Modern x86 processors introduce **AI Compute Extensions (ACE v1.15)**—an outer-product matrix engine tightly coupled with AVX10 512-bit vector registers—that excels at compute-bound **Prefill GEMM**, while suffering severe tile underutilization (1/16 active rows at M = 1) and DRAM bandwidth bottlenecks during memory-bound **Decode GEMV**.

`ACE-Compiler` targets a heterogeneous **x86 CPU (ACE) + DDR DIMM-PIM** server architecture sharing the DDR memory subsystem:

- **Prefill (CPU ACE Matrix Engine)**: Generates high-reuse multi-tile (`4×2` / `2×4` across `T0..T7`) BF16/INT8 GEMM kernels via an out-of-tree MLIR `ace` dialect and LLVM 24 `acev1` backend, fusing KV-cache layout formatting directly into the `TILEMOVROW` vector epilogue (inspired by Intel AMX compiler and layout-fusion techniques).
- **Decode (DDR DIMM-level PIM)**: Offloads memory-bound Decode GEMV (KV-cache attention and low-batch projections) from the host CPU to DDR DIMM-level PIM units (rank / bank-group PIM on DDR4/DDR5 DIMMs).
- **Heterogeneous Pipelining (Experimentally Evaluated)**: Overlaps completed Prefill KV handoff / PIM Decode with subsequent Prefill execution. Rather than assuming a single pipeline schedule upfront, the framework parameterizes and empirically compares three causally legal pipelining modes across workloads and DDR contention regimes:
  1. **Cross-Request Chunked-Prefill + PIM-Decode Pipelining**
  2. **Sub-Batch Layer-Interleaved Pipelining**
  3. **Single-Prompt Chunked-Prefill + Online PIM-Layout KV Handoff**
- **Compiler–Runtime Co-Scheduling**: Emits per-chunk memory access profiles, KV publication boundaries, and preemption points to guide latency-aware placement, chunk sizing, and CPU/PIM arbitration on shared DDR controllers.

## Key Documents

- [Research Plan & Experimental Methodology](docs/RESEARCH_PLAN.md)
- [Operational & Verification Guide (`AGENTS.md`)](AGENTS.md)
- [gem5 ACE v1.15 O3 Patches](third_party/gem5-patches/README.md)
- [Toolchain Verification Baseline (2026-12-06)](docs/baselines/2026-12-06-bf16-smoke/README.md)
- [Archived Legacy Research (`archive/`)](archive/README.md)

## Repository Structure

```text
ACE-Compiler/
├── AGENTS.md                        # Environment map, hardware constraints, and verification gates
├── CMakeLists.txt                   # Out-of-tree C++20 MLIR/LLVM build configuration
├── docs/
│   ├── RESEARCH_PLAN.md             # ACE Prefill + DDR DIMM-PIM Decode research plan & milestones
│   └── baselines/                   # Verified toolchain & kernel calibration records
├── include/ace/
│   ├── Dialect/ACE/                 # MLIR `ace` dialect (`!ace.tile`, outer products, KV publish, PIM GEMV)
│   ├── Transforms/                  # AMX-inspired tiling, KV layout epilogue fusion, PIM partitioning, profiling
│   ├── Conversion/ACEToLLVM/        # Lowering to LLVM 24 `@llvm.x86.acev1.*.internal`
│   └── Runtime/                     # Shared C/C++ ABI (`ace_ddr_pim_abi.h`)
├── lib/                             # C++20 MLIR dialect, heterogeneous transform, and lowering passes
├── tools/ace-opt/                   # Modular MLIR optimizer driver
├── python/ace_compiler/             # Analytical Roofline + DDR DIMM-PIM cost model & frontend tools
├── third_party/gem5-patches/        # Clean `gem5 v26.0` ACE v1.15 O3 patches (`ace-v1-o3` branch)
├── scripts/                         # `13950hx` environment, MLIR builder, and SDE + gem5 smoke runners
├── tests/smoke/                     # Dense 4x2 multi-tile ACE Prefill BF16 kernel smoke test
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
