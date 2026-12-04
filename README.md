# ACE-Compiler

**Co-Designing Compiler & Microarchitecture for Mainstream LLM Inference (Dense Transformer & Sparse MoE) on x86 AI Compute Extensions (ACE v1.15)**

`ACE-Compiler` is a domain-specific MLIR/LLVM compiler and `gem5` microarchitectural co-optimization framework targeting **x86 ISA ACE v1.15 (Palette 2)**. Unlike matrix-load tile extensions (e.g., AMX `TILELOADD`/`TILESTORED`), ACE computes `16×16` tile accumulations directly from **two 512-bit `ZMM` vector operands (`64 Bytes` = 1 cache line)** via outer-product instructions (`TOP2BF16PS`, `TOP4BSSD`) and moves rows back to vector registers via `TILEMOVROW` / `TCVTROWPS2BF16[H,L]`.

## Core Innovations

1. **MLIR `ace` Dialect & Operator Fusion (Dense Transformer $\rightarrow$ Sparse MoE)**
   - End-to-end compilation from PyTorch / HuggingFace layers (`Llama-3`, `Qwen2.5`, `Mixtral-8x7B`, `Qwen3-MoE`) through MLIR `linalg` $\rightarrow$ `ace` dialect $\rightarrow$ LLVM 24 ACEv1 intrinsics (`@llvm.x86.acev1.*`).
   - Register-resident Tile-ZMM fusion for `RMSNorm + QKV`, `SwiGLU (Gate + Up)`, `Residual Add`, and dynamic `M`-bucketed MoE expert kernels across `T0..T7`.
2. **`ACE-BSR` (64B Sub-Block Layout) & `ACE-SMS` (Swing Modulo Software Pipelining)**
   - Exploits ACE's `16×2` BF16 (`64-Byte` single cache line) outer-product atom to capture structured block pruning and contextual activation sparsity missed by coarse `16×16` (1 KiB) tiles.
   - 4-stage Swing Modulo Scheduling over non-zero sub-blocks hides indirect index resolution, L1/L2 vector load latency, and `TOP2BF16PS` execution latency (`8` cycles, `2`-cycle issue interval).
3. **Microarchitectural `AceSGPrefetcher` (Descriptor-Driven Scatter-Gather Cache Prefetching)**
   - Hardware indirect index walker in `gem5` (`src/mem/cache/prefetch/`) guided by compiler-emitted `ace_sg_desc_t` descriptors, featuring **L1D MSHR watermark throttling** (`PF_L2_ONLY` overflow routing) to eliminate MSHR saturation stalls.
4. **Optional Extension: Heterogeneous ACE-CPU + DRAM-PIM Offloading**
   - Modular IR/simulator hooks (`ACE_ENABLE_PIM_EXT`) for offloading ultra-low-batch (`M < 8`) MoE cold-expert GEMVs to bank-level PIM.

## Repository Structure

```text
ACE-Compiler/
├── AGENTS.md                        # Mandatory operational guide & task packs for coding Agents
├── CMakeLists.txt                   # Out-of-tree MLIR/LLVM C++20 build configuration
├── docs/
│   └── FRAMEWORK_SPEC.md            # Complete research & engineering framework specification
├── include/ace/
│   ├── Dialect/ACE/                 # MLIR `ace` dialect, `!ace.tile` type, and outer-product ops
│   ├── Transforms/                  # Fusion, ACE-BSR, Multi-Tile, ACE-SMS, SG-Prefetch passes
│   ├── Conversion/ACEToLLVM/        # Lowering to LLVM 24 `@llvm.x86.acev1.*.internal`
│   └── Runtime/                     # Shared C/C++ ABIs (`ace_bsr.h`, `ace_sg_prefetch_abi.h`, `ace_moe_bucket.h`)
├── lib/                             # C++20 MLIR dialect, transform, and lowering implementations
├── tools/ace-opt/                   # Modular MLIR optimizer driver
├── python/ace_compiler/             # Thin Python frontend & 64B ACE-BSR weight packer
├── third_party/gem5-patches/        # Clean `gem5 v26.0` patches (`ace-v1-o3` branch) + `AceSGPrefetcher` skeleton
├── scripts/                         # Toolchain setup, MLIR+ACEv1 builder, and SDE+gem5 smoke runner
└── tests/smoke/                     # Day-0 verified 4-tile ACE-BSR sparse BF16 kernel (`llc` + SDE + gem5 O3)
```

## Quickstart Verification (on `13950hx_Tailscale`)

```bash
# 1. Run Day-0 functional + timing smoke verification (LLVM 24 ACEv1 -> Intel SDE -> gem5 O3)
bash scripts/run_smoke_sde_gem5.sh

# 2. Build MLIR + LLVM 24 ACEv1 toolchain (if not yet built in build-mlir-acev1)
bash scripts/build_mlir_acev1.sh
```

For full architectural specifications, milestone acceptance criteria (`M1`–`M5`), and experimental matrices, read [`AGENTS.md`](AGENTS.md) and [`docs/FRAMEWORK_SPEC.md`](docs/FRAMEWORK_SPEC.md).
