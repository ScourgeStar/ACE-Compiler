# TileFlow (SC'26) Relevance & Integration Analysis

- **Paper**: Weiling Yang, Jianbin Fang\*, Dezun Dong\*, Chencheng Deng, Runxi He, Junwen Zhang (NUDT), *"TileFlow: Data-Movement-Centric Optimization for Irregular GEMM on Matrix-Unit CPUs"*, SC'26 (Nov 15–20, 2026), IEEE.
- **Artifact**: `https://doi.org/10.5281/zenodo.22088960`

---

## 1. Core Ideas in TileFlow (SC'26)

TileFlow identifies why Intel AMX and Arm SME achieve only ~25% of peak throughput on irregular GEMMs (`min(M, N) <= mc`, ubiquitous in LLM inference and ANNS): two coupled data-movement mismatches.

1. **Data Production Mismatch (Coarse Panel Packing vs. Fine-Grained Contiguous & Adaptive Packing)**:
   - Mainstream BLAS libraries (oneDNN, MKL, OpenBLAS) pack an entire `kc × nc` panel into `Bc` upfront before compute, stalling compute, thrashing L2/LLC, and accessing only `nr` contiguous elements per step (`T_GEBP = T_pack^panel + T_compute^panel`).
   - TileFlow moves packing inside Loop L5 at micro-kernel granularity (`kc × nr`, expanded to `g = 2·nr` for BF16 and `4·nr` for INT8 to reach ~75% STREAM bandwidth) to overlap packing with compute and keep slices private-cache-hot.
   - **Adaptive packing**: in NT/TT modes where `B` already aligns with general-purpose layout, pack only the smaller matrix (`A` when `M << N`) and fuse output transpose in-register.
2. **Data Placement Mismatch (Cross-NUMA Traffic under Page Interleaving)**:
   - Default contiguous `N`-range task decomposition suffers ~50% cross-NUMA traffic under OS page interleaving (`numactl --interleave=all`).
   - TileFlow introduces **Task Pages (TPs)** aligned to 4 KiB physical page granularity (2048 BF16 elements) and assigns each TP to `owner(TP) = floor((kN + n_start + 1024) / 2048) mod N_numa`, cutting cross-NUMA traffic by ≥50% (near 0% when row width is a multiple of 4 KiB).

---

## 2. Direct Value to Our ACE Prefill + DDR DIMM-PIM Decode Research

### A. Directly Adoptable & Specialized to x86 ACE v1.15 Palette 2
1. **Fine-Grained On-Demand K-Block Packing for ACE Prefill (`ACEPrefillTileBlockingPass`)**:
   - In Exp 1A, upfront full-K packing of `A` (`64 × 3584` = 448 KiB) caused 2.6× DRAM read amplification in 512 KiB L2 (10.76 MiB vs. 4.1 MiB minimum).
   - Adopting TileFlow's fine-grained on-demand packing inside our `K_blk = 512` loop (packing only the 64 KiB `M_tile × K_blk` slice into L2-hot scratch right before `N`-panel reuse) directly eliminates L2 thrashing.
   - **ACE-Specific Advantage over AMX**: AMX uses `TILELOADD` from memory, whereas ACE Palette 2 feeds `TOP2BF16PS` directly from 512-bit ZMM registers (no `TILELOADD`/`TILESTORED`), making fine-grained L1/L2-resident K-block packing and register-level epilogue fusion (`TCVTROWPS2BF16L/H + VORPS`) even more natural on ACE.
2. **Generalizing Placement-Aware Physical Alignment from Cross-NUMA to ACE ↔ DDR-DIMM-PIM Channel Isolation (`ACEDDRPIMPartitionPass`)**:
   - TileFlow aligns tasks to physical NUMA pages to avoid cross-socket DRAM stalls.
   - In Exp 1B, we uncovered the exact heterogeneous DDR-PIM analog: unisolated cacheline/page striping across shared DDR channels (`same_rank`, `cross_rank`, `cross_channel`) degrades concurrent Prefill+Decode to `0.69×–0.94×` of serial execution due to Row-Buffer evictions and host-request blocking, whereas compiler-enforced **complementary physical DDR channel isolation** (`0x3` vs `0xC` on DDR5-4ch) eliminates all row conflicts and achieves `1.21×` speedup (matching expensive hardware `dual_row_buffer` within 0.03%).
3. **Evaluation Methodology & Fair Baselines**:
   - TileFlow provides a strong SC'26 CCF-A benchmark blueprint: real Qwen/LLaMA/DeepSeek shapes (`M = 1..256`), BF16-FP32 & BF16-BF16 outputs, incremental ablation (`+f`, `+interleave`, `+aware`), and fair comparison against `oneDNN`, `MKL`, `OpenBLAS`, and `LIBXSMM`.

### B. Where Our Work Goes Fundamentally Beyond TileFlow (Paper Positioning)
- **TileFlow hits the CPU-DDR pin bandwidth wall during LLM Decode (`M = 1..16`)**: even with optimal fine-grained packing and NUMA locality, TileFlow still streams all model weights and KV caches across external DDR pins into CPU matrix units, achieving ~1.47× over IPEX on Llama3-8B decode (and only ~1.10× when weights are pre-packed).
- **Our ACE-Compiler breaks that wall architecturally and at the compiler level**:
  1. Keeps compute-friendly Prefill GEMM (`M >= 16..64`) on host CPU ACE (enhanced with TileFlow-style K-block on-demand packing and 8-tile `4x2/2x4/1x8` register blocking).
  2. Offloads bandwidth-bound Decode GEMV / GQA KV-Attention (`M = 1..8`) to **DDR DIMM-PIM** (~22× faster than single-core ACE).
  3. Eliminates the Prefill→Decode layout tax via hardware-fused **`TCVTROWPS2BF16L/H + VORPS`** direct VNNI-2 PIM KV epilogues (`ACEKVLayoutEpilogueFusionPass`).
  4. Enables safe concurrent overlap over shared commodity DDR via compiler-emitted **physical DDR channel isolation + access profiles + empirical fallback thresholds** (`ACEDDRPIMPartitionPass`, `ACEAccessProfileEmissionPass`).

---

## 3. Recommended Citation Framing for Related Work
Cite TileFlow (Yang et al., SC'26) alongside LibShalom (SC'21), AutoGEMM (SC'24), and LIA (ISCA'25) as the state of the art in **CPU-only data-movement-centric matrix-unit optimization**: acknowledge that fine-grained packing and physical placement alignment are necessary for irregular CPU GEMM, adopt both principles on our ACE Prefill path, and demonstrate that heterogeneous CPU-ACE + DDR-DIMM-PIM co-design is required to transcend the external DDR bandwidth ceiling during autoregressive Decode.
