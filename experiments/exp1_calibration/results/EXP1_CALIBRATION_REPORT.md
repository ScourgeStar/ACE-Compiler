# Exp 1 Calibration Report: x86 ACE Prefill + DDR DIMM-PIM Decode

## 1. Exp 1A: Baseline CPU ACE O3 Calibration (Qwen2.5-7B Real Shapes, Unblocked `K_blk=K`)

| Case | DRAM | M | ROI Cycles | ROI (us) | GFLOP/s | DRAM Rd (KiB) | DRAM Wr (KiB) | Eff BW (GB/s) | Row Hit |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kv_proj_ddr4_2ch_m1_km0` | `ddr4_2ch` | 1 | 588,237 | 294.00 | 12.5 | 4,035.4 | 536.8 | 15.92 | 92.9% |
| `kv_proj_ddr4_2ch_m4_km0` | `ddr4_2ch` | 4 | 589,676 | 295.00 | 49.8 | 4,035.2 | 536.4 | 15.87 | 92.9% |
| `kv_proj_ddr4_2ch_m16_km0` | `ddr4_2ch` | 16 | 591,265 | 296.00 | 198.4 | 4,035.4 | 536.6 | 15.82 | 92.8% |
| `kv_proj_ddr4_2ch_m32_km0` | `ddr4_2ch` | 32 | 767,566 | 384.00 | 305.8 | 5,380.4 | 569.2 | 15.87 | 92.6% |
| `kv_proj_ddr4_2ch_m64_km0` | `ddr4_2ch` | 64 | 1,489,846 | 745.00 | 315.3 | 10,759.4 | 634.3 | 15.66 | 92.7% |
| `kv_proj_ddr5_4ch_m1_km0` | `ddr5_4ch` | 1 | 529,634 | 265.00 | 13.8 | 4,035.4 | 536.6 | 17.67 | 92.7% |
| `kv_proj_ddr5_4ch_m4_km0` | `ddr5_4ch` | 4 | 526,430 | 263.00 | 55.8 | 4,035.4 | 536.8 | 17.80 | 92.7% |
| `kv_proj_ddr5_4ch_m16_km0` | `ddr5_4ch` | 16 | 530,621 | 265.00 | 221.6 | 4,035.4 | 536.7 | 17.67 | 92.7% |
| `kv_proj_ddr5_4ch_m32_km0` | `ddr5_4ch` | 32 | 700,013 | 350.00 | 335.5 | 5,380.6 | 569.0 | 17.41 | 92.0% |
| `kv_proj_ddr5_4ch_m64_km0` | `ddr5_4ch` | 64 | 1,364,750 | 682.00 | 344.4 | 10,759.3 | 634.0 | 17.11 | 92.3% |
| `q_proj_ddr4_2ch_m1_km0` | `ddr4_2ch` | 1 | 3,925,713 | 1963.00 | 13.1 | 28,233.8 | 731.7 | 15.11 | 92.9% |
| `q_proj_ddr4_2ch_m16_km0` | `ddr4_2ch` | 16 | 3,925,868 | 1963.00 | 209.4 | 28,233.8 | 731.5 | 15.11 | 92.9% |
| `q_proj_ddr4_2ch_m64_km0` | `ddr4_2ch` | 64 | 10,279,676 | 5140.00 | 319.9 | 75,302.4 | 1,414.2 | 15.28 | 92.7% |

## 2. Step A: K-Blocking, Hardware-Fused `TCVTROWPS2BF16L/H` KV Epilogue, TileFlow Packing & Fair Industry Baselines

### 2.1 L2-Resident K-Blocking & KV Handoff Epilogue Ablation (`kv_proj M=64, N=512, K=3584`)

| Variant | DRAM | ROI (us) | GFLOP/s | DRAM Rd (KiB) | DRAM Wr (KiB) | vs Unblocked `km0` | vs `+Repack` (`km1`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unblocked `km0` (FP32 GEMM only) | `ddr4_2ch` | 745.00 | 315.3 | 10,759.4 | 634.3 | 1.00x | 1.16x |
| Unblocked `km1` (+separate PIM KV repack) | `ddr4_2ch` | 867.00 | 270.9 | 10,944.4 | 634.0 | 0.86x | 1.00x |
| Unblocked `km2` (L1-hot scalar fused KV) | `ddr4_2ch` | 808.00 | 290.7 | 10,826.0 | 695.9 | 0.92x | 1.07x |
| Unblocked `km3` (**`TCVTROWPS2BF16L/H+VORPS`**) | `ddr4_2ch` | 734.00 | 320.0 | 10,764.3 | 576.1 | **1.01x (-11 us)** | **1.18x** |
| K-blocked `kb512_km0` (FP32 GEMM only) | `ddr4_2ch` | 604.00 | 388.9 | 4,802.8 | 1,307.9 | 1.23x | 1.44x |
| K-blocked `kb512_km3` (**`TCVTROWPS2BF16L/H`**) | `ddr4_2ch` | 589.00 | 398.8 | 4,803.4 | 1,302.4 | 1.26x | 1.47x |
| K-blocked `kb1024_km0` (FP32 GEMM only) | `ddr4_2ch` | 511.00 | 459.6 | 4,418.6 | 924.1 | 1.46x | 1.70x |
| **K-blocked `kb1024_km3` (`TCVTROWPS2BF16L/H`)** | `ddr4_2ch` | **506.00** | **464.2** | **4,419.3** | **918.4** | **1.47x (-58.9% Rd)** | **1.71x** |
| Unblocked `km0` / `km1` / `km2` / `km3` | `ddr5_4ch` | 682 / 810 / 747 / **669** | 344 / 290 / 314 / **351** | 10,759 → 10,765 | 634 → **576** | **1.02x (-13 us)** | **1.21x** |
| **K-blocked `kb1024_km3` (`TCVTROWPS2BF16L/H`)** | `ddr5_4ch` | **511.00** | **459.6** | **4,419.3** | **918.3** | **1.33x (-58.9% Rd)** | **1.59x** |
| Full `q_proj` `kb512` (vs `5140 us` unblocked) | `ddr4_2ch` | **4,125.00** | **398.6** | **30,915.4** | 6,684.2 | **1.25x (-58.9% Rd)** | — |

### 2.2 TileFlow (SC'26) Fine-Grained On-Demand Packing vs Coarse Ahead-of-Time Packing (`M=64, 512x3584, kb512, km3`, In-ROI Packing)

| Packing Policy | DRAM | ROI (us) | DRAM Rd (KiB) | DRAM Wr (KiB) | Speedup vs Upfront |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `pack_upfront` (coarse full-K A packing in ROI) | `ddr4_2ch` | 1,874.00 | 5,704.1 | 1,750.5 | 1.00x |
| **`pack_ondemand` (TileFlow fine-grained L2-hot K-block)** | `ddr4_2ch` | **1,554.00** | **4,895.7 (-14.2%)** | **1,301.4 (-25.7%)** | **1.21x** |
| `pack_upfront` (coarse full-K A packing in ROI) | `ddr5_4ch` | 1,908.00 | 5,704.2 | 1,750.6 | 1.00x |
| **`pack_ondemand` (TileFlow fine-grained L2-hot K-block)** | `ddr5_4ch` | **1,570.00** | **4,896.0 (-14.2%)** | **1,301.4 (-25.7%)** | **1.22x** |

### 2.3 Fair Industry Baselines: AOT LIBXSMM 2.0.0 ACE1 (gem5 O3) & oneDNN 3.14 `AVX10_2_ACE` (SDE `-future-ag`)

**AOT LIBXSMM 2.0.0 ACE1 (`export_gemm ace1`, `VNNI_A|VNNI_B|TRANS_B`, `N_blk=64, K=3584, beta=0`, SDE `max_diff=0.0`) on gem5 O3**:

| Case | DRAM | M | ROI Cycles | ROI (us) | GFLOP/s | DRAM Rd (KiB) | ACE-Compiler Best (`kb1024_km3`/`1x8`) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libxsmm_aot_ddr4_2ch_m16` | `ddr4_2ch` | 16 | 650,507 | 325.00 | 180.7 | 4,480.0 | 296.00 us (`1x8`) | **1.10x** |
| `libxsmm_aot_ddr4_2ch_m32` | `ddr4_2ch` | 32 | 768,109 | 384.00 | 305.8 | 5,384.2 | 384.00 us (`2x4`) | 1.00x |
| `libxsmm_aot_ddr4_2ch_m64` | `ddr4_2ch` | 64 | 1,496,568 | 748.00 | 314.0 | 10,765.4 | **506.00 us (`4x2 kb1024+TCVT`)** | **1.48x** (1.72x w/ KV) |
| `libxsmm_aot_ddr5_4ch_m16` | `ddr5_4ch` | 16 | 585,342 | 293.00 | 200.4 | 4,479.8 | 265.00 us (`1x8`) | **1.11x** |
| `libxsmm_aot_ddr5_4ch_m32` | `ddr5_4ch` | 32 | 700,727 | 350.00 | 335.5 | 5,384.0 | 350.00 us (`2x4`) | 1.00x |
| `libxsmm_aot_ddr5_4ch_m64` | `ddr5_4ch` | 64 | 1,372,618 | 686.00 | 342.4 | 10,765.3 | **511.00 us (`4x2 kb1024+TCVT`)** | **1.34x** (1.59x w/ KV) |

**oneDNN 3.14 (`ONEDNN_MAX_CPU_ISA=AVX10_2_ACE`, `kv_proj 512x3584`) Dynamic Instruction Mix on Intel SDE `-future-ag`**:

| Configuration | Impl Selected | `TOP2BF16PS` | `VDPBF16PS` | `TILEMOVROW` | `TCVTROWPS2BF16[H+L]` | Total Dynamic Insns |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `oneDNN M=1` | `brg_matmul:avx512_core_bf16` | 0 | 57,344 | 0 | 0 | 54,053,916 |
| `oneDNN M=16` | `brg_matmul:avx10_2_ace` | 57,344 | 0 | 512 | 0 | 98,830,986 |
| `oneDNN M=32` | `brg_matmul:avx10_2_ace` | 114,688 | 0 | 1,024 | 0 | 120,112,026 |
| `oneDNN M=64` | `brg_matmul:avx10_2_ace` | 229,376 | 0 | 16,384 | 0 | 121,665,177 |
| **ACE-Compiler `M=64 kb512+TCVT`** | AOT LLVM 24 ACEv1 (`4x2`) | **229,376** | **0** | 24,576 | **2,048** | **12,528,915** |

## 3. Exp 1B: Solo DDR DIMM-PIM Calibration & Architecture Sensitivity Sweep

### 3.1 Solo DDR DIMM-PIM Decode (`rank`, `bw_mult=4.0x`, `128 GFLOP/s/rank`)

| Case | DRAM | Matrix/KV (MiB) | PIM Latency (us) | Eff PIM BW (GB/s) | CA Bus Cmds | DQ Transfer (KiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `pim_solo_gqa_ddr4_2ch_S128` | `ddr4_2ch` | 0.25 | 4.15 | 63.20 | 8 | 0.7 |
| `pim_solo_gqa_ddr4_2ch_S1024` | `ddr4_2ch` | 2.00 | 30.54 | 68.66 | 8 | 3.7 |
| `pim_solo_gqa_ddr4_2ch_S4096` | `ddr4_2ch` | 8.00 | 121.04 | 69.31 | 16 | 14.2 |
| `pim_solo_gqa_ddr4_2ch_S16384` | `ddr4_2ch` | 32.00 | 483.01 | 69.47 | 64 | 56.2 |
| `pim_solo_gqa_ddr5_4ch_S128` | `ddr5_4ch` | 0.25 | 2.28 | 114.98 | 16 | 0.9 |
| `pim_solo_gqa_ddr5_4ch_S1024` | `ddr5_4ch` | 2.00 | 15.54 | 134.99 | 16 | 3.9 |
| `pim_solo_gqa_ddr5_4ch_S4096` | `ddr5_4ch` | 8.00 | 60.98 | 137.55 | 16 | 14.4 |
| `pim_solo_gqa_ddr5_4ch_S16384` | `ddr5_4ch` | 32.00 | 242.78 | 138.21 | 64 | 56.4 |
| `pim_solo_kvproj_ddr4_2ch_m1` | `ddr4_2ch` | 3.50 | 13.41 | 273.77 | 8 | 0.9 |
| `pim_solo_kvproj_ddr5_4ch_m1` | `ddr5_4ch` | 3.50 | 7.61 | 481.98 | 16 | 1.8 |
| `pim_solo_qproj_ddr4_2ch_m1` | `ddr4_2ch` | 24.50 | 89.89 | 285.78 | 32 | 0.5 |
| `pim_solo_qproj_ddr5_4ch_m1` | `ddr5_4ch` | 24.50 | 49.15 | 522.66 | 32 | 1.0 |

### 3.2 DDR DIMM-PIM Sensitivity Sweep (`granularity` × `pim_bw_mult`)

| Workload | DRAM | `rank, 2x` | `rank, 4x` | `rank, 8x` | `bank_group, 4x` | `all_bank, 4x` | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `q_proj M=1` (24.5 MiB) | `ddr4_2ch` | 173.49 us | 89.89 us | **50.93 us** | 89.89 us | 85.73 us | **PIM internal-BW bound** (3.41x scale) |
| `q_proj M=1` (24.5 MiB) | `ddr5_4ch` | 94.71 us | 49.15 us | **26.37 us** | 49.15 us | 47.03 us | **PIM internal-BW bound** (3.59x scale) |
| `GQA-16K` (`M_eff=7`, 32 MiB) | `ddr4_2ch` | 483.01 us | 483.01 us | 483.01 us | 483.01 us | 483.01 us | **PIM MAC-compute roof** (128 GF/rank) |
| `GQA-16K` (`M_eff=7`, 32 MiB) | `ddr5_4ch` | 242.78 us | 242.78 us | 242.78 us | 242.78 us | 242.78 us | **PIM MAC-compute roof** (128 GF/rank) |

## 4. Exp 1B: Closed-Loop 2-Request Concurrent Overlap (ACE Prefill + DDR DIMM-PIM Decode)

### 4.1 Baseline Unblocked ACE (`kb0_km0`) + PIM Decode

| Case | ACE (us) | PIM (us) | Makespan (us) | Serial (us) | Ideal (us) | Speedup vs Serial | Row Conflicts | Host Pkts Blocked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_gqa16k_ddr4_2ch_same_rank` | 1300.66 | 515.17 | 1300.66 | 1227.94 | 744.92 | **0.94x** | 414 | 8922 |
| `pair_gqa16k_ddr4_2ch_cross_rank` | 1752.85 | 1004.31 | 1752.85 | 1227.94 | 744.92 | **0.70x** | 311 | 35560 |
| `pair_gqa16k_ddr4_2ch_cross_channel` | 1776.78 | 1001.87 | 1776.78 | 1227.94 | 744.92 | **0.69x** | 247 | 21528 |
| `pair_gqa16k_ddr4_2ch_isolated_channel` | 1138.24 | 965.65 | 1138.24 | 1227.94 | 744.92 | **1.08x** | **0** | **0** |
| `pair_gqa16k_ddr4_2ch_dual_row_buffer` | 808.32 | 512.91 | 808.32 | 1227.94 | 744.92 | **1.52x** | 0 | 0 |
| `pair_gqa16k_ddr5_4ch_same_rank` | 1140.97 | 268.30 | 1140.97 | 925.15 | 682.38 | **0.81x** | 629 | 7734 |
| `pair_gqa16k_ddr5_4ch_cross_rank` | 1193.83 | 511.77 | 1193.83 | 925.15 | 682.38 | **0.77x** | 314 | 10123 |
| `pair_gqa16k_ddr5_4ch_cross_channel` | 1252.49 | 511.55 | 1252.49 | 925.15 | 682.38 | **0.74x** | 353 | 7575 |
| `pair_gqa16k_ddr5_4ch_isolated_channel` | 766.66 | 485.17 | 766.66 | 925.15 | 682.38 | **1.21x** | **0** | **0** |
| `pair_gqa16k_ddr5_4ch_dual_row_buffer` | 766.46 | 265.62 | 766.46 | 925.15 | 682.38 | **1.21x** | 0 | 0 |
| `pair_qproj_ddr5_4ch_same_rank` | 812.64 | 66.18 | 812.64 | 731.53 | 682.38 | **0.90x** | 483 | 6739 |
| `pair_qproj_ddr5_4ch_isolated_channel` | 766.66 | 97.61 | 766.66 | 731.53 | 682.38 | **0.95x** | 0 | 0 |

### 4.2 Compiler Synergy: K-Blocked + Hardware-Fused `TCVTROWPS2BF16L/H` ACE (`kb512_km3`) + Channel Isolation

| Case (`ACE kb512_km3` + `GQA-16K PIM`) | ACE (us) | PIM (us) | Makespan (us) | Serial (us) | Speedup vs Serial | vs Naive `same_rank` | Row Conflicts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDR4-2ch `same_rank` (naive) | 1,131.33 | 514.77 | 1,131.33 | 1,071.67 | 0.95x | 1.00x | 436 (9,292 blk) |
| DDR4-2ch `isolated_channel` (1ch+1ch) | 743.16 | 965.65 | 965.65 | 1,071.67 | **1.11x** | **1.17x** | **0** |
| DDR5-4ch `same_rank` (naive) | 939.78 | 268.75 | 939.78 | 846.38 | 0.90x | 1.00x | 609 (6,811 blk) |
| **DDR5-4ch `isolated_channel` (2ch+2ch)** | **634.05** | **485.17** | **634.05** | **846.38** | **1.33x** | **1.48x** | **0** |

> **Key Compiler-Architecture Synergy**: K-blocking cuts ACE Prefill DRAM reads by 55–59%, reducing the channel-halving penalty on DDR5-4ch from **+12.4%** (`682 → 767 us`) down to **+5.0%** (`604 → 634 us`), which boosts pure-software compiler channel-isolated overlap speedup from **1.21x** to **1.33x** over serial (and **1.48x** over naive shared-DDR concurrency) with zero row-buffer conflicts and zero hardware changes.
