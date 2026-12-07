# Exp 1 Calibration Report: x86 ACE Prefill + DDR DIMM-PIM Decode

## 1. Exp 1A: CPU ACE O3 Calibration (Qwen2.5-7B Real Shapes)

| Case | DRAM | M | ROI Cycles | ROI (us) | GFLOP/s | DRAM Rd (KiB) | DRAM Wr (KiB) | Eff BW (GB/s) | Row Hit |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kv_handoff_ddr4_2ch_m64_km1` | `ddr4_2ch` | 64 | 1,734,183 | 867.00 | 270.9 | 10,944.4 | 634.0 | 13.68 | 92.6% |
| `kv_handoff_ddr4_2ch_m64_km2` | `ddr4_2ch` | 64 | 1,615,828 | 808.00 | 290.7 | 10,826.0 | 695.9 | 14.60 | 92.7% |
| `kv_handoff_ddr5_4ch_m64_km1` | `ddr5_4ch` | 64 | 1,620,229 | 810.00 | 290.0 | 10,944.2 | 634.0 | 14.64 | 92.1% |
| `kv_handoff_ddr5_4ch_m64_km2` | `ddr5_4ch` | 64 | 1,493,327 | 747.00 | 314.4 | 10,825.9 | 695.9 | 15.79 | 92.2% |
| `kv_proj_ddr4_2ch_m16_km0` | `ddr4_2ch` | 16 | 591,265 | 296.00 | 198.4 | 4,035.4 | 536.6 | 15.82 | 92.8% |
| `kv_proj_ddr4_2ch_m1_km0` | `ddr4_2ch` | 1 | 588,237 | 294.00 | 12.5 | 4,035.4 | 536.8 | 15.92 | 92.9% |
| `kv_proj_ddr4_2ch_m32_km0` | `ddr4_2ch` | 32 | 767,566 | 384.00 | 305.8 | 5,380.4 | 569.2 | 15.87 | 92.6% |
| `kv_proj_ddr4_2ch_m4_km0` | `ddr4_2ch` | 4 | 589,676 | 295.00 | 49.8 | 4,035.2 | 536.4 | 15.87 | 92.9% |
| `kv_proj_ddr4_2ch_m64_km0` | `ddr4_2ch` | 64 | 1,489,846 | 745.00 | 315.3 | 10,759.4 | 634.3 | 15.66 | 92.7% |
| `kv_proj_ddr5_4ch_m16_km0` | `ddr5_4ch` | 16 | 530,621 | 265.00 | 221.6 | 4,035.4 | 536.7 | 17.67 | 92.7% |
| `kv_proj_ddr5_4ch_m1_km0` | `ddr5_4ch` | 1 | 529,634 | 265.00 | 13.8 | 4,035.4 | 536.6 | 17.67 | 92.7% |
| `kv_proj_ddr5_4ch_m32_km0` | `ddr5_4ch` | 32 | 700,013 | 350.00 | 335.5 | 5,380.6 | 569.0 | 17.41 | 92.0% |
| `kv_proj_ddr5_4ch_m4_km0` | `ddr5_4ch` | 4 | 526,430 | 263.00 | 55.8 | 4,035.4 | 536.8 | 17.80 | 92.7% |
| `kv_proj_ddr5_4ch_m64_km0` | `ddr5_4ch` | 64 | 1,364,750 | 682.00 | 344.4 | 10,759.3 | 634.0 | 17.11 | 92.3% |
| `libxsmm_kv_ddr4_2ch_m1` | `ddr4_2ch` | 1 | 7,075,421 | 3538.00 | 1.0 | 7,196.9 | 513.6 | 2.23 | 87.1% |
| `libxsmm_kv_ddr4_2ch_m16` | `ddr4_2ch` | 16 | 83,900,358 | 41950.00 | 1.4 | 43,453.2 | 541.5 | 1.07 | 86.1% |
| `q_proj_ddr4_2ch_m16_km0` | `ddr4_2ch` | 16 | 3,925,868 | 1963.00 | 209.4 | 28,233.8 | 731.5 | 15.11 | 92.9% |
| `q_proj_ddr4_2ch_m1_km0` | `ddr4_2ch` | 1 | 3,925,713 | 1963.00 | 13.1 | 28,233.8 | 731.7 | 15.11 | 92.9% |
| `q_proj_ddr4_2ch_m64_km0` | `ddr4_2ch` | 64 | 10,279,676 | 5140.00 | 319.9 | 75,302.4 | 1,414.2 | 15.28 | 92.7% |

## 2. Exp 1B: Solo DDR DIMM-PIM Decode Calibration

| Case | DRAM | Matrix/KV (MiB) | PIM Latency (us) | Eff PIM BW (GB/s) | CA Bus Cmds | DQ Transfer (KiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `pim_solo_gqa_ddr4_2ch_S1024` | `ddr4_2ch` | 2.00 | 30.54 | 68.66 | 8 | 3.7 |
| `pim_solo_gqa_ddr4_2ch_S128` | `ddr4_2ch` | 0.25 | 4.15 | 63.20 | 8 | 0.7 |
| `pim_solo_gqa_ddr4_2ch_S16384` | `ddr4_2ch` | 32.00 | 483.01 | 69.47 | 64 | 56.2 |
| `pim_solo_gqa_ddr4_2ch_S4096` | `ddr4_2ch` | 8.00 | 121.04 | 69.31 | 16 | 14.2 |
| `pim_solo_gqa_ddr5_4ch_S1024` | `ddr5_4ch` | 2.00 | 15.54 | 134.99 | 16 | 3.9 |
| `pim_solo_gqa_ddr5_4ch_S128` | `ddr5_4ch` | 0.25 | 2.28 | 114.98 | 16 | 0.9 |
| `pim_solo_gqa_ddr5_4ch_S16384` | `ddr5_4ch` | 32.00 | 242.78 | 138.21 | 64 | 56.4 |
| `pim_solo_gqa_ddr5_4ch_S4096` | `ddr5_4ch` | 8.00 | 60.98 | 137.55 | 16 | 14.4 |
| `pim_solo_kvproj_ddr4_2ch_m1` | `ddr4_2ch` | 3.50 | 13.41 | 273.77 | 8 | 0.9 |
| `pim_solo_kvproj_ddr5_4ch_m1` | `ddr5_4ch` | 3.50 | 7.61 | 481.98 | 16 | 1.8 |
| `pim_solo_qproj_ddr4_2ch_m1` | `ddr4_2ch` | 24.50 | 89.89 | 285.78 | 32 | 0.5 |
| `pim_solo_qproj_ddr5_4ch_m1` | `ddr5_4ch` | 24.50 | 49.15 | 522.66 | 32 | 1.0 |

## 3. Exp 1B: Closed-Loop 2-Request Concurrent Overlap (ACE Prefill + DDR DIMM-PIM Decode)

| Case | ACE (us) | PIM (us) | Makespan (us) | Serial (us) | Ideal (us) | Speedup vs Serial | Row Conflicts | Host Pkts Blocked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_qproj_ddr4_2ch_same_rank` | 863.16 | 106.70 | 863.16 | 834.82 | 744.92 | **0.97x** | 153 | 7036 |
| `pair_qproj_ddr4_2ch_cross_rank` | 943.10 | 205.48 | 943.10 | 834.82 | 744.92 | **0.89x** | 295 | 27226 |
| `pair_qproj_ddr4_2ch_cross_channel` | 983.67 | 199.60 | 983.67 | 834.82 | 744.92 | **0.85x** | 93 | 5171 |
| `pair_qproj_ddr4_2ch_dual_row_buffer` | 783.93 | 110.66 | 783.93 | 834.82 | 744.92 | **1.06x** | 0 | 0 |
| `pair_qproj_ddr4_2ch_isolated_channel` | 1138.24 | 179.13 | 1138.24 | 834.82 | 744.92 | **0.73x** | 0 | 0 |
| `pair_gqa16k_ddr4_2ch_same_rank` | 1300.66 | 515.17 | 1300.66 | 1227.94 | 744.92 | **0.94x** | 414 | 8922 |
| `pair_gqa16k_ddr4_2ch_cross_rank` | 1752.85 | 1004.31 | 1752.85 | 1227.94 | 744.92 | **0.70x** | 311 | 35560 |
| `pair_gqa16k_ddr4_2ch_cross_channel` | 1776.78 | 1001.87 | 1776.78 | 1227.94 | 744.92 | **0.69x** | 247 | 21528 |
| `pair_gqa16k_ddr4_2ch_dual_row_buffer` | 808.32 | 512.91 | 808.32 | 1227.94 | 744.92 | **1.52x** | 0 | 0 |
| `pair_gqa16k_ddr4_2ch_isolated_channel` | 1138.24 | 965.65 | 1138.24 | 1227.94 | 744.92 | **1.08x** | 0 | 0 |
| `pair_qproj_ddr5_4ch_same_rank` | 812.64 | 66.18 | 812.64 | 731.53 | 682.38 | **0.90x** | 483 | 6739 |
| `pair_qproj_ddr5_4ch_cross_rank` | 933.65 | 118.17 | 933.65 | 731.53 | 682.38 | **0.78x** | 413 | 11667 |
| `pair_qproj_ddr5_4ch_cross_channel` | 931.83 | 115.46 | 931.83 | 731.53 | 682.38 | **0.79x** | 292 | 5237 |
| `pair_qproj_ddr5_4ch_dual_row_buffer` | 759.94 | 65.89 | 759.94 | 731.53 | 682.38 | **0.96x** | 0 | 0 |
| `pair_qproj_ddr5_4ch_isolated_channel` | 766.66 | 97.61 | 766.66 | 731.53 | 682.38 | **0.95x** | 0 | 0 |
| `pair_gqa16k_ddr5_4ch_same_rank` | 1140.97 | 268.30 | 1140.97 | 925.15 | 682.38 | **0.81x** | 629 | 7734 |
| `pair_gqa16k_ddr5_4ch_cross_rank` | 1193.83 | 511.77 | 1193.83 | 925.15 | 682.38 | **0.77x** | 314 | 10123 |
| `pair_gqa16k_ddr5_4ch_cross_channel` | 1252.49 | 511.55 | 1252.49 | 925.15 | 682.38 | **0.74x** | 353 | 7575 |
| `pair_gqa16k_ddr5_4ch_dual_row_buffer` | 766.46 | 265.62 | 766.46 | 925.15 | 682.38 | **1.21x** | 0 | 0 |
| `pair_gqa16k_ddr5_4ch_isolated_channel` | 766.66 | 485.17 | 766.66 | 925.15 | 682.38 | **1.21x** | 0 | 0 |

