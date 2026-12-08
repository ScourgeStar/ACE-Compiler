# Pillar 1 Controlled Ablation Report: ACE Codegen, Fusion & Instruction Scheduling

## Suite A: Dynamic On-Demand Packing (DDR5-4ch, M=64, N=512, K=512, Row-Major A & W)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_scalar` (Scalar on-demand pack, unscheduled) | 699.0 | 48.0 | 0.80 | 1.12M | 34.7% | 88.4% | 674 / 548 | **1.00x** |
| `V1_tilemovcol` (+ACE `TILEMOVCOL+TILEMOVROW` + Pad) | 266.0 | 126.1 | 0.39 | 0.20M | 2.5% | 81.4% | 706 / 556 | **2.63x** |
| `V3_swp_pf` (+2x K-Unroll SWP + Interleave + `PREFETCH_T0`) | 271.0 | 123.8 | 0.36 | 0.19M | 2.3% | 81.4% | 707 / 557 | **2.58x** |

## Suite B: Qwen2.5-7B `kv_proj` Serving Mode 5-Step Ablation (DDR5-4ch, M=64, N=512, K=3584, Offline VNNI-2 W + Dynamic A)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_base` (Scalar A pack, unpadded, unscheduled, FP32) | 1537.0 | 152.8 | 0.45 | 1.40M | 13.2% | 74.5% | 4894 / 1051 | **1.00x** |
| `V1_tilepack_cache` (+`TILEMOVCOL` A pack + AntiAlias Pad + Snake) | 688.0 | 341.4 | 0.54 | 0.74M | 1.5% | 68.5% | 4634 / 807 | **2.23x** |
| `V2_swp_interleave` (+2x K-Unroll SWP & Load/TOP Interleave) | 686.0 | 342.4 | 0.47 | 0.64M | 1.8% | 68.4% | 4635 / 806 | **2.24x** |
| `V3_swp_prefetch` (+Distance-Aware `PREFETCH_T0`, pfDist=8) | 650.0 | 361.4 | 0.71 | 0.93M | 20.2% | 68.4% | 4638 / 807 | **2.36x** |
| `V3_unfused_repack` (V3 + separate host PIM KV repack) | 755.0 | 311.1 | 1.05 | 1.59M | 31.0% | 68.2% | 4752 / 825 | **2.04x** |
| **`V4_full_fused`** (+`TCVTROWPS2BF16L/H+VORPS` Direct PIM KV) | 649.0 | 361.9 | 0.74 | 0.96M | 26.8% | 68.4% | 4640 / 840 | **2.37x** |

## Suite C: ACE-Specific General Linear Operator Fusion (DDR5-4ch, M=64, N=512, K=1024)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Linear+Bias+Res->BF16` Unfused (GEMM + host add/cvt) | 374.0 | 179.4 | 1.39 | 1.04M | 57.4% | 64.7% | 1602 / 426 | **1.00x** |
| **`Linear+Bias+Res->BF16` ACE Fused** (`TILEMOVROW` seed + `TCVTROWPS2BF16`) | 230.0 | 291.8 | 0.59 | 0.27M | 27.3% | 65.3% | 1463 / 407 | **1.63x** |
| `Linear+Bias+Res+ReLU` Unfused (GEMM + host add/relu) | 467.0 | 143.7 | 0.63 | 0.59M | 56.1% | 64.9% | 1524 / 412 | **1.00x** |
| **`Linear+Bias+Res+ReLU` ACE Fused** (`TILEMOVROW` seed + AVX10.2 `VMINMAXPS`) | 235.0 | 285.6 | 0.58 | 0.27M | 24.6% | 65.4% | 1461 / 381 | **1.99x** |

## Suite A: Dynamic On-Demand Packing (DDR4-2ch, M=64, N=512, K=512, Row-Major A & W)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_scalar` (Scalar on-demand pack, unscheduled) | 692.0 | 48.5 | 0.81 | 1.12M | 35.1% | 88.4% | 674 / 548 | **1.00x** |
| `V1_tilemovcol` (+ACE `TILEMOVCOL+TILEMOVROW` + Pad) | 261.0 | 128.6 | 0.39 | 0.20M | 2.5% | 81.3% | 706 / 556 | **2.65x** |
| `V3_swp_pf` (+2x K-Unroll SWP + Interleave + `PREFETCH_T0`) | 267.0 | 125.7 | 0.37 | 0.19M | 2.3% | 81.4% | 707 / 557 | **2.59x** |

## Suite B: Qwen2.5-7B `kv_proj` Serving Mode 5-Step Ablation (DDR4-2ch, M=64, N=512, K=3584, Offline VNNI-2 W + Dynamic A)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_base` (Scalar A pack, unpadded, unscheduled, FP32) | 1532.0 | 153.3 | 0.46 | 1.40M | 13.6% | 74.5% | 4894 / 1051 | **1.00x** |
| `V1_tilepack_cache` (+`TILEMOVCOL` A pack + AntiAlias Pad + Snake) | 677.0 | 346.9 | 0.55 | 0.74M | 1.6% | 68.4% | 4635 / 808 | **2.26x** |
| `V2_swp_interleave` (+2x K-Unroll SWP & Load/TOP Interleave) | 678.0 | 346.4 | 0.47 | 0.64M | 2.0% | 68.4% | 4636 / 807 | **2.26x** |
| `V3_swp_prefetch` (+Distance-Aware `PREFETCH_T0`, pfDist=8) | 643.0 | 365.3 | 0.72 | 0.93M | 20.3% | 68.4% | 4639 / 808 | **2.38x** |
| `V3_unfused_repack` (V3 + separate host PIM KV repack) | 744.0 | 315.7 | 1.07 | 1.59M | 31.1% | 68.2% | 4753 / 825 | **2.06x** |
| **`V4_full_fused`** (+`TCVTROWPS2BF16L/H+VORPS` Direct PIM KV) | 640.0 | 367.0 | 0.75 | 0.96M | 26.9% | 68.4% | 4640 / 840 | **2.39x** |

## Suite C: ACE-Specific General Linear Operator Fusion (DDR4-2ch, M=64, N=512, K=1024)
| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Linear+Bias+Res->BF16` Unfused (GEMM + host add/cvt) | 363.0 | 184.9 | 1.43 | 1.04M | 57.6% | 64.7% | 1602 / 426 | **1.00x** |
| **`Linear+Bias+Res->BF16` ACE Fused** (`TILEMOVROW` seed + `TCVTROWPS2BF16`) | 226.0 | 296.9 | 0.60 | 0.27M | 27.4% | 65.3% | 1463 / 407 | **1.61x** |
| `Linear+Bias+Res+ReLU` Unfused (GEMM + host add/relu) | 449.0 | 149.5 | 0.66 | 0.59M | 56.3% | 64.9% | 1524 / 413 | **1.00x** |
| **`Linear+Bias+Res+ReLU` ACE Fused** (`TILEMOVROW` seed + AVX10.2 `VMINMAXPS`) | 230.0 | 291.8 | 0.60 | 0.27M | 24.6% | 65.4% | 1461 / 381 | **1.95x** |
