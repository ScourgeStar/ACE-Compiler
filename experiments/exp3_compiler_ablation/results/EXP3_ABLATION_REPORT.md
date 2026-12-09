# Exp 3 Report: 2x2 Compiler Mechanism Ablation & Cost-Model Residual Audit

All 24 binaries are compiled from the **exact same MLIR source** (`exp3_ablation_kernels.mlir`) by toggling real `ace-opt` pass flags (`channel-isolation`, `adaptive-channel-split`, `epoch-staged-kv`, `fuse-kv-epilogue`). Both gem5 physical DDR topology and guest scheduling policy are driven automatically by the compiler-emitted `ace.schedule_plan` (verified bit-exact at runtime).

## 1. 2x2 Compiler Mechanism Ablation Across 6 Serving Regimes

### R1: Single-User Long-Context (`DDR5-4ch, B=0, S=16384`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode C`, `0xf/0xf`, stg=`0` | `32` / `4` | 5842.6 | 5289.7 | 124.7 | 265 / 513 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode C`, `0xf/0xf`, stg=`0` | `64` / `0` | 5664.9 | 5112.0 | 0.7 | 269 / 515 | **1.03x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode C`, `0xf/0xf`, stg=`0` | `32` / `4` | 5842.6 | 5289.7 | 124.7 | 265 / 513 | **1.00x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode C`, `0xf/0xf`, stg=`0` | `64` / `0` | 5664.9 | 5112.0 | 0.7 | 269 / 515 | **1.03x** |

### R2: Light Multi-Request Fallback (`DDR5-4ch, B=1, S=1024`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode A`, `0xf/0xf`, stg=`0` | `32` / `2` | 4049.9 | 4049.5 | 137.9 | 369 / 1544 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode A`, `0xf/0xf`, stg=`0` | `64` / `0` | 3834.2 | 3833.8 | 0.5 | 348 / 1652 | **1.06x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode A`, `0x3/0xc`, stg=`0` | `32` / `2` | 3760.9 | 3760.5 | 135.1 | 0 / 0 | **1.08x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode A`, `0x3/0xc`, stg=`0` | `64` / `0` | 3621.3 | 3621.0 | 0.5 | 0 / 0 | **1.12x** |

### R3: Mid-Batch Mid-Context (`DDR5-4ch, B=2, S=4096`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode A`, `0xf/0xf`, stg=`0` | `32` / `2` | 4076.2 | 4075.6 | 134.2 | 430 / 1308 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode A`, `0xf/0xf`, stg=`0` | `64` / `0` | 3979.4 | 3979.0 | 0.5 | 462 / 1878 | **1.02x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode A`, `0x3/0xc`, stg=`0` | `32` / `2` | 3764.3 | 3763.9 | 135.9 | 0 / 0 | **1.08x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode A`, `0x3/0xc`, stg=`0` | `64` / `0` | 3626.1 | 3625.8 | 0.5 | 0 / 0 | **1.12x** |

### R4: Balanced Long-Context (`DDR5-4ch, B=4, S=16384`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode A`, `0xf/0xf`, stg=`0` | `32` / `2` | 5870.9 | 5870.5 | 143.7 | 382 / 1164 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode A`, `0xf/0xf`, stg=`0` | `64` / `0` | 5675.3 | 5675.0 | 0.5 | 379 / 978 | **1.03x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode A`, `0x3/0xc`, stg=`0` | `32` / `2` | 7059.9 | 7059.5 | 3438.6 | 130 / 140 | **0.83x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode A`, `0x3/0xc`, stg=`1` | `64` / `0` | 4117.1 | 3632.6 | 130.9 | 0 / 0 | **1.43x** |

### R5: Extreme PIM-Heavy (`DDR5-4ch, B=8, S=16384`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode A`, `0xf/0xf`, stg=`0` | `32` / `2` | 7933.1 | 7932.8 | 141.7 | 370 / 1185 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode A`, `0xf/0xf`, stg=`0` | `64` / `0` | 7587.6 | 7587.2 | 0.5 | 480 / 1490 | **1.05x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode A`, `0x1/0xe`, stg=`0` | `32` / `2` | 8805.7 | 8805.3 | 4676.7 | 72 / 147 | **0.90x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode A`, `0x1/0xe`, stg=`1` | `64` / `0` | 5436.7 | 4148.2 | 129.9 | 0 / 0 | **1.46x** |

### R6: Cross-Gen DDR4-2ch (`DDR4-2ch, B=2, S=16384`)
| Config | Compiler Plan (`Mode`, `Pre/PIM`, `Staged`) | `TCVT` ASM / Repacks | Makespan (us) | Prefill TTFT (us) | KV Handoff (us) | RowConf / HostBlk | vs `C0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | `Mode A`, `0x3/0x3`, stg=`0` | `32` / `2` | 5630.5 | 5630.1 | 125.7 | 367 / 3247 | **1.00x** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | `Mode A`, `0x3/0x3`, stg=`0` | `64` / `0` | 5493.1 | 5492.8 | 0.4 | 387 / 862 | **1.03x** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | `Mode A`, `0x1/0x2`, stg=`0` | `32` / `2` | 7364.5 | 7364.1 | 3372.3 | 69 / 138 | **0.76x** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | `Mode A`, `0x1/0x2`, stg=`1` | `64` / `0` | 4121.3 | 4000.1 | 121.2 | 0 / 0 | **1.37x** |

## 2. Mechanism Decomposition & Super-Additive Synergy (`C3` vs `C1` + `C2`)

| Regime | `C1` (+KV-Fusion) | `C2` (+Adaptive Split) | **`C3` (Full Compiler)** | Super-Additive Synergy `Δ = (S_C3-1) - [(S_C1-1)+(S_C2-1)]` |
| :--- | ---: | ---: | ---: | ---: |
| `r1_single_16k` | 1.03x | 1.00x | **1.03x** | **+0.0%** |
| `r2_fallback_b1_1k` | 1.06x | 1.08x | **1.12x** | **-1.5%** |
| `r3_mid_b2_4k` | 1.02x | 1.08x | **1.12x** | **+1.7%** |
| `r4_bal_b4_16k` | 1.03x | 0.83x | **1.43x** | **+56.0%** |
| `r5_heavy_b8_16k` | 1.05x | 0.90x | **1.46x** | **+51.3%** |
| `r6_ddr4_b2_16k` | 1.03x | 0.76x | **1.37x** | **+57.7%** |

## 3. Compiler Cost-Model Prediction Accuracy & Residual Margin (`ace.schedule_plan` vs gem5 O3)

| Regime (`C3`) | Compiler Plan | Predicted Makespan (us) | Measured O3 (us) | Signed Residual (us) | Abs Rel Error (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `r2_fallback_b1_1k` | `Mode A`, `0x3/0xc`, stg=`0` | 3627.8 | 3621.3 | -6.4 | 0.18% |
| `r3_mid_b2_4k` | `Mode A`, `0x3/0xc`, stg=`0` | 3627.8 | 3626.1 | -1.6 | 0.05% |
| `r4_bal_b4_16k` | `Mode A`, `0x3/0xc`, stg=`1` | 4044.7 | 4117.1 | +72.4 | 1.76% |
| `r5_heavy_b8_16k` | `Mode A`, `0x1/0xe`, stg=`1` | 5344.5 | 5436.7 | +92.2 | 1.70% |
| `r6_ddr4_b2_16k` | `Mode A`, `0x1/0x2`, stg=`1` | 4128.8 | 4121.3 | -7.5 | 0.18% |

- **Multi-Request Cost-Model MAPE**: **`0.77%`** (max relative residual **`1.76%`** / **`92.2 us`** across DDR5-4ch & DDR4-2ch).
- **Optimal Mode & Channel-Split Selection Accuracy**: **`6 / 6 (100%)`** (resolves dynamic-4ch `Mode C` on `R1`, zero-staging `Mode A 2+2` on `R2/R3` beating Serial `3640.5 -> 3621.3 us` via L2-eviction-horizon gating, Epoch-Staged `2+2` on `R4`, adaptive asymmetric `1+3` on `R5`, and DDR4 `1+1` on `R6`).
- **Residual Coverage**: Setting safety margin `ε = 1.8%` achieves **100% coverage** for SLO admission gating (`R_hat + Δ_hat + ε <= d`).

## 4. Mixed-Traffic Heterogeneous Serving Latency Distribution (DDR5-4ch, 100-Epoch Mix)

Traffic mix: 15% Single-User `16K` (`R1`), 15% Light `B=1, 1K` (`R2`), 20% Mid `B=2, 4K` (`R3`), 25% Balanced `B=4, 16K` (`R4`), 25% Heavy `B=8, 16K` (`R5`), evaluated directly from measured gem5 O3 latencies.

| Config | Mean Makespan (us) | p50 Makespan (us) | p95 Makespan (us) | p99 Makespan (us) | p95 Prefill TTFT (us) | Mean Speedup vs `C0` | p99 Tail Reduction vs `C0` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0` (Unfused KV + Unhinted `shared_ddr`) | 5750.1 | 5842.6 | 7933.1 | 7933.1 | 7932.8 | **1.00x** | **+0.0%** |
| `C1` (+`TCVTROWPS2BF16` KV-Fusion Only) | 5536.5 | 5664.9 | 7587.6 | 7587.6 | 7587.2 | **1.04x** | **-4.4%** |
| `C2` (+Profile/Adaptive Split Only, Unfused Direct KV) | 6159.8 | 5842.6 | 8805.7 | 8805.7 | 8805.3 | **0.93x** | **+11.0%** |
| **`C3` (Full `ACE-Compiler`: Fused + Epoch-Staged KV + Adaptive Split)** | 4506.6 | 4117.1 | 5664.9 | 5664.9 | 5112.0 | **1.28x** | **-28.6%** |
