# Exp 2 Report: Empirical Comparison of Heterogeneous Pipeline Modes (Mode A / B / C)

All workloads run real MLIR-compiled `V4_full_fused` x86 ACEv1 Prefill kernels (Qwen2.5-7B `kv_proj` + `dense_proj`, 2 layers) on gem5 O3 with native `AcePimDoorbell` MMIO async dispatch and single-simulation physical DDR channel isolation.

## 1. DDR5-4ch Multi-Request Regimes (Mode A vs Mode B vs Serial vs Shared DDR vs Adaptive Split)

### Regime 1: Low-Batch Short-Context (`B=1, S=1024` — Fallback Boundary Test)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 3640.5 | 3537.4 | 3640.4 | 3537.2 | 101.6 | 9 / 0 | **1.00x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 3799.6 | 3799.2 | 104.7 | 3797.8 | 0.1 | 384 / 1512 | **0.96x** |
| `Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`) | 3631.2 | 3630.8 | 192.1 | 3629.5 | 0.1 | 0 / 0 | **1.00x** |
| `Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers) | 4557.6 | 4557.5 | 4557.5 | 4555.1 | 0.2 | 0 / 0 | **0.80x** |

### Regime 2: Mid-Batch Mid-Context (`B=2, S=4096`)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 3859.2 | 3537.4 | 3859.1 | 3537.2 | 320.4 | 9 / 0 | **1.00x** |
| `CPU-Only ACE` (no PIM baseline) | 8835.5 | 3539.7 | 8835.4 | 8835.1 | 0.0 | 0 / 0 | **0.44x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 3959.5 | 3959.1 | 325.5 | 3957.7 | 0.1 | 438 / 1080 | **0.97x** |
| `Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`) | 3631.2 | 3630.8 | 613.0 | 3629.5 | 0.1 | 0 / 0 | **1.06x** |
| `Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers) | 4555.4 | 4555.3 | 4555.3 | 4551.6 | 0.4 | 0 / 0 | **0.85x** |

### Regime 3: High-Batch Mid-Context (`B=4, S=4096`)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 4152.8 | 3537.4 | 4152.6 | 3537.2 | 613.9 | 9 / 0 | **1.00x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 4198.5 | 4198.0 | 619.5 | 4196.6 | 0.1 | 407 / 1328 | **0.99x** |
| `Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`) | 3645.2 | 3644.9 | 1198.7 | 3643.6 | 0.1 | 69 / 2181 | **1.14x** |
| `Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers) | 4555.4 | 4555.3 | 4555.3 | 4551.6 | 0.4 | 0 / 0 | **0.91x** |

### Regime 4: Mid-Batch Long-Context (`B=2, S=16384` — Cross-Pool KV Stall & Balance Point)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 4556.8 | 3537.1 | 4556.7 | 3536.8 | 1018.1 | 5 / 0 | **1.00x** |
| `CPU-Only ACE` (no PIM baseline) | 17852.3 | 3540.7 | 17852.2 | 17851.9 | 0.0 | 0 / 0 | **0.26x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 4632.9 | 4632.5 | 1023.6 | 4631.1 | 0.1 | 438 / 1331 | **0.98x** |
| `Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`) | 3810.3 | 3809.9 | 2013.0 | 3808.6 | 0.1 | 57 / 2368 | **1.20x** |
| **`Mode A (iso 2ch+2ch, Epoch-Staged KV)`** (`0x3`/`0xC`) | 3752.6 | 3622.3 | 2009.1 | 3620.7 | 0.1 | 0 / 0 | **1.21x** |
| `Mode A (iso 1ch+3ch, direct KV)` (`0x1`/`0xE`) | 4348.7 | 4348.3 | 1355.8 | 4347.0 | 0.1 | 84 / 2048 | **1.05x** |
| `Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers) | 4635.6 | 4635.5 | 4635.5 | 4631.7 | 0.4 | 105 / 4239 | **0.98x** |
| `Mode A (dual_row_buffer)` (HW upper bound) | 3684.6 | 3684.3 | 1022.6 | 3682.9 | 0.1 | 0 / 0 | **1.24x** |

### Regime 5: High-Batch Long-Context (`B=4, S=16384` — 1:1 ACE/PIM Crossover)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 5548.0 | 3537.1 | 5547.9 | 3536.8 | 2009.4 | 4 / 0 | **1.00x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 5633.3 | 5632.9 | 2016.8 | 5631.5 | 0.1 | 499 / 1094 | **0.98x** |
| `Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`) | 4463.2 | 4462.8 | 3994.5 | 4461.5 | 0.1 | 128 / 4503 | **1.24x** |
| **`Mode A (iso 2ch+2ch, Epoch-Staged KV)`** (`0x3`/`0xC`) | 4116.3 | 3622.3 | 3986.7 | 3620.7 | 364.4 | 0 / 0 | **1.35x** |
| `Mode A (iso 1ch+3ch, direct KV)` (`0x1`/`0xE`) | 4641.2 | 4640.9 | 2676.4 | 4639.6 | 0.1 | 83 / 2170 | **1.20x** |
| **`Mode A (adaptive 1ch+3ch, Epoch-Staged KV)`** (`0x1`/`0xE`) | 4264.0 | 4132.7 | 2669.5 | 4131.0 | 0.1 | 0 / 0 | **1.30x** |
| `Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers) | 4832.0 | 4831.9 | 4831.9 | 4828.2 | 0.4 | 92 / 3706 | **1.15x** |
| `Mode A (dual_row_buffer)` (HW upper bound) | 3616.8 | 3616.4 | 2014.9 | 3615.0 | 0.1 | 0 / 0 | **1.53x** |

### Regime 6: Extreme PIM-Heavy (`B=8, S=16384` — Adaptive Asymmetric `1ch+3ch` Proof)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (4ch full, no overlap) | 7519.1 | 3528.8 | 7519.1 | 3528.4 | 3989.1 | 3 / 0 | **1.00x** |
| `Mode A (shared_ddr)` (naive unisolated 4ch) | 7621.3 | 7620.9 | 3996.5 | 7619.4 | 0.1 | 452 / 1328 | **0.99x** |
| **`Mode A (iso 2ch+2ch, Epoch-Staged KV)`** (`0x3`/`0xC`) | 8071.5 | 3622.3 | 7941.9 | 3620.7 | 4319.6 | 0 / 0 | **0.93x** |
| **`Mode A (adaptive 1ch+3ch, Epoch-Staged KV)`** (`0x1`/`0xE`) | 5436.7 | 4132.7 | 5307.4 | 4131.0 | 1174.6 | 0 / 0 | **1.38x** |
| `Mode A (dual_row_buffer)` (HW upper bound) | 3994.9 | 3415.7 | 3994.4 | 3414.2 | 578.9 | 0 / 0 | **1.88x** |

## 2. Single-User Long-Context Mode C Ablation (DDR5-4ch, `B=1`, Chunked Prefill + Zero-Repack KV Handoff + 1st Decode Token)
| Context `S_prefix` | Policy | Total Latency (us) | Prefill TTFT (us) | Barrier Wait (us) | RowConf / HostBlk | vs Unfused / Shared |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 4096 | `Mode C (unfused KV repack, static iso 2+2)` | 5395.8 | 5014.4 | 625.4 | 0 / 0 | **1.00x** |
| 4096 | `Mode C (fused TCVT, static iso 2+2)` | 5198.0 | 4816.6 | 625.4 | 0 / 0 | **1.04x** |
| 4096 | **`Mode C (fused TCVT, dynamic 4ch)`** | 4671.2 | 4470.2 | 328.2 | 265 / 401 | **1.16x** |
| 16384 | `Mode C (unfused KV repack, static iso 2+2)` | 6956.9 | 5877.2 | 2022.1 | 21 / 12 | **1.00x** |
| 16384 | `Mode C (fused TCVT, static iso 2+2)` | 6706.0 | 5626.3 | 2022.1 | 24 / 1526 | **1.04x** |
| 16384 | `Mode C (unfused KV repack, dynamic 4ch)` | 5940.1 | 5386.7 | 1029.0 | 283 / 648 | **1.17x** |
| 16384 | **`Mode C (fused TCVT, dynamic 4ch)`** | 5722.2 | 5168.8 | 1029.0 | 281 / 195 | **1.22x** |

## 3. DDR4-2ch Cross-Generation Validation (`1ch` Prefill `0x1` + `1ch` PIM `0x2`)

### DDR4-2ch (`B=2, S=16384`)
| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Serial-Hetero` (2ch full) | 5486.5 | 3477.1 | 5486.4 | 3476.9 | 2008.1 | 16 / 0 | **1.00x** |
| `Mode A (shared_ddr)` (unisolated 2ch) | 5491.4 | 5490.7 | 2018.4 | 5489.4 | 0.1 | 406 / 1515 | **1.00x** |
| `Mode A (iso 1ch+1ch, direct KV)` (`0x1`/`0x2`) | 4996.3 | 4995.9 | 4001.9 | 4994.6 | 0.1 | 64 / 5306 | **1.10x** |
| **`Mode A (iso 1ch+1ch, Epoch-Staged KV)`** (`0x1`/`0x2`) | 4112.5 | 3988.2 | 3991.3 | 3986.6 | 3.2 | 0 / 0 | **1.33x** |
| `Mode B (isolated 1ch+1ch)` (Sub-Batch `2L` barriers) | 6494.6 | 6494.5 | 6494.5 | 6490.1 | 0.4 | 47 / 5101 | **0.84x** |

## 4. Hardware Verification of Channel Isolation & Cross-Pool KV Writeback Backpressure Fix
| Case | Per-Channel DRAM Read (KiB) | Per-Channel DRAM Write (KiB) | Row Conflicts | Host Pkts Blocked |
| :--- | :--- | :--- | ---: | ---: |
| `ddr5_b2_s16384_modeA_shared` | `[6799, 6809, 6798, 6800]` | `[1193, 1201, 1201, 1194]` | 438 | 1331 |
| `ddr5_b2_s16384_modeA_iso22` | `[13601, 13612, 0, 0]` | `[2328, 2329, 64, 64]` | 57 | 2368 |
| `ddr5_b2_s16384_modeA_staged_iso22` | `[13661, 13668, 64, 64]` | `[2406, 2405, 0, 0]` | 0 | 0 |
| `ddr5_b4_s16384_modeA_iso22` | `[13600, 13611, 0, 0]` | `[2327, 2329, 64, 64]` | 128 | 4503 |
| `ddr5_b4_s16384_modeA_staged_iso22` | `[13661, 13668, 64, 64]` | `[2406, 2405, 0, 0]` | 0 | 0 |
| `ddr5_b4_s16384_modeA_iso13` | `[27209, 0, 0, 0]` | `[4654, 0, 128, 0]` | 83 | 2170 |
| `ddr5_b4_s16384_modeA_staged_iso13` | `[27329, 0, 128, 0]` | `[4812, 0, 0, 0]` | 0 | 0 |
| `ddr5_b8_s16384_modeA_staged_iso13` | `[27329, 0, 128, 0]` | `[4812, 0, 0, 0]` | 0 | 0 |
| `ddr4_b2_s16384_modeA_shared` | `[13599, 13610]` | `[2396, 2396]` | 406 | 1515 |
| `ddr4_b2_s16384_modeA_iso11` | `[27209, 0]` | `[4654, 128]` | 64 | 5306 |
| `ddr4_b2_s16384_modeA_staged_iso11` | `[27331, 128]` | `[4813, 0]` | 0 | 0 |
