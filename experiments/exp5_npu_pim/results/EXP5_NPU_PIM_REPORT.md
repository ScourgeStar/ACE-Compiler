# Exp 5: CPU/NPU + DDR/LPDDR-PIM 3-Engine Heterogeneous Parallelism Report

Extends `ACE-Compiler` additively beyond x86 ACE to **Unified-Memory Integrated NPU + LPDDR5X-8ch / DDR5-4ch PIM** and **Discrete PCIe Gen5 / CXL 3.0 NPU + Host DDR5-PIM**, verified end-to-end across **MLIR FileCheck (`ace-opt`)**, **Intel SDE Gate 1D**, **18 cycle-accurate gem5 O3 Patch 0009 (`AceNpuAccelerator` DmaDevice) runs**, and **17,319 official Microsoft Azure holdout requests**.

## 1. Real Cycle-Accurate gem5 O3 3-Engine Runs (`AceNpuAccelerator` DmaDevice + `LPDDR5-8ch` / `DDR5-4ch`)

### 1A. Unified-Memory Integrated NPU (8 TF) + `LPDDR5X-6400 8ch` (102.4 GB/s AI PC / SoC) — Unscaled `Qwen2.5-7B`

| Configuration | Makespan (us) | Full-Model Proj (ms) | CPU AVX10 (us) | NPU Busy (us) | DMA Stall (us) | Decode End (us) | KV Pub (us) | RowConf/HostBlk | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=32, 16K` — `Serial 3-Engine` (8ch) | 38503.4 | 1078.10 | 5458.0 | 10649.8 | 6917.1 | 38500.6 | 0.3 | 14/0 | **1.00x** |
| `B=32, 16K` — `Shared Unisolated` (8ch, Direct DMA) | 36493.0 | 1021.80 | 27709.3 | 13091.4 | 9358.7 | 22392.8 | 0.2 | 487/0 | **1.06x** |
| `B=32, 16K` — `Iso 4+4 Direct KV DMA` (Backpressure) | 44558.7 | 1247.64 | 6067.1 | 19714.5 | 15981.8 | 44556.2 | 0.2 | 28/0 | **0.86x** |
| `B=32, 16K` — `Iso 4+4 Epoch-Staged DMA` | 44564.3 | 1247.80 | 6057.6 | 19560.8 | 15820.3 | 44553.2 | 8.4 | 0/0 | **0.86x** |
| `B=32, 16K` — `Iso 4+4 Zero-Copy Ping-Pong` (Static Half-Half) | 44556.2 | 1247.57 | 6054.8 | 19513.4 | 15780.7 | 44553.2 | 0.3 | 0/0 | **0.86x** |
| **`B=32, 16K` — `Adaptive 2+6 Ping-Pong` (3-Engine Optimal)** | 29777.9 | 833.78 | 6932.8 | 26214.0 | 22481.3 | 29775.1 | 0.2 | 0/0 | **1.29x** |
| `B=32, 16K` — `Extreme 1+7 Ping-Pong` (NPU DMA Starved) | 45223.7 | 1266.26 | 8541.0 | 44844.3 | 41111.5 | 25553.1 | 0.2 | 0/0 | **0.85x** |
| `B=16, 16K` — `Serial 3-Engine` (8ch) | 27321.9 | 765.01 | 5458.0 | 10649.8 | 6917.1 | 27319.1 | 0.3 | 14/0 | **1.00x** |
| **`B=16, 16K` — `Iso 4+4 Ping-Pong` (3-Engine Optimal)** | 22291.1 | 624.15 | 6054.8 | 19513.4 | 15780.7 | 22288.3 | 0.3 | 0/0 | **1.23x** |

### 1B. Server `DDR5-4ch`: Integrated NPU (8 TF) vs Discrete PCIe Gen5 (32 GB/s) & CXL 3.0 (64 GB/s) NPU — `Qwen2.5-7B` (`B=32, 16K`)

| Configuration | Makespan (us) | Full-Model Proj (ms) | CPU AVX10 (us) | NPU Busy (us) | DMA Stall (us) | Decode End (us) | KV Pub (us) | RowConf/HostBlk | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Integrated NPU` — `Serial 3-Engine` (DDR5-4ch) | 39656.8 | 1110.39 | 4549.9 | 12939.0 | 9206.3 | 39654.3 | 0.2 | 3/4 | **1.00x** |
| `Integrated NPU` — `Shared Unisolated` (DDR5-4ch) | 38239.4 | 1070.70 | 26914.3 | 15354.0 | 11621.3 | 22167.8 | 0.2 | 396/2199 | **1.04x** |
| `Integrated NPU` — `Iso 2+2 Ping-Pong` (Static Half-Half) | 44192.1 | 1237.38 | 4822.9 | 23366.1 | 19633.3 | 44189.7 | 0.2 | 0/0 | **0.90x** |
| **`Integrated NPU` — `Adaptive 1+3 Ping-Pong` (3-Engine Optimal)** | 35703.9 | 999.71 | 5345.6 | 35412.4 | 31679.7 | 29501.7 | 0.2 | 0/0 | **1.11x** |
| **`Discrete PCIe Gen5 NPU` (16 TF, 32 GB/s) + 3ch Host PIM** | 29512.9 | 826.36 | 5034.5 | 1877.0 | 0.0 | 29501.7 | 9.3 | 0/0 | **1.34x** |
| **`Discrete CXL 3.0 NPU` (16 TF, 64 GB/s) + 3ch Host PIM** | 29512.9 | 826.36 | 5034.5 | 1877.0 | 0.0 | 29501.7 | 9.3 | 0/0 | **1.34x** |

### 1C. Sparse MoE Generalization (`Mixtral-8x7B`, Top-2) on Integrated NPU + `LPDDR5X-8ch` (`B=32, 16K`)

| Configuration | Makespan (us) | Full-Model Proj (ms) | CPU AVX10 (us) | NPU Busy (us) | DMA Stall (us) | Decode End (us) | KV Pub (us) | RowConf/HostBlk | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mixtral B=32, 16K` — `Serial 3-Engine` (8ch) | 59609.3 | 1907.50 | 7683.6 | 17937.4 | 11625.2 | 59606.0 | 0.3 | 13/0 | **1.00x** |
| `Mixtral B=32, 16K` — `Iso 4+4 Ping-Pong` (Static Half-Half) | 67860.8 | 2171.54 | 8435.7 | 33312.8 | 27000.5 | 67857.8 | 0.3 | 0/0 | **0.88x** |
| **`Mixtral B=32, 16K` — `Adaptive 2+6 Ping-Pong` (3-Engine Optimal)** | 45274.4 | 1448.78 | 9757.9 | 44369.9 | 38057.7 | 45271.7 | 0.2 | 0/0 | **1.32x** |

## 2. Cross-Architecture Open-Loop Serving Replay (17,319 Official Azure Holdout Requests)

### 2A. `Qwen2.5-7B` on `Azure-Conv` (10,000 Holdout Reqs, SLO: TTFT <= 6.0s, TPOT <= 120ms)

| Platform | `Host-Only` Peak | `Serial 3E` Peak | `Static 2E` Peak | **`ACE-Compiler 3E` Peak** | vs Host-Only | vs Serial | ACE p95 TPOT (ms) | `Shared` Unsafe% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| x86 ACE (16-Core) + DDR5-4ch PIM | 0.034 | 0.099 | 0.126 | **0.128** | **3.74x** | **1.30x** | 63.8 | 5.4% |
| CPU + Integrated NPU (32 TF) + LPDDR5X-8ch PIM | 0.000 | 0.147 | 0.238 | **0.274** | **N/A (0% SLO)** | **1.87x** | 69.3 | 9.2% |
| CPU + Integrated NPU (48 TF) + DDR5-4ch PIM | 0.202 | 0.237 | 0.358 | **0.377** | **1.87x** | **1.59x** | 55.6 | 20.7% |
| CPU + Discrete PCIe5 NPU (48 TF, 32 GB/s) + DDR5-4ch PIM | 0.694 | 0.455 | 0.715 | **0.736** | **1.06x** | **1.62x** | 36.0 | 0.0% |
| CPU + Discrete CXL 3.0 NPU (48 TF, 64 GB/s) + DDR5-4ch PIM | 0.732 | 0.433 | 0.795 | **0.839** | **1.15x** | **1.94x** | 38.7 | 0.0% |

### 2B. `Qwen2.5-7B` on `Azure-Code` (7,319 Holdout Reqs, Long Contexts, SLO: TTFT <= 15.0s, TPOT <= 120ms)

| Platform | `Host-Only` Peak | `Serial 3E` Peak | `Static 2E` Peak | **`ACE-Compiler 3E` Peak** | vs Host-Only | vs Serial | ACE p95 TPOT (ms) | `Shared` Unsafe% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| x86 ACE (16-Core) + DDR5-4ch PIM | 0.009 | 0.011 | 0.020 | **0.022** | **2.54x** | **1.94x** | 63.5 | 14.3% |
| CPU + Integrated NPU (32 TF) + LPDDR5X-8ch PIM | 0.000 | 0.017 | 0.038 | **0.061** | **N/A (0% SLO)** | **3.52x** | 69.2 | 21.4% |
| CPU + Integrated NPU (48 TF) + DDR5-4ch PIM | 0.025 | 0.024 | 0.056 | **0.084** | **3.39x** | **3.44x** | 55.6 | 26.7% |
| CPU + Discrete PCIe5 NPU (48 TF, 32 GB/s) + DDR5-4ch PIM | 0.122 | 0.085 | 0.129 | **0.166** | **1.35x** | **1.94x** | 35.5 | 0.0% |
| CPU + Discrete CXL 3.0 NPU (48 TF, 64 GB/s) + DDR5-4ch PIM | 0.122 | 0.087 | 0.129 | **0.173** | **1.42x** | **1.98x** | 35.1 | 0.0% |

## 3. Discrete PCIe / CXL Interconnect Bandwidth Sensitivity (`Qwen2.5-7B`, `Azure-Code` 7.3K Long Contexts)

| Interconnect Tier (48 TF Discrete NPU + DDR5-4ch PIM) | Peak SLO Goodput (req/s) | vs Integrated NPU (`DDR5-4ch`) | ACE p95 TTFT (ms) | ACE p95 TPOT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| PCIe Gen4 x8 (16 GB/s, 2.5 us) | **0.161** | **1.92x** | 143190 | 27.9 |
| PCIe Gen5 x8 (32 GB/s, 1.5 us) | **0.166** | **1.98x** | 127119 | 35.5 |
| CXL 3.0 / PCIe5 x16 (64 GB/s, 0.9 us) | **0.171** | **2.04x** | 228505 | 35.2 |
| CXL 3.1 / Coherent Fabric (128 GB/s, 0.5 us) | **0.174** | **2.08x** | 223105 | 34.9 |

## 4. Explicit 3-Engine Regime & Fallback Boundary Phase Diagram (`Qwen2.5-7B`, Integrated NPU + `LPDDR5X-8ch`)

| Context `S_dec` | Batch `B_dec` | Async Steps | `NPU-Only` (ms) | `Serial 3E` (ms) | `Static 4+4 (2E)` (ms) | **`ACE-Compiler 3E` (ms / Chosen Mode)** | vs NPU-Only | vs Serial | vs Static 2E |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 128 | 1 | 4 | 616.2 | 359.5 | 327.4 | **277.3** (`iso_4+4_3e_pp`) | **2.22x** | **1.30x** | **1.18x** |
| 128 | 16 | 2 | 368.6 | 368.5 | 327.4 | **277.3** (`iso_4+4_3e_pp`) | **1.33x** | **1.33x** | **1.18x** |
| 128 | 64 | 1 | 263.8 | 505.0 | 546.7 | **263.8** (`fallback_npu`) | **1.00x** | **1.91x** | **2.07x** |
| 128 | 128 | 1 | 298.0 | 778.0 | 1092.7 | **298.0** (`fallback_npu`) | **1.00x** | **2.61x** | **3.67x** |
| 2048 | 1 | 4 | 620.0 | 360.6 | 327.4 | **277.3** (`iso_4+4_3e_pp`) | **2.24x** | **1.30x** | **1.18x** |
| 2048 | 16 | 5 | 833.6 | 594.9 | 726.3 | **522.3** (`iso_2+6_3e_pp`) | **1.60x** | **1.14x** | **1.39x** |
| 2048 | 64 | 1 | 301.3 | 522.2 | 581.1 | **301.3** (`fallback_npu`) | **1.00x** | **1.73x** | **1.93x** |
| 2048 | 128 | 1 | 374.1 | 812.4 | 1161.6 | **374.1** (`fallback_npu`) | **1.00x** | **2.17x** | **3.10x** |
| 16384 | 1 | 4 | 648.5 | 368.7 | 327.4 | **277.3** (`iso_4+4_3e_pp`) | **2.34x** | **1.33x** | **1.18x** |
| 16384 | 16 | 1 | 347.6 | 336.6 | 327.4 | **277.3** (`iso_4+4_3e_pp`) | **1.25x** | **1.21x** | **1.18x** |
| 16384 | 64 | 1 | 776.2 | 650.6 | 838.0 | **558.3** (`iso_2+6_3e_pp`) | **1.39x** | **1.17x** | **1.50x** |
| 16384 | 128 | 1 | 1361.6 | 1069.3 | 1675.4 | **1031.7** (`iso_1+7_3e_pp`) | **1.32x** | **1.04x** | **1.62x** |

## 5. Key Architectural Findings for CPU/NPU + PIM Parallelism

1. **DMA-Bound Shift & Heightened Contention on Integrated NPU**: Accelerating Prefill GEMM from 1-core x86 ACE to an Integrated NPU (`8–48 TFLOP/s`) shifts Prefill from compute-bound to DRAM-DMA-bound, making unisolated `shared` channels and `direct` cross-pool KV DMA writes severely destructive, while exposing CPU AVX10.2 Non-GEMM as a co-bottleneck resolved by our 2-microchunk **3-Engine Async DAG (`CPU AVX10.2 || NPU || PIM`)**.
2. **Finer Narrow-Channel Adaptation on `LPDDR5X-8ch`**: The 8×16-bit narrow-channel LPDDR5X topology unlocks power-of-2 asymmetric splits (`4+4` at low batch, `2+6` at heavy PIM `B=64`), outperforming fixed `4+4` while avoiding the NPU DMA starvation seen at extreme `1+7`.
3. **Unified Integrated NPU vs Discrete PCIe Gen5 / CXL 3.0 NPU**: Private HBM frees all host DDR channels for PIM Decode (eliminating host weight contention), yielding higher Peak Goodput once interconnect bandwidth reaches PCIe Gen5 / CXL 3.0 (`32–64 GB/s`), whereas low-bandwidth PCIe Gen4 (`16 GB/s`) is penalized on long-context `Azure-Code` KV transfers.
4. **Engine-Agnostic Compiler Reuse**: All Pillar-2 mechanisms (`ACEDDRPIMPartition`, physical channel isolation, Zero-Copy Ping-Pong KV, residual-guarded admission, and explicit `fallback_npu` at `(S=128, B=128)`) transfer directly from x86 ACE to CPU/NPU + PIM without changing the core heterogeneous scheduling laws.
