# Exp 4: 10K+ Official Azure LLM Trace Replay, Mixtral-8x7B MoE Generalization & DDR/PIM Sensitivity Report

All serving parameters are calibrated directly against cycle-accurate **gem5 O3 + Intel SDE** measurements (100% unscaled Phase-2 AVX10.2 `Qwen2.5-7B` on `DDR5-4ch` & `DDR4-4ch`, and 100% unscaled `Mixtral-8x7B` Top-2 MoE on `DDR5-4ch`).

## 1. Real Cycle-Accurate gem5 O3 Generalization Runs (DDR4-4ch Dense & DDR5-4ch Mixtral-8x7B MoE)

### 1A. 100% Unscaled Mixtral-8x7B MoE (`E=8, Top-2`, `D=4096, H_q=32, H_kv=8, FFN=14336`, DDR5-4ch)

| Configuration | 1-Layer Makespan (us) | 32-Layer Proj (ms) | Prefill TTFT (us) | Decode End (us) | Dual Balance | RowConf/HostBlk | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=32, S=16K` — `Serial-Hetero` (4ch) | 184731.1 | 5911.39 | 151527.6 | 184730.5 | Serial | 22/3 | **1.00x** |
| **`B=32, S=16K` — `Mode A (2+2 Ping-Pong)`** | 157963.7 | 5054.84 | 157961.6 | 66324.8 | **42.0%** | 0/0 | **1.17x** |
| `B=64, S=16K` — `Serial-Hetero` (4ch) | 217887.9 | 6972.41 | 151527.6 | 217887.4 | Serial | 22/3 | **1.00x** |
| **`B=64, S=16K` — `Mode A (2+2 Ping-Pong)` [Compiler Optimal]** | 157970.8 | 5055.06 | 157968.6 | 132604.6 | **83.9%** | 0/0 | **1.38x** |
| `B=64, S=16K` — `Mode A (1+3 Ping-Pong)` | 181773.4 | 5816.75 | 181770.9 | 88439.5 | **48.7%** | 0/0 | **1.20x** |

### 1B. 100% Unscaled Qwen2.5-7B (AVX10.2) on `DDR4-2400 4ch` (Real Hardware DRAM Sensitivity)

| Configuration | 1-Layer Makespan (us) | 28-Layer Proj (ms) | Prefill TTFT (us) | Decode End (us) | Dual Balance | RowConf/HostBlk | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=32, S=16K` — `Serial-Hetero` (DDR4-4ch) | 111874.5 | 3132.48 | 89729.6 | 111874.3 | Serial | 10/1 | **1.00x** |
| **`B=32, S=16K` — `Mode A (2+2 Ping-Pong)`** | 92225.4 | 2582.31 | 92224.6 | 44166.1 | **47.9%** | 0/0 | **1.21x** |
| `B=64, S=16K` — `Serial-Hetero` (DDR4-4ch) | 133983.0 | 3751.53 | 89729.6 | 133982.9 | Serial | 10/1 | **1.00x** |
| **`B=64, S=16K` — `Mode A (2+2 Ping-Pong)` [Compiler Optimal]** | 92225.4 | 2582.31 | 92224.6 | 88296.3 | **95.7%** | 0/0 | **1.45x** |
| `B=64, S=16K` — `Mode A (1+3 Ping-Pong)` | 106698.7 | 2987.56 | 106697.9 | 58934.2 | **55.2%** | 0/0 | **1.26x** |

- **Bit-Exact Verification**: Every Mixtral-8x7B gem5 O3 run matches Intel SDE (`-future-ag`) Gate 1C at `h0 = -0.1400`, and every DDR4-4ch Qwen2.5-7B run matches at `h0 = -0.1201`, with **`RowConf = 0, HostBlk = 0`** across all isolated modes.
- **Hardware-Adaptive Partitioning Insight**: On DDR4-4ch at `B=64, S=16K`, `2+2 Ping-Pong` achieves **`95.7%`** dual-engine balance (`92.2 ms` Prefill vs `88.3 ms` Decode, **`1.45x`** over Serial), outperforming `1+3` (`106.7 ms`, `+18.9%` 1-channel Prefill penalty), demonstrating why `ACEDDRPIMPartitionPass` adapts channel splits dynamically to DRAM bandwidth & PIM compute balance.

## 2. Official Microsoft Azure LLM Inference Traces (Strict Calibration / Holdout Split)

| Production Trace | Total Reqs | Calibration Window | Frozen Holdout Test | Prompt p50 / p95 | Gen p50 / p95 | Frozen $\epsilon$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AzureLLMInferenceTrace_conv.csv` | 19366 | 2000 | **10000** | 1023 / 4088 | 107 / 446 | `0.02` |
| `AzureLLMInferenceTrace_code.csv` | 8819 | 1500 | **7319** | 1475 / 7375 | 13 / 91 | `0.02` |

## 3. Open-Loop Trace Replay: Peak SLO Goodput & Tail Latency (17,319 Holdout Requests)

### 3A. Qwen2.5-7B (`DDR5-4ch`) on `Azure-Conv` (10,000 Holdout Reqs, SLO: TTFT <= 6.0s, TPOT <= 120ms)

| Policy | Peak SLO Goodput (req/s) | vs CPU | vs Serial | @ `0.18` QPS SLO% | Tok/s | TTFT p95 (ms) | TPOT p95 (ms) | Fallback% | JEDEC Unsafe% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CPU-Only ACE` (Sarathi Chunked + CB) | **0.035** | **1.00x** | **0.33x** | 12.9% | 266 | 18507 | 261.5 | 99.7% | 0.0% |
| `Serial-Hetero` (Full Ch) | **0.108** | **3.05x** | **1.00x** | 59.9% | 266 | 18731 | 263.4 | 0.0% | 0.0% |
| `Naive Shared-DDR` (Unisolated) | **0.106** | **2.99x** | **0.98x** | 58.8% | 266 | 26134 | 74.8 | 0.0% | 5.9% |
| `Static Isolated Half-Half` (Staged KV) | **0.136** | **3.85x** | **1.26x** | 69.0% | 266 | 15526 | 60.5 | 0.0% | 0.0% |
| `Static Isolated Half-Half` (Ping-Pong) | **0.136** | **3.85x** | **1.26x** | 69.1% | 266 | 15482 | 60.4 | 0.0% | 0.0% |
| **`ACE-Compiler` (Adaptive + Ping-Pong)** | **0.138** | **3.90x** | **1.28x** | 69.9% | 266 | 14998 | 60.4 | 0.0% | 0.0% |

### 3B. Qwen2.5-7B (`DDR5-4ch`) on `Azure-Code` (7,319 Holdout Reqs, Long Contexts, SLO: TTFT <= 15.0s, TPOT <= 120ms)

| Policy | Peak SLO Goodput (req/s) | vs CPU | vs Serial | @ `0.04` QPS SLO% | Tok/s | TTFT p95 (ms) | TPOT p95 (ms) | Fallback% | JEDEC Unsafe% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CPU-Only ACE` (Sarathi Chunked + CB) | **0.009** | **1.00x** | **0.77x** | 23.2% | 83 | 384791 | 261.3 | 72.9% | 0.0% |
| `Serial-Hetero` (Full Ch) | **0.012** | **1.30x** | **1.00x** | 30.3% | 83 | 386934 | 266.7 | 0.0% | 0.0% |
| `Naive Shared-DDR` (Unisolated) | **0.021** | **2.29x** | **1.76x** | 53.2% | 83 | 366943 | 73.5 | 0.0% | 13.1% |
| `Static Isolated Half-Half` (Staged KV) | **0.022** | **2.37x** | **1.82x** | 55.0% | 83 | 359851 | 60.4 | 0.0% | 0.0% |
| `Static Isolated Half-Half` (Ping-Pong) | **0.022** | **2.37x** | **1.82x** | 55.1% | 83 | 359251 | 60.3 | 0.0% | 0.0% |
| **`ACE-Compiler` (Adaptive + Ping-Pong)** | **0.023** | **2.50x** | **1.92x** | 58.1% | 83 | 314324 | 60.3 | 0.0% | 0.0% |

### 3C. Mixtral-8x7B MoE (`DDR5-8ch` Server Node, 93.4 GB Weights) on `Azure-Conv` (10,000 Holdout Reqs, SLO: TTFT <= 10.0s, TPOT <= 200ms)

| Policy | Peak SLO Goodput (req/s) | vs CPU | vs Serial | @ `0.15` QPS SLO% | Tok/s | TTFT p95 (ms) | TPOT p95 (ms) | Fallback% | JEDEC Unsafe% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CPU-Only ACE` (Sarathi Chunked + CB) | **0.009** | **1.00x** | **0.16x** | 0.0% | 221 | 96825 | 428.5 | 100.0% | 0.0% |
| `Serial-Hetero` (Full Ch) | **0.057** | **6.34x** | **1.00x** | 24.6% | 222 | 1007061 | 509.3 | 0.0% | 0.0% |
| `Naive Shared-DDR` (Unisolated) | **0.107** | **12.04x** | **1.90x** | 71.5% | 222 | 25704 | 99.3 | 0.0% | 7.0% |
| `Static Isolated Half-Half` (Staged KV) | **0.071** | **8.01x** | **1.26x** | 47.6% | 222 | 104179 | 192.2 | 0.0% | 0.0% |
| `Static Isolated Half-Half` (Ping-Pong) | **0.071** | **8.02x** | **1.26x** | 47.6% | 222 | 103297 | 192.1 | 0.0% | 0.0% |
| **`ACE-Compiler` (Adaptive + Ping-Pong)** | **0.080** | **8.92x** | **1.41x** | 53.0% | 222 | 87657 | 171.0 | 0.0% | 0.0% |

> **JEDEC DDR5 Safety Note on `Naive Shared-DDR`**: In Tables 3A–3C, `Naive Shared-DDR` is shown as a non-crashing idealized contention reference; however, on real cycle-accurate gem5 O3 (`DDR5`), unisolated concurrent PIM + Host ACE Prefill violates JEDEC `tREFI` refresh deadlines (`dram_interface.cc:1457` fatal halt; `5.9%–13.1%` unsafe epochs above). Among all **JEDEC-safe** policies (`0.0%` unsafe), **`ACE-Compiler`** delivers the highest Peak SLO Goodput across every workload (`+28%` vs Serial on `Qwen-Conv`, `+92%` on `Qwen-Code`, and `+41%` vs Serial / `+13%` vs Static 4+4 on `Mixtral-8x7B`).

## 4. Memory Subsystem (DDR4 / DDR5 / 8ch) & PIM Granularity Sensitivity (`Azure-Conv` 10K Holdout)

### 4A. DRAM Generation & Channel Count Sensitivity (Peak SLO Goodput across QPS Sweep)

| Hardware Platform | `CPU-Only` Peak | `Serial` Peak | `Static Iso` Peak | **`ACE-Compiler` Peak** | vs CPU-Only | vs Serial | ACE TTFT/TPOT p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DDR4-4ch (16-Core ACE, Rank-PIM 4x) | 0.000 | 0.080 | 0.105 | **0.107** | **N/A (0% SLO)** | **1.33x** | 37469 / 97.2 |
| DDR5-4ch (16-Core ACE, Rank-PIM 4x) | 0.035 | 0.108 | 0.136 | **0.138** | **3.90x** | **1.28x** | 30666 / 60.5 |
| DDR5-8ch (32-Core ACE, Rank-PIM 4x) | 0.300 | 0.302 | 0.369 | **0.372** | **1.24x** | **1.23x** | 10832 / 30.3 |

### 4B. PIM Hardware Granularity Sensitivity (`DDR5-4ch`, 10K `Azure-Conv` @ 0.20 QPS)

| PIM Architecture | `CPU-Only` SLO% | `Serial` SLO% | `Static 2+2` SLO% | **`ACE-Compiler` SLO%** | **`ACE-Compiler` Goodput (req/s)** | ACE TPOT p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDR5-4ch (16-Core ACE, Rank-PIM 4x) | 9.6% | 54.8% | 65.6% | **66.3%** | **0.133** | 60.5 |
| DDR5-4ch (16-Core ACE, BankGroup-PIM 8x) | 9.6% | 60.5% | 65.6% | **66.7%** | **0.133** | 59.8 |
| DDR5-4ch (16-Core ACE, AllBank-PIM 16x) | 9.6% | 62.9% | 65.6% | **67.0%** | **0.134** | 59.5 |

## 5. Explicit Regime & Fallback Boundary Phase Diagram (`Qwen2.5-7B`, `DDR5-4ch`, Equal-Work Makespan)

| Context `S_dec` | Batch `B_dec` | Async Dec Steps | `CPU-Only` (ms) | `Serial` (ms) | `Shared-DDR` (Safe?) | `Static 2+2` (ms) | **`ACE-Compiler` (ms / Chosen Mode)** | vs CPU | vs Serial |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| 128 | 1 | 8 | 1225.9 | 664.0 | 605 (UNSAFE) | 485.0 | **485.0** (`iso_2+2_pp`) | **2.53x** | **1.37x** |
| 128 | 16 | 8 | 1232.2 | 861.1 | 605 (UNSAFE) | 819.8 | **676.7** (`iso_1+3_pp`) | **1.82x** | **1.27x** |
| 128 | 64 | 1 | 561.1 | 655.9 | 605 (UNSAFE) | 485.0 | **485.0** (`iso_2+2_pp`) | **1.16x** | **1.35x** |
| 128 | 128 | 1 | 671.9 | 860.8 | 605 (UNSAFE) | 819.5 | **671.9** (`fallback_cpu`) | **1.00x** | **1.28x** |
| 2048 | 1 | 8 | 1232.2 | 665.8 | 605 (UNSAFE) | 485.0 | **485.0** (`iso_2+2_pp`) | **2.54x** | **1.37x** |
| 2048 | 16 | 8 | 1333.2 | 889.7 | 605 (UNSAFE) | 877.1 | **676.7** (`iso_1+3_pp`) | **1.97x** | **1.31x** |
| 2048 | 64 | 1 | 566.2 | 670.3 | 605 (UNSAFE) | 485.0 | **485.0** (`iso_2+2_pp`) | **1.17x** | **1.38x** |
| 2048 | 128 | 1 | 681.8 | 889.5 | 605 (UNSAFE) | 876.9 | **676.7** (`iso_1+3_pp`) | **1.01x** | **1.31x** |
| 16384 | 1 | 8 | 1279.3 | 679.2 | 605 (UNSAFE) | 485.0 | **485.0** (`iso_2+2_pp`) | **2.64x** | **1.40x** |
| 16384 | 16 | 6 | 1643.0 | 940.7 | 605 (UNSAFE) | 979.2 | **676.7** (`iso_1+3_pp`) | **2.43x** | **1.39x** |
| 16384 | 64 | 1 | 750.1 | 777.4 | 605 (UNSAFE) | 652.7 | **652.7** (`iso_2+2_pp`) | **1.15x** | **1.19x** |
| 16384 | 128 | 1 | 1195.0 | 1103.7 | 836 (UNSAFE) | 1305.4 | **870.2** (`iso_1+3_pp`) | **1.37x** | **1.27x** |

## 6. Key Architectural Takeaways & Honest Boundary Disclosures

1. **Zero-Modification Sparse MoE Generalization (`Mixtral-8x7B`)**: Compiling `Mixtral-8x7B` (`E=8, Top-2`, `50.47 GFLOP`/layer) through the exact same `ACEHardwareFusionPass + ACEDDRPIMPartitionPass` pipeline yields zero tile spills, bit-exact Intel SDE / gem5 O3 parity (`h0 = -0.1400`), `RowConf = 0 / HostBlk = 0` on isolated pools, and strong Peak SLO Goodput gains on `DDR5-8ch` server nodes.
2. **Tail-TPOT Isolation Drives Production Goodput**: Under real bursty Microsoft Azure traces (`17,319` holdout requests), `CPU-Only ACE` (Sarathi-Serve chunked) and `Serial-Hetero` suffer severe Prefill-to-Decode head-of-line interference (`TPOT p95 > 260 ms`), whereas asynchronous isolated `ACE-Compiler` cuts `TPOT p95` by **>4x** (`~60 ms`) while preserving zero JEDEC refresh violations (`0.0%` unsafe vs high `JEDEC Unsafe%` on unisolated `Shared-DDR`).
3. **Hardware-Adaptive Partitioning Across DDR4 / DDR5 / 8ch & PIM Granularities**: Real gem5 O3 runs prove that `2+2` outperforms `1+3` on DDR4-4ch at `B=64` (`95.7%` balance, `1.45x` vs `1.26x`), whereas on DDR5-4ch at `B=128` or DDR5-8ch on Mixtral-8x7B, asymmetric splits (`1+3`, `2+6`, `1+7`) unlock superior Goodput. Rank-PIM (`4x` BW) already captures the vast majority of attainable SLO Goodput once Prefill-Decode overlap saturates the host ACE cores.
4. **Explicit Degradation & Fallback Boundaries**: At short context + high batch (`S=128, B=128`), hybrid-batch `CPU-Only ACE` matches or beats isolated PIM (`671.9 ms` vs `676.7 ms`); `ACE-Compiler` detects this boundary analytically and invokes `fallback_cpu` rather than regressing. Conversely, at `S=16384, B=128`, `Static 2+2` degrades below `CPU-Only` and `Serial`, while `Shared-DDR` is JEDEC-unsafe — proving that **adaptive asymmetric channel partitioning** is essential.
