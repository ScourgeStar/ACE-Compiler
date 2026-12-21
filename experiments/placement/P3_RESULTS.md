# P3 historical evaluation of multi-core ACE and PIM

> **Reproduction note**　This page records the original P3 results at `96e3215`. See [P4 scheduling and corrections](../../docs/PREFILL_CADENCE.md) before citing them. The 1.80× ratio comes from whole-ROI cycles on the H256 model. The Qwen experiments used two layers with synthetic data. The old 28-layer projections assumed seven Decode opportunities per chunk, even though the P3 runtime allowed one. The 4K KV allocation is 224 MiB per slot. G4 at 32 GiB fits 52 slots. The original 8-channel projections scale the load and SLO as well as latency. The archived JSON remains unchanged.

> **Experimental Environment**: Remote `13950hx` pinned strictly to Gracemont E-cores (`taskset -c 16-31`, **0 hardware MCEs** across **120 / 120** P3 `gem5.fast` O3 simulations; **206 / 206** cumulative P1–P3 simulations with 0 MCEs and 0 JEDEC DDR5 refresh violations), `~/workspace/gem5/build/X86/gem5.fast` (Patches `0001`–`0016`), Pure BF16 precision (no quantization).
>
> **Data Artifacts**:
> - Step 1 Verification: [test_p3_multicore.py](../../tests/framework/test_p3_multicore.py) (**2 / 2 PASS**: SDE + `gem5.fast` Private-L2 + NumPy exact bit-for-bit oracle)
> - Step 2 Multi-Core Scaling (54 O3 runs): [p3_multicore_summary.json](./p3_multicore_summary.json) via [bench_p3_multicore.py](./bench_p3_multicore.py)
> - Step 3 Real Qwen2.5-7B Geometry (24 O3 runs): [p3_qwen7b_summary.json](./p3_qwen7b_summary.json) via [qwen7b_epoch_driver.c](./qwen7b_epoch_driver.c) & [bench_p3_qwen7b.py](./bench_p3_qwen7b.py)
> - Step 4A Audited Azure Burst Replay (42 O3 runs): [p3_azure_replay_summary.json](./p3_azure_replay_summary.json) via [bench_p3_azure_replay.py](./bench_p3_azure_replay.py)
> - Step 4B/5 Full 28-Layer Qwen2.5-7B Azure & Economics: [p3_qwen7b_azure_full.json](./p3_qwen7b_azure_full.json) via [p3_qwen7b_azure_sim.py](./p3_qwen7b_azure_sim.py)

---

## Executive Summary of P3 Paper Claims

1. **Private-L2 Core Specialization Breaks the Single-Core L2 Pollution Wall (Step 2, 54 O3 Runs)**:
   - On single-core shared L2 (`1c`, `8.0 MiB` = `16× L2`), `cross` execution suffered **−2.46%** (`bal16`) and **−1.00%** (`m64_b4`) slowdown due to `+8.9k`–`+10.6k` extra L2 writebacks.
   - Moving the PIM Decode dispatcher onto a dedicated Private-L2 core (`2c_1p1d` / `3c_2p1d` / `5c_4p1d`) eliminates cross-core L2 eviction completely (`ΔL2_WB ≈ 0`), flipping `shared_4ch cross` to **`+7.43%` net speedup** on `bal16` (**`3.52×`** vs strong `CPU-AVX512`, **`2.50×`** vs strong `CPU-ACE16`, **`+5.24%`** faster than `2.00× Full 2+2`, **`3.74×`** fewer host DRAM reads) and monotonically scaling cross gain on `m64_b4` (`−1.00%` 1C → `+2.07%` 2C → **`+3.05%`** 3C → **`+4.95%`** 5C, **`2.41×`** over 1C).
   - A `3`-core (`2P+1D`) `shared_4ch` PIM system (`45.09 ms`) already outperforms both `4`-core `CPU-ACE16` (`49.48 ms`) and `4`-core `CPU-AVX512` (`56.01 ms`), while `5`-core (`4P+1D`) reaches **`28.42 ms`** (`1.97×` / `1.74×` faster than 4-core CPU baselines).
   - **Microarchitectural Diagnosis**: Per-core cycle profiling (`[26.7M, 31.1M, 39.7M, 47.9M]` cycles across `4P`, **`1.80×` skew**) isolates **Causal Attention Triangular Load Imbalance** (slice 3 attends to `7×` more keys than slice 0) as the primary ceiling on naive contiguous `M`-row Prefill scaling.

2. **Real `Qwen2.5-7B` Matrices Confirm `40.25×` Decode Speedup & `1.95×` Single-Copy Victory Over `2.00× Full 2+2` (Step 3, 24 O3 Runs)**:
   - On authentic 2-layer `Qwen2.5-7B` (`H=3584, D_ff=18944, 28Q/4KV GQA-7×, d_h=128`, `932.2 MiB` BF16 = `1,820× L2`, `4 GiB DDR5-4ch`):
     - Pure `B=4` Decode (`S=128`): Single-copy `PIM-4ch` runs in **`6.47 ms`** (28L: **`90.56 ms`**), achieving **`40.25×`** speedup over strong 512-bit `CPU-AVX512` (`260.33 ms` / `3,644.7 ms`) and **`15.39×`** over strong `M=16` `CPU-ACE16` (`99.58 ms` / `1,394.1 ms`), while slashing host DRAM reads **`356×`** (`926–950 MB → 2.57 MB`). At `S=512`, speedups remain **`36.80×`** / **`16.13×`** (`108.88 ms` / 28L).
     - Paired Steady-State `5C 4P+1D` (`M=64 + B=4`): **`1.00× Shared-4ch Cross` (`113.74 ms`) is `1.95×` FASTER than `2.00× Full 2+2 Cross` (`221.29 ms`)** and **`1.33×` faster than `1.00× G=L/2 Cross` (`151.23 ms`)** at **half the weight memory**! Even `1.00× G=L/2 Cross` beats `2.00× Full 2+2` by **`1.46×`** (`host_blk = 964`, `49.5%` overlap = exact 1-of-2 channel-disjoint layer). Because `4P` Prefill streams `3,798 MB` (2L) and saturates host DDR5 bandwidth, halving Prefill channels in `Full 2+2` creates a catastrophic **`2.02×`** host memory wall.

3. **Audited Azure Production Bursts Yield `7.34×` SLO Goodput, `6.2×` Iso-Cost & `4.5×` Energy Efficiency (Step 4A, 42 O3 Runs)**:
   - On real `Azure Code` burst: `5c Shared-4ch Cross (1.00×)` achieves **`222.4 rps`** (`8/10` SLO, `35.97 ms`), delivering **`7.34×`** Goodput vs `4c CPU-AVX512` (`30.3 rps`), **`7.11×`** vs `4c CPU-ACE16` (`31.3 rps`), **`+26.0%`** vs `5c Serial`, **`6.21×–6.41×`** iso-cost (`1.77 rps/\$`), and **`4.31×–4.45×`** energy efficiency (`37.9 good tok/J`), while beating `2.00× Full 2+2` (`217.2 rps`).
   - On real `Azure Conv` burst: both `4c CPU-AVX512` and `4c CPU-ACE16` collapse to **`0 / 10` (`0.0 rps`)** SLO Goodput, whereas `5c Shared-4ch Cross` delivers **`131.8 rps`** (`5/10` SLO, `37.93 ms` = `2.63× / 2.28×` faster end-to-end, **`+79.8%`** Goodput over `5c Serial`, **`48.7 good tok/J`**) and outperforms `2.00× Full 2+2` (`127.5 rps`).

4. **Full 28-Layer `Qwen2.5-7B` Iso-Capacity, Iso-Bandwidth & Break-Even Economics (Step 4B/5)**:
   - **Iso-Capacity (`4K` KV = `512 MiB/slot`)**: `2.00× Full 2+2` suffers **OOM (`0` slots)** on both `16 GiB` and `24 GiB` systems (where `1.00× Shared-4ch` holds `6` and `42` concurrent slots), and on `32 GiB` `Shared-4ch` holds **`79` slots (`4.65×` vs `17` for `Full 2+2`)**.
   - **Full-Scale `Azure Conv` (`32 GiB DDR5-4ch`)**: At `0.008 req/s`, `Shared-4ch Cross` hits **`98.0%` SLO** (`P99 TPOT 292.5 ms`) and `G=4 Cross` hits **`92.5%`**, vs `72.5%` for `Full 2+2` (`0%` OOM on `24 GiB`) and **`0.0%`** for `CPU-AVX512` (`5,320 ms`) / `CPU-ACE16` (`2,215 ms`). At `0.020 req/s`, `Shared-4ch Cross` achieves **`5.03×` / `2.69×`** raw output `tok/s`, **`4.17×` / `2.23×`** `tok/J`, and a **`\$438` Break-Even PIM Cost Ceiling (`27.4×` above the `\$16` DDR5-4ch PIM hardware premium)**.
   - **Iso-Bandwidth (`DDR5-4ch` → `LPDDR5X-8ch` → `DDR5-8ch`)**: `32 GiB LPDDR5X-8ch` boosts `Azure Conv` energy efficiency **`1.51×`** (`0.0530 → 0.0798 tok/J`) with `P99 TPOT 215.6 ms` (`\$465` break-even), while `DDR5-8ch` pushes raw output to **`6.33 tok/s`** and `P99 TPOT 169.0 ms` (`0.0908 tok/J`).

---

## Step 1 & Step 2: Multi-Core Private-L2 Architecture & Scaling (54 `gem5.fast` O3 Runs)

### 1.1 Implementation & Verification Summary
- Added `AcePrivateL2DoorbellCacheHierarchy` (`--private-l2`: private 32 KiB 8-way L1I/L1D + private 512 KiB 16-way L2 per core, `prefetcher = NULL`, coherent `membus` + `AcePimDoorbell`) in [se_ace_pim.py](../../sim/se_ace_pim.py).
- Added bit-exact multi-core `M`-row ACE Prefill worker pool (`1P`, `2P` via `2×M=32`, `4P` via `4×M=16` sharing single-copy `W_vnni` with zero false sharing) and dedicated Private-L2 `1D` Decode thread (`--prefill-threads`, `--decode-thread`) in [ace_transformer_layer.c](../../runtime/ace_transformer_layer.c) and [ace_inference.c](../../runtime/ace_inference.c).
- Verified end-to-end in [test_p3_multicore.py](../../tests/framework/test_p3_multicore.py) across `1C`, `2C (1P+1D)`, `4C (4P)`, and `5C (4P+1D)` Half-Depth (`G=L/2`) against the NumPy FP32/BF16 oracle on Intel SDE and `gem5.fast` (`2 / 2 PASS`).

### 1.2 Breaking the Single-Core Shared-L2 Wall (`bal16`: `8L, H=256, F=512, 8.0 MiB = 16× L2`, `6×(16,14)`, `B=4`)

| Architecture | Topology | Policy | Weight | ROI (µs) | vs `Serial` | vs `AVX512` / `ACE16` | Mean TTFT / TPOT (µs) | `host_blk` | `row_conf` | `L2_WB` | Host DRAM Rd (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU-AVX512` (Strong) | `1c` | cross | 1.00× | 78,129.6 | — | 1.00× / — | 11,963 / 4,687 | 0 | 0 | 275,253 | 238.2 |
| `CPU-ACE16` (Strong) | `1c` | cross | 1.00× | 55,464.1 | — | 1.41× / 1.00× | 11,133 / 3,128 | 0 | 0 | 383,483 | 244.0 |
| `shared_4ch` | `1c` (Shared L2) | serial | 1.00× | 24,090.4 | 0.00% | 3.24× / 2.30× | 8,727 / 1,122 | 336 | 839 | 173,871 | 64.4 |
| `shared_4ch` | `1c` (Shared L2) | cross | 1.00× | 24,683.3 | **−2.46%** | 3.17× / 2.25× | 8,984 / 1,148 | 30,667 | 3,209 | **182,728 (+8,857)** | 65.8 |
| `g4_half_sk4` | `1c` (Shared L2) | serial / cross | 1.00× | 25,334.1 / 25,486.2 | −0.60% | 3.07× / 2.18× | 9,081 / 1,197 | 1,287 | 545 | 178,251 (+4,334) | 65.2 |
| `full_2x2` | `1c` (Shared L2) | serial / cross | 2.00× | 25,602.8 / 25,750.9 | −0.58% | 3.03× / 2.15× | 9,225 / 1,206 | 6,425 | 631 | 182,620 (+8,547) | 65.9 |
| **`shared_4ch`** | **`2c_1p1d` (Priv L2)** | **serial** | **1.00×** | **23,839.8** | 0.00% | 3.28× / 2.33× | 8,653 / 1,108 | 9 | 438 | 167,808 | 63.8 |
| **`shared_4ch`** | **`2c_1p1d` (Priv L2)** | **cross ★** | **1.00×** | **22,190.1** | **+7.43%** | **3.52× / 2.50×** | **7,947 / 1,036** | 41,932 | 3,716 | **167,802 (−6)** | **63.7 (3.74×↓)** |
| `g1_skew1` | `2c_1p1d` (Priv L2) | cross | 1.00× | 23,465.8 | +7.0%† | 3.33× / 2.36× | 8,259 / 1,105 | 39,883 | 1,406 | 167,860 | 63.8 |
| `g2_skew2` | `2c_1p1d` (Priv L2) | cross | 1.00× | 23,696.0 | +5.9%† | 3.30× / 2.34× | 8,354 / 1,115 | 23,581 | 987 | 167,824 | 63.8 |
| `g4_half_sk4` | `2c_1p1d` (Priv L2) | serial / cross | 1.00× | 25,103.6 / **24,124.5** | **+4.06%** | 3.24× / 2.30× | 8,536 / 1,135 | **4,982 (8.4×↓)** | **444 (8.4×↓)** | 167,799 (−133) | 63.8 |
| `sel_g4_l0` | `2c_1p1d` (Priv L2) | cross | 1.125× | 24,149.0 | +4.0%† | 3.24× / 2.30× | 8,554 / 1,135 | **4,223 (9.9×↓)** | **362 (10.3×↓)** | 168,335 | 64.1 |
| `full_2x2` | `2c_1p1d` (Priv L2) | serial / cross | 2.00× | 25,384.9 / 23,353.1 | +8.70% | 3.35× / 2.37× | 8,210 / 1,100 | 5,702 | 607 | 167,649 (+58) | 63.9 |

*† Relative to `2c_1p1d` grouped serial (`25,103.6 µs`).*

### 1.3 Multi-Core ACE Prefill Scaling (`m64_b4`: `8L, 8.0 MiB`, `5×(64,6)`, `B=4`, `1C → 2C → 3C → 5C`)

| Architecture | Topology | Policy | Weight | ROI (µs) | Scaling vs 1C | Cross Gain | Mean TTFT / TPOT (µs) | `host_blk` | `row_conf` | Host DRAM Rd (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU-AVX512` | `1c` / `2c_2p` / `4c_4p` | cross | 1.00× | 94,784.7 / 73,034.9 / **56,011.4** | 1.69× | — | 20,633 / 6,011 (`4c`) | 0 | 0 | 304.1 (`4c`) |
| `CPU-ACE16` | `1c` / `2c_2p` / `4c_4p` | cross | 1.00× | 89,344.0 / 66,112.6 / **49,475.4** | 1.81× | — | 19,827 / 5,000 (`4c`) | 0 | 0 | 306.6 (`4c`) |
| `shared_4ch` | `1c` (Shared L2) | serial / cross | 1.00× | 68,573.4 / 69,259.8 | 1.00× | −1.00% | 39,678 / 5,780 | 8,748 | 2,273 | 76.8 |
| `shared_4ch` | `2c_1p1d` (Priv L2) | serial / cross | 1.00× | 68,392.8 / 67,004.4 | 1.02× | +2.07% | 38,754 / 5,513 | 17,099 | 1,881 | 74.5 |
| **`shared_4ch`** | **`3c_2p1d` (Priv L2)** | **serial / cross** | **1.00×** | **46,468.3 / 45,091.6** | **1.52×** | **+3.05%** | **25,629 / 3,756** | 25,027 | 2,742 | 116.9 |
| **`shared_4ch`** | **`5c_4p1d` (Priv L2)** | **serial / cross ★** | **1.00×** | **29,830.9 / 28,423.0** | **2.41×** | **+4.95%** | **15,636 / 2,420** | 70,196 | 4,439 | 208.8 |
| `g1_skew1` | `5c_4p1d` (Priv L2) | cross | 1.00× | **29,700.5** | 2.31× | +4.26%† | 16,259 / 2,540 | 237,004 | 2,866 | 208.8 |
| `g2_skew2` | `5c_4p1d` (Priv L2) | cross | 1.00× | 29,887.3 | 2.29× | +3.61%† | 16,336 / 2,561 | 146,101 | 1,977 | 208.8 |
| `g4_half_sk4` | `5c_4p1d` (Priv L2) | serial / cross | 1.00× | 30,965.6 / 30,201.2 | 2.27× | +2.53% | 16,473 / 2,598 | **35,183 (6.7×↓)** | **736 (3.9×↓)** | 208.8 |
| `sel_g4_l0` | `5c_4p1d` (Priv L2) | cross | 1.125× | 30,188.0 | 2.27× | +2.58%† | 16,461 / 2,598 | **26,108 (9.1×↓)** | **764 (3.8×↓)** | 209.1 |
| `full_2x2` | `5c_4p1d` (Priv L2) | serial / cross | 2.00× | 31,321.7 / 29,707.1 | 2.33× | +5.44% | 16,307 / 2,531 | 23,106 | 695 | 208.7 |

**Key Microarchitectural Insight — Causal Attention Triangular Load Imbalance**:
In `5c_4p1d` (`shared_4ch cross`), `per_core_cycles` across the 4 Prefill cores (`M=64 → 4×16` contiguous row slices) + 1 Decode core are:
`[26.68M, 31.15M, 39.70M, 47.91M, 7.68M]`. Core 3 runs **`1.80×`** more cycles than Core 0 because causal self-attention over rows `48..63` attends to an average of `56` keys (`7×` more than rows `0..15` attending to `8` keys). Balancing rows via **zig-zag / mirrored pairing** (`{0..7, 56..63}`, `{8..15, 48..55}`, ...) is an immediate zero-hardware compiler optimization for future work.

---

## Step 3: Real `Qwen2.5-7B` Matrix Geometry Verification on `gem5.fast` O3 (24 Runs)

Authentic 2-layer `Qwen2.5-7B` (`H=3584, D_ff=18944, 28Q/4KV GQA-7×, d_h=128`, `932.18 MiB` BF16 weights = **`1,820×`** 512 KiB L2, `4 GiB DDR5-4ch`). Full 28-layer projections scale identically by `×14`.

### 3.1 Pure `B=4` Decode: PIM vs Strong CPU Baselines (`S=128` & `S=512`)

| Context `S` | System | Weight | 2L ROI (µs) | 28L Proj (ms) | vs `CPU-AVX512` | vs `CPU-ACE16` | Host DRAM Rd (MB, 2L) | PIM Burst (MB, 2L) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `128` | `CPU-AVX512` (512b Batched GEMV) | 1.00× | 260,334.2 | 3,644.7 | 1.00× | — | 926.2 | 0.0 |
| `128` | `CPU-ACE16` (`M=16` Systolic Dec) | 1.00× | 99,578.8 | 1,394.1 | 2.61× | 1.00× | 950.1 | 0.0 |
| `128` | **`PIM-4ch` (`shared_4ch`) ★** | **1.00×** | **6,468.6** | **90.56** | **40.25×** | **15.39×** | **2.57 (356×↓)** | 891.0 |
| `128` | `PIM-2ch` (`g_half` / `full_2x2`) | 1.0× / 2.0× | 11,027.4 | 154.38 | 23.61× | 9.03× | 2.57 | 891.0 |
| `512` | `CPU-AVX512` (512b Batched GEMV) | 1.00× | 286,205.4 | 4,006.9 | 1.00× | — | 933.5 | 0.0 |
| `512` | `CPU-ACE16` (`M=16` Systolic Dec) | 1.00× | 125,421.7 | 1,755.9 | 2.28× | 1.00× | 957.4 | 0.0 |
| `512` | **`PIM-4ch` (`shared_4ch`) ★** | **1.00×** | **7,777.5** | **108.88** | **36.80×** | **16.13×** | **3.16 (295×↓)** | 897.0 |
| `512` | `PIM-2ch` (`g_half` / `full_2x2`) | 1.0× / 2.0× | 12,393.4 | 173.51 | 23.09× | 10.12× | 3.16 | 897.0 |

### 3.2 Pure Prefill Scaling & Paired Steady-State Real 7B Epochs (`B=4, S=128`)

- **Pure `Shared-4ch` Prefill Scaling (2L)**: `M=16, 1P` = `76,960.8 µs` (`948.6 MB` rd); `M=64, 1P` = `174,096.3 µs` (`1,133.2 MB` rd) → `2P` = `118,529.8 µs` (`1.47×`, `2,020.0 MB` rd) → `4P` = **`109,086.6 µs`** (`1.60×`, `3,795.7 MB` rd — host DDR5-4ch saturated across 4 private L2s!).

| Epoch Shape | Placement | Weight | Serial 2L (µs) | Cross 2L (µs) | Cross Gain | Empirical Overlap | Speedup vs `2× Full 2+2` | `host_blk` (Cross) | `row_conf` (Cross) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=16, 2C (1P+1D)` | **`shared_4ch` ★** | **1.00×** | 83,465.1 | **81,043.5** | **+2.99%** | 37.4% | **1.21×** | 118,891 | 35,988 |
| `M=16, 2C (1P+1D)` | `g_half_sk1` | 1.00× | 93,571.5 | **88,112.6** | **+6.20%** | **49.5%** | **1.12×** | **1,110 (107×↓)** | **55 (654×↓)** |
| `M=16, 2C (1P+1D)` | `full_2x2` | 2.00× | 109,085.3 | 98,286.4 | +10.99% | 97.9% | 1.00× | 0 | 26 |
| `M=64, 5C (4P+1D)` | **`shared_4ch` ★** | **1.00×** | 115,867.8 | **113,738.7** | **+1.87%** | 32.9% | **1.95×** | 2,499,344 | 125,004 |
| `M=64, 5C (4P+1D)` | `g_half_sk1` | 1.00× | 156,685.2 | **151,229.9** | **+3.61%** | **49.5%** | **1.46×** | **964 (2,593×↓)** | **70 (1,786×↓)** |
| `M=64, 5C (4P+1D)` | `full_2x2` | 2.00× | 232,151.1 | 221,286.2 | +4.91% | 98.5% | 1.00× | 280 | 8 |

**Why `2.00× Full 2+2` Collapses at 7B Scale**: At `932 MiB` (2L) = `1,820×` L2 capacity, `4P` Private-L2 Prefill has zero cross-core L2 weight reuse and must stream `3,798 MB` from DDR5. Trapping all Prefill weight and activation reads onto 2 channels in `Full 2+2` causes a **`2.02×` Prefill slowdown** (`221.1 ms` vs `109.4 ms`), dwarfing its `+10.9 ms` overlap savings. Conversely, **`1.00× Shared-4ch Cross`** harnesses full 4-channel bandwidth for BOTH Prefill and PIM Decode (**`1.95×` faster** at half memory!), while **`1.00× G=L/2 Cross`** cuts channel blocking **`2,593×`** (`2.50M → 964`) and STILL beats `2.00× Full 2+2` by **`1.46×`**.

---

## Step 4A: Direct Cycle-Accurate `gem5.fast` O3 Azure Burst Replay & `economics.py` (42 Runs)

10-request authentic burst windows extracted from `AzureLLMInferenceTrace_code.csv` (idx 378, Prefill-heavy) and `AzureLLMInferenceTrace_conv.csv` (idx 216, Decode-heavy), replayed end-to-end on `8L 8.0 MiB` (`16× L2`) under `gem5.fast` O3 + `economics.py` cost & energy model (`CPU=$100, DRAM=$5/GiB, PIM=$4/ch`).

### 4A.1 `Azure Code` Burst (SLO: `TTFT ≤ 35 ms`, `TPOT ≤ 2.5 ms`)

| System | Topo | Policy | Weight | Elapsed (ms) | P99 TTFT (ms) | P99 TPOT (ms) | SLO Good | Goodput (rps) | Iso-Cost (rps/\$) | Energy (J) | Good tok/J | `host_blk` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU-AVX512` | `4c_4p` | cross | 1.00× | 66.00 | 34.68 | 4.93 | 2/10 | 30.30 | 0.275 | 2.82 | 8.50 | 0 |
| `CPU-ACE16` | `4c_4p` | cross | 1.00× | 63.94 | 34.59 | 4.83 | 2/10 | 31.28 | 0.284 | 2.74 | 8.77 | 0 |
| `shared_4ch` | `5c_4p1d` | serial | 1.00× | 39.66 | 20.79 | 3.23 | 7/10 | 176.49 | 1.401 | 2.13 | 31.52 | 15 |
| **`shared_4ch`** | **`5c_4p1d`** | **cross ★** | **1.00×** | **35.97** | **17.10** | **2.84** | **8/10** | **222.41 (7.34×)** | **1.765 (6.41×)** | **1.93** | **37.86 (4.45×)** | 87,844 |
| `g2_skew2` | `5c_4p1d` | cross | 1.00× | 37.78 | 18.72 | 3.00 | 7/10 | 185.27 | 1.470 | 2.03 | 33.08 | 28,439 |
| `g4_half_sk4` | `5c_4p1d` | cross | 1.00× | 38.67 | 19.60 | 3.10 | 7/10 | 181.04 | 1.437 | 2.07 | 32.33 | **6,735 (13.0×↓)** |
| `sel_g4_l0` | `5c_4p1d` | cross | 1.125× | 38.67 | 19.61 | 3.09 | 7/10 | 181.03 | 1.437 | 2.07 | 32.33 | **3,582 (24.5×↓)** |
| `full_2x2` | `5c_4p1d` | cross | 2.00× | 36.82 | 17.72 | 2.89 | 8/10 | 217.25 | 1.841 | 1.89 | 38.71 | 22,193 |

### 4A.2 `Azure Conv` Burst (SLO: `TTFT ≤ 16 ms`, `TPOT ≤ 1.2 ms`)

| System | Topo | Policy | Weight | Elapsed (ms) | P99 TTFT (ms) | P99 TPOT (ms) | SLO Good | Goodput (rps) | Iso-Cost (rps/\$) | Energy (J) | Good tok/J | `host_blk` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU-AVX512` | `4c_4p` | cross | 1.00× | 99.83 | 58.11 | 2.95 | **0/10** | **0.00** | 0.000 | 4.27 | 0.00 | 0 |
| `CPU-ACE16` | `4c_4p` | cross | 1.00× | 86.34 | 49.91 | 2.80 | **0/10** | **0.00** | 0.000 | 3.69 | 0.00 | 0 |
| `shared_4ch` | `5c_4p1d` | serial | 1.00× | 40.95 | 22.15 | 1.90 | 3/10 | 73.27 | 0.581 | 2.19 | 23.24 | 12 |
| **`shared_4ch`** | **`5c_4p1d`** | **cross ★** | **1.00×** | **37.93** | **19.52** | **1.73** | **5/10** | **131.82 (+79.8%)** | **1.046** | **2.03** | **48.69** | 66,927 |
| `g2_skew2` | `5c_4p1d` | cross | 1.00× | 40.01 | 21.07 | 1.81 | 3/10 | 74.98 | 0.595 | 2.14 | 23.78 | 11,009 |
| `g4_half_sk4` | `5c_4p1d` | cross | 1.00× | 40.79 | 21.73 | 1.86 | 3/10 | 73.55 | 0.584 | 2.19 | 23.33 | **661 (101×↓)** |
| `sel_g4_l0` | `5c_4p1d` | cross | 1.125× | 40.78 | 21.78 | 1.86 | 3/10 | 73.56 | 0.584 | 2.19 | 23.33 | 2,282 |
| `full_2x2` | `5c_4p1d` | cross | 2.00× | 39.22 | 20.42 | 1.77 | 5/10 | 127.48 | 1.080 | 2.01 | 49.30 | 12,913 |

---

## Step 4B & Step 5: Full 28-Layer `Qwen2.5-7B` Iso-Capacity, Iso-Bandwidth, Iso-Cost & Break-Even Analysis

Calibrated directly from the 24 real-shape `gem5.fast` O3 runs in Step 3 (`pre64`: `1.53 s` `Shared-4ch` / `2.04 s` `G=L/2, G=4` / `3.10 s` `Full 2+2`; `dec B=4 S=128`: `90.6 ms` `PIM-4ch` / `154.4 ms` `PIM-2ch` / `1,394 ms` `CPU-ACE16` / `3,645 ms` `CPU-AVX512`), evaluated over 200 real requests each from `AzureLLMInferenceTrace_code.csv` (mean 1,794 prompt / 23 gen tokens) and `AzureLLMInferenceTrace_conv.csv` (mean 928 prompt / 185 gen tokens) using a symmetric `G=4` (7-slice) continuous-batching scheduler across `16/24/32/64 GiB` and `DDR5-4ch / LPDDR5X-8ch / DDR5-8ch`.

### 5.1 Exact Iso-Capacity Concurrent KV Slot Limits (`Pure BF16 Qwen2.5-7B`, `4K` Context = `512 MiB/slot`)

| Placement Policy | Weight Copy | `16 GiB` | `24 GiB` | `32 GiB` | `64 GiB` | Capacity Ratio vs `Full 2+2` (`32 GiB`) |
|---|---:|---:|---:|---:|---:|---:|
| `CPU-AVX512` / `CPU-ACE16` | 1.00× | 6 | 43 | 79 | 225 | 4.65× |
| **`Shared-4ch` (Single-Copy) ★** | **1.00×** | **6** | **42** | **79** | **225** | **4.65× (No OOM at 16/24 GiB)** |
| `Half-Depth G=L/2` / `G=4` | 1.00× | 0 | 31 | 68 | 214 | 4.00× (No OOM at 24 GiB) |
| `Selective 12.5%` | 1.125× | 0 | 17 | 54 | 200 | 3.18× |
| `Full 2+2` (Legacy Dual-Copy) | 2.00× | **0 (OOM)** | **0 (OOM)** | 17 | 90 | 1.00× |

### 5.2 Full 28-Layer `Azure Conv` Offered-Load & Iso-Capacity/Bandwidth Summary

| Config | System | Slots | Cost (\$) | Offered `0.008` SLO% (P99 TPOT) | Offered `0.014` SLO% (Goodput) | Mid (`0.020×BW`) Raw Output (tok/s) | Mid P99 TTFT / TPOT | Energy (tok/J) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `24G DDR5-4ch` | `Full 2+2 Cross (2.0×)` | **0 (OOM)** | \$228 | **0.0% (OOM)** | **0.0% (OOM)** | **0.00** | OOM | 0.0000 |
| `24G DDR5-4ch` | **`Shared-4ch Cross (1.0×)`** | **42** | \$236 | **98.0% (292.5 ms)** | **89.5% (0.0125 rps)** | **3.42** | **603 s / 312.6 ms** | **0.0555** |
| `32G DDR5-4ch` | `CPU-AVX512 (4P)` | 79 | \$260 | 0.0% (5,320 ms) | 0.0% (0.0000) | 0.68 | 39,949 s / 7,843 ms | 0.0127 |
| `32G DDR5-4ch` | `CPU-ACE16 (4P)` | 79 | \$260 | 0.0% (2,215 ms) | 0.0% (0.0000) | 1.27 | 16,651 s / 3,104 ms | 0.0238 |
| `32G DDR5-4ch` | `Shared-4ch Serial (1.0×)` | 79 | \$276 | 97.0% (328.6 ms) | 75.0% (0.0104 rps) | 3.32 | 814 s / 353.0 ms | 0.0514 |
| `32G DDR5-4ch` | **`Shared-4ch Cross (1.0×) ★`** | **79** | **\$276** | **98.0% (292.5 ms)** | **89.5% (0.0125 rps)** | **3.42 (5.03×/2.69×)** | **603 s / 312.6 ms** | **0.0530 (4.17×/2.23×)** |
| `32G DDR5-4ch` | `Grouped G=4 Cross (1.0×)` | 68 | \$276 | **92.5% (315.3 ms)** | 64.0% (0.0089 rps) | 3.29 | 875 s / 368.2 ms | 0.0510 |
| `32G DDR5-4ch` | `Half-Depth G=L/2 Cross (1.0×)` | 68 | \$276 | 85.0% (380 ms) | 56.5% (0.0079 rps) | 3.11 | 1,309 s / 442.6 ms | 0.0483 |
| `32G DDR5-4ch` | `Full 2+2 Cross (2.0×)` | 17 | \$268 | 72.5% (444.7 ms) | 38.5% (0.0051 rps) | 2.81 | 2,343 s / 513.4 ms | 0.0454 |
| `32G LPDDR5X-8ch` | **`Shared-8ch Cross (1.0×)`** | **79** | **\$304** | **98.0% (201.7 ms)** | **89.5% (0.0181 rps)** | **4.96** | **416 s / 215.6 ms** | **0.0798 (1.51×↑)** |
| `32G DDR5-8ch` | **`Shared-8ch Cross (1.0×)`** | **79** | **\$292** | **98.0% (158.1 ms)** | **89.5% (0.0231 rps)** | **6.33** | **326 s / 169.0 ms** | **0.0908 (1.71×↑)** |

### 5.3 Full 28-Layer `Azure Code` (77:1 Prefill-Heavy) & Break-Even PIM Cost Ceiling (`32 GiB`)

On `Azure Code` (where `90%` of execution time is `4P` ACE Prefill shared by both `CPU-ACE16` and PIM), **`Shared-4ch Cross (1.0×)`** still reduces **P99 TPOT by `7.1×–12.1×`** (`292.9 ms` vs `2,086.6 ms` `CPU-ACE16` / `3,556.3 ms` `CPU-AVX512`), cuts **P99 TTFT by `2.25×` vs `2.0× Full 2+2`** (`4,460 s` vs `10,043 s`), delivers **`6×–13.6×` higher SLO Goodput than `Full 2+2`**, and remains **cost-positive across every memory technology**:

| Trace | Memory Subsystem (`32 GiB`) | Best CPU (`ACE16`) tok/s | `Shared Cross` tok/s | Raw Speedup | CPU System Cost | PIM System Cost (Actual Premium) | Break-Even PIM Premium Ceiling | Safety Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Azure Conv` | `DDR5-4ch` | 1.275 | **3.422** | **2.68×** | \$260 | \$276 (+\$16) | **+\$438.0** | **27.4×** |
| `Azure Conv` | `LPDDR5X-8ch` | 1.848 | **4.962** | **2.68×** | \$276 | \$304 (+\$28) | **+\$465.0** | **16.6×** |
| `Azure Conv` | `DDR5-8ch` | 2.358 | **6.331** | **2.68×** | \$260 | \$292 (+\$32) | **+\$438.0** | **13.7×** |
| `Azure Code` | `DDR5-4ch` | 0.187 | **0.211** | **1.13×** | \$260 | \$276 (+\$16) | **+\$32.8** | **2.05×** |
| `Azure Code` | `LPDDR5X-8ch` | 0.272 | **0.306** | **1.13×** | \$276 | \$304 (+\$28) | **+\$34.8** | **1.24×** |
| `Azure Code` | `DDR5-8ch` | 0.347 | **0.390** | **1.13×** | \$260 | \$292 (+\$32) | **+\$32.8** | **1.03×** |

---

## Next Research Direction (Post-P3 → CCF-A Paper Finalization)

1. **Zig-Zag Causal Attention Row Pairing (`4P` / `8P`)**: Eliminate the `1.80×` triangular Prefill imbalance observed in Step 2 (`[26.7M..47.9M]` cycles) by pairing outer and inner token slices `{0..7, 56..63}` across ACE cores, unlocking near-linear multi-core TTFT scaling.
2. **CPU/NPU + PIM Heterogeneous Extension**: Generalize the `ace_prefill_threads` + dedicated `1D` PIM Decode runtime and `compile_adaptive_policy()` cost model from x86 ACE systolic arrays to hybrid **CPU/NPU Prefill + LPDDR5X-PIM Decode** SoCs (e.g., AI PC / edge server architectures), directly building on the P3 `LPDDR5X-8ch` iso-bandwidth and energy framework.
