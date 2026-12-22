# P6 Compiler-Microarchitecture Performance Optimization Report (`feat/p6-perf-opt`)

> **Scope & Provenance Statement**: All core kernel, contention, async Decode, replication, dynamic-cadence, and `lm_head` results below are **direct cycle-accurate `gem5.fast` O3 measurements** on authentic BF16 precision with exact deterministic FP32 accumulation (0-ULP KV cache, $\le 1\text{ ULP}$ FP32 logits, verified via Intel SDE + `oracle.py`/`oracle_hybrid.py`). All 28-layer `Qwen2.5-7B` service-level tables in Section 6 are **explicitly marked as 28-layer analytical projections** ($14\times$ measured 2-layer O3 anchors + direct measured full-vocabulary `lm_head` O3, using the exact P4/P5 queue-faithful simulator) and are **never** presented as full 28-layer gem5 runs. Backward compatibility with all P0–P5 gates (`scripts/check_p5.sh`: **91/91 PASS**, all 12 `planning_sha256` functions and `oracle.py` byte-identical) is 100% preserved.

---

## Executive Summary of All 6 Roadmap Items

| Priority | Optimization Item | Key Mechanism Implemented | Direct Measured `gem5.fast` O3 Headline Result | Projected 28L Service Impact (`Qwen2.5-7B`, 32 GiB DDR5-4ch) |
|---|---|---|---|---|
| **P0 #1** | 8P Weight Reuse & Redundant DRAM Read Reduction | **Hybrid-8P** (`Attn 2×4 + FFN 1×8`, decoupled `ffn_tensor_parallel=8` with unrolled 8-way AVX-512 reduction) | `M=64`: **`34.13 ms`** vs P5 `2×4` `44.81 ms` (**1.313×**, **-35.0% / -732 MiB** DRAM reads); `M=32`: **`1.504×`** (-39.6% reads); `M=16`: **`1.365×`** (0 idle cores!) | Single-handedly lifts 1,200-req unseen holdout SLO from `82.75%` (P5 `2×4`) to **`94.00%`**, cutting worst P99 TTFT `2.03×` (`573.8 → 282.9 s`) |
| **P0 #2** | Shared-DDR ACE vs PIM Contention Control | **Patch 0018 v2** (`readEntries`-only demand gating, coarse `div=2` + `1200 ns` host-burst coalescing, negative rank-stagger ablation, and NeuPIMs-style `--pim-dual-row-buffer`) + multi-core `pimPrefillOverlapTicks` fix | *Commodity Single-RB (`d2_ht1200`)*: slashes `row_conf` **-79.8% to -82.5%** (`681K→137K`) & `host_blk` **-54.2% to -68.7%** (`Hybrid-8P db4`: `51.11 ms`). *Dual-RB Co-Design*: `0` `blk`/`rconf`, **92.9%–98.5% Decode hiding**, `Hybrid-8P db4` **`35.03 ms`** (**1.48×** vs Single-RB Cross, **1.80×** vs P5 `2×4`) | On `azure_conv 0.036 rps`, Dual-RB lifts SLO attainment from `65.0%` (Single-RB) to **`93.0%`** (**2.27×** P5 `2×4`) and cuts P99 TTFT to **`87.2 s`** (**5.91×** lower than P5 `2×4`) |
| **P1 #3** | Continuous Async Multi-Batch Decode & Slice/Barrier Overhead | Streaming `Q→K→V` & per-`(j, kh)` `GQA_QK → AVX-512F 0-ULP Softmax → GQA_PV`, lean MMIO staging (`20→3` fences/cmd), packed 64-bit C11 atomic spin-assisted Prefill barrier | **7B 2L Decode**: `S=128` `6.52→5.82 ms` (**1.12×**); **`S=2048` `13.55→7.88 ms` (`1.720×` faster!! `7.64 ms` Dual-RB = `1.774×`)**. **8L Full Replay**: `-20.3%` to `-27.8%` `pimHostWaitTicks`; `K=1` slice overhead only **`+0.65%`** elapsed while cutting P99 TPOT **9.0×** (`3.53→0.39 ms`) | Eliminates long-context Decode bottleneck (`28L S=2048`: `189.7 → 110.3 ms`), cutting worst P99 TPOT across holdouts from `188.4 → 161.8 ms` |
| **P1 #4** | Out-of-L2 Selective Replication Evaluation | Direct O3 sweep at **`32× L2` (`16 MiB` 8L)** and **`1,778× L2` (`889 MiB` 2L 7B)** comparing `Shared (1.0×)`, `Staggered G-half (1.0×)`, `Selective Whole-Layer (1.25–1.5×)`, and `Full 2+2 (2.0×)` | At **both** `32× L2` (`24.54/24.78 ms` vs `26.29–28.07 ms`) and `1,778× L2` (`35.03/51.11 ms` vs `54.29–74.22 ms`), **zero-replication shared 4ch DDR5 strictly dominates** `Staggered`, `Selective`, and `Full 2+2` on **both** latency and KV capacity | Proves compiler-selected $R=0$ (zero replication) maximizes 24/32 GiB KV slots (`42 / 79` vs `0 / 17` for `Full 2+2`) with zero latency sacrifice |
| **P2 #5** | TTFT/TPOT-Aware Adaptive Scheduling | Opt-in C runtime closed-form **Dynamic $K_{\text{eff}}(t)$** controller (`--tpot-slo-ns`, `--ttft-slo-ns`, `--slice-coarse`) + Tail-Guarded offline selector | **Real 8L gem5 O3**: `cross_dyn_bal` (`widths={'8':1,'4':10}`) strictly dominates fixed `K=4` (`21.61` vs `21.66 ms`, fewer epochs `13` vs `14`); `cross_dyn_tight` exhibits live 3-way adaptation (`{'8':1,'2':16,'4':2}`, `-19.2%` epochs vs fixed `K=2`, P99 TPOT `0.94 ms < 1.50 ms` SLO) | On P5 1,200-req holdout: fixes P5 unguarded tuning's P99 TPOT blowup (`442.8→253.4 ms` / `181.6 ms` Dual-RB) and wins **95.42%** (P5 rates) / **85.50%** (stress rates) |
| **P2 #6** | Full 7B Service-Level Evaluation & Paper Baselines | Direct O3 full-vocab `Qwen2.5-7B lm_head` (`V=152,064, H=3,584 = 1,039.5 MiB`), missing `Hybrid-8P` `B=1..3` & `M=16,32` O3 anchors, 12-system 28L Azure tables | **`lm_head` O3**: `CPU 1c = 129.75 ms`, `4c = 37.30 ms`, `8c = 24.97 ms` vs **`PIM 4ch B=1 = 3.30 ms` (`39.3×` vs 1c, `7.57×` vs 8c)** and **`PIM 4ch B=4 = 8.26 ms` (`2.07 ms/tok`, `12.1×` per token vs 8c CPU)** | Full 12-baseline comparison across `24 GiB` & `32 GiB` DDR5-4ch (`CPU-AVX512`, `CPU-ACE16`, `Full 2+2`, `G-half`, `Selective`, `P3–P6`) |

---

## 1. P0 #1: Decoupled 8P Weight-Reuse Grid (`Hybrid-8P`: Attn `2×4` + FFN `1×8`)

**Root Cause Diagnosed**: On `Qwen2.5-7B` (`H=3584, 28Q/4KV, F=18944`), Attention has only `4` KV heads (`tp <= 4`), so P5's uniform `2×4` 8P grid duplicated all `777 MiB` of FFN projection weights across 2 row-groups (`2,094 MiB` DRAM reads per 2 layers, saturating the 4-channel bus at `71.9%` and making `M=32` *slower* than 4P `1×4`, while leaving 4 of 8 cores completely idle at `M=16`).

**Solution Implemented**: Decoupled FFN tensor degree `ffn_tensor_parallel = 8` (`1×8` over `F = 18,944 = 8 × 2,368` columns, `87.3%` of layer weights!) while keeping Attention at `2×4` (`4` GQA groups × `2` M-row groups), plus an unrolled 8-way exact-rank-order AVX-512F reduction (`ace_tp_reduce_res_rmsnorm_avx10`). Every FFN weight byte is read **once** across all 8 cores, and all 8 cores remain active even at `M=16`.

**Direct Measured 2-Layer `Qwen2.5-7B` `gem5.fast` O3 Results** ([p6_7b_p0_8p_reuse.json](p6_7b_p0_8p_reuse.json), 19/19 runs):

| Workload (`2L Qwen2.5-7B`) | P4 `1×4` (4P) | P5 `2×4` (8P) | **P6 `Hybrid-8P` (8P)** | Speedup vs P5 `2×4` | Speedup vs P4 `1×4` | DRAM Reads (`2×4 → Hybrid-8P`) |
|---|---:|---:|---:|---:|---:|---|
| Prefill `M=64, pos=0` | `53.28 ms` (`1,244 MiB`) | `44.81 ms` (`2,094 MiB`) | **`34.13 ms`** (`1,362 MiB`) | **`1.313×`** | **`1.561×`** (`5.10×` vs 1P) | **`-732 MiB (-35.0%)`** |
| Prefill `M=32, pos=0` | `34.45 ms` (`1,045 MiB`) | `36.46 ms` (`1,927 MiB`) | **`24.24 ms`** (`1,163 MiB`) | **`1.504×`** | **`1.421×`** | **`-764 MiB (-39.6%)`** |
| Prefill `M=16, pos=0` | `26.47 ms` (`963 MiB`) | `26.42 ms` (`963 MiB`, 4 idle) | **`19.35 ms`** (`962 MiB`, 8 active) | **`1.365×`** | **`1.368×`** | **`0 MiB` extra** |
| Prefill `M=64, pos=512` | `60.20 ms` (`1,254 MiB`) | `51.66 ms` (`2,109 MiB`) | **`40.76 ms`** (`1,375 MiB`) | **`1.267×`** | **`1.477×`** | **`-734 MiB (-34.8%)`** |
| Paired `db=1` Serial (`B=4,S=128`) | `59.70 ms` | `51.32 ms` | **`40.37 ms`** | **`1.271×`** | **`1.479×`** | `-732 MiB (-35.0%)` |
| Paired `db=1` Cross (`B=4,S=128`) | `57.19 ms` | `49.06 ms` | **`38.28 ms`** | **`1.282×`** | **`1.494×`** | `-733 MiB (-35.0%)` |
| Paired `db=4` Serial (`B=4,S=128`) | `78.82 ms` | `70.51 ms` | **`59.79 ms`** (`57.05 ms` w/ P1#3) | **`1.179×`** (`1.236×`) | **`1.318×`** (`1.382×`) | `-733 MiB (-34.9%)` |
| Paired `db=4` Cross (`B=4,S=128`) | `69.49 ms` | `63.03 ms` | **`51.68 ms`** (`35.03 ms` Dual-RB) | **`1.220×`** (**`1.799×`**) | **`1.345×`** (**`1.984×`**) | **`-736 MiB (-35.0%)`** |

---

## 2. P0 #2: Shared-DDR ACE vs PIM Contention Control (`Patch 0018 v2` + Dual-RB Co-Design)

**Microarchitectural Analysis & Negative Findings**:
1. **Multi-core overlap counter bug fixed** (`ace_pim_doorbell.cc`): Previously gated `pimPrefillOverlapTicks` on `!hostWaiting`, undercounting true multi-core `4P/8P+1D` overlap by 99% whenever the dedicated Decode thread waited on the ring. Fixed to record `pimPrefillOverlapTicks` whenever `pimBusy && hostInPrefill` (preserving exact 1C behavior).
2. **Naive Rank Staggering (`--pim-rank-stagger`) degrades performance under `RoRaBaCoCh`**: Because Prefill weight tiles stripe across both ranks of every channel, alternating Rank 0 and Rank 1 doubles PIM wall duration and leaves one rank blocking Prefill for $2\times$ longer (`1×4 db4`: `69.49 → 75.84 ms`, `host_blk 10.95M → 58.52M`; `Hybrid-8P db4`: `51.68 → 55.79 ms`, `host_blk 24.68M → 194.15M`). Furthermore, gating on `writeEntries` (which stays nonzero below `writeLowThresh` in gem5) falsely penalized standalone Decode (`6.52 → 12.69 ms`). Patch `0018 v2` restricts opt-in host-turn gating strictly to demand reads (`readEntries > 0`).
3. **Micro-quantum host turns (`ht200`/`ht320` at `div=8`) double `PREA` row conflicts** (`527K → 1.31M` on `1×4`, `714K → 1.55M` on `Hybrid-8P`) because interrupting every `487 ns` sub-quantum lets Prefill open more banks only to be precharged again 200–320 ns later.
4. **What Actually Works — Two-Tier Solution**:
   - **Tier 1 (Commodity Single-Row-Buffer DDR5, Zero Die Changes — Coarse Quantum `div=2` + Demand-Read `1200 ns` Host Burst)**: Cuts `PREA` row conflicts by **79.8%–82.5%** and blocked host packets by **54.2%–68.7%**, reducing `Hybrid-8P db4` FFN time by `-1.50 ms` (`51.72 → 51.11 ms`).
   - **Tier 2 (NeuPIMs-Style Shadow Dual-Row-Buffer `--pim-dual-row-buffer`, Exact Shared CA/DQ Bus)**: Eliminates `PREA` (`row_conf = 0`) and `PIM_DRAIN` (`host_blk = 0`), unlocking **92.9%–98.5% Decode hiding** on single-copy 4-channel DDR5!

**Direct Measured 2-Layer `Qwen2.5-7B` `gem5.fast` O3 Contention Ladder** ([p6_7b_p0_contention.json](p6_7b_p0_contention.json) & [p6_7b_p0_contention_v2.json](p6_7b_p0_contention_v2.json), 41 runs):

| Case (`2L Qwen2.5-7B`, `B=4`) | Policy / Arbitration | 2L ROI | FFN Time | `host_blk` | `row_conf` | `avgQLat` | Decode Hiding |
|---|---|---:|---:|---:|---:|---:|---:|
| `1×4 db4` (`S=128`) | Serial (baseline) | `78.82 ms` | `42.30 ms` | `191` | `147` | `31.4 ns` | `0.0%` |
| `1×4 db4` (`S=128`) | Cross Legacy (`div=8`) | `69.49 ms` | `52.58 ms` | `10,954,804` | `526,822` | `68.3 ns` | `35.8%` |
| `1×4 db4` (`S=128`) | Cross `stag` (negative ablation) | `75.84 ms` | `60.36 ms` | `58,522,491` | `1,272,960` | `74.0 ns` | `11.4%` |
| `1×4 db4` (`S=128`) | Cross `ht320` (`div=8`) | `69.07 ms` | `54.97 ms` | `11,935,140` | `1,312,498` | `71.5 ns` | `37.4%` |
| `1×4 db4` (`S=128`) | **Cross `d2_ht1200` (Single-RB opt)** | **`68.98 ms`** | `54.73 ms` | **`3,423,522` (-68.7%)** | **`92,298` (-82.5%)** | `70.4 ns` | `37.7%` |
| `1×4 db4` (`S=128`) | **Cross `Dual-RB` (Co-Design)** | **`53.73 ms`** | **`42.88 ms`** | **`0`** | **`0`** | **`33.7 ns`** | **`98.0%`** |
| `Hybrid-8P db4` (`S=128`) | Serial (w/ P1 #3) | `57.05 ms` | `25.70 ms` | `3,610` | `1,431` | `61.7 ns` | `0.0%` |
| `Hybrid-8P db4` (`S=128`) | Cross Legacy (`div=8`, w/ P1 #3) | `51.72 ms` | `37.79 ms` | `25,003,776` | `681,314` | `134.0 ns` | `23.4%` |
| `Hybrid-8P db4` (`S=128`) | Cross `ht200_stg` (negative) | `55.79 ms` | `41.36 ms` | `194,151,111` | `1,968,602` | `135.2 ns` | `15.3%` |
| `Hybrid-8P db4` (`S=128`) | **Cross `d2_ht1200` (Single-RB opt)** | **`51.11 ms`** | **`36.29 ms`** | **`11,451,719` (-54.2%)** | **`137,332` (-79.8%)** | `134.5 ns` | `26.1%` |
| `Hybrid-8P db4` (`S=128`) | **Cross `Dual-RB` (Co-Design)** | **`35.03 ms`** | **`26.48 ms`** | **`0`** | **`0`** | **`66.2 ns`** | **`96.7%`** |
| `Hybrid-8P db1` (`S=128`) | Cross Legacy → **`Dual-RB`** | `38.28 →` **`34.36 ms`** | `25.84 → 25.95 ms` | `4.89M →` **`0`** | `146.6K →` **`0`** | `78.2 → 63.5 ns` | `32.1% →` **`98.5%`** |
| `Hybrid-8P db1` (`S=2048`) | Cross Legacy → **`Dual-RB`** | `39.17 →` **`34.81 ms`** | `30.63 → 26.28 ms` | `7.48M →` **`0`** | `203.2K →` **`0`** | `81.9 → 64.6 ns` | `62.5% →` **`92.9%`** |

---

## 3. P1 #3: Continuous Async Multi-Batch Decode & Slice/Barrier Overhead

**Mechanisms Implemented** (100% 0-ULP bit-exact, verified via Intel SDE + `test_p6_p1_p2.py` + `check_p5.sh`):
1. **Streaming `Q→K→V` & Per-`(j, kh)` `GQA_QK → Softmax → GQA_PV` Pipelining** (`runtime/ace_decode_progress.c`): Waits per-ticket (`t_q`, `t_k`, `t_v`, `t_qk_first + slot`, `t_pv_first + slot`) so CPU Softmax, RoPE, and BF16 packing overlap continuously with remaining PIM commands (zero arena size change; falls back automatically when `ring_y` is full at `S=2048` while still streaming `15/16` of Softmax behind QK!).
2. **Exact 0-ULP AVX-512F Decode Post-Ops** (`runtime/ace_nn_ops_avx10.c`): 16-wide `ace_add_fp32_avx10`, `ace_fp32_to_bf16_avx10`, and midpoint-repaired `ace_decode_softmax_bf16_avx10` (with `target("no-avx")` scalar reduction avoiding unsupported VEX `vblendvps`).
3. **Lean MMIO Fencing** (`runtime/ace_addressed_pim.c`): Cuts `ace_ring_submit` from `20` to `3` O3 pipeline fences (`sfence` → staged UC stores `0x60..0x18` → `sfence+0xA0+mfence`) and halves wait poll stride (`32→16` pauses).
4. **Packed 64-bit C11 Atomic Spin-Assisted Prefill Barrier** (`runtime/ace_inference.c`, `qwen7b_tp_driver.c`): Packs `(gen << 16) | (phase << 8) | active` into a single `_Atomic uint64_t` with Dekker `seq_cst` sleep fallback — zero futex lock storms on hot barriers and 100% deadlock-free under SDE oversubscription.

**Direct Measured Results**:
- **2-Layer `Qwen2.5-7B` Standalone Decode (`B=4`)**:
  - `S=128`: `6.52 ms` → **`5.82 ms`** (**`1.120×`**, Dual-RB **`5.77 ms`**)
  - `S=2048`: `13.55 ms` → **`7.88 ms`** (**`1.720×`**, `-5.67 ms` / `-41.8%`! Dual-RB **`7.64 ms` = `1.774×`**)
  - `B=1/2/3/4` (`S=128`, post-P1 #3): **`2.46 / 2.89 / 4.37 / 5.82 ms`** (projected 28L: **`34.4 / 40.5 / 61.2 / 81.5 ms`**)
- **8-Layer `1×4 TP=4` Full-Inference Replay (`base` vs `opt`, [p6_p1_async_base.json](p6_p1_async_base.json) vs [p6_p1_async_opt.json](p6_p1_async_opt.json))**:

| Config (`8L`, `4P+1D`, `B=4`) | Base Elapsed | **Opt Elapsed** | Base P99 TTFT | **Opt P99 TTFT** | P99 TPOT | P99 ITL | `pimHostWaitTicks` (`Base → Opt`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `k0_serial` (`K=8`) | `24.28 ms` | **`23.08 ms`** (-4.9%) | `23.30 ms` | **`22.35 ms`** | `3.88 ms` | `4.92 ms` | `0.59 → 0.47 ms` (**-20.3%**) |
| `k0_cross` (`K=8`) | `22.16 ms` | **`21.52 ms`** (-2.9%) | `21.18 ms` | **`20.79 ms`** | `3.53 ms` | `4.57 ms` | `0.62 → 0.48 ms` (**-22.6%**) |
| `k4_cross` (`K=4`) | `21.94 ms` | **`21.37 ms`** (-2.6%) | `21.40 ms` | **`20.97 ms`** | `1.86 ms` | `2.81 ms` | `0.79 → 0.57 ms` (**-27.8%**) |
| `k2_cross` (`K=2`) | `22.04 ms` | **`21.63 ms`** (-1.9%) | `21.50 ms` | **`21.23 ms`** | `0.87 ms` | `1.27 ms` | `1.13 → 0.82 ms` (**-27.4%**) |
| `k1_cross` (`K=1`) | `22.13 ms` | **`21.66 ms`** (-2.1%) | `21.59 ms` | **`21.26 ms`** | **`0.39 ms`** | **`0.46 ms`** | `1.13 → 0.82 ms` (**-27.4%**) |

---

## 4. P1 #4: Out-of-L2 Selective Replication Evaluation (`32× L2` & `1,778× L2`)

Resolves P5's L2-resident limitation (`288 KiB < 512 KiB L2`) at **two strictly out-of-L2 scales**:
1. **8-Layer Full-Inference Out-of-L2 (`16 MiB = 32× L2`, `127 MiB` streamed, [p6_replica_outl2.json](p6_replica_outl2.json))**:
   - **`shared_drb` (0 rep)**: **`24.54 ms`** (`ttft99 = 24.10 ms`, `tpot99 = 0.98 ms`, `blk = 0`, `rconf = 0`) — **#1 fastest**.
   - **`shared_legacy` (0 rep)**: **`24.78 ms`** (`ttft99 = 24.34 ms`, `tpot99 = 1.00 ms`) — **#2 fastest**.
   - **`shared_d2_ht1200` (0 rep)**: **`24.96 ms`** (`blk -17.7%`, `rconf -16.0%` vs `shared_legacy`).
   - `full_2x2` (`16 MiB` rep, `2.0×`): `26.29 ms` (+6.1% slower than `shared_legacy` despite `2×` weight memory!).
   - `staggered_ghalf` (`0 rep`): `27.59 ms`; `staggered_g2`: `27.69 ms`.
   - `selective_p5_p0` (`4 MiB` rep, `1.25×`): `27.85 ms`; `selective_whole_p1` (`4 MiB` rep, `1.25×`): `28.07 ms` (cuts `blk -26%` & `rconf -21%` vs `staggered`, but 2-channel bandwidth loss outweighs contention savings).
2. **2-Layer `Qwen2.5-7B` Out-of-L2 (`889 MiB = 1,778× L2`, `Hybrid-8P`, [p6_7b_p1_7b_replica.json](p6_7b_p1_7b_replica.json))**:

| Placement (`2L 7B Hybrid-8P`, `B=4, S=128`) | Weight Footprint | 32 GiB / 24 GiB KV Slots | `db=1` Serial | **`db=1` Cross** | **`db=4` Cross** | `ffn` (`db=4`) | `blk` (`db=4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Shared 4ch + Dual-RB`** | **`1.0×` (0 rep)** | **`79 / 42`** | `40.37 ms` | **`34.36 ms`** | **`35.03 ms`** | **`26.48 ms`** | **`0`** |
| **`Shared 4ch Single-RB (`d2_ht1200`)`** | **`1.0×` (0 rep)** | **`79 / 42`** | `40.37 ms` | **`38.28 ms`** | **`51.11 ms`** | **`36.29 ms`** | `11.45M` |
| `Full 2+2 (2× Copy)` | `2.0×` (`889 MiB` rep) | `17 / 0 (OOM)` | `64.62 ms` | `54.27 ms` | `54.29 ms` | `41.33 ms` | `4,521` |
| `Staggered G-half (2+2)` | `1.0×` (0 rep) | `68 / 31` | `56.55 ms` | `51.43 ms` | `67.30 ms` | `35.08 ms` | `21,801` |
| `Selective Whole-L1 (2+2)` | `1.5×` (`445 MiB` rep) | `38 / 1` | `63.76 ms` | `58.53 ms` | `74.22 ms` | `40.85 ms` | `37,608` |

**Conclusion**: At both `32× L2` and `1,778× L2`, halving Prefill channels (`4 → 2`) inflicts a `+45%–60%` FFN streaming penalty (`25.6 → 35.1–41.4 ms`) that overwhelms the benefit of channel isolation. Consequently, **compiler-selected zero replication ($R=0$) on shared 4-channel DDR5 + contention control is strictly Pareto-optimal** across both latency and KV capacity.

---

## 5. P2 #5: TTFT/TPOT-Aware Adaptive Scheduling (Runtime Dynamic $K_{\text{eff}}(t)$)

**Implemented Opt-In C Runtime Controller** (`ace_queue_update_slice_layers`, `ace_stream_set_slice_layers`, `tools/ace-run/{main.c,replay.c}`, `--tpot-slo-ns`, `--ttft-slo-ns`, `--slice-coarse`):
- When `N_dec == 0` (cold Prefill), widens $K_{\text{eff}} = L$ (zero unnecessary slice epochs).
- When `N_dec > 0`, self-calibrates EMA per-layer Prefill & Decode latency and chooses $K_{\text{eff}} = \text{clamp}(\lfloor(\text{SLO}_{\text{TPOT}} - \text{age}_{\max} - \hat{t}_{\text{dec}})/\hat{t}_{\text{pre,1L}}\rfloor, K_{\text{fine}}, K_{\text{coarse}})$, tightening to $K_{\text{fine}}$ on TPOT urgency ($\text{age}_{\max} \ge 0.5\,\text{SLO}_{\text{TPOT}}$) and boosting to $K_{\text{coarse}}$ on TTFT urgency when TPOT has $\ge 30\%$ headroom.

**Direct Measured 8-Layer `gem5.fast` O3 Replay Results** ([p6_p2_dynamic_k_o3.json](p6_p2_dynamic_k_o3.json)):

| Policy (`8L`, `4P+1D`, `B=4`) | Elapsed | P99 TTFT | P99 TPOT | P99 ITL | Epochs | Observed Live Slice Widths (`K`) |
|---|---:|---:|---:|---:|---:|---|
| `serial_k0` | `23.75 ms` | `22.58 ms` | `3.85 ms` | `5.08 ms` | `9` | `{'8': 6}` |
| `cross_k0_fixed` (`K=8`) | `22.05 ms` | `20.88 ms` | `3.51 ms` | `4.61 ms` | `9` | `{'8': 6}` |
| `cross_k4_fixed` (`K=4`) | `21.66 ms` | `21.15 ms` | `1.68 ms` | `2.82 ms` | `14` | `{'4': 12}` |
| `cross_k2_fixed` (`K=2`) | `21.58 ms` | `21.18 ms` | `0.85 ms` | `1.27 ms` | `26` | `{'2': 24}` |
| **`cross_dyn_bal`** (`TPOT SLO=2.6 ms`) | **`21.61 ms`** | **`21.10 ms`** | **`1.68 ms`** | **`2.80 ms`** | **`13`** | **`{'8': 1, '4': 10}`** *(strictly dominates fixed `K=4`!)* |
| **`cross_dyn_tight`** (`TPOT SLO=1.5 ms`) | **`21.65 ms`** | `21.26 ms` | **`0.94 ms`** | **`1.77 ms`** | **`21`** | **`{'8': 1, '2': 16, '4': 2}`** *(3-way live adaptation, `-19.2%` epochs vs `K=2`!)* |

---

## 6. P2 #6: Full-Vocab `lm_head` O3 & Projected 28-Layer `Qwen2.5-7B` Service-Level Paper Baselines

### 6.1 Direct Measured Full-Vocab `Qwen2.5-7B lm_head` (`V=152,064, H=3,584 = 1,039.5 MiB` BF16, [p6_7b_lmhead.json](p6_7b_lmhead.json))

| Backend | Batch | Total ROI | `lm_head` MatVec | Argmax | Embed + RMSNorm | Host DRAM Read | PIM Burst | Speedup vs CPU-1c / CPU-8c |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU AVX-512F `1c` | `1` | `129.75 ms` | `129.73 ms` | fused | `17.9 us` | `1,040 MiB` | `0` | `1.00× / 0.19×` |
| CPU AVX-512F `4c` | `1` | `37.30 ms` | `37.28 ms` | fused | `17.9 us` | `1,040 MiB` | `0` | `3.48× / 0.67×` |
| CPU AVX-512F `8c` | `1` | `24.97 ms` | `24.95 ms` | fused | `17.9 us` | `1,040 MiB` | `0` | `5.20× / 1.00×` |
| **4-ch DDR5-PIM** | **`1`** | **`3.30 ms`** | **`2.64 ms`** | `0.64 ms` | `17.8 us` | `1 MiB` | `1,040 MiB` | **`39.3× / 7.57×`** |
| **4-ch DDR5-PIM** | **`4`** | **`8.26 ms`** (`2.07 ms/tok`) | **`5.63 ms`** | `2.56 ms` | `66.9 us` | `2 MiB` | `1,040 MiB` | **`62.8× / 12.1×` per token!** |

> **Key Insight**: Leaving `Qwen2.5-7B`'s `1.04 GiB` `lm_head` on CPU (`~100 ms` for `B=4` even on 8 AVX-512 cores) would *double* total 28-layer Decode latency (`81.5 ms`). Offloading `lm_head` to 4-channel DDR5-PIM keeps full-vocabulary sampling to just **`8.26 ms`** (`2.07 ms/token`, `9.2%` of end-to-end Decode time).

### 6.2 Projected 28-Layer `Qwen2.5-7B` Unseen 1,200-Request Holdout Summary (`32 GiB DDR5-4ch`, [p6_qwen7b_service_eval.json](p6_qwen7b_service_eval.json))

*(28-layer analytical projections from P3/P4/P5 53-point calibration + P6 2-layer O3 anchors; matches `check_p5.sh` exactly at `959/1200` for P4 `1×4` and `993/1200` for P5 `2×4`.)*

| System (`32 GiB DDR5-4ch`, `79` KV slots) | **P5 Exact Holdout (`1,200` reqs)** | Worst P99 TTFT / TPOT (P5 Rates) | **High-Load Stress (`1,200` reqs)** | Worst P99 TTFT / TPOT (Stress) |
|---|---:|---|---:|---|
| P4 `1×4` Fixed `K=4` (5C) | `959 / 1200` (`79.92%`) | `769.0 s` / `203.6 ms` | `642 / 1200` (`53.50%`) | `2016.0 s` / `204.9 ms` |
| P5 `2×4` Fixed `K=4` (9C, fair paired ovlp) | `993 / 1200` (`82.75%`) | `573.8 s` / `188.4 ms` | `715 / 1200` (`59.58%`) | `1764.1 s` / `191.4 ms` |
| P6 `Hybrid-8P` + P1 #3 Serial (9C) | `1,128 / 1200` (`94.00%`) | `282.9 s` / `166.1 ms` | `978 / 1200` (`81.50%`) | `899.5 s` / `168.8 ms` |
| P6 `Hybrid-8P` + P1 #3 Fixed `K=4` (Single-RB) | `1,129 / 1200` (`94.08%`) | `282.0 s` / **`161.8 ms`** | `987 / 1200` (`82.25%`) | `893.2 s` / **`161.8 ms`** |
| P6 `Hybrid-8P` + P1 #3 + Dynamic $K_{\text{eff}}$ (Single-RB) | `1,131 / 1200` (`94.25%`) | `282.0 s` / `253.4 ms` | `1,000 / 1200` (`83.33%`) | `892.8 s` / `262.5 ms` |
| **P6 `Hybrid-8P` + P1 #3 + Dual-RB + Dynamic $K_{\text{eff}}$** | **`1,145 / 1200` (`95.42%`)** | **`270.0 s` / `181.6 ms`** | **`1,026 / 1200` (`85.50%`)** | **`809.1 s` / `196.4 ms`** |

### 6.3 Projected 28-Layer 12-Baseline Paper Comparison (`Azure Conv 200 reqs @ 0.036 rps`, `32 GiB` & `24 GiB` DDR5-4ch)

| Baseline / System | Weight Ratio | `32G` / `24G` Slots | `32G` SLO% | `24G` SLO% | Output `tok/s` (`32G`) | P99 TTFT (`32G`) | P99 TPOT (`32G`) | Modeled `tok/J` (`32G`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU-AVX512 (`4P`, Serial) | `1.000×` | `79 / 42` | `0.00%` | `0.00%` | `0.83` | `25,986.9 s` | `93,255.3 ms` | `0.0156` |
| CPU-ACE16 (`4P`, Serial) | `1.000×` | `79 / 42` | `0.00%` | `0.00%` | `1.55` | `11,961.3 s` | `49,358.5 ms` | `0.0290` |
| Full `2+2` (`4P+1D`, `1×4`, `K=4`) | `2.000×` | `17 / 0 (OOM)` | `37.50%` | **OOM** | `5.79` | `609.2 s` | `214.6 ms` | `0.0933` |
| Staggered `G-half` (`4P+1D`, `1×4`, `K=4`) | `1.000×` | `68 / 31` | `37.00%` | `37.00%` | `5.47` | `871.4 s` | `252.0 ms` | `0.0850` |
| Selective `12.5%` (`4P+1D`, `1×4`, `K=4`) | `1.125×` | `54 / 17` | `37.00%` | `37.00%` | `5.47` | `871.4 s` | `252.0 ms` | `0.0850` |
| P3 Shared `4×1` (`4P+1D`, `K=0`) | `1.000×` | `79 / 42` | `4.00%` | `4.00%` | `2.86` | `6,255.7 s` | `47,448.2 ms` | `0.0444` |
| P4 Shared `1×4` (`4P+1D`, `K=4`) | `1.000×` | `79 / 42` | `39.00%` | `39.00%` | `5.75` | `635.1 s` | `205.9 ms` | `0.0892` |
| P5 Shared `2×4` (`8P+1D`, `K=4`) | `1.000×` | `79 / 42` | `41.00%` | `41.00%` | `5.91` | `515.3 s` | `200.0 ms` | `0.0699` |
| P6 `Hybrid-8P` (`8P+1D`, Serial) | `1.000×` | `79 / 42` | `55.00%` | `55.00%` | `6.19` | `328.1 s` | `203.1 ms` | `0.0732` |
| P6 `Hybrid-8P` (`8P+1D`, Single-RB `K=4`) | `1.000×` | `79 / 42` | `60.00%` | `60.00%` | `6.21` | `282.0 s` | **`179.2 ms`** | `0.0734` |
| P6 `Hybrid-8P` + Dynamic $K_{\text{eff}}$ (Single-RB) | `1.000×` | `79 / 42` | `65.00%` | `65.00%` | `6.21` | `210.9 s` | `268.2 ms` | `0.0740` |
| **P6 `Hybrid-8P` + Dual-RB + Dynamic $K_{\text{eff}}$** | **`1.000×`** | **`79 / 42`** | **`93.00%`** | **`93.00%`** | **`6.23`** | **`87.2 s`** | `211.4 ms` | `0.0741` |

---

## 7. Archived Artifacts & Verification Gate Summary

- **gem5 Patch**: `third_party/gem5-patches/0018-mem-pim-shared-ddr-contention-control.patch` (opt-in `--pim-host-turn-ns`, `--pim-rank-stagger`, demand-read-only gating, multi-core `pimPrefillOverlapTicks` fix; `--pim-dual-row-buffer` wired in `sim/se_ace_pim.py`).
- **Archived O3 Datasets (`114` new `gem5.fast` O3 runs)**:
  - `experiments/placement/p6_7b_p0_8p_reuse.json` (`19` runs)
  - `experiments/placement/p6_7b_p0_contention.json` (`24` runs)
  - `experiments/placement/p6_7b_p0_contention_v2.json` (`17` runs)
  - `experiments/placement/p6_7b_p1_7b_replica.json` (`9` runs)
  - `experiments/placement/p6_7b_p2_7b_anchors.json` (`13` runs)
  - `experiments/placement/p6_7b_lmhead.json` (`5` runs)
  - `experiments/placement/p6_p1_async_base.json` & `p6_p1_async_opt.json` (`10` runs)
  - `experiments/placement/p6_replica_outl2.json` (`11` runs)
  - `experiments/placement/p6_p2_dynamic_k_o3.json` (`6` runs)
  - `experiments/placement/p6_qwen7b_service_eval.json` (projected 28L paper tables)
- **Verification**:
  - `scripts/check_p5.sh`: **91/91 PASS** (all P0–P5 provenance hashes and numerical checks intact)
  - `tests/framework/test_p0_fixes.py`: **5/5 PASS** (SDE + gem5 O3)
  - `tests/framework/test_p6_hybrid_8p.py`: **4/4 PASS** (unit + SDE + 9-core O3, `0.0` KV error)
  - `tests/framework/test_p6_contention.py`: **1/1 PASS** (SDE + 5-core O3, `0` refresh misses, exact SHA-256)
  - `tests/framework/test_p6_p1_p2.py`: **2/2 PASS** (SDE 0-ULP streaming Decode + atomic barrier + Host dynamic $K_{\text{eff}}$)
