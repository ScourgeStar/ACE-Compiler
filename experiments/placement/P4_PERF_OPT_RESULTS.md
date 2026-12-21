# P4 Performance Optimization Results: Multi-Core Weight Reuse, Compiler/AVX-512 Micro-Architecture & Multi-Batch Cross-Request Scheduling

> **Experimental Environment**: Remote `13950hx` pinned strictly to Gracemont E-cores (`taskset -c 16-31`, **0 hardware MCEs** and **0 JEDEC DDR5 refresh deadline misses** across **98 / 98** P4 `gem5.fast` O3 simulations — **304 / 304** cumulative P1–P4 O3 simulations!), `~/workspace/gem5/build/X86/gem5.fast` (Patches `0001`–`0017`), Pure BF16 precision with exact left-to-right FP32 accumulation (`0 ULP` drift against NumPy Oracle and Intel SDE).
>
> **Branch & Division of Labor**: Developed on `feat/perf-opt` (branched from framework base `605efb9`), preserving 100% compatibility with resumable Prefill slicing (`docs/PREFILL_CADENCE.md`), tensor-parallel grids (`experiments/placement/TP_MATRIX.md`), and all existing CLI/runtime/auditor contracts (`107 / 107` regression checks PASS).
>
> **Archived Data & Reproducible Drivers**:
> - Step 1 Baseline 7B Tensor-Grid & Phase Attribution (`17` O3 runs): [p4_7b_tp_baseline.json](./p4_7b_tp_baseline.json) via [bench_p4_7b_tp.py](./bench_p4_7b_tp.py) & [qwen7b_tp_driver.c](./qwen7b_tp_driver.c)
> - Step 2 Compiler & AVX-512 Optimized 7B Runs (`17` O3 runs): [p4_7b_tp_opt.json](./p4_7b_tp_opt.json)
> - Step 3 & Step 4A Cadence Sweep & 6 Held-Out Multi-Window Azure O3 Suite (`64` O3 runs): [p4_cadence_azure_summary.json](./p4_cadence_azure_summary.json) via [bench_p4_cadence_azure.py](./bench_p4_cadence_azure.py)
> - Step 4B Full 28-Layer `Qwen2.5-7B` Calibrated Projection (`24/32 GiB DDR5-4ch` + `LPDDR5X-8ch`, fixed arrival rates & SLOs): [p4_qwen7b_azure_eval.json](./p4_qwen7b_azure_eval.json) via [p4_qwen7b_azure_eval.py](./p4_qwen7b_azure_eval.py)
> - Step 5 New Optimization & Adaptive Compiler Unit Tests: [test_p4_perf_opt.py](../../tests/framework/test_p4_perf_opt.py)

---

## Executive Summary of P4 Performance Breakthroughs

1. **Multi-Core Weight Reuse (`1×4` GQA/Tensor Parallelism) Cuts Real `Qwen2.5-7B` Host DRAM Reads `3.08×` and Breaks the `4P` Scaling Wall (Step 1 & 2, 34 O3 Runs)**:
   - On authentic 2-layer `Qwen2.5-7B` (`H=3584, D_ff=18944, 28Q/4KV GQA-7×, d_h=128`, `889 MiB` projections = `1,778×` 512 KiB L2), naive `4×1` M-split Prefill (`P3`) forced every core to stream the entire `889 MiB` weights (`3,796 MiB` total DRAM reads), stalling at `110.40 ms` (`1.58×` over `1P` `174.10 ms`).
   - Switching to `1×4` GQA-aligned column/row sharding plus our four Step 2 compiler & AVX-512 optimizations achieves **`53.33 ms`** (28L: **`746.6 ms`**) — **`2.07×` faster than P3 `4×1`**, **`3.26×` faster than `1P`** (**`81.6%` 4-core parallel efficiency** on an `1,778×` out-of-L2 model!), while slashing host DRAM reads **`3.08×`** (`3,837 → 1,247 MiB`), DRAM writes **`2.79×`** (`356.5 → 128.0 MiB`), and average DRAM queueing latency from `41.5 → 31.8 ns`.
   - Scaling to `2×4` (`8P`) reaches **`44.94 ms`** (28L: **`629.2 ms`**, **`3.87×` vs `1P`**) with near-perfect `max/min = 1.006` core balance (down from `1.052`).

2. **Four Zero-ULP Compiler & AVX-512 Optimizations Deliver `2.283×` Long-Context `Qwen2.5-7B` Prefill Speedup & `2.79×–4.28×` Lower DRAM Writebacks (Step 2)**:
   - **Opt 2.1 — Output-Stationary L2-Resident Outer `N`-Blocking (`nBlock=256`)** in [Passes.td](../../include/ace/Transforms/Passes.td) & [ACEHeteroPasses.cpp](../../lib/Transforms/ACEHeteroPasses.cpp): Eliminates `7×–37×` repeated DRAM writeback/reload thrashing of output accumulator tiles `C[M×N]`, cutting `L2_WB` **`2.79×–4.28×`** across all grids (`356.5 → 128.0 MiB` on `1×4`, `227.2 → 52.6 MiB` on `4×1`, `384.5 → 121.2 MiB` on `Full 2+2`).
   - **Opt 2.2 — Static `kTail` Support in `ACEPrefillTileBlockingPass`** in [ACEHeteroPasses.cpp](../../lib/Transforms/ACEHeteroPasses.cpp) & [pipeline.py](../../python/ace_compiler/pipeline.py): Unlocks `k_blk=512` with exact static remainder tails for non-512-divisible sharded reductions (`Down_partial K=4736 = 9×512+128`, `O_partial K=896 = 512+384`), eliminating `3.7×` redundant tile reload/store loops (while guarding fused `V_proj` epilogues safely).
   - **Opt 2.3 — 512-bit AVX-512F Fused TP Partial Reduction + Residual + RMSNorm (`ace_tp_reduce_res_rmsnorm_avx10`)** in [ace_nn_ops_avx10.c](../../runtime/ace_nn_ops_avx10.c) & [ace_tensor.c](../../runtime/ace_tensor.c): Cuts `reduce_down` latency **`2.53×–4.0×`** (`0.93 → 0.37 ms` on `1×4`, `0.71 → 0.18 ms` on `2×2`).
   - **Opt 2.4 — 0-ULP Block-Tiled AVX-512F Prefill Causal Attention (`ace_slice_causal_attn_avx10`)** in [ace_nn_ops_avx10.c](../../runtime/ace_nn_ops_avx10.c) & [ace_transformer_layer.c](../../runtime/ace_transformer_layer.c): Replaces the `448×` repeated per-query K/V panel32 unpack and serial 128-element horizontal sum dependency chain with an L1-resident `B_k=32` K/V tile unpack + dual-accumulator 512-bit FMA kernel maintaining strict left-to-right `0 ULP` bit-exactness. On `pre_1x4_pos512` (`Qwen2.5-7B` with `512`-token cached context), **attention alone accelerates `6.97×` (`90.1 → 12.9 ms`) and total 2L Prefill accelerates `2.283×` (`151.23 → 66.24 ms`, saving `-85.0 ms` per 2 layers / `-1,190 ms` per 28 layers!)**. It also reduces pure `4×1` causal attention `5.43×` (`9.72 → 1.79 ms`), confirming that `1×4` (`53.33 ms`) structurally subsumes `4×1` Zig-Zag (`104.32 ms`).

3. **Pool-Disjoint Maximal-Window Overlap & Multi-Batch Decode Cadence `K` Deliver `+33.6%`–`+44.6%` Pure Cross-Request Speedup & `100%` (`48/48`) Held-Out Azure SLO (Step 3 & 4A, 64 O3 Runs)**:
   - On `Qwen2.5-7B` 2L paired `1×4` runs, increasing concurrent Decode batches per Prefill chunk from `db=1 → db=2 → db=4` lifts pure cross-request speedup from **`+4.72%` → `+7.68%` → `+13.04%`** (`78.89 → 69.79 ms`, hiding `-9.10 ms` — so `1.0× Shared` running `Prefill + 4×Decode` (`69.79 ms`) matches `2.0× Full 2+2` running `Prefill + 1×Decode` (`68.81 ms`) at half the memory!).
   - Fixing `execute_stages()` in [ace_inference.c](../../runtime/ace_inference.c) unlocks maximal opposite-pool overlap (`3×–4×` more zero-conflict overlap windows on skewed placements when `span < L`) while keeping unsliced `span == L` lockstep intact.
   - Across `8L (8.0 MiB = 16× L2)` cadence sweeps (`K ∈ {0, 1, 2, 4}`), **`K=2` on `1×4 shared_4ch` achieves a clear U-shaped optimum**: **`24.53 ms`** vs `32.77 ms` Serial (**`+33.6%` pure cross-request speedup**, `ovlp = 37.8%`, `P99 TPOT = 0.89 ms = 2.29×↓` vs `K=0`), beating `2.0× Full 2+2 K=2` (`25.23 ms`) and scaling to **`18.07 ms`** (`276.7 rps`, `P99 TPOT = 0.66 ms`) on `2×4` (`8P+1D`). Selective `12.5%` replication (`31.36 ms`) beats zero-copy `G=half` (`31.49 ms`) by only `0.13 ms` (`0.4%`), proving **zero-copy (`replica_bytes = 0`) must be a first-class legal compiler optimum**.
   - **Recalibrated Private-L2 Adaptive Compiler** ([placement.py](../../python/ace_compiler/placement.py)): Fixes the stale P1 single-core `1,000,000` serialization table via a dedicated `min_kv_for_cross_dedicated` table and joint `recommend_deployment_plan()`. On **`6` held-out real Azure Code & Conv burst windows (`48` total requests)**, `1×4 K=2 Adaptive` achieves **`48 / 48` (`100.0%` SLO)** — vs **`0 / 48` (`0.0%`)** for `4P CPU-ACE16` and **`30 / 48` (`62.5%`)** for P3 `4×1 K=0` — delivering **`2.01×` mean Goodput vs P3 `4×1 K=0`** (`257.3 vs 127.9 rps`), **`+35.8%` pure Cross Goodput over `K=2 Serial`** (peaking at **`+44.6%` speedup / `1.93×` Goodput on `conv_w1`**!), and **`6.66×–8.60×` lower P99 TPOT than CPU**.

4. **Full 28-Layer `Qwen2.5-7B` Calibrated Projection (`24/32 GiB DDR5-4ch` + `LPDDR5X-8ch`, Fixed Arrivals & SLOs) (Step 4B)**:
   - Incorporating exact `prepare_batch()` 224 MiB/slot 4K KV capacities (`Shared: 42/79`, `G=half: 31/68`, `G=4: 20/52`, `Sel 12.5%: 17/54`, `Full 2+2: 0 (OOM)/17` on `24/32 GiB`), empirical `pos=0→512` Prefill attention slope (`7.0×` lower after Opt 2.4!), and **strictly fixed absolute offered loads and SLOs**:
     - On `azure_conv @ 32 GiB DDR5-4ch (0.024 rps)`: SLO attainment leaps from **`0.0%`** (`CPU-AVX512` & `CPU-ACE16`) and **`11.0%`** (`P3 4×1 K=0`, `0.0017 rps`, `P99 TPOT 40.3 s`) → **`22.5%`** (`P4 Base 1×4 K=4`) → **`58.0%`** (`P4 Opt 1×4 K=4 Cross`, **`0.0138 rps` = `8.12×` vs P3**, `P99 TTFT 278.1 s = 15.2×↓`, **`P99 TPOT 215.0 ms = 187.7×↓`**) → **`83.5%`** (`P4 Opt 2×4 K=4 Cross`, **`0.0199 rps` = `11.7×` vs P3**, `P99 TPOT 171.3 ms`).
     - On `24 GiB`, `Full 2+2 (2.0×)` is **100% OOM**, whereas `1.0× Shared 1×4/2×4` preserves the exact `58.0% / 83.5%` SLO.
     - Under **fixed arrival rate and SLO** on `32 GiB LPDDR5X-8ch`, `P4 Opt 1×4 K=4 Cross` improves SLO attainment from `58.0% → 86.0%` (`+28.0%p`, `1.49×` Goodput, `1.71×` SLO-compliant `good tok/J` while raw `total tok/J` changes by a realistic `1.04×`, eliminating the old rescaled-load artifact), and `2×4` reaches **`96.0%` SLO (`P99 TPOT 121.4 ms`)**.

---

## Step 1 & Step 2: Real `Qwen2.5-7B` 2L Tensor-Grid Profiling & Four Microarchitectural Optimizations (`34` `gem5.fast` O3 Runs)

Authentic 2-layer `Qwen2.5-7B` (`H=3584, D_ff=18944, 28Q/4KV GQA-7×, d_h=128`, `889 MiB` projections = `1,778×` 512 KiB L2, `4 GiB DDR5-4400 4ch`, Private-L2 `512 KiB/core`, `M=64`, `B=4`, `S_kv=128`). All 17 configurations were executed identically before (Baseline at `605efb9`) and after Step 2 Optimizations 2.1–2.4.

### 1.1 Pure Prefill Scaling & Optimization Comparison (`14` O3 Runs)

| Config (`Grid`, Cores, `pos`) | Baseline 2L (ms) | **Opt 2L (ms)** | **Opt Speedup** | **28L Proj (ms)** | vs `1P` (`174.1 ms`) | DRAM Rd `B→O` (MiB) | **DRAM Wr `B→O` (MiB)** | `avgQLat` `B→O` (ns) | `max/min` `B→O` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_4x1_fused` (`4P, pos=0`) | 110.40 | **105.07** | `1.051×` | `1,545.6 → 1,471.0` | `1.66×` | `3,795.8 → 3,836.6` | `227.2 → 52.6` (**`4.32×↓`**) | `35.4 → 33.1` | `1.078 → 1.006` |
| `pre_4x1_contig` (`4P, pos=0`) | 112.56 | **104.67** | `1.075×` | `1,575.8 → 1,465.4` | `1.66×` | `3,795.1 → 3,836.0` | `226.5 → 52.5` (**`4.31×↓`**) | `37.4 → 32.1` | `1.080 → 1.008` |
| `pre_4x1_zigzag` (`4P, pos=0`) | 107.50 | **104.32** | `1.030×` | `1,505.0 → 1,460.5` | `1.67×` | `3,795.3 → 3,836.6` | `226.5 → 52.8` (**`4.29×↓`**) | `36.1 → 32.0` | `1.002 → 1.003` |
| `pre_2x2` (`4P, pos=0`) | 74.14 | **68.13** | `1.088×` | `1,038.0 → 953.9` | `2.56×` | `2,081.4 → 2,079.5` | `284.6 → 77.2` (**`3.69×↓`**) | `34.4 → 30.8` | `1.079 → 1.013` |
| **`pre_1x4` (`4P, pos=0`) ★** | 60.95 | **53.33** | **`1.143×`** | **`853.3 → 746.6`** | **`3.26×` (81.6%)** | **`1,271.9 → 1,247.0`** | **`356.5 → 128.0` (`2.79×↓`)** | **`41.5 → 31.8`** | **`1.003 → 1.002`** |
| **`pre_1x4_pos512` (`4P, pos=512`) ★** | **151.23** | **66.24** | **`2.283×`** | **`2,117.2 → 927.4`** | — | `1,297.9 → 1,248.5` | `357.9 → 124.8` (**`2.87×↓`**) | `39.9 → 32.2` | `1.043 → 1.005` |
| **`pre_2x4_8p` (`8P, pos=0`) ★** | 49.73 | **44.94** | **`1.107×`** | **`696.2 → 629.2`** | **`3.87×`** | `2,085.7 → 2,095.4` | `283.4 → 86.1` (**`3.29×↓`**) | `70.4 → 63.2` | `1.052 → 1.006` |

### 1.2 Per-Phase Latency Attribution (`B → O`, ms per 2 Layers)

| Config | `norm` | `qkv` (+fused attn in `1×4`) | `attn_o` (split) | `reduce_o` | `ffn` (Gate/Up/SiLU/Down) | `reduce_down` | `barrier` | Key Bottleneck Eliminated |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `pre_4x1_contig` | 0.00 | `8.00 → 8.10` | **`9.72 → 1.79` (`5.43×↓`)** | 0.00 | `94.84 → 94.78` | 0.00 | **`8.51 → 1.19`** | Opt 2.4 cuts attn `5.43×`, erasing M-split barrier wait! |
| `pre_4x1_zigzag` | 0.00 | `8.00 → 8.12` | **`5.86 → 1.41` (`4.16×↓`)** | 0.00 | `93.64 → 94.79` | 0.00 | `0.25 → 0.44` | Zig-Zag gain over contig shrinks from `4.7%` to `0.3%` once attn is fast. |
| `pre_2x2` | `0.43 → 0.42` | `4.85 → 5.21` | **`11.64 → 5.28` (`2.20×↓`)** | `1.10 → 0.89` | `55.42 → 56.15` | **`0.71 → 0.18` (`3.94×↓`)** | **`5.53 → 1.13`** | Opt 2.3 + Opt 2.4 collapse both reduction and attention skew. |
| `pre_1x4` (`pos=0`) | `0.44 → 0.43` | **`12.35 → 8.64` (`-3.71 ms`)** | (in `qkv`) | `1.37 → 1.37` | **`45.87 → 42.52` (`-3.35 ms`)** | **`0.93 → 0.37` (`2.51×↓`)** | `0.09 → 0.04` | Opt 2.1 + 2.2 cut FFN `-3.35 ms`; Opt 2.4 cuts fused QKV+Attn `-3.71 ms`. |
| **`pre_1x4_pos512`** | `0.44 → 0.44` | **`102.46 → 21.56` (`-80.90 ms`!)** | (in `qkv`) | `1.43 → 1.37` | `45.89 → 42.52` | **`1.00 → 0.36` (`2.78×↓`)** | **`6.07 → 0.32`** | **Attention delta `(pos512 - pos0)` drops `90.11 → 12.92 ms` (`6.97×` faster, 0 ULP)!** |
| `pre_2x4_8p` | `0.24 → 0.23` | `3.46 → 3.55` | **`5.92 → 3.25` (`1.82×↓`)** | `0.74 → 0.75` | **`38.85 → 36.91`** | **`0.52 → 0.24` (`2.17×↓`)** | **`2.77 → 0.67`** | Eliminates `2×4` attention/barrier imbalance (`max/min 1.052 → 1.006`). |

### 1.3 Paired `5C (4P+1D)` Steady-State & Multi-Batch Decode Scaling (`20` O3 Runs)

| Paired Config (`1×4`, `M=64, B=4, S=128`) | Weight | Base Serial / Cross (ms) | **Opt Serial / Cross (ms)** | **Opt Gain (Cross)** | **Pure Cross Gain (Opt)** | Saved (ms) | DRAM Wr `B→O` (MiB) | `host_blk` (Opt) | `avgQLat` `B→O` (ns) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`shared_4ch` (`db=1`) ★** | **1.00×** | `67.11 / 64.47` | **`59.67 / 56.98`** | **`1.131×`** | **`+4.72%`** | `-2.69` | `358.8 → 125.0` | `2,137,168` | `47.1 → 39.1` |
| `shared_4ch` (`db=2`) | 1.00× | `73.91 / 67.46` | **`66.09 / 61.37`** | `1.099×` | **`+7.68%`** | `-4.71` | `357.2 → 124.8` | `4,679,031` | `52.0 → 48.3` |
| **`shared_4ch` (`db=4`) ★** | **1.00×** | `86.49 / 76.15` | **`78.89 / 69.79`** | **`1.091×`** | **`+13.04%`** | **`-9.10`** | `362.3 → 127.1` | `10,639,456` | `75.4 → 69.3` |
| `g_half` (`G=L/2`, `db=1`) | 1.00× | `79.60 / 73.97` | **`70.77 / 65.29`** | `1.133×` | **`+8.40%`** | `-5.48` | `357.8 → 125.9` | **`5` (`427k×↓`)** | `61.8 → 53.3` |
| `full_2x2` (`db=1`) | **2.00×** | `94.24 / 82.75` | **`79.69 / 68.81`** | `1.203×` | `+15.82%` | `-10.89` | `384.5 → 121.2` | `0` | `46.8 → 37.1` |

**Key Takeaway**: Compared against P3 (`pair_m64_5c_shared_4ch_cross` = `113.74 ms`, `full_2x2` = `221.29 ms`), P4 Optimized `1×4 Shared Cross` (`56.98 ms`) is **`2.00×` faster than P3 `4×1 Shared`** and **`3.88×` faster than P3 `2.0× Full 2+2`**! Even after Opt 2.1–2.4 accelerate `2.0× Full 2+2` by `1.203×` (`82.75 → 68.81 ms`), **`1.0× Shared` running `Prefill + 1×Decode` (`56.98 ms`) still beats `2.0× Full 2+2` by `1.21×`**, and **`1.0× Shared` running `Prefill + 4×Decode` (`69.79 ms`) delivers `4×` the Decode throughput at essentially the same latency as `2.0× Full 2+2` running `1×Decode` (`68.81 ms`)**!

---

## Step 3: Prefill Slice Cadence `K` Sweep, Pool-Disjoint Overlap & Zero-Copy Optimality (`28` `gem5.fast` O3 Runs)

Workload: `8`-layer GQA-2× out-of-L2 model (`H=256, D_ff=512, 8Q/4KV, d_h=32`, `8.0 MiB = 16×` 512 KiB L2), `5` concurrent requests (`2×16`-tok short prompts generating `18` tokens + `3×128`-tok prompts generating `10/8/6` tokens, `slots=5, B_dec=4`), `5C (4P+1D)` Private-L2 (plus `9C 8P+1D` for `2×4`).

| Configuration (`Grid`, Placement, `K`, Policy) | Weight | Elapsed (ms) | vs Same `Serial` | P99 TTFT / TPOT (ms) | Goodput (rps) | Iso-Cost (`rps/$`) | `good tok/J` | `ovlp%` | DRAM Rd / Wr (MiB) | `host_blk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×1` `shared` `K=0` `cross` (fused, P3 baseline) | 1.00× | 31.67 | — | `25.15 / 2.11` | 157.9 | 1.253 | 35.23 | 16.9% | `265 / 44` | 516,212 |
| `4×1` `shared` `K=0` `cross` (zigzag) | 1.00× | 30.69 | — | `24.17 / 2.04` | 162.9 | 1.293 | 36.35 | 16.7% | `265 / 44` | 453,953 |
| `1×4` `shared` `K=0` `serial` / `cross` | 1.00× | `31.64 / 28.70` | **`+10.2%`** | `22.17 / 2.04` | 174.2 | 1.383 | 38.97 | 16.6% | `92 / 38` | 344,553 |
| `1×4` `shared` `K=4` `serial` / `cross` | 1.00× | `31.67 / 25.74` | **`+23.0%`** | `22.51 / 1.65` | 194.2 | 1.542 | 43.42 | 32.1% | `93 / 39` | 672,865 |
| **`1×4` `shared` `K=2` `serial` / `cross` ★** | **1.00×** | **`32.77 / 24.53`** | **`+33.6%`** | **`23.21 / 0.89`** | **`203.8`** | **`1.617`** | **`45.53`** | **`37.8%`** | **`94 / 39`** | `817,480` |
| **`1×4` `shared` `K=2` `adaptive` (Recalibrated) ★** | **1.00×** | **`24.64`** | **`+33.0%`** | **`23.31 / 0.90`** | **`203.0`** | **`1.611`** | **`45.35`** | **`38.0%`** | **`95 / 39`** | `867,007` |
| `1×4` `shared` `K=1` `serial` / `cross` | 1.00× | `33.66 / 25.55` | **`+31.7%`** | `24.24 / 0.48` (`4.25×↓`) | 195.7 | 1.553 | 43.70 | 32.6% | `95 / 39` | 1,026,981 |
| **`2×4` `shared` `K=2` `cross` (`8P+1D`) ★** | **1.00×** | **`18.07`** | **`1.75×` vs `4×1 K=0`** | **`16.75 / 0.66`** | **`276.7`** | **`2.196`** | **`44.97`** | **`36.1%`** | **`147 / 27`** | `2,386,698` |
| `1×4` `g2` (`G=S=2`) `K=0` / `K=2` `cross` | 1.00× | `30.31 / 30.56` | `+7.7% / +11.8%` | `29.11 / 1.19` (`K=2`) | 163.6 | 1.299 | 36.59 | 12.6% | `95 / 40` | 191,500 |
| `1×4` `g_half` (`G=S=4`) `K=0` / `K=2` `cross` | 1.00× | `31.10 / 31.49` | `+5.2% / +8.4%` | `30.05 / 1.23` (`K=2`) | 158.8 | 1.260 | 35.50 | 8.6% | `94 / 39` | **`18,373` (`44.5×↓`)** |
| `1×4` `sel125` (`1.125×`) `K=0` / `K=2` `cross` | 1.125× | `30.97 / 31.36` | `+5.2% / +8.5%` | `29.92 / 1.23` (`K=2`) | 159.4 | 1.265 | 35.65 | 8.7% | `93 / 37` | `17,108` |
| `1×4` `full_2x2` `K=0` / `K=2` `cross` | **2.00×** | `29.81 / 25.23` | `+11.3% / +37.4%` | `23.80 / 0.91` (`K=2`) | 198.1 | 1.679 | 46.35 | 31.5% | `95 / 39` | `25,562` |

**Architectural Insights from the Cadence Sweep**:
1. **U-Shaped Optimum at `K=2`**: Moving from `K=0 → K=4 → K=2` matches one Prefill slice duration to one full-depth PIM Decode batch, increasing measured hardware overlap `2.28×` (`16.6% → 37.8%`), lifting pure Cross speedup from **`+10.2% → +33.6%`**, and cutting P99 TPOT **`2.29×`** (`2.04 → 0.89 ms`). At `K=1`, P99 TPOT drops further to **`0.48 ms`** (`4.25×↓`), but the slice becomes shorter than one full-depth Decode batch so total elapsed rises slightly (`24.53 → 25.55 ms`).
2. **Recalibrated Private-L2 Adaptive Policy Matches Oracle Within `0.4%`**: Before recalibration, `--policy adaptive` fell back to Serial (`32.77 ms`) due to the stale single-core `1,000,000` threshold. With `min_kv_for_cross_dedicated`, `1×4 shared K=2 adaptive` runs in **`24.64 ms`** (`+33.0%` speedup, `38.0%` overlap — within `0.11 ms` of Oracle `cross`!).
3. **Zero-Copy Optimality Proven**: `sel125_t4` (`1.125×` weights, `31.36 ms`) beats zero-copy `ghalf_t4` (`31.49 ms`) by only `0.13 ms` (`0.4%`), and both trail `1.0× shared_4ch K=2` (`24.53 ms`, which even beats `2.0× Full 2+2 K=2` `25.23 ms`!). This validates `recommend_deployment_plan()` treating **`replica_bytes = 0`** as a first-class legal compiler optimum.

---

## Step 4A: Held-Out Multi-Window Real Azure Production Bursts (`36` `gem5.fast` O3 Runs)

Six non-overlapping burst windows extracted directly from early/mid/late thirds of `AzureLLMInferenceTrace_code.csv` (`code_w0..w2`, indices `190 / 511 / 1011`, `SLO: 35 ms TTFT / 2.2 ms TPOT`) and `AzureLLMInferenceTrace_conv.csv` (`conv_w0..w2`, indices `216 / 647 / 1096`, `SLO: 22 ms TTFT / 1.5 ms TPOT`), `8` requests per window (`48` total requests), `slots=6, B_dec=4`, audited via [economics.py](./economics.py).

### 4.1 Per-Window O3 Results (`36 / 36` Runs, 0 MCEs)

| Window | System (`Grid, K, Policy`) | Elapsed (ms) | P99 TTFT / TPOT (ms) | SLO Met | Goodput (rps) | Iso-Cost (`rps/$`) | `good tok/J` | `ovlp%` | Host Rd (MiB) | `host_blk` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`code_w0`** | `CPU-ACE16` (`4P`) | 72.47 | `38.43 / 6.04` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 472 | 0 |
| | `P3 4×1 K=0 Cross` | 32.62 | `21.18 / 3.12` | `5 / 8` | `153.3` | `1.217` | `25.07` | 20.9% | 314 | 509,880 |
| | `1×4 K=0 Cross` | 28.33 | `18.04 / 2.53` | `7 / 8` | `247.1` | `1.961` | `36.83` | 21.0% | 111 | 557,269 |
| | `1×4 K=2 Serial` | 33.66 | `23.45 / 0.98` | `8 / 8` | `237.6` | `1.886` | `34.31` | 0.0% | 114 | 15 |
| | `1×4 G=half K=2 Cross` | 33.26 | `23.14 / 0.93` | `8 / 8` | `240.5` | `1.909` | `34.73` | 7.2% | 114 | 24,927 |
| | **`1×4 K=2 Adaptive` ★** | **27.92** | **`19.43 / 0.73`** | **`8 / 8`** | **`286.6`** | **`2.274`** | **`41.34`** | **26.9%** | **114** | 899,536 |
| **`code_w1`** | `CPU-ACE16` (`4P`) | 118.09 | `62.33 / 7.41` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 695 | 0 |
| | `P3 4×1 K=0 Cross` | 48.38 | `29.03 / 3.35` | `3 / 8` | `62.0` | `0.492` | `16.14` | 22.8% | 448 | 976,718 |
| | `1×4 K=0 Cross` | 43.24 | `23.89 / 3.08` | `3 / 8` | `69.4` | `0.551` | `18.10` | 22.4% | 148 | 613,613 |
| | `1×4 K=2 Serial` | 51.90 | `35.63 / 1.14` | `7 / 8` | `134.9` | `1.071` | `24.06` | 0.0% | 153 | 12 |
| | `1×4 G=half K=2 Cross` | 50.80 | `34.25 / 1.12` | `8 / 8` | `157.5` | `1.250` | `29.71` | 6.9% | 153 | 31,352 |
| | **`1×4 K=2 Adaptive` ★** | **42.45** | **`26.17 / 0.97`** | **`8 / 8`** | **`188.5`** | **`1.496`** | **`35.53`** | **28.5%** | **153** | 900,519 |
| **`code_w2`** | `CPU-ACE16` (`4P`) | 90.44 | `46.77 / 5.61` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 491 | 0 |
| | `P3 4×1 K=0 Cross` | 40.10 | `20.92 / 2.56` | `6 / 8` | `149.6` | `1.188` | `30.15` | 17.8% | 306 | 312,019 |
| | `1×4 K=0 Cross` | 32.15 | `16.53 / 1.81` | `8 / 8` | `248.8` | `1.975` | `45.78` | 17.7% | 129 | 594,798 |
| | `1×4 K=2 Serial` | 38.08 | `23.30 / 0.76` | `8 / 8` | `210.1` | `1.667` | `38.65` | 0.0% | 132 | 14 |
| | `1×4 G=half K=2 Cross` | 37.44 | `22.45 / 0.70` | `8 / 8` | `213.7` | `1.696` | `39.31` | 7.0% | 133 | 41,166 |
| | **`1×4 K=2 Adaptive` ★** | **31.10** | **`17.09 / 0.51`** | **`8 / 8`** | **`257.3`** | **`2.042`** | **`47.30`** | **25.3%** | **132** | 1,059,467 |
| **`conv_w0`** | `CPU-ACE16` (`4P`) | 105.76 | `47.20 / 4.89` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 553 | 0 |
| | `P3 4×1 K=0 Cross` | 36.57 | `15.88 / 2.25` | `4 / 8` | `109.4` | `0.868` | `36.12` | 10.0% | 231 | 647,333 |
| | `1×4 K=0 Cross` | 31.57 | `10.92 / 1.39` | `8 / 8` | `253.4` | `2.011` | `74.93` | 8.8% | 98 | 584,018 |
| | `1×4 K=2 Serial` | 35.66 | `18.42 / 1.04` | `8 / 8` | `224.3` | `1.780` | `66.34` | 0.0% | 101 | 11 |
| | `1×4 G=half K=2 Cross` | 34.63 | `16.91 / 0.97` | `8 / 8` | `231.0` | `1.833` | `68.32` | 5.8% | 100 | 19,630 |
| | **`1×4 K=2 Adaptive` ★** | **26.93** | **`9.68 / 0.67`** | **`8 / 8`** | **`297.1`** | **`2.358`** | **`87.76`** | **23.8%** | **102** | 1,609,808 |
| **`conv_w1`** | `CPU-ACE16` (`4P`) | 137.89 | `103.49 / 5.28` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 736 | 0 |
| | `P3 4×1 K=0 Cross` | 45.63 | `31.19 / 1.73` | `4 / 8` | `87.7` | `0.696` | `32.60` | 10.7% | 361 | 925,944 |
| | `1×4 K=0 Cross` | 42.28 | `27.84 / 1.69` | `5 / 8` | `118.2` | `0.938` | `44.07` | 10.5% | 117 | 623,286 |
| | `1×4 K=2 Serial` | 47.55 | `32.47 / 1.24` | `6 / 8` | `126.2` | `1.002` | `42.33` | 0.0% | 120 | 24 |
| | `1×4 G=half K=2 Cross` | 44.95 | `29.52 / 1.11` | `7 / 8` | `155.7` | `1.236` | `53.07` | 7.6% | 118 | 27,611 |
| | **`1×4 K=2 Adaptive` ★** | **32.89** | **`17.80 / 0.74`** | **`8 / 8`** | **`243.2`** | **`1.930`** | **`76.97`** | **33.4%** | **120** | 2,178,398 |
| **`conv_w2`** | `CPU-ACE16` (`4P`) | 129.13 | `74.85 / 4.48` | `0 / 8` | `0.0` | `0.000` | `0.00` | 0.0% | 667 | 0 |
| | `P3 4×1 K=0 Cross` | 38.97 | `20.46 / 1.40` | `8 / 8` | `205.3` | `1.629` | `73.51` | 7.1% | 230 | 719,955 |
| | `1×4 K=0 Cross` | 35.69 | `16.57 / 1.27` | `8 / 8` | `224.2` | `1.779` | `80.40` | 6.9% | 89 | 628,507 |
| | `1×4 K=2 Serial` | 39.32 | `19.85 / 1.18` | `8 / 8` | `203.5` | `1.615` | `72.99` | 0.0% | 91 | 11 |
| | `1×4 G=half K=2 Cross` | 38.26 | `18.15 / 1.13` | `8 / 8` | `209.1` | `1.660` | `75.02` | 4.9% | 90 | 29,784 |
| | **`1×4 K=2 Adaptive` ★** | **29.52** | **`10.06 / 0.79`** | **`8 / 8`** | **`271.0`** | **`2.151`** | **`97.12`** | **21.6%** | **92** | 1,796,997 |

### 4.2 Aggregate Summary Across All 6 Held-Out Azure Windows (`48` Total Requests)

| System | Total SLO Met | Code Mean Goodput (rps) | Conv Mean Goodput (rps) | **Overall Mean Goodput (rps)** | **vs P3 `4×1 K=0`** | **vs `K=2 Serial` (Pure Cross)** | Mean P99 TPOT (Code / Conv) | Mean `good tok/J` (Code / Conv) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU-ACE16 (4P)` | `0 / 48` (0.0%) | `0.0` | `0.0` | `0.0` | — | — | `6.35 / 4.88 ms` | `0.00 / 0.00` |
| `P3 4×1 K=0 Cross` | `30 / 48` (62.5%) | `121.6` | `134.1` | `127.9` | `1.00×` | — | `3.01 / 1.79 ms` | `23.79 / 47.41` |
| `1×4 K=0 Cross` | `45 / 48` (93.8%) | `188.4` | `198.6` | `193.5` | `1.51×` | — | `2.47 / 1.45 ms` | `33.57 / 66.47` |
| `1×4 K=2 Serial` | `46 / 48` (95.8%) | `194.2` | `184.7` | `189.4` | `1.48×` | `1.00×` | `0.96 / 1.15 ms` | `32.34 / 60.55` |
| `1×4 G=half K=2 Cross` | `47 / 48` (97.9%) | `203.9` | `198.6` | `201.3` | `1.57×` | `+6.2%` | `0.92 / 1.07 ms` | `34.58 / 65.47` |
| **`1×4 K=2 Adaptive` ★** | **`48 / 48` (100.0%)** | **`244.1`** | **`270.4`** | **`257.3`** | **`2.01×`** | **`+35.8%`** | **`0.74 / 0.73 ms`** | **`41.39 / 87.28`** |

---

## Step 4B: Full 28-Layer `Qwen2.5-7B` Calibrated Projection (`200` Requests, Fixed Load & SLO)

Calibrated strictly from P3 (`p3_qwen7b_summary.json`) + P4 (`p4_7b_tp_baseline.json`, `p4_7b_tp_opt.json`) 2-layer `gem5.fast` O3 runs, with exact `prepare_batch()` 4K BF16 KV slot counts (`224 MiB/slot`: `Shared = 42/79/225`, `G=half = 31/68/214`, `G=4 = 20/52/180`, `Sel 12.5% = 17/54/200`, `Full 2+2 = 0 (OOM)/17/90` on `24/32/64 GiB`), empirical `pos=0→512` Prefill attention slope (`2.47 → 0.35 ms/tok` after Opt 2.4!), and **identical fixed absolute arrival rates & SLOs** across `DDR5-4ch` and `LPDDR5X-8ch`.

### 4.3 `Azure Conv` (`200` Requests, Fixed `offered = 0.024 rps`, Fixed SLO: `60 s` TTFT / `400 ms` TPOT)

| Memory / DRAM | System (`K`) | 4K Slots | Cost | SLO% | Goodput (rps) | Output (`tok/s`) | P99 TTFT (s) | P99 TPOT (ms) | `total tok/J` | `good tok/J` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `24G DDR5-4ch` | `P4 Opt 1×4 Full 2+2 (K=4)` | **`0 (OOM)`** | `$228` | **OOM** | `0.0000` | `0.00` | OOM | OOM | `0.0000` | `0.0000` |
| `24G DDR5-4ch` | **`P4 Opt 1×4 Shared Cross (K=4)`** | **`42`** | `$236` | **`58.0%`** | **`0.0138`** | **`4.15`** | `278.1` | **`215.0`** | **`0.0674`** | **`0.0357`** |
| `24G DDR5-4ch` | **`P4 Opt 2×4 Shared Cross (K=4)`** | **`42`** | `$236` | **`83.5%`** | **`0.0199`** | **`4.15`** | `126.0` | **`171.3`** | `0.0508` | **`0.0421`** |
| `32G DDR5-4ch` | `CPU-AVX512 (4×1 Baseline, K=0)` | 79 | `$260` | `0.0%` | `0.0000` | `0.70` | `30,752.7` | `116,841.8` | `0.0132` | `0.0000` |
| `32G DDR5-4ch` | `CPU-ACE16 (1×4 Opt Prefill, K=0)` | 79 | `$260` | `0.0%` | `0.0000` | `1.51` | `10,560.0` | `50,209.0` | `0.0284` | `0.0000` |
| `32G DDR5-4ch` | `P3 4×1 Shared Cross (K=0)` | 79 | `$276` | `11.0%` | `0.0017` | `2.70` | `4,221.4` | `40,348.5` | `0.0420` | `0.0024` |
| `32G DDR5-4ch` | `P4 Base 1×4 Shared Cross (K=4)` | 79 | `$276` | `22.5%` | `0.0039` | `3.04` | `3,119.9` | `573.6` | `0.0473` | `0.0075` |
| `32G DDR5-4ch` | `P4 Opt 1×4 Shared Serial (K=0)` | 79 | `$276` | `45.5%` | `0.0109` | `4.15` | `227.3` | `4,642.8` | `0.0645` | `0.0249` |
| `32G DDR5-4ch` | `P4 Opt 1×4 Shared Serial (K=4)` | 79 | `$276` | `45.0%` | `0.0107` | `4.12` | `499.6` | `252.1` | `0.0640` | `0.0241` |
| `32G DDR5-4ch` | **`P4 Opt 1×4 Shared Cross (K=4)` ★** | **`79`** | `$276` | **`58.0%`** | **`0.0138` (`8.12×`)** | **`4.15`** | **`278.1`** | **`215.0`** | **`0.0645`** | **`0.0342` (`14.2×`)** |
| `32G DDR5-4ch` | **`P4 Opt 2×4 Shared Cross (K=4, 8P+1D)` ★** | **`79`** | `$276` | **`83.5%`** | **`0.0199` (`11.7×`)** | **`4.15`** | **`126.0`** | **`171.3`** | `0.0492` | **`0.0407`** |
| `32G DDR5-4ch` | `P4 Opt 1×4 G=14 Cross (K=4)` | 68 | `$276` | `40.0%` | `0.0091` | `3.97` | `702.8` | `292.1` | `0.0617` | `0.0200` |
| `32G DDR5-4ch` | `P4 Opt 1×4 Full 2+2 Cross (K=4)` | **17** | `$268` | `60.0%` | `0.0143` | `4.14` | `260.2` | `197.5` | `0.0669` | `0.0369` |
| `32G LPDDR5X-8ch` | **`P4 Opt 1×4 Shared Cross (K=4)` ★** | **79** | `$304` | **`86.0%`** | **`0.0206` (`1.49×↑`)** | **`4.16`** | **`139.4`** | **`160.8`** | `0.0673` (`1.04×`) | **`0.0584` (`1.71×↑`)** |
| `32G LPDDR5X-8ch` | **`P4 Opt 2×4 Shared Cross (K=4, 8P+1D)` ★** | **79** | `$304` | **`96.0%`** | **`0.0230`** | **`4.16`** | **`69.7`** | **`121.4`** | `0.0508` | `0.0490` |

*(At lower load `0.014 rps` on `32G DDR5-4ch`: `P4 Opt 1×4 K=4 Cross` achieves `87.0%` SLO (`P99 TPOT 207.4 ms`), `2×4` achieves `93.5%` (`P99 TPOT 165.3 ms`), vs `24.0%` for `P3 4×1 K=0` and `0.0%` for CPU. On long-prompt `Azure Code @ 32G DDR5-4ch (0.016 rps)`: Opt 2.4's `7.0×` lower attention slope cuts `P99 TTFT` **`4.07×`** (`14,956 s → 3,678 s` on `1×4`, **`6.38×`** to `2,344 s` on `2×4`, **`9.22×`** to `1,622 s` on `2×4 LPDDR5X-8ch`) and slashes `P99 TPOT` **`30.8×`** vs P3 (`5,786 → 187.6 ms`).)*

---

## Step 5: End-to-End Correctness & Regression Verification Matrix

All tests executed on `13950hx` (`taskset -c 16-31`) after all Step 1–4 compiler, runtime, and policy changes:

| Test Suite | Scope & Backend | Result | Precision / Integrity |
|---|---|---:|---|
| `tests.framework.test_p4_perf_opt` | Private-L2 adaptive calibration, joint `recommend_deployment_plan()`, 0-ULP block-tiled AVX-512 attention (`dh=32,64,128` + `dh=24` fallback), `nBlock=256` & `kTail` SDE verification | **`2 / 2 PASS`** | `0 ULP` vs NumPy Oracle |
| `tests.framework.test_tensor_kernels` (`ACE_TEST_TENSOR_7B=1`) | Full 7B `TP=2/4 M=16/32/64` sharded kernels (`Down K=4736` static `kTail`, `nBlock=256`, `O K=896`) on Intel SDE | **`4 / 4 PASS`** | `0 ULP` bit-exact |
| `tests.framework.test_tensor_prefill` (`ACE_TEST_TENSOR_GEM5=1`) | `1×4`, `2×2`, `2×4` (9-core O3), `4×1` Zig-Zag, dense `Qwen2.5-7B` layer on SDE & `gem5.fast` O3 | **`8 / 8 PASS`** | `max_abs_kv = 0.0`, 0 MCE |
| `tests.framework.test_p4_cadence` (`ACE_TEST_CADENCE_GEM5=1`) | Resumable Prefill slicing `K=0/1/3/4`, Step 3 pool-disjoint overlap, 28L SDE + `gem5.fast` O3 | **`5 / 5 PASS`** | Identical SHA-256 & tokens |
| `tests.framework.test_p4_analytical` | 28L analytical replay, exact `224 MiB/slot` capacity, fixed-load validation | **`7 / 7 PASS`** | Exact planner agreement |
| `tests.framework.test_tp_matrix` | Matrix planner, bundle reuse & SDE execution checks | **`5 / 5 PASS`** | 0 regressions |
| `tests.framework.test_p0_fixes` (`head_dim=24` + O3) | Panel boundary safety, pure Prefill audit, Depth-64 backpressure | **`5 / 5 PASS`** | `head_dim=24` fallback intact |
| `tests.framework.test_p2_adaptive` & `test_p3_multicore` | 1C Shared-L2 backward compatibility + 2C/4C/5C Private-L2 O3 | **`5 / 5 PASS`** | 0 regressions |
| `tests.framework.test_service` + `test_replay` + `test_graph` | Resident HTTP service, cancellation, timed replay, execution graph | **`25 / 25 PASS`** | 0 regressions |
| `tests.framework.test_queue.c` (`-std=c11 -Wall -Wextra -Werror -pedantic`) | Pure C queue state machine & slice boundary contracts | **`ACE_QUEUE_PASS`** | Zero warnings |
| `test_placement`, `test_placement_integration`, `test_pipeline`, `test_layer_skew`, `test_cpu_only`, `test_oracle`, `test_weights`, `test_requests`, `test_mapped_weights` | Full compiler frontend/backend, placement, ABI, oracle & weight tests | **`40 / 40 PASS`** *(1 local-Llama skip)* | 0 regressions |
| **Total Verification** | **All `tests/framework/` Suites + `98` P4 O3 Simulations (`304` P1–P4 Cumulative)** | **`107 / 107 PASS` · `98 / 98 O3`** | **`0 ULP` · `0 MCE` · `0 Refresh Misses`** |
