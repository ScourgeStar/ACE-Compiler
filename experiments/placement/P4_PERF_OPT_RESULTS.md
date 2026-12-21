# P4 performance results and limitations

This report covers the **98 archived gem5 O3 runs** in commit `85b1761`. The tables come from the archived JSON. Later changes to dispatch, profiles and window selection need their own measurements. The archive and current benchmark are distinct experiments.

| Source | Runs | Scope |
| --- | --- | --- |
| [Baseline](./p4_7b_tp_baseline.json) and [optimized](./p4_7b_tp_opt.json) | 17 + 17 | Two layers at Qwen2.5-7B dimensions with timing-only inputs |
| [Cadence and Azure](./p4_cadence_azure_summary.json) | 28 + 36 | Synthetic eight-layer model, timed replay, scaled request lengths and arrival gaps |
| [Original 28-layer projection](./p4_qwen7b_azure_eval.json) | 0 additional O3 runs | Superseded analytical estimate. See [revised model](./P4_PROJECTION.md) |

## What the measurements support

* **Tensor parallelism.** On the optimized build, changing the Prefill grid from fused 4×1 to 1×4 cuts two-layer latency from 105.07 to 53.33 ms (1.97×) and host reads from 3,836.6 to 1,247.0 MiB (−67.5%). The 2.07× ratio using 110.40 ms includes both the grid change and kernel optimizations. Comparisons against a prior 1P result cannot establish same-build parallel efficiency.
* **Overlap.** For four repeated B=4 Decode rounds, 1×4 shared achieves 1.1304× against equal-work serial, while host blocking rises to 10.64 million events. This microbenchmark alone cannot predict continuous service throughput.
* **Scheduling.** For the five-request synthetic trace below, K=2 gives the shortest 1×4 shared runtime among K=0, 1, 2, 4. K=1 gives a lower TPOT. Shared wins over the sampled replication layouts in this case. The single selective layout cannot establish a universal replication policy.
* **Evidence boundary.** The archive used a zero-threshold dedicated-thread policy for balanced shared runs. It omits a fixed shared 1×4 K=2 Cross control on Azure. Thus the 35.8% increase in mean SLO goodput over K=2 Serial combines the effects of parallel execution and policy, with no isolated proof of an adaptive gain.

## Machine and arithmetic

The simulated target has 512 KiB private L2 per core and four DDR5-4400 32-bit channels with two ranks per channel and 32 banks in eight groups per rank. Rank-level DIMM-PIM shares the memory controllers with host traffic. The model uses 150 ns command launch, 4× internal bandwidth, quantum divisor 8, cacheable I/O, 16 reduction lanes and a 20 ns KV visibility fence. ACE projections and PIM GEMV use BF16 data and FP32 accumulation. The observed maxima of the non-preemptible quantum across retained first-ROI `stats.txt` files were 600.377 ns for each two-layer suite and 605.322 ns for the cadence and Azure suite. All four channel counters in every retained ROI report zero refresh deadline misses. The new runners record these counters per run and reject missing counters or deadline misses.

The simulation host and simulated CPU are separate. The ROI covers the guest workload between work markers. Simulated time excludes weight allocation and host process setup. Host DRAM reads include traffic beyond matrix weights. Cost and energy fields in the archive use coefficients in [economics.py](./economics.py) and the benchmark driver. Treat them as estimates.

## Prefill

The [two-layer driver](./qwen7b_tp_driver.c) uses hidden size 3584, FFN 18944, 28 query heads, four KV heads, head dimension 128 and a 256-entry vocabulary. It uses `skip_weights=True` with 889 MiB of projection storage for timing. This experiment neither loads a Qwen checkpoint nor runs end-to-end token generation.

<!-- prefill -->
| Configuration | Base (ms) | Opt (ms) | Base / opt | Opt reads (MiB) | Opt writes (MiB) | Bus use |
| --- | --- | --- | --- | --- | --- | --- |
| pre_1x4 | 60.95 | 53.33 | 1.143× | 1247.0 | 128.0 | 37.95% |
| pre_1x4_pos512 | 151.23 | 66.24 | 2.283× | 1248.5 | 124.8 | 30.53% |
| pre_2x2 | 74.14 | 68.13 | 1.088× | 2079.5 | 77.2 | 46.70% |
| pre_2x4_8p | 49.73 | 44.94 | 1.107× | 2095.4 | 86.1 | 71.79% |
| pre_4x1_contig | 112.56 | 104.67 | 1.075× | 3836.0 | 52.5 | 55.08% |
| pre_4x1_fused | 110.40 | 105.07 | 1.051× | 3836.6 | 52.6 | 54.87% |
| pre_4x1_zigzag | 107.50 | 104.32 | 1.030× | 3836.6 | 52.8 | 55.28% |
<!-- /prefill -->

The compiler and kernel changes include N=256 output blocking, static K tails for O and Down, AVX-512 reduction with residual and RMSNorm, and vectorized causal attention. The vector path uses 16-row blocks with separate multiply and add. Unsupported shapes fall back to scalar attention. The 6.97× value previously quoted for attention compares the *increment* in a fused QKV stage from position 0 to position 512. The directly measured total two-layer 1×4 speedup at position 512 is 2.283×. At position 0 the equal-barrier contiguous and Zig-Zag times differ by only about 0.34%.

## Paired two-layer timing

M=64, B=4, initial KV length 128, 4P+1D. The same B=4 slots advance repeatedly with increasing KV position. The loop omits sampling, new embeddings and slot admission. Each row compares equal numbers of Decode rounds. The two-layer half-depth placement uses G=1.

<!-- paired -->
| Placement | Rounds | Serial (ms) | Cross (ms) | Serial / cross | Cross host blocks |
| --- | --- | --- | --- | --- | --- |
| full_t4 | 1 | 79.69 | 68.81 | 1.1582× | 0 |
| ghalf_t4 | 1 | 70.77 | 65.29 | 1.0840× | 5 |
| shared_t4 | 2 | 66.09 | 61.37 | 1.0768× | 4,679,031 |
| shared_t4 | 4 | 78.89 | 69.79 | 1.1304× | 10,639,456 |
| shared_t4 | 1 | 59.67 | 56.98 | 1.0472× | 2,137,168 |
<!-- /paired -->

## Cadence and placement replay

Eight layers, H=256, FFN 512, 8Q/4KV, head dimension 32, 9 MiB of projection weights. The trace contains two 16-token and three 128-token prompts, five slots and a Decode batch limit of four. K is the number of Prefill layers per slice. K=0 executes a full chunk. P99 is the maximum at this sample size.

<!-- cadence -->
| Configuration | Elapsed (ms) | P99 TTFT (ms) | P99 TPOT (ms) | Paired steps | Host blocks |
| --- | --- | --- | --- | --- | --- |
| cad_1x4_full_t4_k0_crs | 29.81 | 22.82 | 2.11 | 7 | 21,042 |
| cad_1x4_full_t4_k0_ser | 33.17 | 26.17 | 2.39 | 0 | 0 |
| cad_1x4_full_t4_k2_crs | 25.23 | 23.80 | 0.91 | 27 | 25,562 |
| cad_1x4_full_t4_k2_ser | 34.66 | 33.22 | 1.40 | 0 | 0 |
| cad_1x4_g2_t4_k0_crs | 30.31 | 23.37 | 2.15 | 7 | 63,910 |
| cad_1x4_g2_t4_k0_ser | 32.65 | 25.73 | 2.35 | 0 | 9 |
| cad_1x4_g2_t4_k2_crs | 30.56 | 29.11 | 1.19 | 21 | 191,500 |
| cad_1x4_g2_t4_k2_ser | 34.18 | 32.73 | 1.38 | 0 | 9 |
| cad_1x4_ghalf_t4_k0_crs | 31.10 | 24.16 | 2.22 | 7 | 11,447 |
| cad_1x4_ghalf_t4_k0_ser | 32.73 | 25.79 | 2.35 | 0 | 6 |
| cad_1x4_ghalf_t4_k2_crs | 31.49 | 30.05 | 1.23 | 14 | 18,373 |
| cad_1x4_ghalf_t4_k2_ser | 34.15 | 32.71 | 1.38 | 0 | 7 |
| cad_1x4_sel125_t4_k0_crs | 30.97 | 24.05 | 2.21 | 7 | 14,411 |
| cad_1x4_sel125_t4_k0_ser | 32.57 | 25.65 | 2.35 | 0 | 10 |
| cad_1x4_sel125_t4_k2_crs | 31.36 | 29.92 | 1.23 | 14 | 17,108 |
| cad_1x4_sel125_t4_k2_ser | 34.01 | 32.57 | 1.38 | 0 | 6 |
| cad_1x4_shared_k0_crs | 28.70 | 22.17 | 2.04 | 7 | 344,553 |
| cad_1x4_shared_k0_ser | 31.64 | 25.11 | 2.29 | 0 | 11 |
| cad_1x4_shared_k1_crs | 25.55 | 24.24 | 0.48 | 40 | 1,026,981 |
| cad_1x4_shared_k1_ser | 33.66 | 32.35 | 0.71 | 0 | 9 |
| cad_1x4_shared_k2_adp | 24.64 | 23.31 | 0.90 | 27 | 867,007 |
| cad_1x4_shared_k2_crs | 24.53 | 23.21 | 0.89 | 27 | 817,480 |
| cad_1x4_shared_k2_ser | 32.77 | 31.45 | 1.33 | 0 | 10 |
| cad_1x4_shared_k4_crs | 25.74 | 22.51 | 1.65 | 14 | 672,865 |
| cad_1x4_shared_k4_ser | 31.67 | 28.44 | 2.15 | 0 | 15 |
| cad_2x4_k2 | 18.07 | 16.75 | 0.66 | 27 | 2,386,698 |
| cad_4x1_fused_k0 | 31.67 | 25.15 | 2.11 | 7 | 516,212 |
| cad_4x1_zigzag_k0 | 30.69 | 24.17 | 2.04 | 7 | 453,953 |
<!-- /cadence -->

The historical label `sel125_t4` used 1 MiB of extra copies, **11.11%** of 9 MiB. The copy mask was [119, 0, 0, 0, 0, 0, 0, 0], covering six matrices in layer zero. The byte-based objective had no measured per-matrix contention profile. The new runner requests exactly one eighth of projection bytes and saves the actual masks and byte counts. The old dedicated-thread implementation also retained a fixed-offset tail guard. The archived pair counts reflect that guard. The previously derived per-layer graph cannot establish physical overlap windows for the pool scheduler.

## Azure-derived scaled bursts

Historical input consists of three dense windows from each of the [Code](../traces/AzureLLMInferenceTrace_code.csv) and [Conv](../traces/AzureLLMInferenceTrace_conv.csv) CSVs. Each window has eight requests, six slots and a Decode batch limit of four. Prompt lengths and generation lengths were scaled and clipped, input token IDs were synthetic, and arrival spans were compressed to 12 ms (Code) and 10 ms (Conv). SLOs were 35 ms TTFT and 2.2 ms TPOT for Code, 22 ms and 1.5 ms for Conv. Means weight each window equally. Each window's P99 is its maximum.

<!-- azure -->
| System | SLO met | Rate | Mean goodput (req/s) | Mean P99 TTFT (ms) | Mean P99 TPOT (ms) |
| --- | --- | --- | --- | --- | --- |
| 1x4_k0_crs | 39/48 | 81.25% | 193.52 | 18.96 | 1.96 |
| 1x4_k2_adp | 48/48 | 100.00% | 257.27 | 16.71 | 0.74 |
| 1x4_k2_ser | 45/48 | 93.75% | 189.43 | 25.52 | 1.06 |
| 4x1_k0_crs | 30/48 | 62.50% | 127.88 | 23.11 | 2.40 |
| cpu_ace16 | 0/48 | 0.00% | 0.00 | 62.18 | 5.62 |
| ghalf_k2_crs | 47/48 | 97.92% | 201.25 | 24.07 | 0.99 |
<!-- /azure -->

### Sensitivity to P3 request reuse

The historical `conv_w0` interval [216, 224) overlaps the [P3 Conv interval](./p3_azure_replay_summary.json) [216, 226). Removing it checks sensitivity to P3 row reuse only. The remaining rows still come from the same exploratory workload.

<!-- disjoint -->
Excluded *conv_w0* due to P3 overlap.

| System | SLO met | Rate | Mean goodput (req/s) | Mean P99 TTFT (ms) | Mean P99 TPOT (ms) |
| --- | --- | --- | --- | --- | --- |
| 1x4_k0_crs | 31/40 | 77.50% | 181.55 | 20.57 | 2.08 |
| 1x4_k2_adp | 40/40 | 100.00% | 249.31 | 18.11 | 0.75 |
| 1x4_k2_ser | 37/40 | 92.50% | 182.45 | 26.94 | 1.06 |
| 4x1_k0_crs | 26/40 | 65.00% | 131.58 | 24.56 | 2.43 |
| cpu_ace16 | 0/40 | 0.00% | 0.00 | 65.17 | 5.76 |
| ghalf_k2_crs | 39/40 | 97.50% | 195.30 | 25.50 | 1.00 |
<!-- /disjoint -->

### Correctness scope

For the original 48 requests, greedy token sequences matched the corresponding [NumPy reference](../../tests/framework/oracle.py) in 48/48 cases for 1×4 Adaptive against TP4 and 48/48 for 4×1 Cross against TP1. The two references agreed on 44/48 sequences. K splitting changes the order of FP32 summation and residual addition. Greedy agreement against one reference cannot imply bitwise agreement of all logits or KV values. The [P4 tests](../../tests/framework/test_p4_perf_opt.py) check policy decisions and selected SDE executions. They do not certify all head sizes or real-checkpoint accuracy.

### Projection limits

The original 28-layer model scaled two-layer timings by 14, reused 4P overlap coefficients for 8P and applied a 1.45 bandwidth factor for LPDDR5X. It also predicted a lower cost for 17 rows than for 16 rows. Its DDR5 and LPDDR5X SLO, energy and throughput values are historical hypotheses. Use [the revised calibration notes](./P4_PROJECTION.md) before making comparisons.

## Reproduction

From the repository root, check the archived tables with `python3 -B experiments/placement/p4_report.py --check`. Use `--write` to regenerate the five marked tables. For a new set of paired Azure windows, pass `--summary PATH`. Missing systems or inconsistent request sets fail the comparison.

On a host with the three original raw output directories, run `python3 -B experiments/placement/p4_report.py --raw /tmp/p4_7b_base /tmp/p4_7b_opt /tmp/p4_cadence_azure` to verify compiler hashes, guest arguments, ROI timing, host blocks, read bytes, replay SLOs and per-channel refresh counters. This check only reads the original files.

The current runners select new Azure windows in the three equal-sized parts of each CSV after the first 1,200 rows. They compare the same 1×4 shared K=2 schedule under Serial, Cross and Adaptive. The [joint validation report](./P4_JOINT_VALIDATION.md) covers the new `conv_w1` triplet. The remaining windows still need measurements. Inspect the task tags first.

```bash
source scripts/framework_env.sh
bench=experiments/placement
python3 -B "$bench/bench_p4_7b_tp.py" --out build/p4 --matrix calibration --list
python3 -B "$bench/bench_p4_7b_tp.py" --out build/p4 --matrix calibration \
  --only 'cal_pre_1x4_m(16|32)_pos0'
python3 -B "$bench/bench_p4_cadence_azure.py" --out build/p4 \
  --only 'conv_w0_1x4_k2_(ser|crs|adp)'
```

The `standard` matrix selects the original 17 shapes. The `calibration` matrix adds same-build single-core controls, M=16/32/64, B=1/2/3/4, positions 0 and 512, standalone Decode at S=128 and 512 and matched Serial/Cross cases. The `long` matrix extends position and KV sweeps through 4096. For 2×4 at M=16, only one row group participates. The results include the active grid.

The default `current` label measures the checked-out code. For the historical `baseline` label use a separate clean `605efb9` checkout with the current harness files under `experiments/placement` and the archived compiler whose SHA-256 starts with `b95cef192211`. A rebuilt compiler with a different hash should use `current` and retain its provenance. The runner rejects mismatched historical labels.

Results are stored below `--out/experiment-<digest>` with a provenance manifest, per-bundle and per-run receipts, and a summary specific to the selected tags. Input hashes include source, toolchain, simulator, model, executable and requests. A changed input creates a new experiment or causes a cache error. Incomplete and corrupted entries are never silently reused. Use `--fresh` (also `--relink` for the two-layer benchmark) to force a separate build and run. Preserve the receipts and raw ROI files alongside any exported summary.
