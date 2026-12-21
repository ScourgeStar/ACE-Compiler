# P4 projection of 28-layer Qwen2.5-7B service

[Version 2](./p4_qwen7b_azure_projection_v2.json) contains **576 analytical scenarios**.
The timing anchors are two-layer gem5 O3 runs. The 28-layer values predict
service under assumed arrival rates. They do not measure a full checkpoint,
a physical PIM device or a live NPU backend. Keep the [original estimate](./p4_qwen7b_azure_eval.json)
for historical comparisons only.

## Reproduce the archive

Run from the repository root on a Linux host with Python 3.11 or newer and a C compiler.

```sh
python3 -B experiments/placement/p4_qwen7b_azure_eval.py \
  --calibration-json experiments/placement/p4_7b_shape_calibration.json --out /tmp/p4-projection.json
cmp /tmp/p4-projection.json experiments/placement/p4_qwen7b_azure_projection_v2.json
PYTHONPATH=tests/framework python3 -B -m unittest -v test_p4_analytical test_p4_projection test_p4_evidence
```

The report records hashes of its timing inputs, model, replay scripts, planner
functions and source CSVs. The default uses the archived [P3](./p3_qwen7b_summary.json),
[P4 base](./p4_7b_tp_baseline.json) and [P4 opt](./p4_7b_tp_opt.json) inputs.
The command above adds [42 standalone measurements](./p4_7b_shape_calibration.json).
Omitting that argument gives the sparse-input control.
For the underlying memory geometry, BF16 operands, FP32 accumulators, command
parameters and ROI scope, see the [measurement report](./P4_PERF_OPT_RESULTS.md).
The two-layer driver streams projection weights at 7B dimensions with synthetic
inputs and uses a 256-entry vocabulary. Scaling its ROI by 14 omits full-vocabulary
sampling, embeddings, host admission and any added slice-boundary overhead.

Each of the 24 configurations is evaluated at four arrival rates per trace
on three hardware profiles. Each trace uses its first 200 rows. The arrival
span is scaled to request count divided by offered rate. Relative spacing
is preserved. The shared replay queue permits one active Prefill and rotates
Decode through physical slots. Each Prefill slice can issue one Decode batch,
with up to four ready requests by default. K=0 processes all 28 layers.
Prompt lengths are clamped to 16–4096 and generation lengths to 2–256.
Prompt tails are trimmed as needed to reserve the remaining generated KV rows.
See `assumptions.trace_clipping` for the actual clipping counts. These are
scaled scenarios, with no claim that the samples are held out.

## What changed in version 2

- **Prefill.** The runtime rounds valid rows up to 16, 32 or 64. Each active
  M group reads at least one set of projection weights, 13,050,576,896 bytes
  for 28 layers. The number of active groups is the smaller of the configured
  row groups and padded M divided by 16. When both neighboring M buckets are
  measured, a missing intermediate bucket uses linear interpolation. Otherwise
  the model first reserves the weight transfer time at 17.6 GB/s per DDR5-4400
  32-bit subchannel. It scales only residual work and traffic with padded rows.
  The calibrated 1×4 zero-context estimate increases from 367.45 ms at
  16 valid rows to 481.78 ms at 17. For M16 on 2×4 the driver runs one
  active row group. A missing standalone measurement uses the active 1×4
  timing, recorded in `active_grid_tail_proxy`. Idle-worker effects remain
  unknown. For a measured M bucket, the
  model interpolates across prefix lengths. A single available position uses
  the matching build's 1×4 M64 context increment scaled by padded M/64. The
  2×4 fallback keeps this same slope. Long prefixes extrapolate the last
  nonnegative increment.
- **Decode.** The independent variable in the benchmark is the number of
  cached rows immediately before appending the next token. The queue reports
  the length including that token. The cost function subtracts one before
  looking up a timing. It uses the nearest available batch size, favoring
  the larger one on ties. The optimized DDR-PIM input covers B=1 through 4
  at 128, 512, 1024, 2048 and 4096 cached rows for both channel layouts.
  The baseline retains the original B4 curve. Costs stay flat below the
  smallest anchor. The 4096 anchor needs the longer benchmark configuration.
  At most 4095 cached rows precede an append in the 4K service replay.
- **Overlap.** Each shape uses serial and cross timings from the same grid,
  placement and source. A single-batch saving is divided by the available
  overlap, capped at unit efficiency. Slowdowns remain negative savings.
  The two-layer staggered driver overlaps only half of its layers. Its
  normalization accounts for that half. The scheduler computes eligible
  intervals using [pool_windows](../../python/ace_compiler/dispatch.py).
  The saving is the sum over eligible windows of efficiency times the
  shorter side's modeled duration. The 2×4 paired case has no matching
  anchor in the archive, so it receives zero credit. Equal predictions for
  its serial and cross controls indicate missing measurements. The model
  excludes the repeated two- and four-round microbenchmarks.
- **Memory and placement.** The same [slot planner](../../python/ace_compiler/deployment.py)
  as deployment reserves 4096 rows per slot, 128 generated tokens for
  metadata accounting, one prefix buffer, ring storage and per-grid workspace.
  The 24 GiB case uses an analytical pool boundary. The 6.25%, 12.5% and
  25% selective budgets use the byte-based knapsack. Reported masks, slot
  capacity and overlap eligibility use the actual choices. G=4 and selective
  cases share the G=14 cost proxy pending placement-specific timings.
  No independent savings from selective matrix replication are assumed.
- **Sensitivity.** LPDDR5X uses a 1.45× bandwidth multiplier on estimated
  transfer time only. Host traffic uses the peak rates above and rank-internal
  PIM traffic uses the assumed 4× multiplier. The remaining work is unchanged.
  The energy and cost assumptions are scenario coefficients. The P3 energy
  estimator counts host reads, PIM bursts, Decode projection MACs and static
  power. It has no separate Prefill MAC or explicit writeback term.

## Matched controls

The following rows use 200 Azure Conv requests, an offered rate of 0.024 rps,
32 GiB DDR5-4ch, a 60 s TTFT target and a 400 ms TPOT target. The same 1×4
grid, single-copy shared placement, four Prefill cores and dedicated Decode
core are used in every row.

| K | Policy | SLO met | Goodput (rps) | Output (tok/s) | P99 TTFT (s) | P99 TPOT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Serial | 46.5% | 0.01110 | 4.148 | 230.1 | 4685.6 |
| 0 | Cross | 48.5% | 0.01158 | 4.151 | 210.0 | 4281.5 |
| 4 | Serial | 55.0% | 0.01312 | 4.147 | 358.9 | 253.6 |
| 4 | Cross | 60.5% | 0.01445 | 4.152 | 236.2 | 199.6 |

At K=4 the model predicts a 5.5 percentage point gain in SLO attainment
over serial. Comparing K=4 Cross with K=0 Cross shows the tradeoff in
latency. Decode becomes more responsive and P99 TTFT rises. Full replication
at K=4 predicts 61.5% attainment here with 17 slots, compared with 79 slots
for shared. The full configuration cannot fit at 24 GiB. This example cannot
rank layouts universally or establish adaptive-policy gains.

## Add measurements

`--calibration-json` accepts the list output of [bench_p4_7b_tp.py](./bench_p4_7b_tp.py)
with `--matrix calibration` or `--matrix long`. Run the simulator from a
configured experiment host. Keep each revised estimate under a distinct name.

```sh
python3 -B experiments/placement/bench_p4_7b_tp.py --matrix calibration --suite current --out /tmp/p4-sweep --list
python3 -B experiments/placement/p4_qwen7b_azure_eval.py --calibration-json "$TIMINGS" --out /tmp/p4-calibrated.json
```

Supply the matching optimized driver output as `TIMINGS`. Prefill keys use
placement, grid, M and prefix position. Decode keys use channel layout,
batch and KV length. Paired keys use all six dimensions and require both modes
in the same input. Extra points override matching optimized anchors. Fresh
shape measurements for other control grids, such as 1×1, do not replace
1×4 or 2×4 anchors. Save the input file and its provenance with any new output.

## Fit deployment thresholds using measured pairs

The [profile adapter](./p4_deployment_profile.py) exports the exact two-layer
benchmark config. It accepts the two archived timing files by hash and
current runs with matching benchmark provenance, guest arguments and receipts.
Run from a fresh output directory.

```sh
work=$(mktemp -d)
python3 -B experiments/placement/p4_deployment_profile.py --out "$work/pairs"
PYTHONPATH=python python3 -B -m ace_compiler recommend \
    --config "$work/pairs/config.json" --profile "$work/pairs/profile.json" \
    --measured-only --cores 5 --slots 5 --decode-batch 4 --rows 64 --kv 129 --out "$work/plan.json"
```

Here KV=129 includes the current input of a Decode at position 128. Each
observation contains one full Prefill chunk and one Decode batch, K=0. The
three matched optimized pairs are shared, staggered and full. Look for
`source=matched-profile` in the candidate list. Removing `--measured-only`
allows analytically ranked candidates with other K values. Loading the 2L profile on
the 28-layer model fails the config digest check. Analytical projections are
never converted to measured profile points.
