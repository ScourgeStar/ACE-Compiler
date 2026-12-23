# P6 service model and sensitivity checks

These are **analytical 28-layer projections** for Qwen2.5-7B on four DDR5
channels. The inputs include archived two-layer, zero-weight O3 timing and
a full-vocabulary head microbenchmark. The numbers do not establish
end-to-end performance with checkpoint weights. They supersede the service
estimates in the original P6 performance report.

## Matched comparisons

All rows below use the same Hybrid-8P layer model, dedicated Decode thread,
single-copy weights, PIM sampling, batch cap four and 79 slots at 32 GiB.
The entry in each metric column gives the original P5 rates followed by the
stress rates. Tail figures are maxima over six per-trace, per-rate P99 values.

| Prefill slicing and dispatch | Good requests out of 1,200 | Worst P99 TTFT (s) | Worst P99 TPOT (ms) |
|---|---:|---:|---:|
| Serial K4 | 1129 / 996 | 284.2 / 896.2 | 140.7 / 153.5 |
| Cross K4 | 1130 / 998 | 283.5 / 891.7 | 137.2 / 144.8 |
| Cross K4 with strict context matching | 1129 / 996 | 284.2 / 896.2 | 140.7 / 153.5 |
| Cross dynamic K2–4 | 1130 / 998 | 282.8 / 889.0 | 137.2 / 144.8 |
| Cross dynamic K2–7 | 1132 / 1004 | 282.8 / 888.3 | 228.0 / 255.0 |
| Cross dynamic K2–7 with limited Dual-RB credit | 1132 / 1004 | 282.8 / 888.3 | 228.0 / 253.1 |

The wider controller adds two and six good requests over fixed K4 while
increasing the worst P99 TPOT by 90.8 and 110.2 ms. The narrower range
keeps the fixed-K4 attainment and worst TPOT in this model. Treat these
as candidates for paired O3 measurements. The holdout has already been
examined and should not be reused for final policy selection.

At the original rates fixed K4 pairs 16,645 B1, 4,723 B2 and 269 B3 batches.
Of these 21,637 pairs, only six match an anchor's padded M, B, Prefill position
and mean Decode history. The model transfers 21,153 coefficients to different
contexts and grants no credit to 478 unmatched M/B shapes. Requiring all
four coordinates to match removes the one-request difference from Serial.
On the Dual-RB sensitivity path, only 22 pairs receive hardware-specific
credit at the original rates, and 72 at stress rates. This limited coverage
does not resolve the actual benefit of a second row buffer.

## Workload and cost assumptions

* Each group replays 200 Code and 200 Conv records at three offered rates
  each. P5 uses Code 0.003/0.006/0.008 and Conv 0.008/0.014/0.024 requests/s.
  Stress uses Code 0.008/0.016/0.024 and Conv 0.014/0.024/0.036 requests/s.
  Both reuse zero-based rows [1400, 1600). The 1,200 outcomes per group
  are repeated observations of 400 records. The separate `azure_200` table
  uses rows [0, 200) from each trace, with its own offered rates.
* P3 clips generation to 2–256 tokens and trims prompts to keep KV use
  within 4,096 rows. A request must meet both TTFT and mean per-request
  TPOT. Code uses 120 s and 500 ms. Conv uses 60 s and 400 ms. ITL pools
  adjacent token gaps separately. Arrival scaling preserves relative gaps.
  The queue admits at most one active Prefill request, rotates ready decoders
  by physical slot, and publishes tokens at the end of each epoch.
* Multiply layer times and traffic by 14. Hybrid M64 uses the v2 zero-position
  Prefill anchor. Tails use the v2 serial time and traffic minus standalone
  Decode. The position increment transfers the older Hybrid M64 difference
  from 0 to 512 to all M, scaled by padded M/64. Host reads retain the
  FFN's single weight stream. Earlier uniform-grid estimates remain confined
  to historical systems.
* v2 Decode uses B1–3 at S128 and B4 at S128 and S2048. The B4 probe uses
  five cores as a proxy for nine. Extend the B4 KV cost increment linearly
  by B/4 and hold costs flat below S128. At B4, layer-only Decode times
  at S128/1024/2048/4096 become 81.5/95.0/110.4/141.1 ms. The middle and
  last unmeasured points require verification. No multi-round driver rows
  enter the P6 model.
* Matched Single-RB serial and cross layer pairs supply overlap efficiency
  for M64 B1–3 and M16/32 B4. A shared slice saves that efficiency times
  the shorter of its layer work and the Decode layer work. Dual-RB alters
  only M64 B4 at position zero within S128–2048. It uses the sum of the
  standalone Prefill and Dual-RB Decode durations as a serial proxy. All
  other shapes retain Single-RB behavior. A partial slice costs an assumed
  200 microseconds in every policy, outside overlap.
* Sampling is outside overlap. Each first token incurs a B1 call, and a
  Decode batch incurs one PIM call. The head ROI covers a single embedding
  lookup per token, final normalization, 152,064 logits and greedy selection.
  PIM costs interpolate B2 and B3 between 3.301 ms for B1 and 8.257 ms for
  B4. Prompt-wide embedding traffic remains uncalibrated. Historical
  controls and the Hybrid CPU-head sensitivity charge one CPU-1c call of
  129.749 ms per token. Historical grids use older layer cost models.
  Cross-version differences cannot isolate a scheduler speedup.
* All policies use static CPU power of 42/48/68 W for 4/5/9 cores, 0.35 W
  per GiB of DRAM and 1.2 W per PIM channel. The assumed dynamic costs are
  24 pJ per host read byte, 4.5 pJ per PIM burst byte and 0.4 pJ per dense
  MAC including padded Prefill and head work. The model excludes attention
  and elementwise compute energy and extra row-buffer area and power.
  Energy figures support scenario analysis only. 24 GiB is capacity-only.

## Feedback controller

[The C implementation](../../tools/ace-run/cadence.h) and the Python
projection use integer nanoseconds and the same exponential moving averages.
With no decoders the request can complete the current chunk. Otherwise the
oldest decoder age and estimated Decode time reduce the TPOT budget. A
decoder at half its deadline, or an exhausted budget, forces the fine width.
With both SLOs enabled, the controller reserves an assumed 10% of TPOT until
Prefill has waited 70% of TTFT. Releasing the reserve preserves the emergency
guard. The controller divides the residual budget by estimated Prefill time
per layer, clamps to the configured range and truncates at layer 28. It
uses elapsed epoch time including sampling for feedback, so combined work
can inflate the per-layer estimate. This policy supplies no hard deadline
guarantee.

## Reproduction

Run from the project root on the experiment host.

```bash
source scripts/framework_env.sh
PYTHONPATH="tests/framework:$PYTHONPATH" python3 -B -m unittest -v test_p6_service
python3 -B experiments/placement/p6_qwen7b_service_eval.py --check
python3 -B experiments/placement/p6_adaptive_tuning.py --out build/p6-historical-tuning.json
```

The first command after environment setup compares 1,000 C and Python state
transitions when GCC is available. It also checks per-token accounting,
energy consistency and invalid anchors. The second reconstructs the
[archive](p6_qwen7b_service_eval.json) including normalized source and
input hashes. The optional third reruns the historical P5 grid search under
a common CPU-head assumption. The archive exposes per-split metrics and
histograms so missing calibration coverage stays visible.

## P6.1 output-head sensitivity

The [separate replay](p61_head_sensitivity.json) retains the historical P6
layer costs and replaces only the PIM head table with [four audited O3
measurements](p61_head.json). The single-core, four-channel, zero-weight
fixture covers all 152,064 logits. Whole head ROIs at B1–4 are 3.383,
4.295, 6.441 and 8.586 ms. All four costs are measured directly. B2 costs
13.28% less than its prior estimate, while B1 and B4 cost more.

Recomputing the schedule leaves every per-split SLO count unchanged.
Serial, K4, dynamic K2–4 and dynamic K2–7 still achieve 1129, 1130, 1130
and 1132 good requests at the original rates and 996, 998, 998 and 1004
under stress. The wider controller retains its tail cost. Its worst P99
TPOT is 227.4/254.8 ms, compared with 137.3/144.5 ms for both K4 and
dynamic K2–4. These figures measure sensitivity to the assumed head cost
within the analytical model. A complete 28-layer service run remains
unmeasured.

Run `python3 -B experiments/placement/p61_head_sensitivity.py --check`
to audit the input, verify the historical sources and replay all four
policies. The report binds the P6.1 rows and prior service archive using
SHA-256 over canonical JSON.

## Checking the historical costs against nonzero positions

The [transfer audit](p61_transfer.py) compares the frozen layer model with
the [two-layer O3 measurements](p61_pairs.json). It divides historical
28-layer costs by 14, uses the original M64 overlap coefficients at each
batch width, and excludes service overhead and sampling from both arms.
The comparison spans different versions of the runtime and different
standalone core topologies. These differences, context extrapolation and
the historical estimate of the serial cost can all affect the errors.

| Prefill start | Batch | Input KV | Predicted Decode (ms) | Measured Decode (ms) | Signed error |
|---:|---:|---:|---:|---:|---:|
| 320 | 1 | 1280 | 2.773 | 3.181 | −12.82% |
| 448 | 2 | 1280 | 3.503 | 4.359 | −19.63% |
| 960 | 1 | 4032 | 3.511 | 5.121 | −31.44% |

Signed error is prediction divided by observation, minus one. The old
model underestimates all three standalone Decode costs. Errors in separate
stages can offset each other in the combined ROI. At position 448 it
predicts 0.203 ms saved by overlap while the matched serial and cross
measurements differ by 2.562 ms.

The K4 replay with the new head costs produced 21,636 paired slices at
the original rates and 36,480 under stress. Only 0 and 1 respectively
match a new probe on padded M, Prefill start, batch and mean input KV.
These counts ignore individual KV lengths within a batch and differences
between K4 service slices and the two-layer fixture. Coarsening the
match to ignore KV gives 1,750 and 2,789 slices. The experiment leaves
the original fitted coefficients and SLO tables intact. Recalibration
needs a set of probes sampled from the joint distribution of positions,
batch sizes and KV lengths, followed by validation on fresh traces.

Run `python3 -B experiments/placement/p61_transfer.py --check` to
reconstruct the [error and coverage table](p61_transfer.json) from
the queue's dispatch events and the verified timing receipts.
