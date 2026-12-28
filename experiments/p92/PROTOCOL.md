# P92 decision and evaluation protocol

Frozen before running any P92 timed guests. This is a compiler experiment, not a serving benchmark. A window pairs a Prefill layer slice with a Decode step of other already published requests. The two objectives are window completion and a bound on Decode worker completion from the start of the window. Serial runs Decode first. No TPOT guarantee is implied.

## What changes

Compile two legal TP4/FFN8 implementations over one BF16 Panel32 weight arena. TF shares sibling packing with bias preloading and V conversion. TFP additionally pipelines, interleaves and prefetches at distance 16. Inspect the emitted kernels and bind a distinct cost descriptor to each. Hold the input slice, queue, activation layout, weights, clock and DDR model fixed. Compare two policies in one executable with the same six legal candidates and predictor.

* **Sequential** first minimizes predicted solo Prefill time. It then chooses the fastest predicted feasible action for that fixed variant.
* **Joint** minimizes predicted feasible window time across both variants and Serial, Immediate and eligible Gated. A positive budget filters candidates by predicted Decode completion. No budget means minimum window time. When no candidate fits, mark infeasible and run Decode first. Use deterministic ties and report both selected and dispatched choices.

Only paired cross-request work is eligible for a parallel action. A gate cannot be installed before 128 previous rows or when the existing controller excludes it. There is no second threshold table for these policies. Include both selectors inside the timed ROI and expose their tick cost. Same choices require no additional simulations.

## Calibration and independent decision

Keep the existing P8.1 hardware/event model for work outside FFN. Reuse only P91 cases 031–042 to calibrate the effective FFN response to concurrent work, by padded row count and verified pipeline signature. Divide solo FFN duration by compiler loop work and estimate service lost per overlapping time from the paired FFN interval. Include the aggregate relative Decode service change after removing gate waits. The FFN service term includes synchronization. It cannot identify an individual instruction as causal. No learned policy labels, outcome-guided thresholds or use of P92 measurements to refit this revision. M16 at pos 448 and 1P7D is an in-sample explanation only.

**Primary transfer question.** Does a kernel chosen using interference improve the time to complete a new, physically usable four-layer tail while a two-request 28-layer Decode runs? Use a 77-token prompt (64 previous rows plus 13 valid rows), last four layers, B2 with 1024 and 1536 existing KV rows, no time bound. This transfers across row validity, prefix length, layer depth, heterogeneous KV and gate eligibility. Keep full-width 7B dimensions, nine O3 cores, 512 KiB private L2, shared DDR5 4 channels × 2 ranks × 8 bank groups × 4 banks, rank PIM, 128 GFLOP/s per rank, 4× internal bandwidth, single row buffer, quantum divisor 8 and cacheable I/O. Use zero timing weights, identical guest text and equal-length arguments. Compare the actual policies on the same input only if they choose differently. Also inspect the existing 50 ms bound as a Decode protection check, without a redundant timed pair if choices coincide.

Record exact binaries, profile IDs, action, elapsed ticks, work counts, DDR traffic, refresh and publication counters. A positive result requires lower measured total ROI including selection, matching work and no violation of an applicable bound. An unchanged or slower result falsifies the gain on this transfer. Preserve the result and report its scope. No sweep for a favorable replacement. Functional SDE compares both variants against independent split and unsplit references and the same request stream. Run regressions separately from timing.
