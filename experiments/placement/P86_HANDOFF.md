# P8.6 — From compiled loop counts to measured Prefill and shared DDR windows

Use the single-panel TP4/FFN8 plan with **`--tensor-n-block 0`** as the next
7B comparison point. Keep the existing K splits. Both the compiler default
and the runtime's default time model are unchanged.

## Which transformation mattered?

One M16 layer at position zero ran on nine simulated O3 cores with eight
Prefill workers, 512 KiB private L2 and shared four-channel DDR5. All three
guests executed 7,282,688 MatrixOP and no PIM commands. We used the P8
zero-projection timing fixture. The table reports the guest's Prefill
timer in ms and the first ROI's host DRAM traffic.

| Plan | N strips | Local K | Prefill | Fused QKV/attention/O | FFN | Host MiB | v2 ms | v3 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| base | 256 where active | split | 15.375 | 2.020 | 13.175 | 694.34 | 13.203 | 9.921 |
| n0 | off | same splits | **12.788** | 1.806 | **10.797** | **625.70** | 13.335 | 9.272 |
| single | inactive | full where eligible | 13.220 | **1.701** | 11.336 | 655.55 | 13.203 | 9.173 |

Removing N strips reduced layer time by 16.83%. Full reduction then cost
3.38% relative to n0. FFN lost 539 μs while the fused attention stage
saved 105 μs. Both cache misses and read traffic rose. The counters
alone cannot identify the cause. Do not infer a universal best tile.

A separate dense BF16 Gate shard (16 × 3584 × 2368) tested **base vs single**
in one ELF. SDE and single-core O3 matched 37,888 exact FP32 outputs
per arm. Cycles fell 36.55%. Both N and K changed in this contrast.

Carbon's earlier M64 4P28D pair uses matching tensor IR and objects.
The isolated four-layer ROI fell from 72.987 to 61.929 ms and the concurrent
window from 103.854 to 91.944 ms when switching from C (base) to B (n0).
Both fit the 106 ms body budget. Prefill finished last in both. These are
body measurements. They do not establish serving latency.

## How the experimental time model is used

`--tensor-movement-timing` opts into a v3 profile for this shared 7B
single-panel family. The lowerer already records packing repetitions
and K segments. From those records, count additional BF16 A reads and
pack writes, plus FP32 partial C stores and reloads. Add those counts to
logical work and rescale each stage to the v2 M64 base calibration.
The compiler emits separate `time_work` fields. The C predictor and Python
consume them while `r-grid` keeps its logical counts. Rebuild generated
headers and consumers together because the descriptor layout changed.

The model ranked B ahead of C and corrected v2's pessimistic K=2 choice
for B in the known M64 window. The public-grid policy also chose K=4.
For the new M16 set, v3 selected single over n0 and underestimated all
durations. Mean absolute error increased from 0.912 to 4.339 ms. Keep
v3 experimental. Do not retune on this triple and call it a holdout.

## Reproduction

Use a clean worktree with a matching `build/ace-framework/tools/ace-opt/ace-opt`
and the HEP toolchain configured in `scripts/env_hep.sh`. From the root:

```bash
bash scripts/submit_p86.sh --dry-run
bash scripts/submit_p86.sh
```

The second invocation submits a new measurement. Slurm builds three fixtures,
records predictions before starting either O3 path, then scores only after
the layer array and dense Gate job succeed. The original measurements used
separate jobs and froze predictions while the simulations were in progress.
The output directory is unique per submission. To reuse a finished run on
a compute node without new simulations:

```bash
source scripts/framework_env.sh
# Set RUN to the printed run directory and NEW to a fresh output file.
python3 -B experiments/placement/p86_transfer.py "$RUN/layer" "$NEW" \
    --compare "$RUN/predictions.json" "$RUN/gate/result.json"
```

For the retrospective M64 comparison, run `p86_archived.py` with the layer
directory, Carbon's `adjudication.json`, `standalone_prefill_comparison.json`,
`pair.json`, and a new JSON output path. The scorer matches the v2 profile
hash and all six tensor IR/object hashes for each plan. It never launches gem5.

Next decision for code generation: separate the choice to repack A from
the choice to extend the reduction. Preserve the FFN n0 comparator.
Only evaluate a scheduler change if the same kernel and request state
produce a meaningful difference in action.
