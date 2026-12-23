# P6.1 Prefill grid selection and reproducible replay

## Two requests on nine simulated x86 cores

The [grid profile](p6_grid_profile.json) covers one paired epoch per option
on a [two-layer BF16 fixture](p6_grid_config.json) with hidden size 128,
FFN size 256, four attention and four KV heads. Weights are synthetic and
nonzero. Request 1 prefills 16 tokens in epoch 0. Epoch 1 combines its
next token (KV length 17 including the append) with 64 Prefill tokens of
request 2. The two requests finish in epoch 1. Both paths perform final
normalization, CPU vocabulary projection and greedy sampling.

| Attention | FFN | Serial epoch (µs) | Cross-request epoch (µs) | Serial / Cross |
|---|---|---:|---:|---:|
| 2×4 | 2×4 | 375.811 | 329.817 | 1.139× |
| 2×4 | 1×8 | 393.186 | 346.579 | 1.134× |

The measured selector chooses uniform 2×4 for this fixture. These times
describe the second epoch alone, with one ready decoder, a full two-layer
Prefill slice and one independent Prefill request. They do not estimate
7B service throughput or a tail percentile.

Both grids produced greedy IDs `[[35, 57], [48]]` in serial and concurrent
execution. The largest SDE absolute logit error against the corresponding
shard-order reference was 1.49e-8, with zero observed KV difference.
Each full ROI executed 51,200 matrix instructions, 336,384 PIM MACs and
30 commands. The shared four-channel DDR5 model has two ranks per
channel, 32 banks and eight bank groups per rank, private 512 KiB L2,
and a single row buffer. Each measurement had zero refresh deadline
misses and a longest non-preemptible quantum of 345.816 ns. See the JSON
for full-ROI KV visibility ticks, host blocking, row conflicts, tool
digests, per-grid ELF digests, execution timestamps and receipt digests.
The source snapshot includes uncommitted integration changes on top of the
recorded revision. The simulator, guest and weight digests identify it.

## Reproduce the measured selection

From the repository root on the experiment host run the following commands.

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments/placement
work=$(mktemp -d)
python3 -B -m ace_compiler recommend --hybrid --measured-only \
  --config "$p/p6_grid_config.json" --profile "$p/p6_grid_profile.json" \
  --cores 9 --slots 2 --memory-gib 2 --max-seq 64 --rows 64 --kv 17 \
  --decode-batch 1 --out "$work/plan.json"
python3 -B -m ace_compiler build --config "$p/p6_grid_config.json" \
  --deployment "$work/plan.json" --out "$work/bundle"
python3 -B -m ace_compiler replay --bundle "$work/bundle" --use-deployment \
  --requests "$p/p6_grid_trace.json" --engine gem5 --out "$work/replay"
ACE_TEST_P6_DEPLOY=1 ACE_TEST_P6_DEPLOY_GEM5=1 PYTHONPATH="tests/framework:$PYTHONPATH" \
  python3 -B -m unittest -v test_p6_deployment
```

To retrain on the current toolchain, run `python3 -B experiments/placement/p6_grid_profile.py --out build/p6_grid`.
Each invocation creates a fresh experiment directory with the model,
workload, SDE captures, two matched serial/cross pairs and a `profile.json`.
Pass that directory to the same script with `--audit --out DIRECTORY` to
recheck the raw receipts. Pass its `profile.json` to `recommend` when using
a new binary. The archived grid profile checks the executable and weights
on deployment launch and the simulator and SE configuration on O3 replay.

## Deployment settings

- `recommend --hybrid` adds the independent FFN degree 8 candidate to
  eligible eight-worker grids. For unmeasured 8P shapes, ranking scales
  standalone two-layer Prefill observations by projection bytes. That
  proxy includes no paired overlap credit. Use `--measured-only` and
  matched profiles to constrain the search to the sampled shape.
- The scratch allocation uses the larger tensor degree. Logical FP32
  partial writes per layer equal `M × hidden_size × (TP_O + TP_Down) × 4`
  bytes. The capacity function `deployment.grid_slot_capacity` also accounts
  for the optional PIM head on 24 GiB capacity studies and runnable guests.
- `recommend --pim-lm-head` reserves the output head on shared DDR and
  excludes CPU-head calibration. Without a matched profile, the head's
  memory cost is included and its timing remains uncalibrated.
  Select this option at recommendation time and omit it from
  `build --deployment`. Explicit builds and `memory-plan` can use
  `--pim-lm-head --placement shared --fast-runtime`.
- To bind dynamic slicing for replay, pass `--tpot-slo-ns` and optionally
  `--ttft-slo-ns` and `--slice-coarse` to `recommend`. The search ranks the
  fine width as a fixed-width proxy unless an appropriate profile is
  available. Dynamic plans require `replay`. Static plans support
  `run`, `replay` and `serve`.
- The compiled plan binds the PIM quantum divisor, host-turn duration,
  rank staggering and dual-row-buffer selection. The CLI rejects conflicting
  overrides. Analytical scores do not model incremental arbitration gains.
