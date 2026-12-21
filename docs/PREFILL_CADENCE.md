# Resumable Prefill and cross-request Decode

One Prefill chunk can now span several scheduling epochs. At each epoch the runtime runs a contiguous range of Prefill layers and up to one full Decode batch from previously published requests. All requests maintain their own causal order. This path uses the existing x86 ACE and DDR5 DIMM-PIM backends.

## Running a comparison

Build a new bundle once to get `prefill_slice_version=1`. Existing bundles remain usable at the default cadence. Run the following from the repository root on the experiment host with the existing ACE toolchain and simulator.

```bash
source scripts/framework_env.sh
out=$(mktemp -d)
python3 -B -m ace_compiler build --config models/qwen-tiny-cross.json \
  --placement shared --fast-runtime --tail-tiles --out "$out/model"
for k in 0 1; do
  python3 -B -m ace_compiler run --bundle "$out/model" \
    --requests examples/framework/batch.json --slots 3 --decode-batch 2 \
    --prefill-slice-layers "$k" --engine sde --verify --out "$out/k$k"
done
python3 -B -m ace_compiler graph --bundle "$out/model" \
  --result "$out/k1/result.json" --out "$out/graph.json"
```

`run`, `replay`, `serve` and `memory-plan` accept `--prefill-slice-layers K`. The Python keyword is `prefill_slice_layers`. Choose 0 for the original whole chunk. For a model with L layers any integer 1 through L is valid. The last slice can be shorter. A 28-layer model with K=4 has seven Decode opportunities per chunk. A batch may be empty. This parameter does not change the number of prompt rows, physical weight placement, channel grouping or the Decode batch limit.

For the private-L2 path, `run` and `replay` also expose `--prefill-threads 4 --decode-thread --num-cores 5 --private-l2`. With gem5 use at least one simulated CPU per thread. SDE serves as a correctness check. Measure elapsed time and overlap inside the gem5 O3 ROI. For timed comparisons keep `arrival_ns`, requests, slots, hardware and absolute SLOs fixed. Logical `arrival_epoch` counts slice boundaries, so the same nonzero logical epoch can represent different physical arrivals at different K.

## State and interfaces

| Boundary | Contract |
|---|---|
| Queue | Call `ace_queue_set_prefill_slices` before the first reservation. A reservation exposes `[layer_begin, layer_end)` and the chunk's actual row count. A Decode-only epoch has interval [0,0). Repeated reservation without commit returns the same plan. |
| First slice | Embed the prompt rows and open their graph block once. The FIFO retains exclusive ownership of the staging prefix until the request completes Prefill or is cancelled. |
| Resume | Keep the original layer index, ping-pong parity, causal position and KV owner. Advance `next_layer` on partial commits. Advance `prefilled` only after the whole chunk. |
| Decode | Rotate across ready slots, run each selected request from layer 0 through L−1, sample and commit once per epoch. A request can first enter Decode in the epoch after the final prompt sample. |
| Publication | Only the last slice of the last prompt chunk publishes all layer caches and produces the first token. Check completion before releasing a slot. |
| Cancellation | At a boundary, clear the unfinished prefix or release the published KV. A cancelled first slice can have zero committed rows and a nonempty computation graph. Waiting requests have no graph nodes. |

The `serial` control uses the same cadence and completes Decode before Prefill in each paired epoch. `adaptive` applies the compiled M/B/KV thresholds before the execution legality check. K is fixed per run.

### Which layers can overlap?

- Cooperative dispatch preserves the compiled offset S. With S>0, Prefill layer p is paired with Decode layer p+S. A slice starting at or after L−S executes serially. With S=0, each slice starts at Decode layer 0.
- With `--decode-thread` and S=0, the entire Decode batch can run alongside the current Prefill range. The worker joins once at the end of that window.
- With `--decode-thread` and S>0 on a colored layout (`grouped`, `staggered` or `selective`), S enables pool-based scheduling. The channel map and replica masks determine the actual windows. Each full-depth Decode starts at layer 0. The dispatcher groups adjacent Prefill layers by their effective weight mask and maps each run to a contiguous disjoint Decode run. A sliced chunk can spread the run across multiple such Decode runs. Decode gaps execute separately in order. If no Decode run can overlap any layer in this slice, the epoch executes serially.

For L=8, G=S=4 and K=2, P[2,4) runs alongside D[4,8) after D[0,4) drains. The final slice P[6,8) runs alongside D[0,4), then D[4,8) drains. These ranges preserve the direction of data dependencies within each request.

For selective placement the compiler's seven-bit replica mask controls which projections read CPU copies from channels 0–1 (mask 3). A pool-1 layer (mask 12) with some but not all projections replicated reads both pairs (mask 15) and therefore runs alone under pool-based scheduling. Replicating all seven changes the effective Prefill mask to 3. Pool disjointness concerns projection weights and the Decode layer's PIM mask. CPU activations, synchronization and other host accesses may still contend with Decode. A `host` run checks the logical schedule without simulating physical channel traffic.

The execution record keeps the existing `events` and `decode_batches` arrays. `layer_ranges` is indexed by the same epoch record. Timed sliced events also carry `layer_begin` and `layer_end`. Legacy replay keeps its original wire format when K=0. Sliced replay adds two little-endian uint32 endpoints after the three event fields and before the Decode IDs. Use the same K for writing and reading.

- `chunks` counts started prompt blocks. `prefill_layers` counts completed prompt layers, including those later cancelled. Repeated row counts in the same chunk must not be summed.
- `paired_steps` counts epochs dispatched in cross mode with both stages. `paired_decode_steps` counts participating Decode lanes. The measured overlap is `pimPrefillOverlapTicks` for the async gem5 path. A higher pairing count alone does not establish speedup.
- The Python auditors reconstruct queue rotation, layer ranges, graph events, padded matrix work, publication counts and token timestamps. `graph` assigns embeddings to the first slice and publication and sampling to the last. Layer order in the graph expresses a logical schedule. Thread start and finish times can differ.
- New bundles carry `dispatch_version=1` in `plan.json`. In dedicated cross epochs the guest records `dispatch_windows` and `dispatch_checksum` with constant storage. The count includes each launch interval and unpaired prefix or tail within a cross epoch. A 64-bit rolling checksum covers the epoch ordinal, both half-open ranges, each Prefill layer's weight and replica masks and each Decode layer's PIM mask. Batch, replay and live auditors independently reconstruct and verify that sequence. This adds accounting inside the ROI, so compare identical builds.
- In `graph`, use `epochs[].dispatch_windows` to inspect launch barriers and per-layer masks. Empty [0,0) denotes an absent stage. `layer_order` lists each side in order for display, with no per-layer synchronization implied within a window. The graph marks a checked window sequence with `dispatch_verified=true`. Pre-version P4 bundles retain their historical tail cutoff and panel-only scheduling and cannot provide a runtime checksum.
- For kernel work, preserve the layer boundary at `run_prefill_layer_mt`, the global layer number, and one graph completion per layer. If the generated instruction count changes, update the matrix-work model in `check_device` alongside the new kernel tests. Preserve zero-copy and whole-chunk baselines. Calibrate policy changes independently.

## Verification

```bash
source scripts/framework_env.sh
export ACE_TEST_FRAMEWORK=1 ACE_TEST_CADENCE_GEM5=1
export ACE_TEST_DISPATCH_GEM5=1
taskset -c 16-31 python3 -B -m unittest -v \
  tests.framework.test_dispatch \
  tests.framework.test_p4_cadence tests.framework.test_p4_analytical \
  tests.framework.test_service tests.framework.test_replay tests.framework.test_graph
cc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude \
  tests/framework/test_queue.c runtime/ace_queue.c -o "$out/test_queue"
"$out/test_queue"
```

The [functional tests](../tests/framework/test_p4_cadence.py) use generated BF16 weights. With a 28-layer H128 fixture on SDE, K=0 and K=4 yielded respectively 1 and 7 paired batches while executing 56 Prefill layers, 9 Decode steps and 7,942 graph events. The complete captured outputs have identical SHA-256. Against NumPy, the maximum absolute KV error was zero and maximum absolute logit error was 5.96e−8. This checks the depth and dependency chain with reduced matrix dimensions.

The following historical gem5 O3 integration cases predate `dispatch_version=1` and used the fixed-skew tail cutoff. They use a four-layer H128 model, prompts of 5, 9 and 67 rows, 2P+1D, three slots, B≤2, a private 512 KiB L2 per core and BF16 inputs with FP32 accumulation. The DDR5-4400 configuration has four 32-bit channels, two ranks per channel and 32 banks in eight groups per rank. PIM issues rank-level commands with 150 ns launch, 4× internal bandwidth, sub-quantum divisor 8, cacheable I/O, 16 reduction lanes and a 20 ns KV fence. Host and PIM contend in the shared controllers. The table records two functional checks with different placements and trace interfaces. It is unsuitable for performance comparisons.

| Check | Shared batch, K=1 | Staggered replay, K=3, G=S=2 |
|---|---:|---:|
| Actual Prefill layers / Decode tokens after first sample | 16 / 13 | 16 / 13 |
| Paired epochs | 9 | 3 |
| MatrixOP | 129,024 | 129,024 |
| PIM commands / rank jobs | 488 / 2,032 | 432 / 912 |
| Observed maximum non-preemptible quantum | 522.968 ns | 464.764 ns |
| KV visibility / coherence ticks, 1 ps per tick | 7,296,000 / 29,984,000 | 7,296,000 / 29,984,000 |
| Measured Prefill overlap ticks | 92,567,868 | 18,009,594 |
| Refresh deadline misses | 0 | 0 |

Both produced identical token sequences. The batch run also checked the full capture against SDE and NumPy. See the [recorded verification data](../experiments/placement/p4_cadence_checks.json) for per-channel counters and the simulator digest.

## Analytical projections and historical corrections

```bash
for k in 0 4; do
  python3 -B experiments/placement/p3_qwen7b_azure_sim.py \
    --qwen7b-json experiments/placement/p3_qwen7b_summary.json \
    --max-reqs 200 --prefill-slice-layers "$k" --load-mode fixed \
    --out "$out/azure_k$k.json"
done
```

The default is now K=0 with fixed arrivals and SLOs across memory profiles. The optional `--load-mode normalized` scales the arrival rate and SLO by the historical bandwidth convention. For 4K slots, reserve prompt length + generation length − 1 and record clipping. At 32 GiB the planner yields 79 shared slots, 52 with G4, 68 with G14, 54 with 12.5% selective replication on G14, and 17 with full 2+2. G4 has 16 layers in one pool and 12 in the other. One slot holds 224 MiB of KV. The 24 GiB case uses the planner's byte sizes with adjusted physical bounds, solely as an analytical scenario.

The P3 1.80× cycle ratio describes the whole ROI of the 8-layer H256 test. On the two-layer 7B-shaped shared 4P+1D case it was 1.064×. The underlying P3 7B timings come from two layers with synthetic matrices. The 28-layer trace model multiplies these timings by 14 and estimates overlap and tail costs. The new tests check queue events against C. Layer-dependent timing, synchronization overhead, the integrated NPU and LPDDR5X timing remain uncalibrated. The archived P3 JSON files keep the original assumptions.
