# P6.1 Decode grouping with a shared PIM output head

Five requests arrive together. Prompt lengths are 2, 4, 6, 8 and 64,
with 5, 4, 3, 2 and 1 output tokens respectively. Each epoch admits
one prompt and runs one Decode step for every older request. The last
epoch pairs 64 Prefill rows with requests 2, 3, 4 and 1 in that order.
The serial control keeps the same admissions, order and commit barriers.
The dedicated Decode worker splits a ready snapshot into groups of one,
two, or all available requests (width 0). No group uses a newly sampled
token before the end of the epoch. All Decode logits for a snapshot
share one PIM head command regardless of grouping.

The [two-layer TP4 fixture](p6_grid_config.json) uses nonzero synthetic
BF16 weights and FP32 accumulation. All three binaries gave identical
SDE serial and cross outputs with zero maximum absolute logit and KV
error against the TP4 reference. O3 replay checks the 15 greedy IDs,
81,920 ACE matrix instructions and 3,430,400 PIM MACs. For a total of
`g` groups, the expected command count is `2 × (7g + 8 × 10) + 9`
from two layers, seven projections per group, two attention operations
per KV head per token, five Prefill heads and four Decode heads.

## Matched gem5 O3 measurements

Times in µs use the guest replay clock within the ROI. The last epoch
spans its start and end events. Matrix bytes are internal PIM scans,
separate from host DDR traffic. The graph reconstructs group boundaries
from the compiled width and recorded request order. Device command and
matrix byte counters verify their aggregate effect.

| Width | Groups | Commands | Matrix bytes | Serial | Cross | Serial / Cross | Last serial | Last cross |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 309 | 6,762,496 | 1113.590 | 842.963 | 1.321× | 558.044 | 453.573 |
| 2 | 6 | 253 | 4,141,056 | 1069.043 | 832.025 | 1.285× | 535.001 | 450.553 |
| 0 (whole) | 4 | 225 | 2,830,336 | 1052.583 | 820.249 | 1.283× | 528.242 | 446.671 |

Across the five epochs, merging the snapshot instead of issuing one
request at a time cut PIM matrix bytes by 58.1%. Cross-request elapsed
time fell by 2.69%, and the last epoch fell by 1.52%. The width-two
case had 7,041 host readiness checks blocked by PIM compared with 3,498
at width one and 3,648 for whole snapshots. Repeated attempts for the
same packet count separately. Breaking up a ready batch can increase
matrix work and does not guarantee less contention. This single small
synthetic trace cannot establish a general optimum or predict 7B service
performance.

Five x86 O3 cores each have 512 KiB private L2. Four workers run ACE
Prefill and one runs Decode. The shared DDR5 model uses four channels,
two ranks per channel and 32 banks in eight groups per rank. Rank PIM
uses 128 GFLOP/s, 4× internal bandwidth, a 150 ns launch cost, quantum
divisor 8 and cacheable I/O. All six runs published 96,256 KV bytes
in 30 updates and charged 6.616 µs for visibility. The model uses
tREFI 3.9 µs and tRFC 295 ns. The longest non-preemptible quantum was
451.523 ns and no controller missed a refresh deadline.

## Reproduction

Run `python3 -B experiments/placement/p61_micro.py --check` for the
portable [archive](p61_micro.json). The archive records the tool and
binary identities, raw receipt digests, workload, schedules and counters.
The source snapshot includes uncommitted changes on the recorded revision.
The portable check validates internal consistency. The raw audit also
reads the original files from the experiment directory.

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments/placement/p61_micro.py
mkdir -p build/micro
out=$(mktemp -d build/micro/run.XXXXXXXX)
taskset -c 24-31 python3 -Bu "$p" --out "$out" --jobs 2
python3 -B "$p" --audit "$out"/experiment-*
```
