# Tensor Prefill and multi-batch Decode experiments

Run [bench_tp_matrix.py](bench_tp_matrix.py) from the repository root. Its default mode checks the model, each grid, the physical memory budget and the trace without compiling or simulating. The 28-layer Qwen2.5-7B plan contains 64 cases and 12 unique bundles. All output paths must be new.

```bash
source scripts/framework_env.sh
work=$(mktemp -d)
driver=experiments/placement/bench_tp_matrix.py
python3 -B "$driver" --out "$work/plan"
```

The two default requests arrive together with 64-row prompts. They generate nine tokens and one token, respectively. Each first token comes from Prefill. This leaves eight Decode tokens for the first request. In shared cross mode, the second prompt supports one paired batch at K=0 or seven at K=4. With skew S, only slices beginning before L−S can overlap. At K=4 this permits six paired batches for G=S=4 and four for G=S=14. The serial controls use identical Decode batches and layer boundaries.

| Option | Meaning |
|---|---|
| `--grids 4x1 1x4 2x2 2x4` | Row groups × tensor shards. The first three use 4P+1D. The fourth uses 8P+1D. Short prompts may use fewer row groups. |
| `--attention-orders fused contiguous zigzag` | Optional 4×1 controls. Compare contiguous and zigzag with the same extra barrier. The fused baseline uses the original two phases. Tensor grids always use fused. Use 64 prompt rows to exercise all four M workers. |
| `--placements shared g4 half selective` | Four shared channels, alternating groups of 4 or ⌊L/2⌋ layers, and selective replicas on the half-layer grouping. The last reserves up to 1/8 of the projection bytes using the existing byte-benefit planner. |
| `--slices 0 4` | Whole-chunk control and a scheduling opportunity after every four Prefill layers. |
| `--trace FILE --slots 5 --decode-batch 4` | Timed token-ID requests with `arrival_ns=0`, no cancellation and no EOS. Use the regular replay command for time-varying arrivals. |
| `--weights zero` | Default timing-only fixture. All projection weights are zero and no checkpoint is exported. |
| `--weights synthetic` | Deterministically generated BF16 matrices. Every distinct bundle contains its own exported weight file. Start with a small model. |

## Smoke test

Use the following commands for a small end-to-end check of the SDE and gem5 O3 paths. The two-layer configuration supports four tensor shards. Reuse the bundles with another grid of the same tensor degree if needed. Rebuild after source or compiler changes.

```bash
python3 -B - "$work" <<'PY'
from pathlib import Path
import sys
from ace_compiler.framework import read, write
root = Path(sys.argv[1])
cfg = read(Path("models/qwen-tiny-cross.json"))
cfg.update(num_key_value_heads=4)
write(root / "tiny.json", cfg)
write(root / "mini.json", [
    dict(id=1, arrival_ns=0, prompt=[1, 2], max_new_tokens=2),
    dict(id=2, arrival_ns=0, prompt=[3, 4], max_new_tokens=1)])
PY
args=(--config "$work/tiny.json" --trace "$work/mini.json" --memory-gib 2
      --grids 1x4 --placements shared --slices 1 --weights synthetic)
python3 -B "$driver" "${args[@]}" --engine sde --out "$work/sde"
python3 -B "$driver" "${args[@]}" --engine gem5 --out "$work/o3" \
  --reuse-bundles "$work/sde/bundles"
```

## Reading results

- `matrix.json` lists intended configurations, physical replicas, workspace and eligible slices. `summary.json` contains one row per completed replay. Each row references its raw run directory. SDE summary rows check token and schedule agreement only. For an independent numerical reference use `ace_compiler run --verify` on a nonzero bundle.
- `layers_by_grid` reconstructs dispatch from actual prompt rows, including tails. `logical_partial_write_bytes` counts the FP32 partial results written by each rank before both reductions. Cache residency determines which of these bytes reach DRAM.
- Each gem5 run measures the whole timed request stream including initial Prefill, output sampling and Decode drain. Compare equal workloads. The P3 two-layer steady-state epoch has different boundaries. Cross-run speedup is reported as serial ROI ticks divided by cross ROI ticks after matching the bundle, trace, token stream, schedule, simulator, hardware and MatrixOP work.
- `dram_read_bytes` and `dram_write_bytes` cover host traffic including activations and instructions. `bus_util_pct_mean` averages the four gem5 `busUtil` percentages. `host_blk` counts packet scheduling checks blocked by a busy PIM rank. `overlap_ticks` is the measured Prefill/PIM overlap. `paired_steps` counts dispatches, including those with little measured overlap. One tick represents 1 ps.
- Compare 4×1, 2×2 and 1×4 with the same placement, cadence, policy and trace before scaling to 2×4. Keep the grid fixed when comparing K=0 and K=4. The 8P case uses a larger core budget. A reduction in DRAM reads alone does not establish higher throughput.
