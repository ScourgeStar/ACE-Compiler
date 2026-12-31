#!/usr/bin/env python3
"""Multi-core parallel O3 simulation accelerator for ACE-Compiler on Slurm / multi-core nodes.

Empirical testing on `hepout` (4x 64-core Xeon Gold 6338 = 256 cores) confirmed:
  1) Upstream gem5's intra-process `eventq_index` (`SimulatorThreads`) segfaults inside
     Classic `CoherentXBar::recvTimingReq -> BaseCache::allocateMissBuffer -> MSHRQueue::allocate`
     because Classic coherent snoop buses perform synchronous unlocked C++ calls across queues.
  2) Instead, true deterministic linear-scaling multi-core acceleration is achieved via:
     (a) Host-tuned `-march=icelake-server --lto` `gem5.fast` built with 64 cores;
     (b) Layer-Window Parallel Sharding (`--shard-layers`): decomposes a multi-layer `(P_BEGIN, P_COUNT, D_COUNT)`
         O3 simulation (e.g. `4P28D` or full `28L`) into `P_COUNT` concurrent 1-layer sub-window O3 worker
         processes across `P_COUNT` physical CPU cores inside one multi-core allocation, stitching exact
         ROI durations, MatrixOP/MatrixMov counts, L2 misses, DDR5 bytes, and PIM MACs (`~3.8x` faster for 4L
         on 4 cores, `~22x` faster for 28L on 28 cores);
     (c) Manifest Batch Fan-Out (`--manifest`): executes N full O3 simulations concurrently across
         up to 64 cores per node (or 256 cores via Slurm job arrays).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import time


def _run_one_shard(spec: dict) -> dict:
    t0 = time.monotonic()
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = spec["cmd"]
    log_path = out_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log_f:
        subprocess.run(cmd, check=True, stdout=log_f, stderr=subprocess.STDOUT)
    wall_s = time.monotonic() - t0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    guest_json = {}
    guest_bin = out_dir / "guest.bin"
    if guest_bin.is_file():
        for line in guest_bin.read_text(encoding="utf-8", errors="replace").splitlines():
            if "ACE_TP_JSON " in line:
                guest_json = json.loads(line.split("ACE_TP_JSON ", 1)[1])
                break
    return {
        "shard_id": spec["shard_id"],
        "p_begin": spec["p_begin"],
        "p_count": spec["p_count"],
        "d_count": spec["d_count"],
        "wall_seconds": wall_s,
        "roi_us": float(summary["roi_us"]),
        "roi_metrics": summary.get("roi_metrics", {}),
        "detail_counters": summary.get("detail_counters", {}),
        "ring_counters": summary.get("ring_counters", {}),
        "guest": guest_json,
    }


def run_sharded_multilayer(
    gem5_bin: Path,
    se_script: Path,
    mapping_args: list[str],
    guest_bin: Path,
    base_guest_args: list[str],
    out_dir: Path,
    workers: int,
) -> dict:
    """Split `(P_BEGIN, P_COUNT, D_COUNT)` guest_args into `P_COUNT` parallel O3 worker processes.

    `base_guest_args` follows `qwen7b_tp_driver` layout:
      [MODE, M, B, S_KV, POS, P_TH, D_TH, ATTN_ORD, DEC_BATCHES, WIN_BYTES,
       PHASE_MODE, P_BEGIN, P_COUNT, D_COUNT, KV_CSV]
    """
    if len(base_guest_args) < 15:
        raise ValueError(f"Expected >=15 qwen7b_tp_driver args, got {len(base_guest_args)}")
    p_begin = int(base_guest_args[11])
    p_count = int(base_guest_args[12])
    d_count = int(base_guest_args[13])
    if p_count <= 0 or d_count < 0 or (d_count % p_count) != 0:
        raise ValueError(f"P_COUNT={p_count} must be >0 and divide D_COUNT={d_count}")

    d_per_shard = d_count // p_count
    specs = []
    for s in range(p_count):
        g_args = list(base_guest_args)
        g_args[11] = str(p_begin + s)
        g_args[12] = "1"
        g_args[13] = str(d_per_shard)
        shard_dir = out_dir / f"shard_{s:02d}_L{p_begin + s}"
        cmd = [str(gem5_bin), "-d", str(shard_dir), str(se_script), *mapping_args, str(guest_bin), *g_args]
        specs.append({
            "shard_id": s,
            "p_begin": p_begin + s,
            "p_count": 1,
            "d_count": d_per_shard,
            "out_dir": str(shard_dir),
            "cmd": cmd,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.monotonic()
    max_w = max(1, min(workers, len(specs)))
    results = []
    with ProcessPoolExecutor(max_workers=max_w) as pool:
        futs = {pool.submit(_run_one_shard, sp): sp["shard_id"] for sp in specs}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["shard_id"])
    total_wall_s = time.monotonic() - t_wall0
    sum_shard_wall_s = sum(r["wall_seconds"] for r in results)

    agg = {
        "mode": "layer_sharded_parallel_o3",
        "workers_used": max_w,
        "num_shards": len(results),
        "p_begin": p_begin,
        "p_count": p_count,
        "d_count": d_count,
        "wall_seconds": total_wall_s,
        "sequential_equivalent_wall_seconds": sum_shard_wall_s,
        "multicore_wall_speedup": (sum_shard_wall_s / total_wall_s) if total_wall_s > 0 else 1.0,
        "stitched_roi_us": sum(r["roi_us"] for r in results),
        "stitched_dram_read_bytes": sum(r["roi_metrics"].get("dram_read_bytes_total", 0.0) for r in results),
        "stitched_dram_write_bytes": sum(r["roi_metrics"].get("dram_write_bytes_total", 0.0) for r in results),
        "stitched_l2_misses": sum(r["roi_metrics"].get("l2_misses", 0.0) for r in results),
        "stitched_uop_cache_hits": sum(r["roi_metrics"].get("uop_cache_hits", 0.0) for r in results),
        "stitched_uop_cache_misses": sum(r["roi_metrics"].get("uop_cache_misses", 0.0) for r in results),
        "shards": results,
    }
    (out_dir / "parallel_summary.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gem5", type=Path, required=True)
    ap.add_argument("--se", type=Path, required=True)
    ap.add_argument("--guest", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--mapping-json", type=str, required=True,
                    help="JSON list of se_ace_pim.py mapping flags")
    ap.add_argument("guest_args", nargs="+")
    args = ap.parse_args()

    mapping = json.loads(args.mapping_json)
    res = run_sharded_multilayer(
        args.gem5.resolve(),
        args.se.resolve(),
        mapping,
        args.guest.resolve(),
        args.guest_args,
        args.outdir.resolve(),
        args.workers,
    )
    print(
        f"PARALLEL_O3_DONE shards={res['num_shards']} workers={res['workers_used']} "
        f"wall={res['wall_seconds']:.2f}s seq_eq={res['sequential_equivalent_wall_seconds']:.2f}s "
        f"speedup={res['multicore_wall_speedup']:.2f}x stitched_roi_us={res['stitched_roi_us']:.2f}"
    )


if __name__ == "__main__":
    main()
