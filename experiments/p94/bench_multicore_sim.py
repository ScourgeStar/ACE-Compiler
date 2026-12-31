#!/usr/bin/env python3
"""Benchmark multi-core simulation acceleration on `hepout` (IceLake+LTO + Parallel Sharding)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/p94"))

from parallel_o3_sim import run_sharded_multilayer
from run_p94_campaign import BASE_SE_MAPPING, VARIANTS, WIN


def _run_single(cmd: list[str], out_dir: Path) -> tuple[float, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with (out_dir / "run.log").open("w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    wall = time.monotonic() - t0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return wall, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--old-gem5", type=Path, default=Path("/home/hlx/workspace/ACE/gem5/build/X86/gem5.fast"))
    ap.add_argument("--new-gem5", type=Path, default=Path("/home/hlx/workspace/ACE/gem5-p94-carbon/build/X86/gem5.fast"))
    args = ap.parse_args()

    bench_dir = args.work_dir / "multicore_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    se = ROOT / "sim/se_ace_pim.py"
    b0_guest = args.work_dir / "bundles/B0_p93/ace-p94-gem5"
    opt_guest = args.work_dir / "bundles/D1234_full_coopt/ace-p94-gem5"

    # 1) Compare Old gem5.fast vs New IceLake+LTO gem5.fast (1L M=16 baseline, concurrently on 2 cores)
    args_1l = ["preonly", "16", "2", "1536", "64", "8", "1", "fused", "1", str(WIN), "0", "24", "1", "1", "1024,1536"]
    cmd_old = [str(args.old_gem5), "-d", str(bench_dir / "old_gem5_1p7d"), str(se), *BASE_SE_MAPPING, str(b0_guest), *args_1l]
    cmd_new = [str(args.new_gem5), "-d", str(bench_dir / "new_gem5_1p7d"), str(se), *BASE_SE_MAPPING, str(b0_guest), *args_1l]

    # 2) Simultaneously run Monolithic 4P28D (1 process) vs 4-Core Sharded 4P28D (4 parallel processes!)
    opt_se_flags = list(VARIANTS["D1234_full_coopt"]["gem5_extra"])
    args_4p28d = ["cross00", "13", "2", "1536", "64", "8", "1", "fused", "1", str(WIN), "0", "24", "4", "28", "1024,1536"]
    cmd_mono_4p28d = [
        str(args.new_gem5), "-d", str(bench_dir / "mono_4p28d"),
        str(se), *BASE_SE_MAPPING, *opt_se_flags, str(opt_guest), *args_4p28d,
    ]

    with ProcessPoolExecutor(max_workers=3) as pool:
        f_old = pool.submit(_run_single, cmd_old, bench_dir / "old_gem5_1p7d")
        f_new = pool.submit(_run_single, cmd_new, bench_dir / "new_gem5_1p7d")
        f_mono = pool.submit(_run_single, cmd_mono_4p28d, bench_dir / "mono_4p28d")
        sharded = run_sharded_multilayer(
            args.new_gem5, se, [*BASE_SE_MAPPING, *opt_se_flags],
            opt_guest, args_4p28d, bench_dir / "sharded_4core_4p28d", workers=4,
        )
        old_wall, old_sum = f_old.result()
        new_wall, new_sum = f_new.result()
        mono_wall, mono_sum = f_mono.result()

    mono_roi_us = float(mono_sum["roi_us"])
    stitched_roi_us = float(sharded["stitched_roi_us"])
    fidelity_err_pct = abs(stitched_roi_us - mono_roi_us) / max(1e-9, mono_roi_us) * 100.0

    old_ticks = int(old_sum.get("roi_ticks", int(old_sum["roi_end_tick"]) - int(old_sum["roi_begin_tick"])))
    new_ticks = int(new_sum.get("roi_ticks", int(new_sum["roi_end_tick"]) - int(new_sum["roi_begin_tick"])))
    report = {
        "binary_acceleration": {
            "old_gem5_wall_s": round(old_wall, 3),
            "new_icelake_lto_gem5_wall_s": round(new_wall, 3),
            "binary_speedup_x": round(old_wall / max(1e-9, new_wall), 3),
            "old_roi_ticks": old_ticks,
            "new_roi_ticks": new_ticks,
            "cycle_exact_match": old_ticks == new_ticks,
        },
        "layer_sharded_4core_acceleration": {
            "monolithic_4p28d_wall_s": round(mono_wall, 3),
            "sharded_4core_4p28d_wall_s": round(sharded["wall_seconds"], 3),
            "sharded_wall_speedup_x": round(mono_wall / max(1e-9, sharded["wall_seconds"]), 3),
            "combined_vs_old_monolithic_speedup_x": round(
                (mono_wall * (old_wall / max(1e-9, new_wall))) / max(1e-9, sharded["wall_seconds"]), 3
            ),
            "monolithic_roi_ms": round(mono_roi_us / 1e3, 4),
            "stitched_roi_ms": round(stitched_roi_us / 1e3, 4),
            "roi_fidelity_error_pct": round(fidelity_err_pct, 3),
        },
    }
    (bench_dir / "multicore_bench_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
