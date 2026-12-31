#!/usr/bin/env python3
"""P94 End-to-End Compiler-Microarchitecture Co-Optimization Build, SDE Verify & gem5 O3 Campaign."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.p94_coopt import DEFAULT_OPT, build_p94_variant

MEM = 32 << 30
WIN = 14 << 30
BASE_SE_MAPPING = [
    "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
    "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
    "--pim-window-bytes", str(WIN), "--mem-size", "32GiB", "--num-cores", "9",
    "--private-l2", "--max-ticks", "4000000000000", "--pim-detail",
    "--pim-quantum-divisor", "8", "--pim-cacheable-io",
    "--pim-window-base", str(MEM - WIN),
]

VARIANTS = {
    "B0_p93": dict(
        d1_datapath=False, d2_frontend=False, d3_loadbal=False, d4_cache=False,
        gem5_extra=[],
    ),
    "D1_datapath": dict(
        d1_datapath=True, d2_frontend=False, d3_loadbal=False, d4_cache=False,
        gem5_extra=["--num-ace-move-units", "2"],
    ),
    "D12_frontend": dict(
        d1_datapath=True, d2_frontend=True, d3_loadbal=False, d4_cache=False,
        gem5_extra=["--num-ace-move-units", "2", "--uop-cache-entries", "512",
                    "--uop-cache-assoc", "8", "--o3-wide-lsu"],
    ),
    "D123_loadbal": dict(
        d1_datapath=True, d2_frontend=True, d3_loadbal=True, d4_cache=False,
        gem5_extra=["--num-ace-move-units", "2", "--uop-cache-entries", "512",
                    "--uop-cache-assoc", "8", "--o3-wide-lsu",
                    "--pim-host-turn-ns", "200", "--pim-rank-stagger"],
    ),
    "D1234_full_coopt": dict(
        d1_datapath=True, d2_frontend=True, d3_loadbal=True, d4_cache=True,
        gem5_extra=["--num-ace-move-units", "2", "--uop-cache-entries", "512",
                    "--uop-cache-assoc", "8", "--o3-wide-lsu",
                    "--pim-host-turn-ns", "200", "--pim-rank-stagger",
                    "--l2-hint-brrip"],
    ),
}


def build_all(work_dir: Path, ace_opt: Path, workers: int) -> dict[str, dict]:
    bundles_dir = work_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for vname, spec in VARIANTS.items():
        t0 = time.monotonic()
        m = build_p94_variant(
            bundles_dir / vname,
            ace_opt=ace_opt,
            d1_datapath=spec["d1_datapath"],
            d2_frontend=spec["d2_frontend"],
            d3_loadbal=spec["d3_loadbal"],
            d4_cache=spec["d4_cache"],
            compile_workers=workers,
        )
        m["compile_wall_s"] = round(time.monotonic() - t0, 3)
        manifests[vname] = m
        print(f"[BUILD] {vname} compiled in {m['compile_wall_s']}s -> {m['gem5_bin']}", flush=True)
    (work_dir / "build_manifests.json").write_text(json.dumps(manifests, indent=2) + "\n", encoding="utf-8")
    return manifests


def _run_one_sde(task: tuple[str, str, int, int, str, str]) -> dict:
    vname, sde_exe, m, pos, sde64, tmp_root = task
    case_dir = Path(tmp_root) / f"{vname}_M{m}"
    case_dir.mkdir(parents=True, exist_ok=True)
    dump_bin = case_dir / "sde_out.bin"
    t0 = time.monotonic()
    # Step 1: Execute 8-thread ACEv1+AVX10.2 layer under Intel SDE in isolated cwd (<1s!)
    cmd_sde = [sde64, "-future-ag", "--", sde_exe, "verify-sde-run", str(m), str(pos), str(dump_bin)]
    p1 = subprocess.run(cmd_sde, cwd=case_dir, text=True, capture_output=True, check=False)
    if p1.returncode != 0:
        raise RuntimeError(f"SDE run failed for {vname} M={m}: rc={p1.returncode}\n"
                           f"STDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}")
    # Step 2: Run independent pure-C11 scalar FP32 Transformer oracle natively on Xeon host
    host_exe = str(Path(sde_exe).with_name("ace-p94-host"))
    cmd_ref = [host_exe if Path(host_exe).is_file() else sde_exe,
               "verify-host-check", str(m), str(pos), str(dump_bin)]
    p2 = subprocess.run(cmd_ref, cwd=case_dir, text=True, capture_output=True, check=False)
    wall = round(time.monotonic() - t0, 3)
    jline = next((ln.split("ACE_P94_VERIFY_JSON ", 1)[1]
                  for ln in p2.stdout.splitlines() if "ACE_P94_VERIFY_JSON " in ln), None)
    if p2.returncode != 0 or not jline:
        raise RuntimeError(f"Host oracle check failed for {vname} M={m}: rc={p2.returncode}\n"
                           f"STDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}")
    rec = json.loads(jline)
    rec["variant"] = vname
    rec["wall_s"] = wall
    return rec


def verify_sde_all(work_dir: Path, sde64: str, max_workers: int = 16) -> list[dict]:
    import tempfile
    manifests = json.loads((work_dir / "build_manifests.json").read_text(encoding="utf-8"))
    results = []
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp_root:
        tasks = []
        for vname, m in manifests.items():
            test_ms = [13, 32, 64, 128] if 128 in m["rows_buckets"] else [13, 32, 64]
            for rows in test_ms:
                tasks.append((vname, m["sde_bin"], rows, 16, sde64, tmp_root))
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            for r in pool.map(_run_one_sde, tasks):
                print(f"[SDE-OK] {r['variant']:18s} M={r['valid_m']:3d} (pad={r['padded_m']:3d}) "
                      f"cos={r['cosine_sim']:.10f} max_err={r['max_abs_err']:.3e} "
                      f"kv_err={r['kv_max_abs_err']:.3e} ({r['wall_s']}s)", flush=True)
                results.append(r)
    (work_dir / "sde_verification.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def build_o3_cases(work_dir: Path) -> list[dict]:
    """Define the full P94 O3 ablation + 8-core makespan experiment matrix."""
    bundles = work_dir / "bundles"
    cases: list[dict] = []

    def add(name: str, variant: str, mode: str, rows: int, pos: int,
            p_beg: int, p_cnt: int, d_cnt: int,
            extra_se: list[str] | None = None) -> None:
        vspec = VARIANTS[variant]
        se_flags = list(vspec["gem5_extra"])
        if extra_se is not None:
            se_flags = [x for x in se_flags if x != "--l2-hint-brrip"] + extra_se
        guest = str(bundles / variant / "ace-p94-gem5")
        guest_args = [
            mode, str(rows), "2", "1536", str(pos), "8", "1", "fused",
            "1", str(WIN), "0", str(p_beg), str(p_cnt), str(d_cnt), "1024,1536",
        ]
        cases.append(dict(
            index=len(cases),
            name=name,
            variant=variant,
            mode=mode,
            rows=rows,
            pos=pos,
            p_begin=p_beg,
            p_count=p_cnt,
            d_count=d_cnt,
            se_extra=se_flags,
            guest=guest,
            guest_args=guest_args,
        ))

    # Group A: 1-Layer Prefill Solo Step-by-Step 4-Pillar Ablation across M in {16, 32, 64} + M=128 reuse
    for rows in (16, 32, 64):
        for vname in ("B0_p93", "D1_datapath", "D12_frontend", "D123_loadbal", "D1234_full_coopt"):
            add(f"solo_1L_M{rows}_{vname}", vname, "preonly", rows, 128, 24, 1, 1)

    # M=128 Weight-Panel Stationary Reuse (streaming-bypass RRPV=3 keeps 32KiB W_panel hot for mt=0->mt=1 without L2 pollution)
    add("solo_1L_M128_D1234_wreuse", "D1234_full_coopt", "preonly", 128, 128, 24, 1, 1)

    # Group B: Full 8-Core Co-Execution Makespan (`Core 0-7` ALWAYS active on L24..L27 + PIM Decode!)
    #   1) Fast 1P7D exact-ratio slice (L24 + 7D) across M in {13, 32, 64} & M=128 (2P14D vs 2x 1P7D)
    for rows, tag in ((13, "M16"), (32, "M32"), (64, "M64")):
        add(f"coexec_1P7D_{tag}_B0_serial", "B0_p93", "serial0", rows, 128, 24, 1, 7)
        add(f"coexec_1P7D_{tag}_B0_cross",  "B0_p93", "cross00", rows, 128, 24, 1, 7)
        add(f"coexec_1P7D_{tag}_D1234_cross", "D1234_full_coopt", "cross00", rows, 128, 24, 1, 7)

    #   2) Full 4P28D Makespan Windows (L24..L27 all 8 cores active + 28L PIM Decode, NO Decode cap!)
    for rows, tag in ((13, "M16"), (32, "M32"), (64, "M64")):
        pos_w = 128 if rows >= 32 else 64
        add(f"makespan_4P28D_{tag}_B0_serial",   "B0_p93",           "serial0", rows, pos_w, 24, 4, 28)
        add(f"makespan_4P28D_{tag}_B0_cross",    "B0_p93",           "cross00", rows, pos_w, 24, 4, 28)
        add(f"makespan_4P28D_{tag}_D1234_cross", "D1234_full_coopt", "cross00", rows, pos_w, 24, 4, 28)

    #   3) M=128 (128-token prompt over 2 layers = 256 layer-tokens + 28D) co-execution makespan
    add("makespan_2P28D_M128_D1234_cross", "D1234_full_coopt", "cross00", 128, 128, 24, 2, 28)

    (work_dir / "o3_cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return cases


def parse_o3_run(run_dir: Path, case: dict, wall_s: float) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    guest_txt = (run_dir / "guest.bin").read_text(errors="replace")
    jline = next(ln.split("ACE_TP_JSON ", 1)[1]
                 for ln in guest_txt.splitlines() if "ACE_TP_JSON " in ln)
    guest_json = json.loads(jline)

    stats_txt = (run_dir / "stats.txt").read_text(encoding="utf-8")
    roi = stats_txt.partition("---------- Begin Simulation Statistics ----------")[2].partition(
        "---------- End Simulation Statistics")[0]

    def sum_cores(pattern_fmt: str, n: int = 8) -> int:
        tot = 0
        for cid in range(n):
            m = re.search(pattern_fmt.format(cid=cid), roi, re.M)
            if m:
                tot += int(m.group(1))
        return tot

    def sum_ch(key: str) -> int:
        tot = 0
        for ch in range(4):
            m = re.search(rf"^board\.memory\.mem_ctrl{ch}\.dram\.{key}\s+(\d+)\s", roi, re.M)
            if m:
                tot += int(m.group(1))
        return tot

    uop_hits = sum_cores(r"^board\.processor\.cores{cid}\.core\.fetch\.uopCacheHits\s+(\d+)\s", 8)
    uop_miss = sum_cores(r"^board\.processor\.cores{cid}\.core\.fetch\.uopCacheMisses\s+(\d+)\s", 8)
    mat_op = sum_cores(r"^board\.processor\.cores{cid}\.core\.commit\.committedInstType_0::MatrixOP\s+(\d+)\s", 8)
    mat_mov = sum_cores(r"^board\.processor\.cores{cid}\.core\.commit\.committedInstType_0::MatrixMov\s+(\d+)\s", 8)
    if (not mat_op or not mat_mov) and case["p_count"] and case["mode"] in ("preonly", "serial0", "cross00"):
        raise ValueError(f"Missing committed MatrixOP or MatrixMov in Prefill ROI {run_dir}")
    l2_miss = sum_cores(r"^board\.cache_hierarchy\.l2caches{cid}\.demandMisses::total\s+(\d+)\s", 8)
    l2_hits = sum_cores(r"^board\.cache_hierarchy\.l2caches{cid}\.demandHits::total\s+(\d+)\s", 8)
    ipc_vals = []
    for cid in range(8):
        m = re.search(rf"^board\.processor\.cores{cid}\.core\.ipc\s+([0-9.]+)\s", roi, re.M)
        if m:
            ipc_vals.append(float(m.group(1)))

    rd_bytes = sum_ch("bytesRead::total")
    wr_bytes = sum_ch("bytesWritten::total")
    pim_macs = sum_ch("pimMacOps")

    roi_ticks = int(summary.get("roi_ticks", int(summary["roi_end_tick"]) - int(summary["roi_begin_tick"])))
    return dict(
        index=case["index"],
        name=case["name"],
        variant=case["variant"],
        mode=case["mode"],
        rows=case["rows"],
        p_count=case["p_count"],
        d_count=case["d_count"],
        wall_s=round(wall_s, 2),
        roi_ms=round(roi_ticks / 1e9, 4),
        roi_us=round(roi_ticks / 1e6, 2),
        prefill_ms=round(guest_json["prefill_us"] / 1e3, 4),
        decode_ms=round(guest_json["decode_us"] / 1e3, 4),
        qkv_ms=round(guest_json["qkv_us"] / 1e3, 4),
        attn_o_ms=round(guest_json["attn_o_us"] / 1e3, 4),
        ffn_ms=round(guest_json["ffn_us"] / 1e3, 4),
        barrier_ms=round(guest_json["barrier_us"] / 1e3, 4),
        stolen_gu=guest_json.get("stolen_gu", 0),
        stolen_dn=guest_json.get("stolen_dn", 0),
        avg_core_ipc=round(sum(ipc_vals) / max(1, len(ipc_vals)), 4),
        uop_cache_hits=uop_hits,
        uop_cache_misses=uop_miss,
        uop_cache_hit_rate=round(uop_hits / max(1, uop_hits + uop_miss), 4),
        matrix_op=mat_op,
        matrix_mov=mat_mov,
        l2_demand_hits=l2_hits,
        l2_demand_misses=l2_miss,
        ddr_read_mib=round(rd_bytes / (1024.0 * 1024.0), 2),
        ddr_write_mib=round(wr_bytes / (1024.0 * 1024.0), 2),
        pim_macs=pim_macs,
    )


def run_one_o3(work_dir: Path, gem5_bin: Path, index: int) -> dict:
    cases = json.loads((work_dir / "o3_cases.json").read_text(encoding="utf-8"))
    case = cases[index]
    run_dir = work_dir / "runs" / f"{index:02d}_{case['name']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(gem5_bin), "-d", str(run_dir),
        str(ROOT / "sim/se_ace_pim.py"),
        *BASE_SE_MAPPING, *case["se_extra"],
        case["guest"], *case["guest_args"],
    ]
    t0 = time.monotonic()
    with (run_dir / "run.log").open("w", encoding="utf-8") as logf:
        subprocess.run(cmd, check=True, stdout=logf, stderr=subprocess.STDOUT)
    wall_s = time.monotonic() - t0
    parsed = parse_o3_run(run_dir, case, wall_s)
    (run_dir / "parsed_p94.json").write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    print(f"[O3-DONE] #{index:02d} {case['name']:36s} roi={parsed['roi_ms']:7.3f} ms "
          f"(P={parsed['prefill_ms']:.2f} D={parsed['decode_ms']:.2f} bar={parsed['barrier_ms']:.2f}) "
          f"DDR_R={parsed['ddr_read_mib']:.1f}MiB DDR_W={parsed['ddr_write_mib']:.1f}MiB "
          f"IPC={parsed['avg_core_ipc']:.3f} wall={parsed['wall_s']}s", flush=True)
    return parsed


def collect_o3(work_dir: Path) -> dict:
    cases = json.loads((work_dir / "o3_cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        run_dir = work_dir / "runs" / f"{case['index']:02d}_{case['name']}"
        p = run_dir / "parsed_p94.json"
        prev_wall = 0.0
        if p.is_file():
            prev_wall = float(json.loads(p.read_text(encoding="utf-8")).get("wall_s", 0.0))
        if (run_dir / "summary.json").is_file() and (run_dir / "stats.txt").is_file():
            parsed = parse_o3_run(run_dir, case, prev_wall)
            p.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
            results.append(parsed)
        elif p.is_file():
            results.append(json.loads(p.read_text(encoding="utf-8")))
    summary = {"total_cases": len(cases), "completed_cases": len(results), "results": results}
    (work_dir / "p94_o3_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="P94 4-Pillar Co-Optimization Campaign")
    ap.add_argument("action", choices=("build", "verify-sde", "prepare-o3", "run-case", "collect"))
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    ap.add_argument("--gem5", type=Path, default=ROOT.parent / "gem5-p94-carbon/build/X86/gem5.fast")
    ap.add_argument("--sde64", default="sde64")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()

    if args.action == "build":
        build_all(args.work_dir, args.ace_opt, args.workers)
    elif args.action == "verify-sde":
        verify_sde_all(args.work_dir, args.sde64, args.workers)
    elif args.action == "prepare-o3":
        cases = build_o3_cases(args.work_dir)
        print(f"Prepared {len(cases)} O3 cases in {args.work_dir / 'o3_cases.json'}")
    elif args.action == "run-case":
        run_one_o3(args.work_dir, args.gem5, args.index)
    elif args.action == "collect":
        s = collect_o3(args.work_dir)
        print(f"Collected {s['completed_cases']}/{s['total_cases']} O3 cases -> {args.work_dir / 'p94_o3_results.json'}")


if __name__ == "__main__":
    main()
