#!/usr/bin/env python3
"""P95 Unified Compiler-Microarchitecture Co-Optimization Verification & Locked-Hardware Evaluation.

Implements Astra's 3-task closure:
  - P0:  256-mask FFN ownership test + Intel SDE non-zero forced-transfer byte-identical verification
         + committed MatrixOP / MatrixMov hardware counter verification.
  - P1-A: Cache-role cost model & loop-derived MLIR access profile 2x2 M=64 replay verification.
  - P1-B: Out-of-sample 1P7D rate calibration + 12-case locked-hardware gem5 O3 Makespan evaluation
         comparing Fixed_QoS0, Fixed_QoS1, and Compiler_Dynamic_Makespan on one identical binary &
         one identical locked gem5 configuration.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.p94_coopt import DEFAULT_OPT, build_p94_variant
from ace_compiler.tensor_counters import core_counts
from ace_compiler.target_binding import (
    verify_p95_bundle_contract,
    verify_p95_gem5_run,
    verify_p95_launch_args,
)

MEM = 32 << 30
WIN = 14 << 30

# 100% LOCKED target hardware configuration across ALL calibration and evaluation runs!
# Note: Neither --pim-rank-stagger nor --pim-host-turn-ns is passed on CLI; guest software
# controls AcePimDoorbell[0xF0] (PIM_QOS_CTRL) inside the timed ROI.
LOCKED_P95_SE_ARGS = [
    "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
    "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
    "--pim-window-bytes", str(WIN), "--mem-size", "32GiB", "--num-cores", "9",
    "--private-l2", "--max-ticks", "4000000000000", "--pim-detail",
    "--pim-quantum-divisor", "8", "--pim-cacheable-io",
    "--pim-window-base", str(MEM - WIN),
    "--num-ace-move-units", "2",
    "--uop-cache-entries", "512",
    "--uop-cache-assoc", "8",
    "--o3-wide-lsu",
    "--l2-hint-brrip",
]


WINDOWS = [
    ("W1_4P28D_M13", 13, 64, 24, 4, 28),
    ("W2_4P28D_M32", 32, 128, 24, 4, 28),
    ("W3_4P28D_M64", 64, 128, 24, 4, 28),
    ("W4_4P14D_M64", 64, 128, 24, 4, 14),
]
POLICIES = [
    ("Fixed_QoS0", "cross_qos0"),
    ("Fixed_QoS1", "cross_qos1"),
    ("Dynamic_Makespan", "cross_dyn"),
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read_cases(work_dir: Path, stage: str) -> list[dict]:
    """Bind the expected workload and policy to the immutable case index."""
    if stage not in ("calib", "eval"):
        raise ValueError("Unknown measurement stage")
    cases = json.loads((work_dir / f"{stage}_cases.json").read_text(encoding="utf-8"))
    if stage == "calib":
        expected = [(f"calib_1P7D_M32_{label}", mode, 32, 128, 24, 1, 7, None, None)
                    for label, mode in (("serial", "serial0"), ("qos0", "cross_qos0"),
                                        ("qos1", "cross_qos1"))]
    else:
        expected = [(f"{w}_{p}", mode, m, pos, first, pc, dc, w, p)
                    for w, m, pos, first, pc, dc in WINDOWS for p, mode in POLICIES]
    if not isinstance(cases, list) or len(cases) != len(expected):
        raise ValueError(f"Expected {len(expected)} distinct indexed {stage} cases")
    if stage == "eval":
        frozen = json.loads((work_dir / "p95_calibration_frozen.json").read_text(encoding="utf-8"))
    versions = {c.get("launch_version", 0) for c in cases}
    if len(versions) != 1 or not versions <= {0, 1, 2}:
        raise ValueError(f"Mixed or unsupported {stage} launch versions")
    for i, (case, values) in enumerate(zip(cases, expected)):
        name, mode, m, pos, first, pc, dc, window, policy = values
        args = [mode, str(m), "2", "1536", str(pos), "8", "1", "fused", "1", str(WIN),
                "0", str(first), str(pc), str(dc), "1024,1536"]
        want = dict(index=i, name=name, mode=mode, rows=m, pos=pos, p_count=pc, d_count=dc,
                    guest_args=args, guest_sha256=cases[0]["guest_sha256"])
        if stage == "eval":
            want.update(window=window, policy=policy, p_begin=first,
                        guest_sha256=frozen["frozen_guest_sha256"],
                        gem5_sha256=frozen["frozen_gem5_sha256"],
                        se_script_sha256=frozen["frozen_se_script_sha256"])
        if any(case.get(key) != val for key, val in want.items()):
            raise ValueError(f"Unexpected workload, policy or binary lock for {stage} case {i}")
    return cases


def _launch_case(work_dir: Path, gem5_bin: Path, stage: str, case: dict) -> tuple[Path, float]:
    """Lock actual inputs before launch. Never reuse a completed run directory."""
    bundle = work_dir / ("bundle_init" if stage == "calib" else "bundle_frozen")
    info = verify_p95_launch_args(bundle, LOCKED_P95_SE_ARGS)
    guest = bundle / "ace-p94-gem5"
    if Path(case["guest"]).resolve() != guest.resolve() or case["guest_sha256"] != info["guest_sha256"]:
        raise ValueError(f"Wrong guest for {case['name']}")
    se = ROOT / "sim/se_ace_pim.py"
    lock = {"guest_sha256": info["guest_sha256"], "gem5_sha256": _sha256(gem5_bin),
            "se_script_sha256": _sha256(se), "plan_sha256": info["plan_sha256"],
            "case": case, "se_args": LOCKED_P95_SE_ARGS}
    if stage == "eval":
        for key in ("gem5_sha256", "se_script_sha256"):
            if case[key] != lock[key]:
                raise ValueError(f"Changed {key} for {case['name']}")
    d = work_dir / f"{stage}_runs" / f"{case['index']:02d}_{case['name']}"
    d.mkdir(parents=True, exist_ok=True)
    if any((d / n).exists() for n in ("summary.json", "parsed.json", "launch.json", "run.log")):
        raise FileExistsError(f"Refusing to overwrite {d}, use a fresh work directory")
    with (d / "launch.json").open("x", encoding="utf-8") as out:
        json.dump(lock, out, indent=2)
    cmd = [str(gem5_bin), "-d", str(d), str(se), *LOCKED_P95_SE_ARGS,
           case["guest"], *case["guest_args"]]
    t0 = time.monotonic()
    with (d / "run.log").open("x", encoding="utf-8") as logf:
        subprocess.run(cmd, check=True, stdout=logf, stderr=subprocess.STDOUT)
    wall_s = round(time.monotonic() - t0, 2)
    _verify_run(bundle, d, case)
    return d, wall_s


def _verify_run(bundle: Path, d: Path, case: dict) -> dict:
    result = verify_p95_gem5_run(bundle, d)
    # Gem5 prints one command here. No command from a log is executed.
    lines = (d / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    commands = [shlex.split(line[len("command line: "):]) for line in lines if line.startswith("command line: ")]
    want = [*LOCKED_P95_SE_ARGS, case["guest"], *case["guest_args"]]
    if len(commands) != 1 or commands[0][4:] != want:
        raise ValueError(f"Unexpected launch command for {d.name}")
    p = d / "launch.json"
    if p.is_file() or case.get("launch_version"):
        lock = json.loads(p.read_text(encoding="utf-8"))
        if (lock["case"] != case or lock["guest_sha256"] != result["guest_sha256"] or
                lock["plan_sha256"] != result["plan_sha256"] or lock["se_args"] != LOCKED_P95_SE_ARGS or
                any(k in case and lock[k] != case[k] for k in ("gem5_sha256", "se_script_sha256"))):
            raise ValueError(f"Launch identity changed for {d.name}")
    prev = d / "parsed.json"
    if prev.exists():
        parsed = json.loads(prev.read_text(encoding="utf-8"))
        for key in ("guest_sha256", "gem5_sha256", "se_script_sha256", "name", "index", "policy"):
            if key in parsed and key in case and parsed[key] != case[key]:
                raise ValueError(f"Stale {key} in {prev}")
    sm = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    g = json.loads(next(line[12:] for line in (d / "guest.bin").read_text().splitlines()
                        if line.startswith("ACE_TP_JSON ")))
    _verify_guest_work(g, case)
    expected = {"serial0": -1, "cross_qos0": 0, "cross_qos1": 1, "cross_dyn": 2}[case["mode"]]
    if g["qos_policy"] != expected:
        raise ValueError(f"Observed policy differs from requested policy for {d.name}")
    if expected in (0, 1) and g[f"qos{expected}_layers"] != case["p_count"]:
        raise ValueError(f"Incorrect fixed policy layer count for {d.name}")
    tickets = case["d_count"] * 23
    if not (sm["ring_counters"]["pimRingCommands"] == sm["detail_counters"]["pimDetailedCommands"]
            == g["commands"] == tickets):
        raise ValueError(f"Physical Decode ticket count mismatch for {d.name}")
    if expected >= 0 and g["qos0_layers"] + g["qos1_layers"] != case["p_count"]:
        raise ValueError(f"Incomplete QoS dispatch for {d.name}")
    actual = _parse_o3_dir(d, case["p_count"])
    if actual["pim_macs"] != case["d_count"] * 2 * 3584 * (2 * 3584 + 2 * 512 + 3 * 18944 + 2562):
        raise ValueError(f"Addressed Decode work differs from the window for {d.name}")
    if case.get("launch_version", 0) >= 2:
        # Measure split dispatches directly. A split can complete with zero steals.
        rows = 16 if case["rows"] <= 16 else 32 if case["rows"] <= 32 else 64
        receipt = json.loads((bundle / "unified_compiler_receipt.json").read_text())
        bucket = next(b for b in receipt["makespan_buckets"] if b["padded_m"] == rows)
        split, layers = g.get("split_ffn_layers"), case["p_count"]
        if (type(split) is not int or not 0 <= split <= layers or
                not 0 <= g["stolen_gu"] <= 40 * split or g["stolen_dn"] != 0):
            raise ValueError(f"Impossible FFN ownership counters for {d.name}")
        moves = (layers * bucket["committed_matrix_mov_whole_1l"]
                 + split * bucket["extra_matrix_mov_per_split_layer"])
        ops = rows * layers * 3584 * (2 * 3584 + 2 * 512 + 3 * 18944) // 512
        if (actual["matrix_op"], actual["matrix_mov"]) != (ops, moves):
            raise ValueError(f"Committed ACE instructions disagree with dispatched work for {d.name}")
    return result


def _verify_guest_work(guest, case, *, baseline=False):
    """Check the executed shape and CPU partition independently of the requested argv."""
    m = case["rows"]
    expected = dict(mode="serial" if case["mode"] == "serial0" else "cross",
                    m=m, padded_m=16 if m <= 16 else 32 if m <= 32 else 64,
                    b=2, s_kv=1536, pos_offset=case["pos"], p_threads=8, d_thread=1,
                    attn_order="fused", tp=4 if baseline else 8, ffn_tp=8,
                    tp8_single_read=int(not baseline), dynamic_ffn_steal=int(not baseline),
                    p_begin=24, p_count=case["p_count"], d_count=case["d_count"], gate_enabled=0)
    changed = [k for k, v in expected.items() if guest.get(k) != v]
    if changed:
        raise ValueError(f"Guest executed a different workload for {case['name']}: {changed}")


def _parse_o3_dir(run_dir: Path, p_count: int) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    guest_path = run_dir / "guest.bin"
    guest_txt = guest_path.read_text(encoding="utf-8", errors="replace") if guest_path.is_file() else ""
    if "ACE_TP_JSON " not in guest_txt and (run_dir / "run.log").is_file():
        guest_txt = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace")
    stats_txt = (run_dir / "stats.txt").read_text(encoding="utf-8", errors="replace")

    reports = [ln.split("ACE_TP_JSON ", 1)[1] for ln in guest_txt.splitlines() if "ACE_TP_JSON " in ln]
    if len(reports) != 1:
        raise ValueError(f"Expected one ACE_TP_JSON in {run_dir / 'guest.bin'}")
    guest = json.loads(reports[0])

    roi = stats_txt.partition("---------- Begin Simulation Statistics ----------")[2].partition(
        "---------- End Simulation Statistics"
    )[0]
    if not roi or "---------- End Simulation Statistics" not in stats_txt:
        raise ValueError(f"Missing complete ROI in {run_dir}")
    counts = {}
    for line in roi.splitlines():
        if not line.startswith(("board.memory.mem_ctrl", "board.cache_hierarchy.l2caches",
                                "board.cache_hierarchy.pim_doorbell.", "sim", "finalTick")):
            continue
        fields = line.split(None, 2)
        if len(fields) >= 2 and fields[1].isdigit():
            counts.setdefault(fields[0], []).append(int(fields[1]))

    def counter(label):
        values = counts.get(label, ())
        if len(values) != 1:
            raise ValueError(f"Missing or duplicate {label} in {run_dir}")
        return values[0]

    ticks = summary["roi_end_tick"] - summary["roi_begin_tick"]
    if (ticks <= 0 or counter("simFreq") != 10**12 or counter("simTicks") != ticks
            or counter("finalTick") != summary["roi_end_tick"] or summary.get("roi_ticks", ticks) != ticks):
        raise ValueError(f"Inconsistent ROI boundaries in {run_dir}")

    def sum_l2(key):
        return sum(counter(f"board.cache_hierarchy.l2caches{cid}.{key}::total") for cid in range(8))

    def channels(key):
        return [counter(f"board.memory.mem_ctrl{ch}.dram.{key}") for ch in range(4)]

    def sum_ch(key):
        return sum(channels(key))

    # Addressed PIM completion, KV visibility and bus use belong to the same ROI.
    detail, ring = summary["detail_counters"], summary["ring_counters"]
    # The preonly driver reserves the Decode buffers but submits no work.
    decode_layers = 0 if guest["mode"] == "prefill" else guest["d_count"]
    if (any(counter("board.cache_hierarchy.pim_doorbell." + k) != v
            for k, v in {**detail, **ring}.items()) or
            detail["pimRankJobs"] != sum_ch("pimOpsSubmitted") or
            channels("pimOpsSubmitted") != channels("pimChunksCompleted") or
            sum_ch("pimRefreshDeadlineMisses") != 0 or
            detail["pimKvPublications"] != 2 * decode_layers or
            detail["pimKvVisibleBytes"] != 4096 * decode_layers or
            detail["pimKvVisibilityTicks"] < 20000 * detail["pimKvPublications"] or
            guest["prefill_ovlp_ticks"] != ring["pimPrefillOverlapTicks"] or
            not 0 <= ring["pimPrefillOverlapTicks"] <= ring["pimTrueOverlapTicks"] <=
            ring["pimActiveWindowTicks"] <= ticks):
        raise ValueError(f"Inconsistent PIM work, overlap or KV visibility in {run_dir}")

    ops = core_counts(roi, "MatrixOP", 9)
    mov = core_counts(roi, "MatrixMov", 9)
    if ops[-1] or mov[-1]:
        raise ValueError(f"Decode worker executed ACE instructions in {run_dir}")
    mat_op, mat_mov = sum(ops), sum(mov)
    if p_count > 0 and (not mat_op or not mat_mov):
        raise ValueError(f"Missing committed MatrixOP/MatrixMov in {run_dir}")

    l2_miss = sum_l2("demandMisses")
    l2_hits = sum_l2("demandHits")
    rd_bytes = sum_ch("bytesRead::total")
    wr_bytes = sum_ch("bytesWritten::total")
    pim_macs = sum_ch("pimMacOps")
    host_turns = sum_ch("pimHostTurns")
    stagger_defers = sum_ch("pimRankStaggerDefers")

    roi_ticks = ticks
    return {
        "roi_ticks": roi_ticks,
        "roi_ms": round(roi_ticks / 1e9, 4),
        "roi_us": round(roi_ticks / 1e6, 2),
        "prefill_ms": round(guest["prefill_us"] / 1e3, 4),
        "decode_ms": round(guest["decode_us"] / 1e3, 4),
        "qkv_attn_o_ms": round((guest["qkv_us"] + guest["attn_o_us"]) / 1e3, 4),
        "ffn_ms": round(guest["ffn_us"] / 1e3, 4),
        "barrier_ms": round(guest["barrier_us"] / 1e3, 4),
        "qos_policy": guest.get("qos_policy", -1),
        "apriori_k1": guest.get("apriori_k1", 0),
        "qos0_layers": guest.get("qos0_layers", 0),
        "qos1_layers": guest.get("qos1_layers", 0),
        "target_cache_policy": guest.get("target_cache_policy", ""),
        "selected_m64_ffn": guest.get("selected_m64_ffn", ""),
        "stolen_gu": guest.get("stolen_gu", 0),
        "stolen_dn": guest.get("stolen_dn", 0),
        "split_ffn_layers": guest.get("split_ffn_layers"),
        "commands": guest.get("commands", 0),
        "matrix_op": mat_op,
        "matrix_mov": mat_mov,
        "l2_demand_hits": l2_hits,
        "l2_demand_misses": l2_miss,
        "ddr_read_bytes": rd_bytes,
        "ddr_write_bytes": wr_bytes,
        "ddr_read_mib": round(rd_bytes / (1024.0 * 1024.0), 2),
        "ddr_write_mib": round(wr_bytes / (1024.0 * 1024.0), 2),
        "pim_macs": pim_macs,
        "pim_rank_jobs": detail["pimRankJobs"],
        "pim_max_quantum_ticks": max(channels("pimMaxQuantumTicks")),
        "pim_kv_visibility_ticks": detail["pimKvVisibilityTicks"],
        "pim_coherence_ticks": ring["pimCoherenceTicks"],
        "pim_prefill_overlap_ticks": ring["pimPrefillOverlapTicks"],
        "pim_host_wait_ticks": ring["pimHostWaitTicks"],
        "pim_dq_bus_ticks_sum_channels": sum_ch("pimDqBusTicks"),
        "pim_ca_bus_commands": sum_ch("pimCaBusCmds"),
        "pim_host_turns": host_turns,
        "pim_rank_stagger_defers": stagger_defers,
    }


def verify_p0_and_p1a(work_dir: Path, ace_opt: Path, sde64: str, workers: int) -> dict:
    """Run unit tests + P1-A 2x2 replay + P0 SDE forced-transfer byte-exact verification."""
    if any((work_dir / x).exists() for x in ("calib_cases.json", "calib_runs", "eval_cases.json",
                                              "eval_runs", "bundle_init", "bundle_frozen")):
        raise FileExistsError("Refusing to rebuild a measured bundle, use a fresh work directory")
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run framework unit tests (including 256-mask C ownership & ace-opt 2x2 M=64 replay)
    env = dict(os.environ, ACE_OPT=str(ace_opt.resolve()), PYTHONPATH=str(ROOT / "python"))
    ut_cmd = [
        sys.executable, "-m", "unittest", "-v",
        "tests/framework/test_p94_coopt.py",
        "tests/framework/test_p93_corun_joint.py",
        "tests/framework/test_unified_plan.py",
        "tests/framework/test_tensor_kernels.py",
        "tests/framework/test_p6_hybrid_8p.py",
    ]
    subprocess.run(ut_cmd, cwd=ROOT, env=env, check=True)

    # 2. Build unified P95 bundle (initial default rates) and run 9-case SDE forced-transfer suite
    bundle_dir = work_dir / "bundle_init"
    manifest = build_p94_variant(
        bundle_dir,
        ace_opt=ace_opt,
        d1_datapath=True,
        d2_frontend=True,
        d3_loadbal=True,
        d4_cache=False,
        l2_streaming_policy="streaming_bypass_brrip",
        ddr_pim_arbitration="doorbell_dynamic_qos",
        include_m128=False,
        compile_workers=workers,
    )
    sde_exe = manifest["sde_bin"]
    host_exe = manifest["host_bin"]

    scenarios = [
        ("idle", "0x0"),
        ("active", "0xFF"),
        # Deterministically force rank 0 (slow_tag=0x01, slow_mode=0xFF) to yield all 5 tail chunks to sibling stealers
        ("active_forced_transfer", "0x01FF0000000000FF"),
    ]
    sde_records = []
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp_root:
        for rows in (13, 32, 64):
            payload_hashes = []
            for sname, telem_hex in scenarios:
                cdir = Path(tmp_root) / f"M{rows}_{sname}"
                cdir.mkdir(parents=True, exist_ok=True)
                dump_bin = cdir / "sde_out.bin"
                senv = dict(os.environ, ACE_TEST_RANK_TELEMETRY=telem_hex)
                t0 = time.monotonic()
                p1 = subprocess.run(
                    [sde64, "-future-ag", "--", sde_exe, "verify-sde-run", str(rows), "16", str(dump_bin)],
                    cwd=cdir, env=senv, text=True, capture_output=True, check=True,
                )
                p2 = subprocess.run(
                    [host_exe, "verify-host-check", str(rows), "16", str(dump_bin)],
                    cwd=cdir, text=True, capture_output=True, check=True,
                )
                wall = round(time.monotonic() - t0, 3)
                raw = dump_bin.read_bytes()
                # First 8 bytes of sde_out.bin are (stolen_gu, stolen_dn) uint32 header; remainder is outputs + KV.
                payload_sha = hashlib.sha256(raw[8:]).hexdigest()
                payload_hashes.append(payload_sha)
                jline = next(ln.split("ACE_P94_VERIFY_JSON ", 1)[1]
                             for ln in p2.stdout.splitlines() if "ACE_P94_VERIFY_JSON " in ln)
                oracle = json.loads(jline)
                if not oracle["passed"] or oracle["max_abs_err"] != 0.0 or oracle["kv_max_ulp"] != 0:
                    raise RuntimeError(f"SDE numerical mismatch on M={rows} {sname}: {oracle}")
                if sname == "idle" and oracle["stolen_gu"] != 0:
                    raise RuntimeError(f"Expected 0 steals in idle mode, got {oracle['stolen_gu']}")
                if sname == "active_forced_transfer" and oracle["stolen_gu"] < 5:
                    raise RuntimeError(f"Expected >=5 forced steals on M={rows}, got {oracle['stolen_gu']}")
                rec = {
                    "rows": rows,
                    "scenario": sname,
                    "telemetry_injected": telem_hex,
                    "payload_bytes": len(raw) - 8,
                    "outputs_and_kv_sha256": payload_sha,
                    "stolen_gu": oracle["stolen_gu"],
                    "max_abs_err": oracle["max_abs_err"],
                    "kv_max_ulp": oracle["kv_max_ulp"],
                    "cosine_sim": oracle["cosine_sim"],
                    "passed": oracle["passed"],
                    "wall_s": wall,
                    "sde_bin_sha256": manifest["sde_sha256"],
                }
                sde_records.append(rec)
                print(f"[P0-SDE-OK] M={rows:2d} {sname:24s} stolen={rec['stolen_gu']} "
                      f"max_err={rec['max_abs_err']:.1e} sha256={payload_sha[:16]}... ({wall}s)", flush=True)
            if len(set(payload_hashes)) != 1:
                raise RuntimeError(f"Output+KV SHA-256 diverged across FFN modes for M={rows}: {payload_hashes}")

    out_report = {
        "unit_tests_passed": True,
        "sde_forced_transfer_all_passed": True,
        "byte_identical_across_idle_active_transfer": True,
        "target_binding_brrip": verify_p95_launch_args(bundle_dir, LOCKED_P95_SE_ARGS),
        "sde_records": sde_records,
        "unified_compiler_receipt": json.loads((bundle_dir / "unified_compiler_receipt.json").read_text()),
    }
    # Also verify dual-target LRU automatic build contract (without k_block override -> selects half_k)
    lru_dir = work_dir / "bundle_lru_check"
    build_p94_variant(
        lru_dir,
        ace_opt=ace_opt,
        d1_datapath=True,
        d2_frontend=True,
        d3_loadbal=True,
        d4_cache=False,
        l2_streaming_policy="lru",
        ddr_pim_arbitration="doorbell_dynamic_qos",
        include_m128=False,
        compile_workers=workers,
    )
    lru_se_args = [a for a in LOCKED_P95_SE_ARGS if a != "--l2-hint-brrip"]
    out_report["target_binding_lru"] = verify_p95_launch_args(lru_dir, lru_se_args)
    out_report["lru_unified_compiler_receipt"] = json.loads(
        (lru_dir / "unified_compiler_receipt.json").read_text()
    )
    (work_dir / "p95_p0_p1a_verification.json").write_text(
        json.dumps(out_report, indent=2) + "\n", encoding="utf-8"
    )
    return out_report


def prepare_1p7d_calibration(work_dir: Path) -> list[dict]:
    """Prepare 3 out-of-sample 1P7D M=32 probes on locked hardware to calibrate (rp, rd) for QoS0 & QoS1."""
    if (work_dir / "calib_cases.json").exists() or (work_dir / "calib_runs").exists():
        raise FileExistsError("Calibration exists, use a fresh work directory")
    verify_p95_launch_args(work_dir / "bundle_init", LOCKED_P95_SE_ARGS)
    guest = str(work_dir / "bundle_init" / "ace-p94-gem5")
    probes = []
    for idx, (name, mode) in enumerate((
        ("calib_1P7D_M32_serial", "serial0"),
        ("calib_1P7D_M32_qos0", "cross_qos0"),
        ("calib_1P7D_M32_qos1", "cross_qos1"),
    )):
        probes.append({
            "index": idx,
            "launch_version": 2,
            "name": name,
            "mode": mode,
            "rows": 32,
            "pos": 128,
            "p_count": 1,
            "d_count": 7,
            "guest": guest,
            "guest_sha256": _sha256(Path(guest)),
            "guest_args": [
                mode, "32", "2", "1536", "128", "8", "1", "fused",
                "1", str(WIN), "0", "24", "1", "7", "1024,1536",
            ],
        })
    (work_dir / "calib_cases.json").write_text(json.dumps(probes, indent=2) + "\n", encoding="utf-8")
    return probes


def run_calib_case(work_dir: Path, gem5_bin: Path, index: int) -> dict:
    probes = _read_cases(work_dir, "calib")
    case = probes[index]
    rdir, wall_s = _launch_case(work_dir, gem5_bin, "calib", case)
    parsed = _parse_o3_dir(rdir, case["p_count"])
    parsed["wall_s"] = wall_s
    parsed["name"] = case["name"]
    (rdir / "parsed.json").write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    print(f"[CALIB-DONE] {case['name']} roi={parsed['roi_ms']} ms "
          f"(P={parsed['prefill_ms']} D={parsed['decode_ms']})", flush=True)
    return parsed


def _rates(ser, q0, q1):
    """The probe phase alone determines rates. Keep historical rounding unchanged."""
    p0_ms = ser["prefill_ms"]
    d0_ms = ser["decode_ms"]

    def extract_rates(co: dict) -> tuple[float, float]:
        p_co, d_co = co["prefill_ms"], co["decode_ms"]
        t_ov = min(p_co, d_co)
        if d_co <= p_co:
            # Decode finished first; tail (p_co - d_co) ran solo Prefill
            rd = d0_ms / t_ov
            p_done_in_ov = max(0.05 * p0_ms, p0_ms - (p_co - t_ov))
            rp = p_done_in_ov / t_ov
        else:
            # Prefill finished first; tail (d_co - p_co) ran solo Decode
            rp = p0_ms / t_ov
            d_done_in_ov = max(0.05 * d0_ms, d0_ms - (d_co - t_ov))
            rd = d_done_in_ov / t_ov
        return round(min(0.98, max(0.10, rp)), 6), round(min(0.98, max(0.10, rd)), 6)

    rp0, rd0 = extract_rates(q0)
    rp1, rd1 = extract_rates(q1)
    # 1L Decode clean base from 7L clean Decode (kv_sum = 2560)
    kv_us_per_tok = 0.0172
    d1l_clean_us = (d0_ms * 1000.0) / 7.0
    d1l_base_us = round(d1l_clean_us - kv_us_per_tok * 2560.0, 3)

    return {
        "rp_qos0": rp0,
        "rd_qos0": rd0,
        "rp_qos1": rp1,
        "rd_qos1": rd1,
        "qos1_host_turn_ns": 200,
        "decode_1l_base_us": d1l_base_us,
        "decode_1l_kv_us_per_tok": kv_us_per_tok,
    }


def finalize_calibration_and_prepare_eval(
    work_dir: Path, ace_opt: Path, gem5_bin: Path, workers: int
) -> dict:
    """Derive frozen out-of-sample (rp, rd) from 1P7D probes, build frozen P95 binary, and emit 12 eval cases."""
    probes = _read_cases(work_dir, "calib")
    by_name = {}
    for case in probes:
        rdir = work_dir / "calib_runs" / f"{case['index']:02d}_{case['name']}"
        _verify_run(work_dir / "bundle_init", rdir, case)
        by_name[case["name"]] = _parse_o3_dir(rdir, case["p_count"])

    ser = by_name["calib_1P7D_M32_serial"]
    q0 = by_name["calib_1P7D_M32_qos0"]
    q1 = by_name["calib_1P7D_M32_qos1"]

    frozen_rates = _rates(ser, q0, q1)
    for case in probes:
        launch = work_dir / "calib_runs" / f"{case['index']:02d}_{case['name']}" / "launch.json"
        if case.get("launch_version"):
            lock = json.loads(launch.read_text())
            if (lock["gem5_sha256"] != _sha256(gem5_bin) or
                    lock["se_script_sha256"] != _sha256(ROOT / "sim/se_ace_pim.py")):
                raise ValueError("Calibration and evaluation simulator inputs differ")

    if (work_dir / "eval_cases.json").exists() or (work_dir / "eval_runs").exists():
        raise FileExistsError("Frozen evaluation exists, use a fresh work directory")
    frozen_dir = work_dir / "bundle_frozen"
    manifest = build_p94_variant(
        frozen_dir,
        ace_opt=ace_opt,
        d1_datapath=True,
        d2_frontend=True,
        d3_loadbal=True,
        d4_cache=False,
        l2_streaming_policy="streaming_bypass_brrip",
        ddr_pim_arbitration="doorbell_dynamic_qos",
        qos_rates=frozen_rates,
        include_m128=False,
        compile_workers=workers,
    )

    verify_p95_launch_args(frozen_dir, LOCKED_P95_SE_ARGS)
    guest_path = Path(manifest["gem5_bin"])
    guest_sha = _sha256(guest_path)
    gem5_sha = _sha256(gem5_bin)
    se_sha = _sha256(ROOT / "sim/se_ace_pim.py")

    eval_cases = []
    for wname, rows, pos, p_beg, p_cnt, d_cnt in WINDOWS:
        for pname, mode in POLICIES:
            eval_cases.append({
                "index": len(eval_cases),
                "launch_version": 2,
                "window": wname,
                "policy": pname,
                "name": f"{wname}_{pname}",
                "mode": mode,
                "rows": rows,
                "pos": pos,
                "p_begin": p_beg,
                "p_count": p_cnt,
                "d_count": d_cnt,
                "guest": str(guest_path),
                "guest_sha256": guest_sha,
                "gem5_sha256": gem5_sha,
                "se_script_sha256": se_sha,
                "guest_args": [
                    mode, str(rows), "2", "1536", str(pos), "8", "1", "fused",
                    "1", str(WIN), "0", str(p_beg), str(p_cnt), str(d_cnt), "1024,1536",
                ],
            })

    calib_summary = {
        "calibration_source": "1P7D_M32_pos128_out_of_sample_only",
        "calibration_guest_sha256": probes[0]["guest_sha256"],
        "serial_probe": ser,
        "qos0_probe": q0,
        "qos1_probe": q1,
        "frozen_rates": frozen_rates,
        "frozen_guest_sha256": guest_sha,
        "frozen_gem5_sha256": gem5_sha,
        "frozen_se_script_sha256": se_sha,
        "compiler_plan_sha256": manifest["compiler_plan_sha256"],
        "eval_case_count": len(eval_cases),
    }
    (work_dir / "p95_calibration_frozen.json").write_text(
        json.dumps(calib_summary, indent=2) + "\n", encoding="utf-8"
    )
    (work_dir / "eval_cases.json").write_text(
        json.dumps(eval_cases, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(calib_summary, indent=2), flush=True)
    return calib_summary


def run_eval_case(work_dir: Path, gem5_bin: Path, index: int) -> dict:
    cases = _read_cases(work_dir, "eval")
    case = cases[index]
    rdir, wall_s = _launch_case(work_dir, gem5_bin, "eval", case)
    parsed = _parse_o3_dir(rdir, case["p_count"])
    parsed["wall_s"] = wall_s
    for k in ("index", "window", "policy", "name", "mode", "rows", "pos",
              "p_count", "d_count", "guest_sha256", "gem5_sha256", "se_script_sha256"):
        parsed[k] = case[k]
    (rdir / "parsed.json").write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    print(f"[EVAL-DONE] #{index:02d} {case['name']:32s} roi={parsed['roi_ms']:7.4f} ms "
          f"(P={parsed['prefill_ms']:.3f} D={parsed['decode_ms']:.3f}) "
          f"k1={parsed['apriori_k1']} (q1={parsed['qos1_layers']},q0={parsed['qos0_layers']}) "
          f"wall={parsed['wall_s']}s", flush=True)
    return parsed


def collect_eval(work_dir: Path, *, write_report: bool = True) -> dict:
    check_frozen_runs(work_dir)
    cases = _read_cases(work_dir, "eval")
    results = []
    for case in cases:
        rdir = work_dir / "eval_runs" / f"{case['index']:02d}_{case['name']}"
        prev_wall = 0.0
        if (rdir / "parsed.json").is_file():
            prev_wall = float(json.loads((rdir / "parsed.json").read_text()).get("wall_s", 0.0))
        parsed = _parse_o3_dir(rdir, case["p_count"])
        parsed["wall_s"] = prev_wall
        for k in ("index", "window", "policy", "name", "mode", "rows", "pos",
                  "p_count", "d_count", "guest_sha256", "gem5_sha256", "se_script_sha256"):
            parsed[k] = case[k]
        results.append(parsed)

    out = summarize_locked(results)
    if write_report:
        (work_dir / "p95_locked_hw_makespan_results.json").write_text(
            json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=2), flush=True)
    return out


def summarize_locked(results):
    """Only compare policies on one machine. Software baselines need their own matched runs."""
    by_key = {(r["window"], r["policy"]): r for r in results}
    expected = {(w[0], policy) for w in WINDOWS for policy, _ in POLICIES}
    if len(results) != len(expected) or set(by_key) != expected:
        raise ValueError("Expected exactly four windows by three distinct policies")
    if any(type(r["roi_ticks"]) is not int or r["roi_ticks"] <= 0 for r in results):
        raise ValueError("Expected positive integer ROI ticks")

    def gain(base, new):
        return round(100 * (base - new) / base, 6)

    summaries = {}
    best_per_window = 0
    for w, *_ in WINDOWS:
        q0, q1, dyn = (by_key[w, p]["roi_ticks"] for p, _ in POLICIES)
        rd = by_key[w, "Dynamic_Makespan"]
        best_per_window += min(q0, q1)
        summaries[w] = {
            "Fixed_QoS0_ms": q0 / 1e9,
            "Fixed_QoS1_ms": q1 / 1e9,
            "Dynamic_Makespan_ms": dyn / 1e9,
            "posthoc_best_fixed_ms": min(q0, q1) / 1e9,
            "dynamic_apriori_k1": rd["apriori_k1"],
            "dynamic_qos1_layers": rd["qos1_layers"],
            "dynamic_qos0_layers": rd["qos0_layers"],
            "dynamic_prefill_ms": rd["prefill_ms"],
            "dynamic_decode_ms": rd["decode_ms"],
            "gain_vs_Fixed_QoS0_pct": gain(q0, dyn),
            "gain_vs_Fixed_QoS1_pct": gain(q1, dyn),
            "gain_vs_posthoc_best_fixed_pct": gain(min(q0, q1), dyn),
        }
    ticks = {p: sum(by_key[w[0], p]["roi_ticks"] for w in WINDOWS) for p, _ in POLICIES}
    best = min(("Fixed_QoS0", "Fixed_QoS1"), key=ticks.get)
    dyn = ticks["Dynamic_Makespan"]
    totals = {
        "roi_ticks": ticks,
        **{f"total_{k}_ms": v / 1e9 for k, v in ticks.items()},
        "best_single_fixed_policy": best,
        "best_single_fixed_total_ms": ticks[best] / 1e9,
        "posthoc_per_window_fixed_ms": best_per_window / 1e9,
        "dynamic_gain_vs_best_single_fixed_ms": (ticks[best] - dyn) / 1e9,
        "dynamic_gain_vs_best_single_fixed_pct": gain(ticks[best], dyn),
        "dynamic_gain_vs_Fixed_QoS1_pct": gain(ticks["Fixed_QoS1"], dyn),
    }
    return dict(total_cases=len(expected), completed_cases=len(results),
                window_summaries=summaries, suite_totals=totals, results=results)


def check_frozen_runs(work_dir: Path) -> dict:
    """Read-only compatibility verification of all frozen calibration and evaluation runs."""
    records = []
    for stage, bundle in (("calib", "bundle_init"), ("eval", "bundle_frozen")):
        cases = _read_cases(work_dir, stage)
        root = work_dir / f"{stage}_runs"
        names = {f"{c['index']:02d}_{c['name']}" for c in cases}
        realized = {p.parent.name for p in root.glob("*/summary.json")}
        if realized != names:
            raise ValueError(f"{stage} runs missing={sorted(names-realized)}, extra={sorted(realized-names)}")
        for case in cases:
            name = f"{case['index']:02d}_{case['name']}"
            records.append(_verify_run(work_dir / bundle, root / name, case))
    freeze = json.loads((work_dir / "p95_calibration_frozen.json").read_text(encoding="utf-8"))
    if ("calibration_guest_sha256" in freeze and
            freeze["calibration_guest_sha256"] != records[0]["guest_sha256"]):
        raise ValueError("Calibration guest changed")
    if freeze["eval_case_count"] != 12 or any(
            r["plan_sha256"] != freeze["compiler_plan_sha256"] for r in records):
        raise ValueError("Frozen plan or case count changed")
    probes = []
    for case, key in zip(_read_cases(work_dir, "calib"), ("serial_probe", "qos0_probe", "qos1_probe")):
        run = work_dir / "calib_runs" / f"{case['index']:02d}_{case['name']}"
        if case.get("launch_version"):
            launch = json.loads((run / "launch.json").read_text())
            if any(launch[k] != freeze["frozen_" + k] for k in ("gem5_sha256", "se_script_sha256")):
                raise ValueError("Calibration simulator inputs changed")
        probe = _parse_o3_dir(run, case["p_count"])
        if any(probe[k] != freeze[key][k] for k in ("roi_ticks", "prefill_ms", "decode_ms")):
            raise ValueError("Probe no longer matches the calibration record")
        probes.append(probe)
    receipt = json.loads((work_dir / "bundle_frozen/unified_compiler_receipt.json").read_text())
    if _rates(*probes) != freeze["frozen_rates"] or receipt["makespan_catalog_rates"] != freeze["frozen_rates"]:
        raise ValueError("Cannot reproduce the compiled rates from independent probes")
    report = {
        "checked_runs": len(records),
        "all_matched": all(r["match"] for r in records),
        "default_unconstrained_qos_policy": "Fixed_QoS0",
        "records": records,
    }
    print(json.dumps({"checked_runs": report["checked_runs"], "all_matched": report["all_matched"]}, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action",
        choices=(
            "verify-p0-p1a",
            "prepare-calib",
            "run-calib-case",
            "finalize-calib",
            "run-eval-case",
            "collect-eval",
            "check-frozen",
        ),
    )
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    ap.add_argument("--gem5", type=Path, default=ROOT.parent / "gem5-p94-carbon/build/X86/gem5.fast")
    ap.add_argument("--sde64", default="sde64")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    args.work_dir = args.work_dir.resolve()
    if args.action in ("run-calib-case", "run-eval-case"):
        limit = 3 if args.action == "run-calib-case" else 12
        if not 0 <= args.index < limit:
            ap.error(f"expected a case index in [0, {limit})")

    if args.action == "verify-p0-p1a":
        verify_p0_and_p1a(args.work_dir, args.ace_opt, args.sde64, args.workers)
    elif args.action == "prepare-calib":
        probes = prepare_1p7d_calibration(args.work_dir)
        print(f"Prepared {len(probes)} 1P7D calibration probes")
    elif args.action == "run-calib-case":
        run_calib_case(args.work_dir, args.gem5, args.index)
    elif args.action == "finalize-calib":
        finalize_calibration_and_prepare_eval(args.work_dir, args.ace_opt, args.gem5, args.workers)
    elif args.action == "run-eval-case":
        run_eval_case(args.work_dir, args.gem5, args.index)
    elif args.action == "collect-eval":
        collect_eval(args.work_dir)
    elif args.action == "check-frozen":
        check_frozen_runs(args.work_dir)


if __name__ == "__main__":
    main()
