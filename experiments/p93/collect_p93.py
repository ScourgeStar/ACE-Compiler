"""Collect and audit all 11 pre-frozen P93 out-of-sample 4P28D gem5 O3 runs."""
import argparse
import json
from math import isclose
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.corun_joint import KERNELS, MODES
from ace_compiler.framework import GEM5, SE, digest, open_bundle, read, require, write
from ace_compiler.prefill import execution_grid
from ace_compiler.stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from ace_compiler.tensor_audit import predict_instructions, read_roi_counters


def collect(out: Path, out_json: Path):
    freeze_path = out / "freeze.json"
    record = read(freeze_path)
    require(record["script_sha256"] == digest(ROOT / "experiments/p93/evaluate_p93.py")
            and record["simulator_sha256"] == digest(GEM5)
            and record["se_sha256"] == digest(SE)
            and record["driver"]["guest_sha256"] == digest(out / "qwen7b-tp-gem5"),
            "freeze provenance mismatch")
    b = Path(record["bundle_path"])
    cfg, plan, _ = open_bundle(b)
    c4_kernels = {m: parse_mlir_access_profiles((b / "corun" / f"tensor_m{m}.opt.mlir").read_text(),
                                                require_movement=True, include_fused=True)
                  for m in BUCKET_ROWS}
    s8_kernels = {m: parse_mlir_access_profiles((b / f"tensor_m{m}.opt.mlir").read_text(),
                                                require_movement=True, include_fused=True)
                  for m in BUCKET_ROWS}

    collected = {}
    for case in record["cases"]:
        folder = out / "runs" / case["name"]
        summary = read(folder / "summary.json")
        launch = read(folder / "launch.json")
        require(launch["freeze_sha256"] == digest(freeze_path), "run launched under different freeze")
        guest_path = folder / "guest.bin"
        lines = [x.split("ACE_TP_JSON ", 1)[1]
                 for x in guest_path.read_text(errors="replace").splitlines()
                 if "ACE_TP_JSON " in x]
        require(len(lines) == 1, f"missing ACE_TP_JSON in {folder}")
        g = json.loads(lines[0])
        cr = g["corun"]
        pred = record["predictions"][case["name"]]
        a, ps = cr["selected"], pred["selected"]
        require(cr["policy"] == pred["policy"] and cr["catalog"] == record["catalog"]
                and all(a[k] == ps[k] for k in ("kernel", "mode", "k_ovlp", "handover", "feasible"))
                and all(isclose(a[k], ps[k], rel_tol=1e-10, abs_tol=1e-12)
                        for k in ("roi_us", "decode_us", "host_gate_wait_us")),
                f"guest decision drifted in {case['name']}")

        # Verify exact per-core MatrixOP and MatrixMov against executed CORUN4 + SOLO8 layer split!
        stats_path = folder / "stats.txt"
        actual_counts = read_roi_counters(stats_path, 9)
        rows = case["window"]["rows"]
        c4_l, s8_l = cr["corun4_layers"], cr["solo8_layers"]
        require(c4_l + s8_l == 4, "layer split must sum to 4")
        exp_op = [0] * 9
        exp_mov = [0] * 9
        if c4_l:
            grid4 = dict(execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=4,
                                             prefill_threads=4, tail_tiles=True), rows, c4_l),
                         active_threads=4, ffn_active_threads=4)
            w4 = predict_instructions(cfg, plan, c4_kernels,
                                      [dict(prefill=1, layer_begin=0, layer_end=c4_l,
                                            prefill_dispatch=grid4)], 9,
                                      tp_override=4, ftp_override=4)
            exp_op = [x + y for x, y in zip(exp_op, w4["per_core"]["matrix_op"])]
            exp_mov = [x + y for x, y in zip(exp_mov, w4["per_core"]["matrix_mov"])]
        if s8_l:
            grid8 = execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=8,
                                        prefill_threads=8, tail_tiles=True), rows, s8_l)
            w8 = predict_instructions(cfg, plan, s8_kernels,
                                      [dict(prefill=1, layer_begin=0, layer_end=s8_l,
                                            prefill_dispatch=grid8)], 9,
                                      tp_override=4, ftp_override=8)
            exp_op = [x + y for x, y in zip(exp_op, w8["per_core"]["matrix_op"])]
            exp_mov = [x + y for x, y in zip(exp_mov, w8["per_core"]["matrix_mov"])]
        require(actual_counts["matrix_op"] == exp_op,
                f"MatrixOP mismatch in {case['name']}: {actual_counts['matrix_op']} vs {exp_op}")
        require(actual_counts["matrix_mov"] == exp_mov,
                f"MatrixMov mismatch in {case['name']}: {actual_counts['matrix_mov']} vs {exp_mov}")

        roi_txt = stats_path.read_text(encoding="utf-8").partition(
            "---------- Begin Simulation Statistics ----------")[2].partition(
            "---------- End Simulation Statistics")[0]
        m_ticks = re.search(r"^simTicks\s+(\d+)\s", roi_txt, re.M)
        roi_ticks = summary["roi_end_tick"] - summary["roi_begin_tick"]
        require(m_ticks and int(m_ticks.group(1)) == roi_ticks, "ROI ticks mismatch")
        pim_macs = 0
        host_rd = 0
        host_wr = 0
        wait_host = 0
        pkts_blocked = 0
        for ch in range(4):
            def _stat(key):
                m = re.search(rf"^board\.memory\.mem_ctrl{ch}\.dram\.{key}\s+(\d+)\s", roi_txt, re.M)
                require(m is not None, f"missing {key} ch{ch} in {case['name']}")
                return int(m.group(1))
            require(_stat("pimRefreshDeadlineMisses") == 0, "refresh deadline miss")
            pim_macs += _stat("pimMacOps")
            host_rd += _stat("bytesRead::total")
            host_wr += _stat("bytesWritten::total")
            wait_host += _stat("pimWaitHostTicks")
            pkts_blocked += _stat("hostPktsBlockedByPim")
        require(pim_macs == record["expected_pim"]["pim_macs"]
                and g["commands"] == record["expected_pim"]["commands"], "PIM work mismatch")
        l2_misses = []
        for core in range(8):
            m = re.search(rf"^board\.cache_hierarchy\.l2caches{core}\.demandMisses::total\s+(\d+)\s",
                          roi_txt, re.M)
            l2_misses.append(int(m.group(1)) if m else 0)

        roi_us = roi_ticks / 1e6
        dec_end_us = cr["decode_end_ticks"] / 1e6
        hg_wait_us = cr["host_gate_wait_ticks"] / 1e6
        sel = ps
        budget = case["window"]["budget_us"]
        collected[case["name"]] = dict(
            window_id=case["window_id"],
            policy=case["policy"],
            window=case["window"],
            selected_kernel=KERNELS[sel["kernel"]],
            selected_mode=MODES[sel["mode"]],
            selected_k_ovlp=sel["k_ovlp"],
            dispatched=("CORUN4+SOLO8" if cr["dispatched"] == 3 else KERNELS[cr["dispatched"]]),
            corun4_layers=c4_l,
            solo8_layers=s8_l,
            roi_us=roi_us,
            decode_end_us=dec_end_us,
            selector_us=cr["selector_ticks"] / 1e6,
            prefill_compute_us=g["prefill_us"],
            barrier_us=g["barrier_us"],
            host_gate_wait_us=hg_wait_us,
            predicted_roi_us=sel["roi_us"],
            predicted_decode_us=sel["decode_us"],
            roi_pred_err_pct=round(100.0 * (sel["roi_us"] - roi_us) / roi_us, 4),
            decode_pred_err_pct=round(100.0 * (sel["decode_us"] - dec_end_us) / dec_end_us, 4),
            budget_us=budget,
            budget_met=(True if not budget else dec_end_us <= float(budget)),
            matrix_op_total=sum(actual_counts["matrix_op"]),
            matrix_mov_total=sum(actual_counts["matrix_mov"]),
            matrix_op_per_core=actual_counts["matrix_op"],
            matrix_mov_per_core=actual_counts["matrix_mov"],
            pim_macs=pim_macs,
            host_read_bytes=host_rd,
            host_write_bytes=host_wr,
            pim_wait_host_ms=round(wait_host / 1e9, 4),
            host_pkts_blocked_by_pim=pkts_blocked,
            l2_demand_misses=l2_misses,
            p_layers_us=g.get("p_layers_us", []),
            sha256={fn: digest(folder / fn)
                    for fn in ("config.ini", "summary.json", "guest.bin", "launch.json", "stats.txt")},
        )

    by_win = {}
    for item in collected.values():
        by_win.setdefault(item["window_id"], {})[item["policy"]] = item
    comparisons = {}
    for wid, group in by_win.items():
        seq = group["sequential"]
        jnt = group["joint"]
        require(seq["matrix_op_total"] == jnt["matrix_op_total"]
                and seq["pim_macs"] == jnt["pim_macs"], "unmatched window work")
        saved_us = seq["roi_us"] - jnt["roi_us"]
        pct = 100.0 * saved_us / seq["roi_us"]
        comparisons[wid] = dict(
            sequential_roi_us=seq["roi_us"],
            joint_roi_us=jnt["roi_us"],
            net_us_saved=round(saved_us, 3),
            roi_reduction_pct=round(pct, 4),
            sequential_decode_end_us=seq["decode_end_us"],
            joint_decode_end_us=jnt["decode_end_us"],
            sequential_budget_met=seq["budget_met"],
            joint_budget_met=jnt["budget_met"],
            policies={p: dict(
                selected_kernel=r["selected_kernel"],
                selected_mode=r["selected_mode"],
                k_ovlp=r["selected_k_ovlp"],
                dispatched=r["dispatched"],
                corun4_layers=r["corun4_layers"],
                solo8_layers=r["solo8_layers"],
                roi_us=r["roi_us"],
                decode_end_us=r["decode_end_us"],
                budget_met=r["budget_met"],
                predicted_roi_us=round(r["predicted_roi_us"], 3),
                predicted_decode_us=round(r["predicted_decode_us"], 3),
                roi_pred_err_pct=r["roi_pred_err_pct"],
                decode_pred_err_pct=r["decode_pred_err_pct"],
                barrier_us=r["barrier_us"],
                host_gate_wait_us=r["host_gate_wait_us"],
                host_read_mib=round(r["host_read_bytes"] / (1024 * 1024), 2),
                matrix_mov_total=r["matrix_mov_total"],
            ) for p, r in group.items()},
        )

    report = dict(
        version=1,
        freeze_sha256=digest(freeze_path),
        source_commit=record["source_commit"],
        catalog=record["catalog"],
        calibration_sha256=record["calibration_sha256"],
        matched_matrix_op_per_window=True,
        matched_pim_macs=True,
        zero_refresh_deadline_misses=True,
        all_budgets_met=all(r["budget_met"] for r in collected.values()),
        comparisons=comparisons,
        runs=collected,
    )
    write(out_json, report)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("out_json", type=Path)
    a = ap.parse_args()
    collect(a.out.resolve(), a.out_json.resolve())
