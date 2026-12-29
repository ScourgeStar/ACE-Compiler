"""Pre-freeze, execute and audit P93 out-of-sample 4P28D gem5 O3 evaluation runs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.corun_joint import KERNELS, MODES, POLICIES, linked_pair, probe
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, digest, open_bundle, read, require, write
from ace_compiler.prefill import execution_grid
from ace_compiler.stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from ace_compiler.tensor_audit import predict_instructions, read_roi_counters, verify_tensor

MEM = 32 << 30
WIN = 14 << 30
MAPPING = [
    "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
    "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
    "--pim-window-bytes", str(WIN), "--mem-size", "32GiB", "--num-cores", "9",
    "--private-l2", "--max-ticks", "4000000000000", "--pim-detail",
    "--pim-quantum-divisor", "8", "--pim-cacheable-io",
    "--pim-window-base", str(MEM - WIN),
]


def _args(policy, rows, pos, budget_us):
    return [f"corun{POLICIES[policy]:02d}", str(rows), "2", "1536", str(pos), "8", "1", "fused",
            "1", str(WIN), str(budget_us), "24", "4", "28", "1024,1536"]


def compile_driver(b, guest):
    modules = ("addressed_pim", "transformer_layer", "scheduler", "decode_progress",
               "nn_ops", "kv_pool", "doorbell", "tensor")
    flags = ["-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
             "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
             "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
             "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
             "-DACE_TENSOR_PARALLEL=4", "-DACE_FFN_TENSOR_PARALLEL=8",
             "-DACE_HAS_STAGE_PROFILE=1", "-DACE_CORUN_PREFILL=1"]
    inputs = [ROOT / "experiments/placement/qwen7b_tp_driver.c",
              *(ROOT / f"runtime/ace_{m}.c" for m in modules), b / "model.o",
              *(folder / f"tensor_m{m}.o" for folder in (b, b / "corun") for m in BUCKET_ROWS),
              b / "ace_nn_ops_avx10.o"]
    cc = os.environ.get("ACE_X86_CC", "gcc")
    subprocess.run([cc, *flags, "-include", b / "placement.h", "-I", ROOT / "include", "-I", b,
                    *inputs, "-lm", "-o", guest], check=True)
    return dict(cc=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
                flags=flags, guest_sha256=digest(guest), linked=linked_pair(b, [guest]))


def verify_functional(b, nz, corun4_res, solo8_res):
    require(linked_pair(b) == linked_pair(nz), "SDE and timing projections differ")
    checks = {}
    tokens_by_k = {}
    for k, path in (("corun4", corun4_res), ("solo8", solo8_res)):
        audit = verify_tensor(nz, path)["execution"]
        r = read(path)
        require(r["engine"] == "sde" and r["verified"] and r["checks"] == ["sde-cross", "sde-serial"]
                and r["source"] == "synthetic" and r["reference"]["greedy_match"]
                and r["reference"]["max_abs_kv"] == 0.0
                and r["unsplit_reference"]["passed"]
                and r["memory"]["corun_policy"] == k
                and [s["window"]["rows"] for s in r["execution"]["corun"]] == [13, 17, 33],
                f"missing matched nonzero functional test for {k}")
        tokens_by_k[k] = [x["token_ids"] for x in r["requests"]]
        checks[k] = dict(audit=audit, reference=r["reference"], unsplit=r["unsplit_reference"],
                         output_sha256=r["output_sha256"], requests_sha256=r["requests_sha256"])
    require(tokens_by_k["corun4"] == tokens_by_k["solo8"], "CORUN4 and SOLO8 greedy tokens differ")
    return checks


def build_eval_suite():
    windows = [
        ("w1_p92_protect_m16_50ms",
         dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=50000),
         ("sequential", "joint")),
        ("w2_p92_transfer_m16_0ms",
         dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=0),
         ("sequential", "joint")),
        ("w3a_synergy_m32_50800us",
         dict(rows=32, pos=128, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=50800),
         ("sequential", "joint")),
        ("w3b_handover_m32_52500us",
         dict(rows=32, pos=128, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=52500),
         ("sequential", "joint_2a", "joint")),
        ("w4_fullchunk_m64_53000us",
         dict(rows=64, pos=128, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=53000),
         ("sequential", "joint")),
    ]
    cases = []
    idx = 0
    for wname, win, pols in windows:
        arg_lens = set()
        for pol in pols:
            argv = _args(pol, win["rows"], win["pos"], win["budget_us"])
            arg_lens.add(len(" ".join(argv)))
            cases.append(dict(index=idx, name=f"{idx:02d}_{wname}_{pol}",
                              window_id=wname, policy=pol, window=win, args=argv))
            idx += 1
        require(len(arg_lens) == 1, f"unmatched argv lengths within {wname}: {arg_lens}")
    return windows, cases


def freeze(out: Path, b: Path, nz: Path, corun4_res: Path, solo8_res: Path):
    cfg, plan, manifest = open_bundle(b)
    require(manifest.get("timing_only") and cfg["num_hidden_layers"] == 28
            and "corun_prefill" in plan, "need 28L --joint-corun timing bundle")
    functional = verify_functional(b, nz, corun4_res, solo8_res)
    windows, cases = build_eval_suite()
    predictions = {}
    all_policy_predictions = {}
    for wname, win, _ in windows:
        all_policy_predictions[wname] = {
            pol: probe(b, pol, [win])[0]
            for pol in ("sequential", "joint_2a", "joint_2b", "joint")
        }
    for c in cases:
        predictions[c["name"]] = all_policy_predictions[c["window_id"]][c["policy"]]
    out.mkdir(parents=True, exist_ok=False)
    driver = compile_driver(b, out / "qwen7b-tp-gem5")
    d, kv, f = 3584, 512, 18944
    pim_macs = 28 * (2 * d * (2 * d + 2 * kv + 3 * f) + 2 * d * 2562)
    record = dict(
        version=1,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        script_sha256=digest(Path(__file__)),
        bundle_sha256=digest(b / "manifest.json"),
        bundle_path=str(b),
        ace_opt_sha256=manifest["ace_opt_sha256"],
        catalog=plan["corun_prefill"]["sha256"],
        calibration_sha256=plan["corun_prefill"]["calibration_sha256"],
        functional=functional,
        cases=cases,
        predictions=predictions,
        all_policy_predictions=all_policy_predictions,
        driver=driver,
        expected_pim=dict(pim_macs=pim_macs, commands=28 * (7 + 2 * 4 * 2),
                          publications=28 * 2, kv_visible_bytes=28 * 2 * 4 * kv),
        simulator_sha256=digest(GEM5),
        se_sha256=digest(SE),
        mapping=MAPPING,
    )
    write(out / "freeze.json", record)
    print(json.dumps(dict(freeze_sha256=digest(out / "freeze.json"), cases=len(cases)), indent=2))


def run_case(out: Path, index: int):
    record = read(out / "freeze.json")
    guest = out / "qwen7b-tp-gem5"
    case = record["cases"][index]
    require(case["index"] == index and
            record["driver"]["guest_sha256"] == digest(guest) and
            record["simulator_sha256"] == digest(GEM5) and
            record["se_sha256"] == digest(SE) and
            record["script_sha256"] == digest(Path(__file__)),
            "frozen guest, simulator or script changed")
    folder = out / "runs" / case["name"]
    folder.mkdir(parents=True, exist_ok=False)
    cmd = list(map(str, [GEM5, "-d", folder, SE, *MAPPING, guest, *case["args"]]))
    write(folder / "launch.json", dict(freeze_sha256=digest(out / "freeze.json"),
                                       case=case, command=cmd,
                                       job=os.environ.get("SLURM_JOB_ID")))
    with (folder / "run.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(case["name"], read(folder / "summary.json")["roi_us"], "us", flush=True)


def collect(out: Path, out_json: Path):
    record = read(out / "freeze.json")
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
        guest_path = folder / "guest.bin"
        lines = [x.split("ACE_TP_JSON ", 1)[1]
                 for x in guest_path.read_text(errors="replace").splitlines()
                 if "ACE_TP_JSON " in x]
        require(len(lines) == 1, f"missing ACE_TP_JSON in {folder}")
        g = json.loads(lines[0])
        cr = g["corun"]
        pred = record["predictions"][case["name"]]
        require(cr["selected"] == pred["selected"] and cr["policy"] == pred["policy"]
                and cr["catalog"] == record["catalog"], f"guest decision drifted in {case['name']}")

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
            exp_op = [a + b for a, b in zip(exp_op, w4["per_core"]["matrix_op"])]
            exp_mov = [a + b for a, b in zip(exp_mov, w4["per_core"]["matrix_mov"])]
        if s8_l:
            grid8 = execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=8,
                                        prefill_threads=8, tail_tiles=True), rows, s8_l)
            w8 = predict_instructions(cfg, plan, s8_kernels,
                                      [dict(prefill=1, layer_begin=0, layer_end=s8_l,
                                            prefill_dispatch=grid8)], 9,
                                      tp_override=4, ftp_override=8)
            exp_op = [a + b for a, b in zip(exp_op, w8["per_core"]["matrix_op"])]
            exp_mov = [a + b for a, b in zip(exp_mov, w8["per_core"]["matrix_mov"])]
        require(actual_counts["matrix_op"] == exp_op,
                f"MatrixOP mismatch in {case['name']}: {actual_counts['matrix_op']} vs {exp_op}")
        require(actual_counts["matrix_mov"] == exp_mov,
                f"MatrixMov mismatch in {case['name']}: {actual_counts['matrix_mov']} vs {exp_mov}")

        roi_txt = stats_path.read_text(encoding="utf-8").partition(
            "---------- Begin Simulation Statistics ----------")[2].partition(
            "---------- End Simulation Statistics")[0]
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
        require(pim_macs == record["expected_pim"]["pim_macs"], "PIM MAC mismatch")
        l2_misses = []
        for core in range(8):
            m = re.search(rf"^board\.cache_hierarchy\.l2caches{core}\.demandMisses::total\s+(\d+)\s",
                          roi_txt, re.M)
            l2_misses.append(int(m.group(1)) if m else 0)

        roi_us = summary["roi_ticks"] / 1e6
        dec_end_us = cr["decode_end_ticks"] / 1e6
        hg_wait_us = cr["host_gate_wait_ticks"] / 1e6
        sel = cr["selected"]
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
            prefill_compute_us=g["prefill_us"],
            barrier_us=g["barrier_us"],
            host_gate_wait_us=hg_wait_us,
            predicted_roi_us=sel["roi_us"],
            predicted_decode_us=sel["decode_us"],
            budget_us=budget,
            budget_met=(True if not budget else dec_end_us <= float(budget)),
            matrix_op_total=sum(actual_counts["matrix_op"]),
            matrix_mov_total=sum(actual_counts["matrix_mov"]),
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

    # Summarize window comparisons vs sequential baseline
    by_win = {}
    for item in collected.values():
        by_win.setdefault(item["window_id"], {})[item["policy"]] = item
    comparisons = {}
    for wid, group in by_win.items():
        seq = group["sequential"]
        jnt = group["joint"]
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
                corun4_layers=r["corun4_layers"],
                solo8_layers=r["solo8_layers"],
                roi_us=r["roi_us"],
                decode_end_us=r["decode_end_us"],
                budget_met=r["budget_met"],
                predicted_roi_us=round(r["predicted_roi_us"], 3),
                predicted_decode_us=round(r["predicted_decode_us"], 3),
                host_read_mib=round(r["host_read_bytes"] / (1024 * 1024), 2),
                matrix_mov_total=r["matrix_mov_total"],
            ) for p, r in group.items()},
        )

    report = dict(
        version=1,
        freeze_sha256=digest(out / "freeze.json"),
        source_commit=record["source_commit"],
        catalog=record["catalog"],
        calibration_sha256=record["calibration_sha256"],
        matched_matrix_op_per_window=True,
        matched_pim_macs=True,
        zero_refresh_deadline_misses=True,
        comparisons=comparisons,
        runs=collected,
    )
    write(out_json, report)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_frz = sub.add_parser("freeze")
    for k in ("out", "bundle", "nonzero", "corun4_res", "solo8_res"):
        p_frz.add_argument(k, type=Path)
    p_run = sub.add_parser("run-case")
    p_run.add_argument("out", type=Path)
    p_run.add_argument("index", type=int)
    p_col = sub.add_parser("collect")
    p_col.add_argument("out", type=Path)
    p_col.add_argument("out_json", type=Path)
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.out.resolve(), a.bundle.resolve(), a.nonzero.resolve(),
               a.corun4_res.resolve(), a.solo8_res.resolve())
    elif a.cmd == "run-case":
        run_case(a.out.resolve(), a.index)
    else:
        collect(a.out.resolve(), a.out_json.resolve())
