#!/usr/bin/env python3
"""Read-only comparison of archived B0 and the fixed-throughput candidate.

Supply a P95-format measurement directory and the prior same-machine B0 archive.
This command neither launches a simulation nor trusts rounded manuscript tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/p94"))
from run_p95_unified_eval import (LOCKED_P95_SE_ARGS, WINDOWS, _parse_o3_dir, _read_cases,
                                  _verify_guest_work, collect_eval)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def machine_digest(path):
    # Only workload paths and the guest argument string may differ. Keep
    # every CPU, FU, cache, controller, routing and address-range parameter.
    text = path.read_text(encoding="utf-8")
    config = re.sub(r"^(?:cmd|errout|output|executable|cwd)=.*\n", "", text, flags=re.M)
    return hashlib.sha256(config.encode()).hexdigest()


def baseline(root, case, candidate):
    window = case["window"]
    run = root / "new" / f"{window}_B0_samehw"
    bundle = root / "p94/bundles/B0_p93"
    receipt, launch = read(run / "receipt.json"), read(run / "launch.json")
    manifest = read(bundle / "p94_manifest.json")
    files = ("config.ini", "stats.txt", "summary.json", "guest.bin", "launch.json", "run.log")
    require(all(receipt["files"].get(k) == sha(run / k) for k in files),
            f"{window} B0 raw record changed")
    command = launch["computed_cmd"]
    require(command == receipt["computed_cmd"] and launch["sha256"] == receipt["sha256"]
            and launch["reference_name"] == case["name"], f"{window} B0 launch mismatch")
    logged = [shlex.split(s.removeprefix("command line: "))
              for s in (run / "run.log").read_text().splitlines() if s.startswith("command line: ")]
    require(logged == [command] and command[4:-16] == LOCKED_P95_SE_ARGS,
            f"{window} B0 simulator arguments changed")
    guest, args = command[-16], command[-15:]
    require(args == ["cross00", *case["guest_args"][1:]] == read(run / "summary.json")["guest_args"],
            f"{window} B0 workload changed")
    ini = (run / "config.ini").read_text()
    for option, value in (("cmd", " ".join([guest, *args])), ("executable", guest)):
        require(set(re.findall(rf"^{option}=(.*)$", ini, re.M)) == {value},
                f"{window} B0 instantiated guest mismatch")
    hashes = launch["sha256"]
    require(hashes[command[0]] == case["gem5_sha256"] and hashes[command[3]] == case["se_script_sha256"],
            f"{window} different simulator or SE script")
    require(manifest["tp"] == 4 and manifest["ffn_tp"] == 8 and not any(manifest["flags"].values())
            and hashes[guest] == manifest["gem5_sha256"] == sha(bundle / "ace-p94-gem5"),
            f"{window} B0 binary mismatch")
    require(machine_digest(run / "config.ini") == machine_digest(candidate / "config.ini"),
            f"{window} different hardware configuration")
    data = _parse_o3_dir(run, case["p_count"])
    report = json.loads(next(line[12:] for line in (run / "guest.bin").read_text().splitlines()
                             if line.startswith("ACE_TP_JSON ")))
    _verify_guest_work(report, case, baseline=True)
    summary = read(run / "summary.json")
    require(summary["ring_counters"]["pimRingCommands"] == summary["detail_counters"]["pimDetailedCommands"]
            == data["commands"] == case["d_count"] * 23, f"{window} B0 ticket count differs")
    return data, hashes[guest]


def compare(work, control):
    locked = collect_eval(work, write_report=False)
    config = {machine_digest(p) for stage in ("calib", "eval")
              for p in (work / f"{stage}_runs").glob("*/config.ini")}
    require(len(config) == 1, "Expected one hardware configuration across calibration and evaluation")
    rows = []
    cases = _read_cases(work, "eval")
    for case in cases:
        if case["d_count"] != 28 or case["policy"] != "Fixed_QoS0":
            continue
        run = work / "eval_runs" / f"{case['index']:02d}_{case['name']}"
        old, guest = baseline(control, case, run)
        new = locked["results"][case["index"]]
        require(all(old[k] == new[k] for k in ("matrix_op", "commands", "pim_macs"))
                and old["pim_rank_stagger_defers"] == new["pim_rank_stagger_defers"] == 0,
                f"{case['window']} different work or rank arbitration")
        a, b = old["roi_ticks"], new["roi_ticks"]
        rows.append(dict(window=case["window"], b0_guest_sha256=guest, rows=case["rows"],
                         b0_ticks=a, fixed_qos0_ticks=b, software_saved_pct=round((a-b)*100/a, 6),
                         speedup=round(a/b, 7), matrix_op=new["matrix_op"],
                         b0_matrix_mov=old["matrix_mov"], fixed_qos0_matrix_mov=new["matrix_mov"],
                         physical_tickets=new["commands"], pim_macs=new["pim_macs"],
                         b0_ddr_read_bytes=old["ddr_read_bytes"], fixed_qos0_ddr_read_bytes=new["ddr_read_bytes"],
                         saved_ddr_read_mib=round((old["ddr_read_bytes"]-new["ddr_read_bytes"]) / 2**20, 4),
                         b0_overlap_ticks=old["pim_prefill_overlap_ticks"],
                         fixed_qos0_overlap_ticks=new["pim_prefill_overlap_ticks"],
                         b0_prefill_ms=old["prefill_ms"], b0_decode_ms=old["decode_ms"],
                         fixed_qos0_prefill_ms=new["prefill_ms"], fixed_qos0_decode_ms=new["decode_ms"]))
    require([r["window"] for r in rows] == [w[0] for w in WINDOWS if w[-1] == 28]
            and len({r["b0_guest_sha256"] for r in rows}) == 1, "Expected the same B0 at all 4P28D points")
    a = sum(r["b0_ticks"] for r in rows)
    b = sum(r["fixed_qos0_ticks"] for r in rows)
    freeze = read(work / "p95_calibration_frozen.json")
    return dict(version=1, scope="Three 4P28D windows on one machine, immediate concurrent B0 vs Fixed_QoS0",
                units="1e12 ticks per second", machine_sha256=config.pop(),
                calibration_guest_sha256=read(work / "calib_cases.json")[0]["guest_sha256"],
                **{key: freeze[key] for key in ("frozen_guest_sha256", "frozen_gem5_sha256",
                                                "frozen_se_script_sha256", "compiler_plan_sha256")},
                rows=rows, totals=dict(b0_ticks=a, fixed_qos0_ticks=b,
                                       software_saved_pct=round((a-b)*100/a, 6), speedup=round(a/b, 7)),
                policy_suite=locked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.work_dir, args.controls)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(three_windows=result["totals"],
                          four_windows=result["policy_suite"]["suite_totals"]), indent=2))
