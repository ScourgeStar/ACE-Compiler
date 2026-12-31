#!/usr/bin/env python3
"""One M64 Prefill layer. Cross two fixed guests with two L2 policies.

Production launch validation stays strict. Only this preonly probe assigns a
non-selected kernel to each target. That assignment is recorded before launch.
"""
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/p94")]

from ace_compiler.framework import digest, read, require, write
from ace_compiler.p94_coopt import DEFAULT_OPT, build_p94_variant
from ace_compiler.paired_gqa import DEFAULT_POLICY
from ace_compiler.stage_profile import parse_mlir_access_profiles
from ace_compiler.target_binding import verify_p95_launch_args
from ace_compiler.tensor_link import verify_linked_projections
from compare_same_hardware import machine_digest
from run_p95_unified_eval import LOCKED_P95_SE_ARGS, WIN, _parse_o3_dir


TARGET = {"half": "lru", "full": DEFAULT_POLICY}
CELLS = [(hw, kernel) for hw in TARGET for kernel in TARGET]
ARGS = ["preonly", "64", "2", "1536", "128", "8", "1", "fused", "1", str(WIN),
        "0", "24", "1", "1", "1024,1536"]


def hardware_args(hw):
    return [a for a in LOCKED_P95_SE_ARGS if a != "--l2-hint-brrip" or hw == "full"]


def validate(folder):
    for k, policy in TARGET.items():
        b = folder / k
        info = verify_p95_launch_args(b, hardware_args(k))
        require(info["l2_streaming_policy"] == policy and info["selected_m64_ffn"] == k + "_k",
                "Wrong cache target or kernel")
        verify_linked_projections(b, [b / "ace-p94-sde", b / "ace-p94-gem5"], fused=True, paired_width=2368)
    for f in ("tensor_m16.o", "tensor_m32.o", "p94_kernels.h", "ace_nn_ops_avx10.o"):
        require(digest(folder / "half" / f) == digest(folder / "full" / f), f"Unrelated change in {f}")


def prepare(folder, work, opt, sde):
    freeze = read(work / "p95_calibration_frozen.json")
    folder.mkdir(parents=True)
    shutil.copytree(work / "bundle_frozen", folder / "full")
    build_p94_variant(folder / "half", ace_opt=opt, d1_datapath=True, d2_frontend=True, d3_loadbal=True,
                      d4_cache=False, l2_streaming_policy="lru", ddr_pim_arbitration="doorbell_dynamic_qos",
                      qos_rates=freeze["frozen_rates"], include_m128=False, compile_workers=3)
    validate(folder)
    # Nonzero, idle FFN. Both use the same independent reference and no work stealing.
    payloads = {}
    for k in TARGET:
        path = folder / f"{k}.bin"
        env = dict(os.environ, ACE_TEST_RANK_TELEMETRY="0")
        subprocess.run([sde, "-future-ag", "--", folder / k / "ace-p94-sde", "verify-sde-run",
                        "64", "16", path], env=env, check=True)
        log = subprocess.check_output([folder / "full/ace-p94-host", "verify-host-check", "64", "16", path],
                                      env=env, text=True)
        record, = [json.loads(line.split("ACE_P94_VERIFY_JSON ", 1)[1]) for line in log.splitlines()
                   if "ACE_P94_VERIFY_JSON " in line]
        require(record["passed"] and record["max_abs_err"] == record["kv_max_ulp"] == record["stolen_gu"] == 0,
                f"Nonzero M64 {k} verification failed")
        payloads[k] = dict(check=record, payload_sha256=digest(path))
    require(payloads["half"]["payload_sha256"] == payloads["full"]["payload_sha256"],
            "Changing K changed the idle output or KV")
    hashes = {k: digest(folder / k / "ace-p94-gem5") for k in TARGET}
    require(hashes["full"] == freeze["frozen_guest_sha256"], "Joint and standalone full-K guest differ")
    write(folder / "design.json", dict(guest_sha256=hashes, gem5_sha256=freeze["frozen_gem5_sha256"],
          se_sha256=freeze["frozen_se_script_sha256"], payloads=payloads, guest_args=ARGS, cells=cases()))


def cases():
    return [dict(index=i, hardware=TARGET[hw], kernel=k + "_k", compiler_choice=hw == k,
                 se_args=hardware_args(hw)) for i, (hw, k) in enumerate(CELLS)]


def launch(folder, simulator, index):
    design = read(folder / "design.json")
    hw, k = CELLS[index]
    se = ROOT / "sim/se_ace_pim.py"
    exe = folder / k / "ace-p94-gem5"
    require(design["cells"] == cases() and design["guest_args"] == ARGS and
            digest(exe) == design["guest_sha256"][k] and digest(se) == design["se_sha256"] and
            digest(simulator) == design["gem5_sha256"], "Changed intervention or binary")
    validate(folder)
    run = folder / f"cell{index}"
    run.mkdir()
    cmd = [str(simulator), "-d", str(run), str(se), *hardware_args(hw), str(exe), *ARGS]
    write(run / "launch.json", dict(case=cases()[index], command=cmd, guest_sha256=digest(exe),
                                     gem5_sha256=digest(simulator), se_sha256=digest(se)))
    with (run / "run.log").open("x") as fp:
        subprocess.run(cmd, check=True, stdout=fp, stderr=subprocess.STDOUT)
    print(json.dumps(cell(folder, index), indent=2))


def machine_without_replacement(path, hw, argv):
    config = configparser.ConfigParser(interpolation=None)
    config.read(path, encoding="utf-8")
    expected = dict(type="LRURP", eventq_index="0")
    if hw == "full":
        expected.update(type="BRRIPRP", btp="0", hit_priority="false", num_bits="2",
                        streaming_paddr_base=str((32 << 30) - WIN), streaming_paddr_size=str(WIN))
    for i in range(9):
        section = f"board.cache_hierarchy.l2caches{i}.replacement_policy"
        require(dict(config[section]) == expected, "L2 policy or streaming interval changed")
        del config[section]
    require({s["cmd"] for s in config.values() if "cmd" in s} == {" ".join(argv)} and
            {s["executable"] for s in config.values() if "executable" in s} == {argv[0]},
            "Incorrect M64 executable or command")
    ignored = {"cmd", "executable", "output", "errout", "cwd"}
    machine = {key: {k: v for k, v in section.items() if k not in ignored}
               for key, section in config.items()}
    return hashlib.sha256(json.dumps(machine, sort_keys=True).encode()).hexdigest()


def cell(folder, index):
    hw, k = CELLS[index]
    run = folder / f"cell{index}"
    design, record = read(folder / "design.json"), read(run / "launch.json")
    command = record["command"]
    lines = (run / "run.log").read_text(encoding="utf-8").splitlines()
    actual = [shlex.split(x.removeprefix("command line: ")) for x in lines if x.startswith("command line: ")]
    require(actual == [command] and command[4:-16] == hardware_args(hw) and command[-15:] == ARGS and
            command[-16].endswith(f"/{k}/ace-p94-gem5") and
            record["case"] == cases()[index] == design["cells"][index] and
            record["guest_sha256"] == design["guest_sha256"][k] == digest(folder / k / "ace-p94-gem5") and
            all(record[n] == design[n] for n in ("gem5_sha256", "se_sha256")),
            "Unexpected M64 launch or inputs")
    machine = machine_without_replacement(run / "config.ini", hw, command[-16:])
    summary = read(run / "summary.json")
    guest, = [json.loads(line[12:]) for line in (run / "guest.bin").read_text().splitlines()
              if line.startswith("ACE_TP_JSON ")]
    expected = dict(mode="prefill", raw_mode="preonly", m=64, padded_m=64, p_begin=24, p_count=1,
                    tp=8, ffn_tp=8, p_threads=8, pos_offset=128, split_ffn_layers=0, stolen_gu=0,
                    target_cache_policy=TARGET[k], selected_m64_ffn=k + "_k", commands=0)
    require(summary["guest_args"] == ARGS and all(guest[n] == v for n, v in expected.items()),
            "Work, compiler target or FFN dispatch changed")
    raw = _parse_o3_dir(run, 1)
    receipt = read(folder / k / "unified_compiler_receipt.json")
    bucket, = [b for b in receipt["makespan_buckets"] if b["padded_m"] == 64]
    require(raw["matrix_mov"] == bucket["committed_matrix_mov_whole_1l"] and
            raw["matrix_op"] == 64 * 3584 * (2 * 3584 + 1024 + 3 * 18944) // 512 and
            raw["pim_macs"] == summary["ring_counters"]["pimRingCommands"] == 0,
            "M64 ACE or PIM work mismatch")
    return dict(hardware=TARGET[hw], kernel=k + "_k", compiler_choice=hw == k,
                guest_sha256=record["guest_sha256"], machine_sha256=machine_digest(run / "config.ini"),
                hardware_excluding_l2_policy=machine, ffn_us=guest["ffn_us"],
                **{n: raw[n] for n in ("roi_ticks", "matrix_op", "matrix_mov", "ddr_read_bytes",
                                        "ddr_write_bytes", "l2_demand_hits", "l2_demand_misses")})


def blocking(bundle):
    """Report the complete fused loop change. K and N blocking move together."""
    plan = read(bundle / "compiler_plan.json")
    profile = parse_mlir_access_profiles((bundle / "tensor_m64.opt.mlir").read_text(encoding="utf-8"),
                                         include_fused=True)["gate_up_swiglu"]
    selected = plan["prefill"]["tensor_variants"]["fused_ffn_by_local_m"]["64"]["winner_metrics"]
    fields = ("k_block", "k_splits", "n_block", "n_stripes", "apack_calls", "resident_reuse_bytes",
              "stream_panel_bytes", "partial_sum_bytes")
    require(all(profile[n] == selected[n] for n in fields) and
            profile["est_matrix_mov"] == selected["matrix_mov_per_worker"],
            "Compiled fused FFN loop differs from the selected candidate")
    return {key: selected[key] for key in (*fields, "matrix_mov_per_worker", "protected_l2_bytes")}


def collect(folder, work):
    design = read(folder / "design.json")
    freeze = read(work / "p95_calibration_frozen.json")
    validate(folder)
    require(design["cells"] == cases() and design["guest_args"] == ARGS and
            design["gem5_sha256"] == freeze["frozen_gem5_sha256"] and
            design["se_sha256"] == freeze["frozen_se_script_sha256"] and
            design["guest_sha256"]["full"] == freeze["frozen_guest_sha256"],
            "Cache and joint experiments have different versions")
    payload = digest(folder / "full.bin")
    for k in TARGET:
        verify = design["payloads"][k]
        r = verify["check"]
        require(payload == verify["payload_sha256"] == digest(folder / (k + ".bin")) and r["passed"] and
                r["max_abs_err"] == r["kv_max_ulp"] == r["stolen_gu"] == 0, "M64 SDE check mismatch")
        require(read(folder / k / "unified_compiler_receipt.json")["makespan_catalog_rates"] ==
                freeze["frozen_rates"], "Policy constants changed")
    plans = {k + "_k": blocking(folder / k) for k in TARGET}
    expected_moves = 8 * (plans["full_k"]["matrix_mov_per_worker"] -
                          plans["half_k"]["matrix_mov_per_worker"])
    rows = [cell(folder, i) for i in range(4)]
    require(len({r["hardware_excluding_l2_policy"] for r in rows}) == 1,
            "Other hardware variables changed in the cache experiment")
    by_hw = {}
    for target in TARGET.values():
        half, full = [r for r in rows if r["hardware"] == target]
        require(half["machine_sha256"] == full["machine_sha256"], "Machine changed between binaries")
        require(full["matrix_mov"] - half["matrix_mov"] == expected_moves,
                "Observed change in ACE transfers differs from the generated fused FFN")
        delta = full["roi_ticks"] - half["roi_ticks"]
        by_hw[target] = dict(observed_faster="tie" if delta == 0 else ("half_k" if delta > 0 else "full_k"),
                             full_minus_half_ticks=delta, full_minus_half_ddr_read_bytes=(
                                 full["ddr_read_bytes"] - half["ddr_read_bytes"]),
                             full_minus_half_matrix_mov=full["matrix_mov"]-half["matrix_mov"])
    interaction = by_hw["lru"]["full_minus_half_ticks"] - by_hw[DEFAULT_POLICY]["full_minus_half_ticks"]
    return dict(scope="Single M64 Prefill layer 24, no Decode", payload_sha256=payload,
                gem5_sha256=design["gem5_sha256"], fused_ffn_per_worker=plans, cells=rows,
                comparison=by_hw, lru_minus_streaming_full_k_penalty_ticks=interaction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "collect"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--gem5", type=Path)
    parser.add_argument("--index", type=int, choices=range(4))
    parser.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--sde", default=os.environ.get("ACE_SDE"))
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == "run":
        if args.index is None or args.gem5 is None:
            parser.error("run requires --gem5 and --index")
        launch(folder, args.gem5.resolve(), args.index)
    elif args.work_dir is None:
        parser.error("prepare and collect require --work-dir")
    elif args.action == "prepare":
        if not args.sde:
            parser.error("Set ACE_SDE or supply --sde")
        prepare(folder, args.work_dir.resolve(), args.ace_opt.resolve(), args.sde)
    else:
        data = collect(folder, args.work_dir.resolve())
        write(folder / "crossover.json", data)
        print(json.dumps(data["comparison"], indent=2))


if __name__ == "__main__":
    main()
