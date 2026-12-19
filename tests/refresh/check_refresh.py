#!/usr/bin/env python3
"""Run or audit the gem5 DDR DIMM-PIM refresh regression.

From the ACE-Compiler tree after building gem5 and the Exp2 guest:

    python3 tests/refresh/check_refresh.py --out build/refresh-run
    python3 tests/refresh/check_refresh.py --out build/refresh-run --audit
    python3 tests/refresh/check_refresh.py --full-layer --out build/refresh-qwen

Default cases use the Exp2 one-layer projection workload. --full-layer uses
the Exp4 Qwen scalar guest and the same host and PIM timing configuration.
Both exercise the shape-based PIM interface, not functional GEMV execution.
"""

import argparse
import configparser
import hashlib
import json
import re
import subprocess
from pathlib import Path

if __package__:
    from .capacity import QWEN_MODEL, check_capacity
else:
    from capacity import QWEN_MODEL, check_capacity


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"
GUEST = ROOT / "build/exp2_modes/exp2_gem5_elf"
QWEN = ROOT / "build/full_graph/qwen25_full_gem5"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def audit(directory, dram, isolated, batch, context, full=False):
    log = (directory / "run.log").read_text(errors="replace")
    check(not re.search(r"fatal:|panic:|WARNING: .*bank", log, re.I),
          f"{directory}: simulator failure or DRAMPower warning")
    result = json.loads((directory / "summary.json").read_text())
    placement = "isolated_ch" if isolated else "shared_ddr"
    check(result["dram"] == dram and result["placement"] == placement,
          f"{directory}: wrong DRAM or placement")
    guest = result["guest_metrics"]
    check((guest["b_dec"], guest["s_dec"], guest["layers"]) ==
          (batch, context, 1), f"{directory}: wrong guest workload")
    check(guest["pim_ch_mask"] == (12 if isolated else 15),
          f"{directory}: wrong PIM mask")
    mode = directory.name
    if full:
        expected = {"serial": "serial", "shared": "mode_a_shared",
                    "staged": "mode_a_staged"}[mode]
        check(guest["model"] == "Qwen2.5-7B", f"{directory}: wrong model")
    else:
        expected = "mode_a_staged" if isolated else "mode_a"
    check(guest["mode"] == expected, f"{directory}: wrong guest mode")

    # Read only the WORKBEGIN..WORKEND block. Subsequent dumps include exit.
    roi = (directory / "stats.txt").read_text().split(
        "---------- Begin Simulation Statistics ----------", 1)[1].split(
        "---------- End Simulation Statistics", 1)[0]
    stats = dict(re.findall(r"^(\S+)\s+([0-9]+)\s", roi, re.M))
    ticks = int(stats["simTicks"])
    check(int(stats["simFreq"]) == 10**12, f"{directory}: unexpected timebase")
    ops = int(stats["board.processor.cores.core.commitStats0."
                    "committedInstType::MatrixOP"])
    check(ops > 0, f"{directory}: ACE did not execute")
    cfg = configparser.ConfigParser(interpolation=None, strict=False)
    cfg.read(directory / "config.ini")
    check(cfg["board"]["mem_ranges"] == "0:3221225472",
          f"{directory}: expected a 3 GiB guest")
    timing_keys = (
        "device_size", "devices_per_rank", "ranks_per_channel",
        "device_rowbuffer_size", "banks_per_rank", "bank_groups_per_rank",
        "tCK", "tBURST", "tREFI", "tRFC", "tRP", "tRCD",
        "pim_internal_bw_mult", "pim_gflops_per_rank", "pim_cmd_launch_lat",
        "pim_sync_reduce_lat", "pim_granularity", "pim_dual_row_buffer",
    )
    geometry = {k: cfg["board.memory.mem_ctrl0.dram"][k] for k in timing_keys}

    # M, N, K, logical chunks for each command. K and V have 7 query
    # heads per KV head. BF16 input is broadcast to each participating rank.
    channels = 2 if isolated else 4
    rows = 2 * batch * context
    commands = [
        (batch, 8192 if full else 2048, 3584, 16),
        (7, rows, 512, 32 if rows >= 8192 else 16),
    ]
    if full:
        commands.extend([(batch, 37888, 3584, 32), (batch, 3584, 18944, 16)])
    matrix_bytes = 2 * sum(n * k for m, n, k, _ in commands)
    macs = sum(m * n * k for m, n, k, _ in commands)
    chunks = sum(c for m, n, k, c in commands)
    inputs = 2 * sum(m * k for m, n, k, _ in commands)
    outputs = 2 * sum(m * n for m, n, k, _ in commands)
    check(guest["pim_submits"] == len(commands), f"{directory}: missing job")
    report = []
    for ch in range(4):
        key = f"board.memory.mem_ctrl{ch}.dram"
        conf = cfg[key]
        ranks = int(conf["ranks_per_channel"])
        interval = int(conf["tREFI"])
        limit = interval - int(conf["tRFC"]) - int(conf["tRP"])

        def counter(name):
            return int(stats[key + "." + name])

        def require(ok, reason):
            check(ok, f"{directory}, channel {ch}: {reason}")

        require(all(conf[k] == geometry[k] for k in timing_keys),
                "mixed DRAM geometry or PIM parameters")
        require(conf.getboolean("enable_ddr_dimm_pim"), "PIM disabled")
        # ROI boundaries can straddle the nominal issue and actual REF.
        refs = counter("pimRefreshCount")
        require(abs(refs / ranks - ticks / interval) <= 2,
                "lost or duplicated refresh intervals")
        require(counter("pimRefreshDeadlineMisses") == 0 and
                counter("pimMaxRefreshDelayTicks") < limit,
                "refresh exceeded the next preparation deadline")
        require(counter("pimMaxQuantumTicks") < limit,
                "non-preemptible quantum too long")
        active = not isolated or ch >= 2
        require(counter("pimOpsSubmitted") == (len(commands) if active else 0),
                "wrong channel or job count")
        require(counter("pimChunksCompleted") == (chunks * ranks if active else 0),
                "incorrect number of logical chunks")
        if active:
            require(counter("pimQuantaCompleted") > chunks * ranks,
                    "expected hardware subdivision")
            require(counter("pimMacOps") * channels == macs,
                    "MAC conservation failed")
            require(counter("pimMatrixBytes") * channels == matrix_bytes,
                    "matrix byte conservation failed")
            dq = ranks * inputs + outputs // channels
            require(counter("pimDqTransferBytes") == dq,
                    "broadcast/return traffic mismatch")
            require(counter("pimDqBusTicks") > 0 and
                    counter("pimCaBusCmds") > 0 and
                    counter("pimWaitRefreshTicks") > 0,
                    "missing CA, DQ or refresh accounting")
            if not isolated and mode != "serial":
                require(counter("pimHostTurns") > 0 and
                        counter("bytesRead::total") > 0,
                        "no host traffic alongside PIM")
        report.append({
            "channel": ch, "ranks": ranks, "banks": int(conf["banks_per_rank"]),
            "bank_groups": int(conf["bank_groups_per_rank"]),
            "tREFI_ticks": interval, "refresh_count": refs,
            "max_refresh_delay_ticks": counter("pimMaxRefreshDelayTicks"),
            "max_quantum_ticks": counter("pimMaxQuantumTicks"),
            "quanta": counter("pimQuantaCompleted"),
            "host_turns": counter("pimHostTurns"),
            "logical_chunks": counter("pimChunksCompleted"),
            "refresh_deadline_misses": counter("pimRefreshDeadlineMisses"),
            "refresh_yields": counter("pimRefreshYields"),
            "ca_commands": counter("pimCaBusCmds"),
            "dq_ticks": counter("pimDqBusTicks"),
            "dq_bytes": counter("pimDqTransferBytes"),
            "host_blocked_checks": counter("hostPktsBlockedByPim"),
        })
    extra = {}
    if full:
        check(not result.get("addressed_pim", False),
              f"{directory}: expected shape-only PIM descriptors")
        lo, hi = map(int, cfg["board"]["mem_ranges"].split(":"))
        # Exp4 S_dec already names the entire history of the single
        # descriptor. No additional KV append is executed in this ROI.
        capacity = check_capacity(
            json.loads(QWEN_MODEL.read_text()), batch=batch,
            context_tokens=context, generated_tokens=0,
            resident_layers=guest["layers"], budget_bytes=hi - lo,
            channels=len(report), pim_channels=guest["pim_ch_mask"].bit_count(),
            execution="shape_only",
        )
        check(capacity["pim_minimum_bytes"] == matrix_bytes,
              f"{directory}: model shapes do not match the PIM scan")
        # Each active controller interleaves the same contiguous PIM pool.
        for ch in range(len(report)):
            if not guest["pim_ch_mask"] & (1 << ch):
                continue
            raw = cfg[f"board.memory.mem_ctrl{ch}.dram"]["range"]
            start, end, match, *masks = map(int, raw.split(":"))
            check(end - start == capacity["pim_budget_bytes"] and
                  1 << len(masks) == capacity["pim_channels"] and
                  match == ch % channels,
                  f"{directory}: inconsistent PIM mapping on channel {ch}")
        extra["capacity"] = capacity
    return {"case": mode, "roi_ticks": ticks, "matrix_ops": ops, **extra,
            "geometry": geometry,
            "makespan_us": guest["makespan_us"],
            "prefill_us": guest["prefill_ttft_us"],
            "decode_completion_us": guest["decode_complete_us"],
            "pim_macs": macs, "pim_matrix_bytes": matrix_bytes,
            "guest_args": result["guest_args"], "dram": dram,
            "placement": placement, "channels": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gem5", type=Path, default=GEM5)
    parser.add_argument("--guest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", action="store_true",
                        help="check existing output without running gem5")
    parser.add_argument("--full-layer", action="store_true",
                        help="run the three Exp4 scalar Qwen single-layer cases")
    parser.add_argument("--summary", type=Path,
                        help="write a JSON summary with binary digests")
    args = parser.parse_args()
    args.guest = args.guest or (QWEN if args.full_layer else GUEST)
    cases = [
        ("ddr4shr", "ddr4_4ch", False, 2, 1024),
        ("ddr4iso", "ddr4_4ch", True, 2, 1024),
        ("ddr5shr", "ddr5_4ch", False, 2, 1024),
        ("ddr5iso", "ddr5_4ch", True, 2, 1024),
        ("ddr5stress", "ddr5_4ch", False, 64, 16384),
    ]
    if args.full_layer:
        cases = [(name, "ddr5_4ch", name == "staged", 64, 16384)
                 for name in ("serial", "shared", "staged")]
    if not args.audit:
        args.out.mkdir(parents=True, exist_ok=False)
    results = []
    geometry = {}
    for name, dram, isolated, batch, context in cases:
        directory = args.out / name
        if not args.audit:
            directory.mkdir()
            mode = "mode_a_staged" if isolated else "mode_a"
            if args.full_layer and not isolated:
                mode = "serial" if name == "serial" else "mode_a_shared"
            command = [
                args.gem5, "-d", directory, RUNNER, "--dram", dram,
                "--mem-size", "3GiB", "--max-ticks",
                "1000000000000" if args.full_layer else "100000000000",
                "--placement", "isolated_ch" if isolated else "shared_ddr",
                "--prefill-channels", "2" if isolated else "0", args.guest, mode,
                str(batch), str(context), "0xC" if isolated else "0xF",
            ]
            layers_and_va = ["1", "1" if isolated else "0"]
            command += layers_and_va if args.full_layer else layers_and_va[::-1]
            with (directory / "run.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log,
                               stderr=subprocess.STDOUT)
        result = audit(directory, dram, isolated, batch, context, args.full_layer)
        current = result.pop("geometry")
        check(geometry.setdefault(dram, current) == current,
              f"{name}: unequal hardware budget within {dram}")
        results.append(result)
        print(f"{name} passed in {result['roi_ticks']} ROI ticks", flush=True)
    if args.summary:
        bundle = {
            "scope": "Qwen2.5-7B scalar one layer" if args.full_layer
                     else "Exp2 representative projections",
            "pim": "BF16 rank-level timing descriptors, no numerical output",
            "tick_unit": "ps", "memory": "3 GiB guest, 4 DDR channels",
            "geometry": geometry,
            "gem5_sha256": hashlib.sha256(args.gem5.read_bytes()).hexdigest(),
            "guest_sha256": hashlib.sha256(args.guest.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
            "cases": results,
        }
        with args.summary.open("x") as out:
            json.dump(bundle, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
