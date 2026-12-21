"""Recompute the P4 tables from the archived JSON, or inspect a new replay."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows):
    result = {r["tag"]: r for r in rows}
    if not result or len(result) != len(rows):
        raise ValueError("empty data or repeated run tag")
    return result


def table(columns, rows):
    def line(row):
        return "| " + " | ".join(str(x) for x in row) + " |"
    return "\n".join([line(columns), line(["---"] * len(columns)), *map(line, rows)])


def p3_overlap(meta, prior):
    """Original row intervals are half-open. Arrival and length scaling cannot remove overlap."""
    overlapping = set()
    for name, win in meta.items():
        start = win["window_start_idx"]
        stop = start + len(win["prompts"])
        for source in prior.values():
            left = source["window_start_idx"]
            right = left + len(source["raw_ctx"])
            if win["source_csv"] == source["source_csv"] and max(left, start) < min(right, stop):
                overlapping.add(name)
    return overlapping


def azure(summary, excluded=()):
    groups = defaultdict(dict)
    identity = {}
    for row in indexed(summary["runs"]).values():
        win = row["suite"]
        if win == "cadence" or win in excluded:
            continue
        group = row["tag"].removeprefix(win + "_")
        n, good = row["total_requests"], row["good_requests"]
        if (group == row["tag"] or n != len(summary["meta"][win]["prompts"])
                or not 0 <= good <= n or row["elapsed_ms"] <= 0
                or not math.isclose(row["goodput_rps"], 1000 * good / row["elapsed_ms"])):
            raise ValueError(f"invalid replay statistics for {row['tag']}")
        workload = tuple(row.get(key) for key in ("request_sha256", "ttft_slo_ns", "tpot_slo_ns"))
        if workload != identity.setdefault(win, workload):
            raise ValueError(f"workload or SLO mismatch in {win}")
        groups[group][win] = row
    results = []
    for group, group_rows in sorted(groups.items()):
        if group_rows.keys() != identity.keys():
            raise ValueError(f"incomplete paired windows for {group}")
        rows = list(group_rows.values())
        met = sum(r["good_requests"] for r in rows)
        total = sum(r["total_requests"] for r in rows)
        results.append((group, f"{met}/{total}", f"{100*met/total:.2f}%",
                        f"{fmean(r['goodput_rps'] for r in rows):.2f}",
                        f"{fmean(r['ttft_p99_ms'] for r in rows):.2f}",
                        f"{fmean(r['tpot_p99_ms'] for r in rows):.2f}"))
    if not results:
        raise ValueError("no Azure rows")
    return table(("System", "SLO met", "Rate", "Mean goodput (req/s)", "Mean P99 TTFT (ms)",
                  "Mean P99 TPOT (ms)"), results)


def tables():
    base = indexed(read(HERE / "p4_7b_tp_baseline.json"))
    opt = indexed(read(HERE / "p4_7b_tp_opt.json"))
    summary = read(HERE / "p4_cadence_azure_summary.json")
    excluded = p3_overlap(summary["meta"], read(HERE / "p3_azure_replay_summary.json")["meta"])
    if base.keys() != opt.keys() or len(opt) != 17 or len(summary["runs"]) != 64:
        raise ValueError("the P4 archive must contain 17 + 17 + 64 runs")
    pre, paired, cadence = [], [], []
    for tag, r in sorted(opt.items()):
        old = base[tag]
        keys = ("grid", "mode", "m", "b", "s_kv", "pos_offset", "num_cores", "bundle",
                "attn_order", "dec_batches")
        if any(old[k] != r[k] for k in keys):
            raise ValueError(f"baseline shape mismatch in {tag}")
        ms = r["roi_2l_us"] / 1000
        if r["mode"] == "prefill":
            before = old["roi_2l_us"] / 1000
            pre.append((tag, f"{before:.2f}", f"{ms:.2f}", f"{before/ms:.3f}×",
                        f"{r['dram_rd_mib']:.1f}", f"{r['dram_wr_mib']:.1f}", f"{r['bus_util_pct']:.2f}%"))
        elif r["mode"] == "cross":
            serial = opt[tag.removesuffix("_cross") + "_serial"]
            if any(r[k] != serial[k] for k in keys if k != "mode"):
                raise ValueError(f"unmatched serial comparison in {tag}")
            before = serial["roi_2l_us"] / 1000
            paired.append((r["bundle"], r["dec_batches"], f"{before:.2f}", f"{ms:.2f}",
                           f"{before/ms:.4f}×", f"{r['host_blk']:,}"))
    for r in summary["runs"]:
        if r["suite"] == "cadence":
            cadence.append((r["tag"], f"{r['elapsed_ms']:.2f}", f"{r['ttft_p99_ms']:.2f}",
                            f"{r['tpot_p99_ms']:.2f}", r["paired_steps"], f"{r['host_blk']:,}"))
    return {
        "prefill": table(("Configuration", "Base (ms)", "Opt (ms)", "Base / opt",
                          "Opt reads (MiB)", "Opt writes (MiB)", "Bus use"), pre),
        "paired": table(("Placement", "Rounds", "Serial (ms)", "Cross (ms)", "Serial / cross",
                         "Cross host blocks"), paired),
        "cadence": table(("Configuration", "Elapsed (ms)", "P99 TTFT (ms)", "P99 TPOT (ms)",
                          "Paired steps", "Host blocks"), cadence),
        "azure": azure(summary),
        "disjoint": "Excluded *" + ", ".join(sorted(excluded)) + "* due to P3 overlap.\n\n"
                    + azure(summary, excluded),
    }


def render(source):
    for name, text in tables().items():
        start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
        source, count = re.subn(f"{start}.*?{end}", lambda m: f"{start}\n{text}\n{end}",
                                source, flags=re.S)
        if count != 1:
            raise ValueError(f"expected one {name} table in report")
    return source


def audit_archive(folders):
    """Cross-check retained raw directories without populating new benchmark caches."""
    sys.path.insert(0, str(HERE.parents[1] / "python"))
    sys.path.insert(0, str(HERE))
    from ace_compiler.framework import digest
    from economics import evaluate
    from p4_provenance import BASE_OPT, timing_counters

    compiler = "19c368c3419ba1f98267cc7c796aa7909ee5d61a85f4f6c72145b54ab2079149"
    slos = {"cadence": (40_000_000, 3_000_000), "code": (35_000_000, 2_200_000),
            "conv": (22_000_000, 1_500_000)}
    inputs = [
        ("baseline", BASE_OPT, read(HERE / "p4_7b_tp_baseline.json")),
        ("opt", compiler, read(HERE / "p4_7b_tp_opt.json")),
        ("replay", compiler, read(HERE / "p4_cadence_azure_summary.json")["runs"]),
    ]
    output = []
    for folder, (name, ace_opt, rows) in zip(folders, inputs, strict=True):
        requests, max_ns = {}, 0.0
        for tag, row in indexed(rows).items():
            run = folder / "runs" / tag
            manifest = folder / ("bundle_" + row["bundle"]) / "manifest.json"
            if read(manifest)["ace_opt_sha256"] != ace_opt:
                raise ValueError(f"unexpected compiler in {tag}")
            if name == "replay":
                report = read(run / "result.json")
                ttft, tpot = slos[row["suite"].split("_")[0]]
                score = evaluate(report, ttft_ns=ttft, tpot_ns=tpot)
                workload = digest(run / "requests.json")
                if (report["policy"] != row["policy"] or report["bundle_sha256"] != digest(manifest)
                        or report["memory"].get("prefill_slice_layers", 0) != row["slice_k"]
                        or score["requests_sha256"] != workload
                        or requests.setdefault(row["suite"], workload) != workload
                        or score["good_requests"] != row["good_requests"]
                        or not math.isclose(score["goodput_rps"], row["goodput_rps"])
                        or score["elapsed_ns"] / 1e6 != row["elapsed_ms"]):
                    raise ValueError(f"replay mismatch in {tag}")
                run = run / ("gem5-" + row["policy"]) / "gem5"
            raw = read(run / "summary.json")
            if name == "replay":
                time_ok = raw["roi_us"] / 1e3 == row["roi_ms"]
            else:
                expected = [str(row[k]) for k in ("mode", "m", "b", "s_kv", "pos_offset",
                                                   "prefill_threads", "decode_thread", "attn_order",
                                                   "dec_batches")]
                time_ok = raw["roi_us"] == row["roi_2l_us"] and raw["guest_args"] == expected + ["1342177280"]
            metrics = raw["roi_metrics"]
            if (not time_ok or raw["num_cores"] != row["num_cores"] or not raw["private_l2"]
                    or raw["dram"] != "ddr5_4ch" or raw["pim_quantum_divisor"] != 8
                    or raw["roi_us"] != (raw["roi_end_tick"] - raw["roi_begin_tick"]) / 1e6
                    or metrics["host_pkts_blocked_by_pim"] != row["host_blk"]
                    or metrics["dram_read_bytes_total"] / 2**20 != row["dram_rd_mib"]):
                raise ValueError(f"ROI or configuration mismatch in {tag}")
            roi = (run / "stats.txt").read_text(errors="replace").split(
                "---------- Begin Simulation Statistics ----------")[1]
            stats = timing_counters(roi.split("---------- End Simulation Statistics")[0])
            max_ns = max(max_ns, stats["max_quantum_ns"])
        output.append(dict(suite=name, runs=len(rows), max_quantum_ns=max_ns, refresh_misses=0))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--summary", type=Path, help="print the Azure table of a new replay")
    action.add_argument("--raw", nargs=3, type=Path, metavar=("BASE", "OPT", "REPLAY"),
                        help="check archived rows against three retained raw output directories")
    action.add_argument("--check", action="store_true", help="fail on stale archive tables")
    action.add_argument("--write", action="store_true", help="regenerate archive tables")
    args = ap.parse_args()
    if args.raw:
        print(json.dumps(audit_archive(args.raw), indent=2))
        return
    if args.summary:
        print(azure(read(args.summary)))
        return
    report = HERE / "P4_PERF_OPT_RESULTS.md"
    source = report.read_text(encoding="utf-8")
    updated = render(source)
    if args.write:
        report.write_text(updated, encoding="utf-8", newline="\n")
    elif updated != source:
        raise SystemExit("stale P4 tables, run p4_report.py --write")


if __name__ == "__main__":
    main()
