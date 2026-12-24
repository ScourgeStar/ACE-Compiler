"""Read-only consistency audit of P7's three two-layer timing archives.

Only make_cases is used from the runner. No simulator, build or cache lookup.
Supply --raw BUILD to check the original receipts and per-channel counters.
"""
import argparse
import configparser
import json
import math
from pathlib import Path
import re

from bench_p7_contention import make_cases

HERE = Path(__file__).resolve().parent
SUITES = {
    "p7_aw_pim": "p7_7b_aw_pim.json",
    "p7_joint_cal": "p7_7b_joint_cal.json",
    "p7_replica_disjoint": "p7_7b_replica_disjoint.json",
}
PHASES = ("norm_us", "qkv_us", "attn_o_us", "reduce_o_us", "ffn_us", "reduce_down_us")
COUNTERS = ("host_blk", "row_conf", "l2_wb", "l2_misses", "refresh_deadline_misses")
METRICS = ("roi_2l_us", "proj_28l_ms", "active_2l_us", "pre_ovlp_2l_us", "pre_ovlp_pct",
           "gate_wait_us", "dram_rd_mib", "dram_wr_mib", "pim_burst_mib", "bus_util_pct",
           "avg_q_lat_ns", "max_quantum_ns", "p_max_min")
# Qwen2.5-7B BF16 projection MACs per token over the two measured layers.
ATTN_MACS = 2 * 3584 * (2 * 3584 + 2 * 512)
FFN_MACS = 2 * 3584 * 3 * 18944


def require(valid, message):
    if not valid:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and 0 <= x < math.inf


def load(directory=HERE):
    return {s: json.loads((directory / f).read_text(encoding="utf-8")) for s, f in SUITES.items()}


def check_row(row, task):
    (_, tag, bundle, place, tp, ftp, _, mode, m, b, kv, pos, cores, pt, dt, db, gate, extra) = task
    p = m if mode != "decode" else 0
    d = b * db if mode != "prefill" else 0
    expected = dict(tag=tag, bundle=bundle, placement=place, grid="2x4+ffn1x8", tp=tp, ffn_tp=ftp,
                    mode=mode, phase_mode=gate, m=m, b=b, s_kv=kv, pos_offset=pos,
                    num_cores=cores, prefill_threads=pt, decode_thread=dt, dec_batches=db,
                    independent_decode_requests=d, weights="zero-timing", sim_extra=list(extra))
    require(set(row) == {*expected, *COUNTERS, *METRICS, "elf_sha256", "provenance_sha256",
                         "per_core_matrix_ops", "p_cycles", "phase_prof"}, f"{tag}: row schema")
    for key, value in expected.items():
        require(type(row[key]) is type(value) and row[key] == value, f"{tag}: unexpected {key}")
    for key in ("elf_sha256", "provenance_sha256"):
        require(isinstance(row[key], str) and re.fullmatch("[a-f0-9]{64}", row[key]),
                f"{tag}: invalid {key}")
    require(all(type(row[k]) is int and row[k] >= 0 for k in COUNTERS)
            and all(number(row[k]) for k in METRICS), f"{tag}: invalid counter or metric")
    require(row["refresh_deadline_misses"] == 0 and 0 < row["bus_util_pct"] <= 100
            and row["avg_q_lat_ns"] > 0 and all(row[k] > 0 and row[k] * (1 << 20) % 64 == 0
                for k in ("dram_rd_mib", "dram_wr_mib")), f"{tag}: DDR traffic or refresh")

    # M16 has only one TP4 attention group. All eight cores still execute the FFN.
    attn_cores = 4 if m == 16 else 8
    matrix = [p * FFN_MACS // 512 // 8 +
              (p * ATTN_MACS // 512 // attn_cores if i < attn_cores else 0) for i in range(8)]
    ops, cycles = row["per_core_matrix_ops"], row["p_cycles"]
    require(ops == matrix + [0] and all(type(x) is int for x in ops), f"{tag}: ACE work")
    require(isinstance(cycles, list) and len(cycles) == 8 and all(number(x) and x > 0 for x in cycles)
            and math.isclose(row["p_max_min"], max(cycles) / min(cycles)), f"{tag}: core cycles")
    # One projection scan per microbatch. Each request reads (kv+1) rows
    # and publishes one row of K and V over both layers (4096 bytes per row).
    burst_bytes = 2 * (ATTN_MACS + FFN_MACS) * db + 4096 * d * (kv + 2) if d else 0
    require(row["pim_burst_mib"] * (1 << 20) == burst_bytes, f"{tag}: PIM bytes")

    roi, active, overlap = (row[k] for k in ("roi_2l_us", "active_2l_us", "pre_ovlp_2l_us"))
    require(roi > 0 and math.isclose(row["proj_28l_ms"], roi * 14 / 1000)
            and 0 <= overlap <= active <= roi and bool(active) == bool(row["max_quantum_ns"]) == bool(d)
            and bool(overlap) == (mode == "cross")
            and math.isclose(row["pre_ovlp_pct"], 100 * overlap / active if active else 0),
            f"{tag}: ROI or overlap accounting")
    t = row["phase_prof"]
    require(isinstance(t, dict) and set(t) == {*PHASES, "prefill_us", "decode_us", "barrier_us"}
            and all(number(v) and v <= roi + .001 for v in t.values())
            and all(bool(t[k]) == bool(p and (k != "attn_o_us" or m > 16))
                    for k in (*PHASES, "prefill_us"))
            and bool(t["decode_us"]) == bool(d) and t["barrier_us"] <= t["prefill_us"]
            and sum(t[k] for k in PHASES) <= t["prefill_us"] + .004
            and (mode == "cross" or t["prefill_us"] + t["decode_us"] <= roi + .001),
            f"{tag}: invalid phase profile")
    require((gate or row["gate_wait_us"] == 0)
            and max(row["gate_wait_us"], active) <= t["decode_us"] + .001, f"{tag}: gate or PIM timing")


def compare(arms):
    serial, legacy, aw = (arms[k] for k in ("serial", "cross_legacy", "cross_awpim"))
    base, old, new = (r["roi_2l_us"] for r in (serial, legacy, aw))
    decode = arms.get("decode")
    # Only identical shapes qualify for a standalone Decode denominator.
    # A serial phase timer excludes driver overhead and is a different metric.
    return dict(
        roi_us={name: row["roi_2l_us"] for name, row in arms.items()},
        aw_vs_legacy_us=old-new, aw_vs_legacy_pct=100*(old-new)/old,
        aw_vs_serial_us=base-new, aw_vs_serial_pct=100*(base-new)/base,
        standalone_decode_hidden_pct=100*(base-new)/decode["roi_2l_us"] if decode else None,
        aw_vs_legacy_blocked_pct=(100*(legacy["host_blk"]-aw["host_blk"])/legacy["host_blk"]
                                  if legacy["host_blk"] else None),
        aw_gate_wait_us=aw["gate_wait_us"], aw_host_blk=aw["host_blk"],
        aw_qkv_dispatch_vs_serial_pct=100*(aw["phase_prof"]["qkv_us"]/serial["phase_prof"]["qkv_us"]-1),
        qkv_includes_attention_and_o=aw["m"] == 16,
        legacy_overlap_pct=legacy["pre_ovlp_pct"], aw_overlap_pct=aw["pre_ovlp_pct"],
        aw_vs_legacy_host_mib_delta=sum(aw[k]-legacy[k] for k in ("dram_rd_mib", "dram_wr_mib")),
    )


def audit(archives):
    require(set(archives) == set(SUITES), "incomplete or unexpected suite")
    groups, elfs, sources = {}, {}, {}
    for suite, rows in archives.items():
        pending = {task[1]: task for task in make_cases(HERE, suite)}
        require(isinstance(rows, list), f"{suite}: expected list")
        for row in rows:
            tag = row.get("tag") if isinstance(row, dict) else None
            require(isinstance(tag, str) and tag in pending, f"{suite}: duplicate or unknown tag {tag}")
            task = pending.pop(tag)
            check_row(row, task)
            require(elfs.setdefault(row["bundle"], row["elf_sha256"]) == row["elf_sha256"],
                    f"{tag}: inconsistent ELF across bundle")
            require(sources.setdefault(suite, row["provenance_sha256"]) == row["provenance_sha256"],
                    f"{tag}: inconsistent suite provenance")
            shape = (row["m"], row["pos_offset"], row["b"], row["s_kv"], row["dec_batches"])
            arms = groups.setdefault(shape, {})
            arm = row["mode"]
            if row["placement"] != "shared":
                arm = row["placement"]
            elif arm == "cross":
                arm = "cross_" + tag.split("_cross_")[1]
            require(arm not in arms, f"{tag}: duplicate shape and arm")
            arms[arm] = row
        require(not pending, f"{suite}: missing {sorted(pending)}")
    pairs = {}
    for shape, arms in sorted(groups.items()):
        label = "M%d_pos%d_B%d_S%d_db%d" % shape
        require({"serial", "cross_legacy", "cross_awpim", "cross_drb"} <= arms.keys(),
                f"{label}: incomplete comparison")
        require(len({a["provenance_sha256"] for a in arms.values()}) == 1,
                f"{label}: mixed provenance")
        pairs[label] = compare(arms)
    return dict(scope="Two-layer zero-weight gem5 O3 summaries. No raw receipts, per-channel DDR "
                      "verification, real-weight accuracy or end-to-end serving measurement.",
                rows=sum(map(len, archives.values())), provenance=sources, elf=elfs, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=HERE)
    parser.add_argument("--raw", type=Path, help="read original experiment directories under BUILD")
    parser.add_argument("--json", action="store_true", help="write the report to stdout")
    args = parser.parse_args()
    try:
        archives = load(args.archives)
        report = audit(archives)
        if args.raw:
            from p71_raw import verify
            report["raw"] = verify(args.raw, archives, ATTN_MACS + FFN_MACS)
            report["scope"] = ("Two-layer zero-weight gem5 O3 timing, checked against raw receipts. "
                               "No real-weight accuracy or end-to-end serving measurement.")
    except (ValueError, OSError, KeyError, configparser.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    pairs = report["pairs"]
    print(report["scope"])
    if "raw" in report:
        raw = report["raw"]
        print(f'{len(raw["runs"])} run receipts, {raw["bundles"]} bundles, '
              f'{4*len(raw["runs"])} DDR channel checks, zero refresh misses. '
              f'Dirty source tree recorded: {any(s["dirty"] for s in raw["sources"].values())}.')
    wins = sum(p["aw_vs_legacy_us"] > 0 for p in pairs.values())
    print(f'{report["rows"]} rows, {len(set(report["provenance"].values()))} provenance hashes, '
          f'AW faster than Legacy on {wins}/{len(pairs)} shapes. Positive savings favor AW.')
    print("shape                         vs Legacy   vs Serial  hidden*   QKV vs Serial")
    for label, p in pairs.items():
        hidden = p["standalone_decode_hidden_pct"]
        fraction = "n/a" if hidden is None else f"{hidden:.2f}%"
        suffix = " (includes attention + O)" if p["qkv_includes_attention_and_o"] else ""
        print(f'{label:30} {p["aw_vs_legacy_pct"]:+7.2f}%   {p["aw_vs_serial_pct"]:+7.2f}% '
              f'{fraction:>8} {p["aw_qkv_dispatch_vs_serial_pct"]:+9.2f}%{suffix}')
    print("* (Serial - AW) / standalone Decode, only for an identical shape.")


if __name__ == "__main__":
    main()
