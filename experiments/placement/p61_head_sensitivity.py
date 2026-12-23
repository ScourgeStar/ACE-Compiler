"""Replace only the historical P6 PIM head table with four P6.1 O3 measurements.

All layer costs, capacity assumptions, controller settings, and trace splits
stay fixed. The replay recomputes the schedule under each new head latency.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import p6_qwen7b_service_eval as p6
from ace_compiler.framework import read, require
from p4_provenance import fingerprint

HERE = Path(__file__).resolve().parent
HEAD = HERE / "p61_head.json"
OUT = HERE / "p61_head_sensitivity.json"
POLICIES = ("p6_hyb8p_ser", "p6_hyb8p_k4", "p6_hyb8p_dyn4", "p6_hyb8p_dyn")
LOADS = ("holdout_1200_p5_rates", "holdout_1200_stress_rates")


def measured_costs(rows):
    """Require all four batches. Use the whole ROI and both traffic counters."""
    require(isinstance(rows, list) and len(rows) == 4, "four PIM head measurements required")
    costs = {}
    for row in rows:
        b = row["batch"]
        require(type(b) is int and 1 <= b <= 4 and b not in costs and
                row["tag"] == f"lmhead_pim_4ch_b{b}" and row["mode"] == "pim_4ch" and
                row["threads"] == row["cores"] == 1 and row["weights"] == "zero-timing"
                and row["refresh_deadline_misses"] == 0, "invalid PIM head measurement")
        ns = round(p6.p4._metric(row, "roi_ms") * 1e6)
        host = p6.p4._metric(row, "dram_rd_mib") * 2**20
        pim = p6.p4._metric(row, "pim_burst_mib") * 2**20
        require(ns > 0 and host > 0 and pim == 152064 * 3584 * 2, "wrong full-vocabulary head cost")
        costs[b] = (ns, host / 1e9, pim / 1e9)
    require(len({(r["elf_sha256"], r["provenance_sha256"]) for r in rows}) == 1,
            "mixed PIM head experiments")
    return costs


def baseline():
    archive = read(p6.ARCHIVE)
    require(archive["version"] == 2, "expected the corrected P6 service archive")
    for path, digest in archive["meta"]["sha256_lf"].items():
        content = (p6.ROOT / path).read_text(encoding="utf-8").encode()
        require(hashlib.sha256(content).hexdigest() == digest, f"P6 input changed {path}")
    return archive


def evaluate():
    import p61_head

    source = read(HEAD)
    p61_head.check(source)
    costs = measured_costs(source["rows"])
    old = baseline()
    systems, _ = p6.build_p6_systems()
    policies = {sid: (key, dyn) for sid, key, dyn, _ in p6.POLICIES}
    controls = old["meta"]["head_costs"]["pim_4ch"]
    changes = {}
    for b in range(1, 5):
        previous = controls[str(b)][0]
        ns = costs[b][0]
        changes[str(b)] = dict(p6_ns=previous, p61_ns=ns, change_ns=ns-previous,
                               change_pct=round(100*(ns-previous)/previous, 4))

    traces = {kind: p6.p5.load_split(kind, "holdout")[0] for kind in p6.SLO}

    @lru_cache(maxsize=None)
    def run(sid, slots, kind, rate):
        key, dynamic = policies[sid]
        system = dict(systems[key], head_cost=costs)
        require(system["head_backend"] == "pim_4ch" and slots == 79, "unexpected service baseline")
        ttft, tpot = p6.SLO[kind]
        return p6.p6t.simulate_service(
            traces[kind], system, slots=slots, mem_gib=32, dynamic=dynamic, offered_rps=rate,
            k_coarse=system.get("k_coarse", 7), ttft_slo_s=ttft, tpot_slo_s=tpot)

    def compare(base, sid):
        updated = []
        for ref in base["splits"]:
            kind = ref["trace"].removeprefix("azure_")
            r = run(sid, base["slots"], kind, ref["rps"])
            require(r["output_tokens"] == sum(g for _, _, g in traces[kind]), "incomplete decoding")
            updated.append(dict(trace=ref["trace"], rps=ref["rps"], good=r["good_requests"],
                                delta_good=r["good_requests"] - ref["good"],
                                ttft_p99_ms=r["ttft_p99_ms"], tpot_p99_ms=r["tpot_p99_ms"],
                                itl_p99_ms=r["itl_p99_ms"], output_tok_s=r["total_tok_s"],
                                output_tok_per_j=r["total_tok_per_j"], head_ns=r["head_ns"],
                                delta_head_ns=r["head_ns"] - ref["head_ns"]))
        good = sum(r["good"] for r in updated)
        change = good - base["good_of_1200"]
        require(len(updated) == 6 and change == sum(r["delta_good"] for r in updated),
                "inconsistent reference totals")
        return dict(good_of_1200=good, delta_good=change,
                    delta_head_ns=sum(r["delta_head_ns"] for r in updated),
                    worst_ttft_p99_ms=max(r["ttft_p99_ms"] for r in updated),
                    worst_tpot_p99_ms=max(r["tpot_p99_ms"] for r in updated),
                    worst_itl_p99_ms=max(r["itl_p99_ms"] for r in updated), splits=updated)

    return dict(version=1, kind="analytical_head_sensitivity",
                scope="Historical P6 layer estimates with P6.1 1-core PIM head ROIs at B1-B4, no head interpolation.",
                limits="Separate zero-weight head fixture. Each group replays 400 Azure records at three rates.",
                head_rows_sha256=fingerprint(source["rows"]), p6_service_sha256=fingerprint(old),
                head_roi=changes,
                **{group: {sid: compare(old[group][sid], sid) for sid in POLICIES} for group in LOADS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path, nargs="?", const=OUT)
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = evaluate()
    if args.check:
        require(report == read(args.check), "head sensitivity archive differs from recomputed replay")
        print("P6.1 head sensitivity verified")
    else:
        path = args.out or OUT
        require(path.resolve() not in {HEAD.resolve(), p6.ARCHIVE.resolve()}, "cannot overwrite an input")
        path.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    for group in LOADS:
        for sid, row in report[group].items():
            print(group, sid, row["good_of_1200"], row["delta_good"], row["worst_tpot_p99_ms"])


if __name__ == "__main__":
    main()
