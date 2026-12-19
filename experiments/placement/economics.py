"""SLO goodput and explicitly parameterized cost/energy for gem5 replay."""
import argparse
import json
import math
from pathlib import Path
import sys


def _check(cond, text):
    if not cond:
        raise ValueError(text)


def _valid_counts(*values):
    return all(type(v) is int and v >= 0 for v in values)


def _estimate(rates, quantities):
    _check(rates.keys() == quantities.keys(), f"expected {sorted(quantities)}")
    _check(all(type(v) in (int, float) and 0 <= v and math.isfinite(v)
               for v in rates.values()), "invalid price or energy coefficient")
    parts = {k: rates[k]*v for k, v in quantities.items()}
    total = sum(parts.values())
    _check(0 < total and math.isfinite(total), "invalid total estimate")
    return dict(assumptions=dict(rates), components=parts, total=total)


def evaluate(report, *, ttft_ns, tpot_ns, roi=None, pim_channels=None, prices=None, energy=None):
    """Evaluate one audited replay() result. SLO bounds are inclusive.

    roi is the output of experiments/calibration/roi.measure. Rates are
    optional, each complete set using one consistent cost unit or SI units.
    """
    _check(report["clock"] == report["engine"] == "gem5", "expected gem5 replay")
    rows, device = report["requests"], report["device"]
    elapsed = report["execution"]["elapsed_ns"]
    ticks = device["roi_end_tick"] - device["roi_begin_tick"]
    gib = report["memory"]["memory_gib"]
    _check(_valid_counts(ttft_ns, tpot_ns, elapsed, ticks, gib) and gib and
           0 < elapsed*1000 <= ticks and elapsed == report["metrics"]["elapsed_ns"],
           "invalid SLO, memory or replay window")
    good = tokens = cancelled = emitted = 0
    _check(rows and len({r["id"] for r in rows}) == len(rows), "empty or repeated requests")
    for row in rows:
        times, arrival, finish = row["token_ns"], row["arrival_ns"], row["finish_ns"]
        _check(_valid_counts(arrival, finish, *times) and arrival <= finish <= elapsed and
               len(times) == len(row["token_ids"]) and
               (not times or arrival <= times[0] <= times[-1] <= finish) and
               all(a <= b for a, b in zip(times, times[1:])), "invalid token timeline")
        emitted += len(times)
        if row["finish_reason"] == "cancelled":
            cancelled += 1
            continue
        _check(row["finish_reason"] in ("length", "eos") and times and times[-1] == finish,
               "invalid completion")
        # A one-token completion only has a TTFT constraint.
        if times[0]-arrival <= ttft_ns and times[-1]-times[0] <= tpot_ns*(len(times)-1):
            good += 1
            tokens += len(times)
    _check((len(rows), cancelled, emitted) == tuple(report["metrics"][k] for k in
           ("total", "cancelled", "output_tokens")), "request totals disagree with replay")
    channels = device["channels"]
    active = sum(c["MacOps"] > 0 for c in channels)
    _check(channels and sum(c["MacOps"] for c in channels) == device["pim_macs"]
           and all(c["RefreshDeadlineMisses"] == 0 for c in channels), "invalid PIM counters")
    if prices is not None or energy is not None or pim_channels is not None:
        _check(_valid_counts(pim_channels) and active <= pim_channels <= len(channels),
               "specify installed PIM channels, including any idle ones")
    traffic = dict(pim_macs=device["pim_macs"],
                   pim_dq_B=sum(c["DqTransferBytes"] for c in channels),
                   pim_burst_B=device.get("detail_counters", {}).get("pimBurstBytes"))
    if roi is not None:
        _check(roi["ticks"] == ticks and len(roi["traffic"]) == len(channels) and
               roi["matrix_ops"] == device["matrix_ops"] and
               roi.get("config", {}).get("ticks_per_s", 10**12) == 10**12,
               "ROI counters disagree with replay")
        for kind in ("dram_read_B", "dram_write_B"):
            traffic[kind] = sum(c[kind] for c in roi["traffic"])
    _check(_valid_counts(*(n for n in traffic.values() if n is not None)), "invalid traffic")
    rps = good*1e9/elapsed
    result = dict(model=report["model"], source=report["source"],
                  requests_sha256=report["requests_sha256"], simulator_sha256=report["simulator_sha256"],
                  ttft_ns=ttft_ns, tpot_ns=tpot_ns, memory_gib=gib,
                  channels=len(channels), installed_pim_channels=pim_channels,
                  elapsed_ns=elapsed, roi_ticks=ticks, traffic=traffic,
                  total=len(rows), cancelled=cancelled, good_requests=good, good_tokens=tokens,
                  goodput_rps=rps, goodput_tokens_per_s=tokens*1e9/elapsed,
                  goodput_rps_per_gib=rps/gib, estimated_cost=None, estimated_energy_j=None)
    if prices is not None:
        cost = _estimate(prices, dict(cpu=1, dram_per_gib=gib, pim_per_channel=pim_channels))
        cost.update(goodput_rps_per_unit=rps/cost["total"])
        result["estimated_cost"] = cost
    if energy is not None:
        _check(roi is not None and traffic["pim_burst_B"] is not None,
               "energy requires physical DRAM burst counters and detailed PIM")
        seconds = ticks/1e12
        joules = _estimate(energy, dict(
            cpu_w=seconds, dram_w_per_gib=gib*seconds, pim_w_per_channel=pim_channels*seconds,
            dram_pj_per_byte=(traffic["dram_read_B"]+traffic["dram_write_B"])*1e-12,
            pim_burst_pj_per_byte=traffic["pim_burst_B"]*1e-12,
            pim_dq_pj_per_byte=traffic["pim_dq_B"]*1e-12,
            pim_pj_per_mac=traffic["pim_macs"]*1e-12))
        joules.update(good_tokens_per_j=tokens/joules["total"],
                      j_per_good_request=joules["total"]/good if good else None)
        result["estimated_energy_j"] = joules
    return result


def compare(base, candidate):
    """Cost ceiling at equal good requests/s per cost unit. No division by zero."""
    for key in ("model", "source", "requests_sha256", "ttft_ns", "tpot_ns"):
        _check(base[key] == candidate[key], f"mismatched {key}")
    rps = base["goodput_rps"]
    ratio = candidate["goodput_rps"]/rps if rps else None
    ceiling = delta = None
    if ratio is not None and base["estimated_cost"] is not None:
        ceiling = base["estimated_cost"]["total"]*ratio
        if candidate["estimated_cost"] is not None:
            delta = ceiling-candidate["estimated_cost"]["total"]
    installed = [row["installed_pim_channels"] for row in (base, candidate)]
    return dict(equal_capacity_channels=all(base[k] == candidate[k] for k in ("memory_gib", "channels")),
                equal_installed_pim_channels=None if None in installed else installed[0] == installed[1],
                same_simulator=base["simulator_sha256"] == candidate["simulator_sha256"],
                goodput_delta_rps=candidate["goodput_rps"]-rps, break_even_cost_ratio=ratio,
                break_even_candidate_cost=ceiling, candidate_cost_headroom=delta)


def load_replay(path):
    """Use the raw counters alongside result.json if the run directory is available."""
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    raw = path.parent / ("gem5-" + report["policy"]) / "gem5"
    if not raw.is_dir():
        return report, None
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from experiments.calibration.roi import measure
    finally:
        sys.path.pop(0)
    summary = json.loads((raw/"summary.json").read_text(encoding="utf-8"))
    _check(summary["mem_bytes"] == (report["memory"]["memory_gib"] << 30) and
           summary["guest_metrics"]["elapsed_ns"] == report["execution"]["elapsed_ns"] and
           all(summary[k] == report["device"][k] for k in ("roi_begin_tick", "roi_end_tick")) and
           summary.get("detail_counters", {}) == report["device"].get("detail_counters", {}),
           "wrong replay directory or inconsistent summary")
    return report, measure(raw, len(report["device"]["channels"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--ttft-ns", required=True, type=int)
    parser.add_argument("--tpot-ns", required=True, type=int)
    parser.add_argument("--scenarios", type=Path, help="JSON list of coefficient sets")
    args = parser.parse_args()
    scenarios = json.loads(args.scenarios.read_text(encoding="utf-8")) if args.scenarios else [{}]
    _check(isinstance(scenarios, list) and scenarios, "expected nonempty scenario list")
    runs = {"candidate": load_replay(args.result)}
    if args.baseline:
        runs["base"] = load_replay(args.baseline)
    output = []
    for scenario in scenarios:
        _check(scenario.keys() <= runs.keys(), "unexpected scenario label")
        row = {k: evaluate(report, ttft_ns=args.ttft_ns, tpot_ns=args.tpot_ns,
                           roi=roi, **scenario.get(k, {})) for k, (report, roi) in runs.items()}
        if args.baseline:
            row["comparison"] = compare(row["base"], row["candidate"])
        output.append(row)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
