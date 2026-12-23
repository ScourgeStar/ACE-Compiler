"""Evaluate historical layer-cost transfer without fitting to the new O3 timings."""
import argparse
from collections import Counter
from pathlib import Path

import p61_head_sensitivity as heads
import p61_pairs as pairs
from p61_head_sensitivity import p6, read, require, fingerprint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "p61_transfer.json"
MODES = ("prefill", "decode", "serial", "cross")


def contexts(trace, events):
    """Reconstruct K4 coordinates from the queue's public per-epoch events."""
    seen = Counter()
    outputs = [0] * len(trace)
    prompt = pos = layer = 0
    for event in events:
        dec, width = event["decode"], event["width"]
        require(width in (0, 4) and len(dec) == len(set(dec)) and
                all(0 <= i < prompt and 0 < outputs[i] < trace[i][2] for i in dec),
                "invalid K4 dispatch or Decode ownership")
        if width:
            rows = min(64, trace[prompt][1] - pos)
            m = 16 if rows <= 16 else 32 if rows <= 32 else 64
            if dec:
                kv = sum(trace[i][1] + outputs[i] - 1 for i in dec)
                seen[m, pos, len(dec), kv / len(dec)] += 1
            layer += width
            if layer == 28:
                pos += rows
                layer = 0
        require(event["first"] == (prompt < len(trace) and pos == trace[prompt][1]),
                "incorrect prompt completion")
        if event["first"]:
            outputs[prompt] = 1
            prompt += 1
            pos = 0
        for i in dec:
            outputs[i] += 1
    require(outputs == [r[2] for r in trace], "incomplete service replay")
    return seen


def coverage(system, group, targets):
    counts = Counter()
    for ref in group["splits"]:
        kind = ref["trace"].removeprefix("azure_")
        trace = p6.p5.load_split(kind, "holdout")[0]
        ttft, tpot = p6.SLO[kind]
        events = []
        r = p6.p6t.simulate_service(trace, system, slots=79, offered_rps=ref["rps"],
                                    ttft_slo_s=ttft, tpot_slo_s=tpot, events=events)
        obs = contexts(trace, events)
        require(sum(obs.values()) == r["paired_batches"] and ref["good"] == r["good_requests"] and
                ref["output_tok_s"] == r["total_tok_s"] and
                all(ref[k] == r[k] for k in ("head_ns", "ttft_p99_ms", "tpot_p99_ms", "itl_p99_ms")),
                "K4 replay differs from the measured-head sensitivity")
        counts.update(obs)
    return dict(pairs=sum(counts.values()), exact_by_shape={k: counts[v] for k, v in targets.items()},
                exact=sum(counts[v] for v in targets.values()),
                ignoring_kv={k: sum(n for key, n in counts.items() if key[:3] == v[:3])
                             for k, v in targets.items()})


def transfer(model, coords, actual):
    """Project a two-layer pair only. Exclude all sampling and service overheads."""
    m, pos, b, kv = coords
    pre = model.prefill(m, pos)[0] / p6.p4.SEC
    dec = model.decode(b, b*(kv+1))[0] / p6.p4.SEC
    source, saved = model.credit(0, 2, pre, dec, m, pos, b, b*(kv+1))
    predicted = dict(prefill=pre, decode=dec, serial=pre+dec, cross=pre+dec-saved)
    return dict(context=coords, credit=source, projected_us=predicted, measured_us=actual,
                error_pct={k: 100*(predicted[k]/actual[k]-1) for k in MODES},
                projected_saving_us=saved, measured_saving_us=actual["serial"]-actual["cross"])


def evaluate(data):
    pairs.check(data)
    old = heads.baseline()
    head = read(heads.HEAD)
    sensitivity = read(heads.OUT)
    require(fingerprint(old) == sensitivity["p6_service_sha256"] and
            fingerprint(head["rows"]) == sensitivity["head_rows_sha256"], "wrong replay archives")
    systems, _ = p6.build_p6_systems()
    system = dict(systems["p6_hyb8p_k4_crs"], head_cost=heads.measured_costs(head["rows"]))
    model = p6.p6t.Projection(system)
    targets, estimates = {}, {}
    for name in sorted(data["pairs"]):
        rows = {mode: data["rows"][name+"_"+mode] for mode in MODES}
        m, b, kv, pos = map(int, rows["cross"]["guest_args"][1:5])
        targets[name] = [m, pos, b, kv]
        estimates[name] = transfer(model, targets[name], {k: v["roi_2l_us"] for k, v in rows.items()})
    return dict(version=1, pairs_sha256=data["sha256"], sensitivity_sha256=fingerprint(sensitivity),
                context_order=["padded_m", "prefill_position", "batch", "mean_input_kv"],
                scope="Historical two-layer predictions vs zero-weight O3. K4 coverage counts "
                      "coordinates only, regardless of slice depth. No changes to service costs.",
                estimates=estimates,
                coverage={k: coverage(system, sensitivity[k]["p6_hyb8p_k4"],
                                      {n: tuple(c) for n, c in targets.items()}) for k in heads.LOADS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=ROOT / "p61_pairs.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", nargs="?", type=Path, const=OUT)
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = evaluate(read(args.timings))
    if args.out:
        pairs.save(args.out, report)
    else:
        require(report == read(args.check), "transfer report differs from replay")
    for k, v in report["coverage"].items():
        print(k, v["exact"], "matching coordinates out of", v["pairs"])
