"""Prioritize actual K4 queue shapes for the next O3 campaign using only P5 train."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import median_low

import p71_service as svc

# Split at the automatic gate and separate longer contexts. The KV band uses
# the longest lane for priority only. Preserve all lane lengths in the output.
POS = (0, 128, 448, 1024, 2048, 4096)
KV = (0, 512, 1024, 2048, 3072, 4096)


def band(edges, x):
    i = bisect_right(edges, x) - 1
    svc.require(0 <= i < len(edges)-1, "out-of-range context")
    return edges[i:i+2]


def shape(event):
    lanes = tuple(event["input_kv"])
    valid, pos = event["valid"], event["pos"]
    svc.require(0 < valid <= 64 and pos % 64 == 0 and pos + valid <= 4096
                and 1 <= len(lanes) == len(event["decode"]) <= 4 and min(lanes) > 0
                and event["prefill"] not in event["decode"], "invalid joint window")
    m = 16 if valid <= 16 else 32 if valid <= 32 else 64
    return (m, len(lanes), band(POS, pos), band(KV, max(lanes))), (pos, valid, event["layer"], lanes)


def representative(points):
    # Pick an observed point near the componentwise medians. Do not synthesize
    # uniform KV lengths for the current single-S calibration driver.
    def features(p):
        return (p[0], p[1], *sorted(p[3]))

    target = tuple(map(median_low, zip(*(features(p) for p in points))))
    return min(points, key=lambda p: (sum(abs(x-y) for x, y in zip(features(p), target)), p))


def evaluate():
    model, anchors = svc.calibrate()
    slots = svc.capacity()
    groups, sources = defaultdict(list), {}
    for kind, rates in svc.p7.RATES_HIGH.items():
        trace, info = svc.p7.p5.load_split(kind, "train")
        svc.require(info["rows_half_open"] == [1200, 1400], "changed training split")
        sources[kind] = dict(rows=info["rows_half_open"], sha256=info["rows_sha256"], rps=list(rates))
        for rate in rates:
            events = []
            svc.replay(trace, model, anchors, arm="serial", slots=slots, rps=rate, events=events)
            for event in events:
                if event["prefill"] is not None and event["decode"]:
                    key, point = shape(event)
                    groups[key].append(point)
    rows = []
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        m, b, pos_band, kv_band = key
        pos, valid, layer, lanes = representative(groups[key])
        rows.append(dict(m=m, batch=b, pos_band=pos_band, max_kv_band=kv_band,
                         occurrences=len(groups[key]), pos=pos, valid=valid, layer=layer,
                         input_kv=lanes, gate=pos >= svc.GATE,
                         uniform_kv=len(set(lanes)) == 1))
    total = sum(r["occurrences"] for r in rows)
    return dict(scope="Proposed measurements only. Serial K4 analytical queue, train rows [1200,1400).",
                slots=slots, sources=sources, windows=total, bins=len(rows),
                nonuniform_kv_windows=sum(len(set(p[3])) > 1 for g in groups.values() for p in g),
                top12_windows=sum(r["occurrences"] for r in rows[:12]), priority=rows[:12])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = json.dumps(evaluate(), indent=2, allow_nan=False)
    if args.check:
        svc.require(svc.read(args.check) == json.loads(result), "training panel changed")
    else:
        print(result)
