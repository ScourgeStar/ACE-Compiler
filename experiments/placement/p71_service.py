"""Matched K=4 sensitivity analysis of the frozen P7 service projection.

Run with --out FILE to save or --check FILE to recompute an archive.
The two Azure windows have already been used in P7. Results describe a
28-layer analytical replay, even when a 2-layer calibration shape is exact.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import p7_qwen7b_service_eval as p7
import p6_qwen7b_service_eval as p6
from ace_compiler.framework import read, require

HERE, ROOT = p7.HERE, p7.ROOT
INPUTS = ("p7_7b_aw_pim", "p7_7b_joint_cal", "p6_7b_p0_contention_v2",
          "p6_7b_p2_7b_anchors", "p7_lmhead_avx512")
RULES = ("same_mb", "exact", "nearest")
GATE = 128
WIDTH = 4
LAYERS = p7.p3.LAYERS_7B


def capacity():
    cfg = p7.normalize_config(read(p7.p3.QWEN7B_CFG_PATH))
    return p7.deployment.grid_slot_capacity(
        cfg, p7.p4.plan_placement(cfg, "shared"), 32, p7.p3.KV_ROWS,
        generation=p7.p5.MAX_GEN, decode_batch=4, prefill_threads=8,
        tensor_parallel=4, ffn_tensor_parallel=8, pim_lm_head=True,
        prefill_slice_layers=WIDTH)


def calibrate():
    """Use P7 standalone curves and pair both scheduling arms by shape.

    The P7 M64 B4 pos0 constant has no matching single-batch Legacy
    measurement in these inputs. Use the five actual P6 short-context
    pairs instead. Preserve slowdowns when cross takes longer than serial.
    """
    aw, cal, v2, old, head = [read(HERE / f"{name}.json") for name in INPUTS]
    require(len(head["rows"]) == 4 and all(r["mode"] == "pim_4ch" and r["roi_ms"] > 0
            for r in head["rows"]), "invalid full-vocabulary head")
    model = p7.JointP7Model(aw, cal, v2, old, head, mode="serial")
    anchors = {}
    prior = p6.index(v2 + old)
    for m, b in ((64, 1), (64, 2), (64, 3), (32, 4), (16, 4)):
        ser, cross = [p6.cost(prior, f"anc_hyb8p_m{m}_b{b}_s128_{mode}",
                             mode, m=m, b=b)[0] for mode in ("serial", "cross")]
        d = model.decode_28l(b, 128)[0] / 1e9
        require(ser > d > 0, "invalid short-context pair")
        efficiency = (ser - cross) / min(ser - d, d)
        anchors[m, 0, b, 128] = (efficiency, efficiency)

    current = p6.index(aw + cal)
    for tag, row in current.items():
        if row["mode"] != "serial" or row["dec_batches"] != 1:
            continue
        shape = tuple(row[k] for k in ("m", "pos_offset", "b", "s_kv"))
        m, pos, b, kv = shape
        require(pos >= GATE and shape not in anchors, f"unexpected shape {tag}")
        durations = []
        for suffix, mode, phase in (("serial", "serial", 0), ("cross_legacy", "cross", 0),
                                    ("cross_awpim", "cross", 1)):
            key = tag.removesuffix("serial") + suffix
            r = current.get(key, {})
            expected = dict(m=m, pos_offset=pos, b=b, s_kv=kv, mode=mode,
                            placement="shared", grid="2x4+ffn1x8", num_cores=9,
                            dec_batches=1, independent_decode_requests=b, phase_mode=phase,
                            sim_extra=[], refresh_deadline_misses=0, weights="zero-timing",
                            elf_sha256=row["elf_sha256"])
            require(all(r.get(k) == v for k, v in expected.items()), f"mismatched arm {key}")
            durations.append(p7.p4._cost(r)[0])
        ser, legacy, gated = durations
        d = model.decode_28l(b, kv)[0] / 1e9
        require(ser > d > 0, f"invalid timing {tag}")
        anchors[shape] = tuple((ser - t) / min(ser - d, d) for t in (legacy, gated))
    require(len(anchors) == 12 and all(math.isfinite(e) and e <= 1
            for pair in anchors.values() for e in pair), "incomplete or invalid paired grid")
    return model, anchors


def match(anchors, rule, m, pos, b, kv, uniform=True):
    """One choice for both arms, with a hard boundary at the runtime gate."""
    require(rule in RULES, "unknown matching rule")
    key = (m, pos, b, kv)
    if uniform and key in anchors:
        return "exact", anchors[key]
    if rule != "exact":
        choices = [a for a in anchors if (a[1] < GATE) == (pos < GATE)
                   and (rule == "nearest" or (a[0], a[2]) == (m, b))]
        if choices:
            # Normalization follows P7. Tie order cannot depend on the outcome.
            chosen = min(choices, key=lambda a: (
                1.5 * abs(m-a[0])/32 + abs(pos-a[1])/400
                + abs(b-a[2])/2 + abs(kv-a[3])/2000, a))
            label = "context" if (chosen[0], chosen[2]) == (m, b) else "other_mb"
            return label, anchors[chosen]
    return "unsupported", (0., 0.)


def replay(trace, model, anchors, *, arm, rule="same_mb", slots=79, rps=.024,
           slo=(60., .4), events=None):
    """Fixed slices only. Commit both heads at epoch end, after paired work."""
    require(arm in ("serial", "legacy", "aw_pim") and rule in RULES, "invalid policy")
    require(trace and type(slots) is int and slots > 0 and
            all(math.isfinite(v) and v > 0 for v in (rps, *slo)), "invalid workload")
    require(all(math.isfinite(t) and type(p) is int and type(g) is int and
                p > 0 and g > 0 and p+g-1 <= p7.p3.KV_ROWS for t, p, g in trace)
            and all(a[0] <= b[0] for a, b in zip(trace, trace[1:])), "invalid trace or KV size")
    n = len(trace)
    span = trace[-1][0] - trace[0][0]
    scale = n / rps / span if span else 1.
    arrivals = [round((t - trace[0][0]) * scale * 1e9) for t, _, _ in trace]
    ttft, tpot = (round(t * 1e9) for t in slo)
    first, last, produced = [0]*n, [0]*n, [0]*n
    active = {}
    pre = None
    waiting = cursor = now = saved_total = 0
    itls, coverage = [], Counter()
    pre_cost = lru_cache(maxsize=1024)(model.prefill_28l)
    dec_cost = lru_cache(maxsize=16384)(model.decode_28l)
    while waiting < n or active:
        if not active:
            now = max(now, arrivals[waiting])
        if pre is None and waiting < n and arrivals[waiting] <= now and len(active) < slots:
            # ace_queue_offer reuses the smallest free physical slot.
            pre = next(s for s in range(slots) if s not in active)
            active[pre] = waiting
            waiting += 1
            pos = layer = 0
        dec = sorted((s for s in active if s != pre), key=lambda s: (s-cursor) % slots)[:4]
        b = len(dec)
        p_ns = d_ns = saved = heads = 0
        emit = False
        if pre is not None:
            i = active[pre]
            rows = min(64, trace[i][1] - pos)
            p_ns = round(pre_cost(rows, pos)[0] * (WIDTH / LAYERS))
            emit = layer + WIDTH == LAYERS and pos + rows == trace[i][1]
            if emit:
                heads += model.head_cost[1][0]
        if b:
            cursor = (dec[-1]+1) % slots
            contexts = [trace[active[s]][1] + produced[active[s]] - 1 for s in dec]
            kv = sum(contexts)/b
            d_ns = round(dec_cost(b, kv)[0])
            heads += model.head_cost[b][0]
            if pre is not None and arm != "serial":
                m = 16 if rows <= 16 else 32 if rows <= 32 else 64
                label, pair = match(anchors, rule, m, pos, b, kv, min(contexts) == max(contexts))
                coverage[("off_" if pos < GATE else "on_") + label] += 1
                saved = round(pair[int(arm == "aw_pim")] * min(p_ns, d_ns))
                saved_total += saved
        # The P6 partial-slice overhead and both head costs stay outside overlap.
        now += p_ns + d_ns - saved + heads + (p7.p6t.SLICE_OVERHEAD_NS if pre is not None else 0)
        if events is not None:
            events.append(dict(prefill=active.get(pre), slot=pre, first=emit, end_ns=now,
                               pos=pos if pre is not None else None, valid=rows if pre is not None else 0,
                               layer=layer if pre is not None else None, input_kv=contexts if b else [],
                               decode=[active[s] for s in dec], saved_ns=saved, head_ns=heads))
        if pre is not None:
            layer = (layer + WIDTH) % LAYERS
            if layer == 0:
                pos += rows
            if emit:
                first[i] = last[i] = now
                produced[i] = 1
                if trace[i][2] == 1:
                    del active[pre]
                pre = None
        for s in dec:
            j = active[s]
            itls.append(now - last[j])
            last[j] = now
            produced[j] += 1
            if produced[j] == trace[j][2]:
                del active[s]
    require(produced == [g for _, _, g in trace] and len(itls) == sum(produced)-n,
            "token accounting mismatch")
    ttfts = [t-a for t, a in zip(first, arrivals)]
    tpots = [(t-f)/(g-1) for f, t, g in zip(first, last, produced) if g > 1]
    good = sum(t <= ttft and l-f <= (g-1)*tpot for t, l, f, g in zip(ttfts, last, first, produced))

    def p99_ms(values):
        return round(sorted(values)[(99*len(values)-1)//100] / 1e6, 6) if values else None

    return dict(requests=n, good=good, goodput_rps=round(good*1e9/now, 9),
                ttft_p99_ms=p99_ms(ttfts), tpot_p99_ms=p99_ms(tpots), itl_p99_ms=p99_ms(itls),
                saved_ns=saved_total, coverage=dict(coverage))


def evaluate():
    model, anchors = calibrate()
    slots = capacity()
    require(slots == 79, "capacity differs from P7")
    files = [HERE / f"{name}.json" for name in (*INPUTS, "p5_windows")]
    files += [Path(__file__).resolve(), p7.p3.QWEN7B_CFG_PATH, ROOT/"runtime/ace_queue.c",
              ROOT/"include/ace/Runtime/ace_phase.h",
              ROOT/"runtime/ace_inference.c", *(Path(m.__file__).resolve() for m in
              (p6, p7, p7.p3, p7.p4, p7.p5, p7.p6t, p7.deployment))]
    files += [ROOT / f"experiments/traces/AzureLLMInferenceTrace_{k}.csv" for k in p7.RATES_HIGH]
    report = dict(
        version=1, scope="Reused P7 Azure windows, high rates, standard SLOs. Analytical 28-layer estimates.",
        limits=["P6/P7 standalone curves include extrapolation and synthetic B3/B4 points.",
                "Single-batch zero-weight 2L efficiency transferred to 4 Prefill and 28 Decode layers.",
                "M16/M32 P7 pairs use an S,B-matched Decode denominator from M64.",
                "Exact uses padded M and uniform KV. Context uses mean KV. Unsupported pairs save zero.",
                "Each window replays 400 requests at three rates. Counts are repeated trials."],
        slots=slots, slice_layers=WIDTH, gate_pos=GATE,
        slo_seconds={k: list(pair) for k, pair in p7.SLO_STD.items()},
        slice_overhead_ns=p7.p6t.SLICE_OVERHEAD_NS,
        sha256_lf={f.relative_to(ROOT).as_posix(): hashlib.sha256(
            f.read_text(encoding="utf-8").encode()).hexdigest() for f in files},
        anchors=[dict(shape=list(key), legacy=v[0], aw_pim=v[1]) for key, v in sorted(anchors.items())],
        splits={})
    for name, bounds in p7.FRESH_SPLITS.items():
        traces = {k: p7.load_fresh_split(k, *bounds) for k in p7.RATES_HIGH}
        results = report["splits"][name] = {}
        cases = [("serial", "same_mb")] + [(a, r) for r in RULES for a in ("legacy", "aw_pim")]
        for arm, rule in cases:
            runs = [dict(trace=k, rps=r, **replay(traces[k], model, anchors, arm=arm, rule=rule,
                         slots=slots, rps=r, slo=p7.SLO_STD[k])) for k, rates in p7.RATES_HIGH.items()
                    for r in rates]
            coverage = sum((Counter(row.pop("coverage")) for row in runs), Counter())
            key = arm if arm == "serial" else f"{arm}_{rule}"
            results[key] = dict(
                requests=sum(x["requests"] for x in runs), good=sum(x["good"] for x in runs),
                total_saved_s=sum(x["saved_ns"] for x in runs)/1e9,
                worst_ttft_p99_ms=max(x["ttft_p99_ms"] for x in runs),
                worst_tpot_p99_ms=max(x["tpot_p99_ms"] for x in runs),
                worst_itl_p99_ms=max(x["itl_p99_ms"] for x in runs),
                coverage=dict(coverage), runs=runs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = evaluate()
    if args.check:
        require(read(args.check) == result, "P7.1 projection or input fingerprint mismatch")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(result["scope"])
    for split, rows in result["splits"].items():
        for policy, row in rows.items():
            print(f"{split} {policy:18} {row['good']:4}/{row['requests']}  "
                  f"max TTFT99 {row['worst_ttft_p99_ms']/1000:.2f} s  "
                  f"max TPOT99 {row['worst_tpot_p99_ms']:.2f} ms")


if __name__ == "__main__":
    main()
