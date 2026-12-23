"""P6 analytical replay for fixed and feedback-controlled Prefill slicing.

The optional CLI reruns the historical P5 grid search with one common CPU
sampling model. See p6_qwen7b_service_eval.py for the P6 Hybrid calibration.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
import p4_qwen7b_azure_eval as p4
import p5_trace_tuning as p5

LAYERS = p4.LAYERS_7B
NS = 10**9
SLICE_OVERHEAD_NS = 200_000   # P6 sensitivity assumption for each partial slice


class Cadence:
    """Integer-ns mirror of tools/ace-run/cadence.h, checked step by step in CI."""

    def __init__(self):
        self.pre_1l_ns = 0
        self.dec_ns = 0

    def width(self, layers, fine, coarse, ndec, age, wait, tpot, ttft):
        if not ndec:
            return layers
        if not fine <= coarse <= layers:
            coarse = layers
        budget = tpot - age - (self.dec_ns or tpot // 4)
        if age * 2 >= tpot or budget <= 0:
            return fine
        if ttft and wait * 10 < ttft * 7:
            budget -= tpot // 10
            if budget <= 0:
                return fine
        return min(coarse, max(fine, budget // self.pre_1l_ns)) if self.pre_1l_ns else coarse

    def observe(self, duration, layers, ndec):
        def ema(old, sample):
            return (3 * old + sample) // 4 if old else sample
        if layers:
            self.pre_1l_ns = ema(self.pre_1l_ns, max(1, duration // layers))
            if ndec and not self.dec_ns:
                self.dec_ns = duration // 2
        elif ndec:
            self.dec_ns = ema(self.dec_ns, duration)


def head_costs(rows):
    """One complete profiling ROI per call, including embedding, norm and argmax.

    Units are ns and decimal GB. A CPU call consumes a single request. The PIM
    model interpolates any missing interior batch sizes between measured neighbors.
    """
    table = {}
    for r in rows:
        mode, b = r["mode"], r["batch"]
        if mode not in ("cpu_1c", "pim_4ch"):
            continue
        if (mode, b) in table or b not in ((1,) if mode == "cpu_1c" else (1, 2, 3, 4)):
            raise ValueError("unexpected or duplicate lm_head timing")
        ns = round(p4._metric(r, "roi_ms") * 1e6)
        if ns <= 0:
            raise ValueError("missing lm_head time")
        table[mode, b] = (ns, p4._metric(r, "dram_rd_mib") * 2**20 / NS,
                          p4._metric(r, "pim_burst_mib") * 2**20 / NS)
    if not {("cpu_1c", 1), ("pim_4ch", 1), ("pim_4ch", 4)} <= table.keys():
        raise ValueError("incomplete lm_head calibration")
    for b in (2, 3, 4):
        table["cpu_1c", b] = tuple(v * b for v in table["cpu_1c", 1])
    measured = sorted(b for mode, b in table if mode == "pim_4ch")
    for left, right in zip(measured, measured[1:]):
        lo, hi = table["pim_4ch", left], table["pim_4ch", right]
        if lo[0] > hi[0]:
            raise ValueError("reversed lm_head batch latency")
        for b in range(left+1, right):
            ns, host, pim = (x + (y-x)*(b-left)/(right-left) for x, y in zip(lo, hi))
            table["pim_4ch", b] = (round(ns), host, pim)
    return {mode: {b: table[mode, b] for b in range(1, 5)} for mode in ("cpu_1c", "pim_4ch")}


class Projection(p4.Projection):
    """Use P4 interpolation and legal pool windows with P6-specific traffic."""

    def prefill(self, rows, pos):
        if not self.s.get("ffn_tensor_parallel"):
            return super().prefill(rows, pos)
        # Hybrid streams FFN once. Preserve measured reads at each anchor
        # instead of imposing the old two-copy lower bound on every matrix.
        m = 16 if rows <= 16 else 32 if rows <= 32 else 64
        return p4._lookup(self.curves[m], pos)

    def credit(self, begin, end, pre, dec, rows, pos, batch, kv_sum):
        if not self.s.get("ffn_tensor_parallel"):
            # P4 precomputes only fixed-width windows. A dynamic shared
            # slice can always pair its whole duration with one Decode.
            if self.plan is None:
                self.windows.setdefault((begin, end), [(1.0, 1.0)])
            paired, saved = super().overlap(begin, end, pre, dec, rows, pos, batch, kv_sum)
            return ("historical" if paired else "disjoint-unavailable"), saved

        # Single-RB permits context transfer only within an observed M/B.
        # Dual-RB is an optimistic hardware sensitivity, with no B4 -> B1-3
        # transfer or extrapolation beyond its measured context interval.
        m = 16 if rows <= 16 else 32 if rows <= 32 else 64
        kv = kv_sum / batch - 1
        dual = self.s.get("dual_efficiency", {})
        if (m, batch) in dual and pos == 0 and 128 <= kv <= 2048:
            eff, = p4._lookup(dual[m, batch], kv)
            return "dual", min(pre, dec) * eff
        for am, ap, ab, akv, eff in self.s["overlap"]:
            if (m, batch) == (am, ab):
                if self.s.get("same_context") and (pos, kv) != (ap, akv):
                    return "unmeasured", 0
                return ("single-exact" if (pos, kv) == (ap, akv) else "single-context-proxy",
                        min(pre, dec) * eff)
        return "unmeasured", 0


def simulate_service(trace_rows, scfg, *, slots, mem_gib=32, decode_batch=4,
                     offered_rps=0.024, ttft_slo_s=60.0, tpot_slo_s=0.400,
                     dynamic=False, k_fine=2, k_coarse=7,
                     slice_overhead_ns=SLICE_OVERHEAD_NS, events=None):
    """One Prefill request and a round-robin batch of distinct ready decoders.

    Epochs finish after both sampling operations. Only layer work can overlap.
    Times are integer ns after scaling Azure arrivals to the specified rate.
    """
    if (not trace_rows or not 1 <= decode_batch <= 4 or not 0 <= scfg["slice_k"] <= LAYERS
            or scfg["policy"] not in ("serial", "cross") or slots < 0
            or not all(math.isfinite(x) and x > 0 for x in (offered_rps, ttft_slo_s, tpot_slo_s))
            or type(slice_overhead_ns) is not int or slice_overhead_ns < 0
            or (dynamic and (not 1 <= k_fine <= k_coarse <= LAYERS or scfg["group_size"]))):
        raise ValueError("unsupported service configuration")
    if not slots:
        return dict(oom=True, good_requests=0, slo_attainment_pct=0, goodput_rps=0,
                    total_tok_s=0, total_tok_per_j=0, ttft_p50_ms=None, ttft_p99_ms=None,
                    tpot_p50_ms=None, tpot_p99_ms=None, itl_p99_ms=None)
    n = len(trace_rows)
    t0 = trace_rows[0][0]
    span = trace_rows[-1][0] - t0
    scale = n * NS / (offered_rps * span) if span > 0 else 1
    arrivals = [round((t - t0) * scale) for t, _, _ in trace_rows]
    if (arrivals != sorted(arrivals) or
            any(c <= 0 or g <= 0 or c+g-1 > p4.p3.KV_ROWS for _, c, g in trace_rows)):
        raise ValueError("invalid arrival or KV reservation")
    model = Projection(scfg)
    controller = Cadence()
    ttft, tpot = round(ttft_slo_s * NS), round(tpot_slo_s * NS)
    waiting = cursor = now = 0
    active = {}  # physical slot -> request index
    pslot = None
    produced = [0] * n
    first = [0] * n
    last = [0] * n
    itls = []
    head = scfg["head_cost"]
    widths, batches, coverage = Counter(), Counter(), Counter()
    host_gb = pim_gb = 0.0
    head_ns = saved_ns = padded = overhead_ns = sampled = 0
    while waiting < n or active:
        if not active:
            now = max(now, arrivals[waiting])
        if pslot is None and waiting < n and arrivals[waiting] <= now and len(active) < slots:
            pslot = next(i for i in range(slots) if i not in active)
            active[pslot] = waiting
            waiting += 1
            pos = begin = 0
        ready = [s for s in active if s != pslot]
        decoders = sorted(ready, key=lambda s: (s - cursor) % slots)[:decode_batch]
        b = len(decoders)
        pre = dec = saved = width = 0
        emit = False
        if pslot is not None:
            pi = active[pslot]
            length = trace_rows[pi][1]
            rows = min(64, length-pos)
            k = scfg["slice_k"] or LAYERS
            if dynamic:
                age = max((now-last[active[s]] for s in ready), default=0)
                k = controller.width(LAYERS, k_fine, k_coarse, len(ready), age,
                                     now-arrivals[pi], tpot, ttft)
            width = min(k, LAYERS-begin)
            end = begin+width
            widths[width] += 1
            sec, host = model.prefill(rows, pos)
            pre = round(sec * NS * width / LAYERS)
            host_gb += host * width / LAYERS
            if end == LAYERS:
                padded += 16 if rows <= 16 else 32 if rows <= 32 else 64
                emit = pos+rows == length

        if b:
            cursor = (decoders[-1]+1) % slots
            kv_sum = sum(trace_rows[active[s]][1] + produced[active[s]] for s in decoders)
            sec, host, pim = model.decode(b, kv_sum)
            dec = round(sec * NS)
            host_gb += host
            pim_gb += pim
            if width and scfg["policy"] == "cross":
                kind, saved = model.credit(begin, end, pre, dec, rows, pos, b, kv_sum)
                saved = round(saved)
                if saved > min(pre, dec):
                    raise ValueError("invalid overlap duration")
                saved_ns += saved
                coverage[kind] += 1
                batches[b] += 1

        # Separate first-token and Decode heads. The profiling ROI already
        # includes one embedding lookup and one final RMSNorm per token.
        duration = pre + dec - saved
        if 0 < width < LAYERS:
            duration += slice_overhead_ns
            overhead_ns += slice_overhead_ns
        for size in (int(emit), b):
            if size:
                ns, host, pim = head[size]
                duration += ns
                head_ns += ns
                sampled += size
                host_gb += host
                pim_gb += pim
        if dynamic:
            controller.observe(duration, width, b)
        if events is not None:
            events.append(dict(start=now, end=now+duration, width=width, first=emit,
                               decode=[active[s] for s in decoders], saved_ns=saved))
        now += duration
        if width:
            begin = end
            if begin == LAYERS:
                begin = 0
                pos += rows
                if emit:
                    produced[pi] = 1
                    first[pi] = last[pi] = now
                    if trace_rows[pi][2] == 1:
                        del active[pslot]
                    pslot = None
        for s in decoders:
            i = active[s]
            itls.append(now-last[i])
            produced[i] += 1
            last[i] = now
            if produced[i] == trace_rows[i][2]:
                del active[s]

    model.prefill.cache_clear()
    model.decode.cache_clear()
    if produced != [g for _, _, g in trace_rows] or sampled != sum(produced):
        raise ValueError("incomplete decoding or head accounting")

    ttfts = [t-a for t, a in zip(first, arrivals)]
    tpots = [(last[i]-first[i])/(g-1) if g > 1 else 0 for i, g in enumerate(produced)]
    good = [g for g, t, p in zip(produced, ttfts, tpots) if t <= ttft and p <= tpot]

    def percentile(values, p):
        return round(sorted(values)[(p * len(values)+99)//100-1] / 1e6, 3) if values else None

    multi = [p for p, g in zip(tpots, produced) if g > 1]
    # Scenario coefficients follow P3. MACs cover dense projections, including
    # padded Prefill and the full head. Attention and elementwise MACs excluded.
    elapsed = now / NS
    macs = (padded + sampled-n) * (scfg["projection_bytes"]//2) + sampled*152064*3584
    cpu_w = {4: 42, 9: 68}.get(scfg["cores"], 48)
    static_j = (cpu_w + 0.35*mem_gib + 1.2*scfg["pim_channels"]) * elapsed
    dynamic_j = (24*host_gb + 4.5*pim_gb) * 1e-3 + macs * 0.4e-12
    return dict(oom=False, good_requests=len(good), good_tokens=sum(good), output_tokens=sampled,
                slo_attainment_pct=round(100*len(good)/n, 3), elapsed_s=round(elapsed, 6),
                goodput_rps=round(len(good)/elapsed, 6), total_tok_s=round(sampled/elapsed, 4),
                ttft_p50_ms=percentile(ttfts, 50), ttft_p99_ms=percentile(ttfts, 99),
                tpot_p50_ms=percentile(multi, 50), tpot_p99_ms=percentile(multi, 99),
                itl_p99_ms=percentile(itls, 99), static_j=round(static_j, 6),
                dynamic_j=round(dynamic_j, 6), total_tok_per_j=round(sampled/(static_j + dynamic_j), 6),
                head_ns=head_ns, saved_ns=saved_ns, slice_overhead_ns=overhead_ns,
                paired_batches=sum(batches.values()), prefill_slices=sum(widths.values()),
                k_hist=dict(widths), batch_hist=dict(batches), coverage=dict(coverage))


def simulate_dynamic_cadence(trace_rows, scfg, **kwargs):
    return simulate_service(trace_rows, scfg, dynamic=True, **kwargs)


def choose_tail_guarded(results, budget, tpot_slo_ms, beta=0.85):
    """P6 Tail-Guarded Selector: enforce P99 TPOT <= beta * tpot_slo_ms headroom before ranking."""
    eligible = [i for i, (c, _, _) in enumerate(p5.CANDIDATES) if c <= budget]
    guarded = [i for i in eligible if results[i]["tpot_p99_ms"] <= beta * tpot_slo_ms]
    pool = guarded if guarded else eligible

    def rank(i):
        r = results[i]
        cores, k, b = p5.CANDIDATES[i]
        return -r["good_requests"], r["tpot_p99_ms"] if not guarded else 0.0, r["elapsed_s"], cores, 28 // (k or 28), b

    return min(pool, key=rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    specs, slots, _ = p5.inputs()
    cpu = head_costs(p4.read(HERE / "p6_7b_lmhead.json"))["cpu_1c"]
    specs = {c: dict(s, head_cost=cpu) for c, s in specs.items()}

    def run(rows, case, rate, policy="cross", *, coarse=None):
        c, k, b = case
        return simulate_service(rows, dict(specs[c], slice_k=k, policy=policy),
                                slots=slots[case], decode_batch=b, offered_rps=rate,
                                ttft_slo_s=ttft_s, tpot_slo_s=tpot_s,
                                dynamic=coarse is not None, k_coarse=coarse or 7)

    summary = {"5": [], "9": []}
    for kind, rates in p5.RATES.items():
        tr_rows, _ = p5.load_split(kind, "train")
        ho_rows, _ = p5.load_split(kind, "holdout")
        _, ttft_s, tpot_s = p4.WORKLOADS["azure_" + kind]
        tpot_ms = tpot_s * 1000.0
        for rate in rates:
            tr_res = [run(tr_rows, (c, k, b), rate)
                      for (c, k, b) in p5.CANDIDATES]
            tr_scores = [[r["good_requests"], r["elapsed_s"]] for r in tr_res]
            for budget in (5, 9):
                i_p5 = p5.choose(tr_scores, budget)
                i_tg = choose_tail_guarded(tr_res, budget, tpot_ms, beta=0.50)
                c_p5 = p5.CANDIDATES[i_p5]
                c_tg = p5.CANDIDATES[i_tg]
                base = (budget, 4, 4)
                r_p5 = run(ho_rows, c_p5, rate)
                r_fx = run(ho_rows, base, rate)
                r_tg = run(ho_rows, c_tg, rate)
                r_dy = run(ho_rows, (budget, 2, 4), rate, coarse=4)
                r_dy_c = run(ho_rows, (budget, 2, 4), rate, coarse=7)
                r_ser = run(ho_rows, base, rate, "serial")
                summary[str(budget)].append(dict(
                    trace=kind, rps=rate, tpot_slo_ms=tpot_ms,
                    p5_cfg=list(c_p5), tg_cfg=list(c_tg),
                    p5=r_p5, fixed=r_fx, tail_guarded=r_tg, dynamic_k24=r_dy, dynamic_k27=r_dy_c, serial=r_ser,
                ))
    for b in ("5", "9"):
        rows = summary[b]
        print(f"\n=== Budget {b} cores (400 Azure records at 3 offered rates each) ===")
        for label, key in (("Serial (K=4,B=4)", "serial"),
                           ("P5 Fixed (K=4,B=4)", "fixed"),
                           ("P5 Unguarded Tuned", "p5"),
                           ("P6 Tail-Guarded (0.50x)", "tail_guarded"),
                           ("P6 Dynamic K_eff (2..4/28)", "dynamic_k24"),
                           ("P6 Dynamic K_eff (2..7/28)", "dynamic_k27")):
            good = sum(r[key]["good_requests"] for r in rows)
            mean_tpot = sum(r[key]["tpot_p99_ms"] for r in rows) / len(rows)
            mean_ttft = sum(r[key]["ttft_p99_ms"] for r in rows) / len(rows)
            tpot_wins_vs_fx = sum(r[key]["tpot_p99_ms"] < r["fixed"]["tpot_p99_ms"] for r in rows)
            tpot_wins_vs_p5 = sum(r[key]["tpot_p99_ms"] < r["p5"]["tpot_p99_ms"] for r in rows)
            print(f"  {label:26s}: good={good:4d}/1200 ({100*good/1200:5.2f}%) "
                  f"mean_P99_TTFT={mean_ttft:7.1f}ms mean_P99_TPOT={mean_tpot:6.1f}ms "
                  f"(TPOT better vs fixed: {tpot_wins_vs_fx}/6, vs P5-tuned: {tpot_wins_vs_p5}/6)")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
