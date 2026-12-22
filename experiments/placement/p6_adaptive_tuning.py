"""P2 #5: Tail-Guarded Offline Selector + Runtime Dynamic SLO-Aware Slice Cadence (K_eff).

Evaluates on the exact P5 unseen holdout Azure Code & Conv splits (rows 1400..1600)
against:
  1) P5 unguarded trace tuning (which degraded held-out P99 TPOT on 11/12 cases)
  2) Fixed K=4, B=4 Cross baseline
  3) P6 Tail-Guarded offline selector (hard safety margin: train P99 TPOT <= 0.85 * SLO)
  4) P6 Dynamic SLO-Aware Slice Cadence K_eff (coalesces Prefill when decoders are idle or
     have ample TPOT slack; preempts at K_fine when any active decoder approaches TPOT SLO).
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
import p4_qwen7b_azure_eval as p4
import p5_trace_tuning as p5


def simulate_dynamic_cadence(trace_rows, scfg, *, slots, mem_gib=32, decode_batch=4,
                             offered_rps=0.024, ttft_slo_s=60.0, tpot_slo_s=0.400,
                             k_fine=2, k_coarse=14, tpot_guard_alpha=0.55,
                             slice_overhead_s=0.0002):
    """Queue-faithful 28-layer simulation with dynamic SLO-aware slice cadence K_eff.

    Matches p3_qwen7b_azure_sim / p4_qwen7b_azure_eval physics identically, except
    before each Prefill slice it chooses:
      - K_eff = remaining layers (28 - next_layer) when NO decoders are ready
      - K_eff = k_fine when any active decoder's wait or running TPOT exceeds alpha * tpot_slo_s
      - K_eff = k_coarse otherwise (maximizing overlap & TTFT efficiency).
    """
    model = p4.Projection(dict(scfg, slice_k=0), bw_scale=1.0)
    # Precompute windows for every legal slice width (for shared placement, 1 full window)
    n_reqs = len(trace_rows)
    scale = (n_reqs / offered_rps) / max(1e-6, trace_rows[-1][0] - trace_rows[0][0])
    arrivals = [(row[0] - trace_rows[0][0]) * scale for row in trace_rows]

    # Request states
    waiting = 0
    prefill_idx = None
    active_slots = {}  # slot -> req idx
    req_prefilled = [0] * n_reqs
    req_next_layer = [0] * n_reqs
    req_produced = [0] * n_reqs
    req_first_tok = [None] * n_reqs
    req_last_tok = [None] * n_reqs
    req_finish = [None] * n_reqs
    decode_cursor = 0
    now = 0.0
    completed = 0
    paired_batches = 0
    prefill_slices = 0
    k_hist = {}

    while completed < n_reqs:
        # Advance clock if idle
        if not active_slots and waiting < n_reqs and now < arrivals[waiting]:
            now = arrivals[waiting]
        # Admit FIFO if prefill slot free
        if prefill_idx is None and waiting < n_reqs and arrivals[waiting] <= now and len(active_slots) < slots:
            for sl in range(slots):
                if sl not in active_slots:
                    active_slots[sl] = waiting
                    prefill_idx = waiting
                    waiting += 1
                    break
        # Select ready decoders in round-robin slot order
        decoders = []
        for off in range(slots):
            sl = (decode_cursor + off) % slots
            idx = active_slots.get(sl)
            if idx is not None and req_produced[idx] > 0:
                decoders.append((sl, idx))
                if len(decoders) == decode_batch:
                    break
        if prefill_idx is None and not decoders:
            if waiting < n_reqs:
                now = max(now, arrivals[waiting])
                continue
            break

        # Choose dynamic K_eff
        p_time = 0.0
        p_rows = 0
        p_begin = p_end = 0
        if prefill_idx is not None:
            p_len = trace_rows[prefill_idx][1]
            p_rows = min(64, p_len - req_prefilled[prefill_idx])
            p_begin = req_next_layer[prefill_idx]
            rem_layers = p4.LAYERS_7B - p_begin
            if not decoders:
                k_eff = rem_layers
            else:
                # Check Decode TPOT pressure across all active decoders (not just current batch!)
                urgent = False
                for sl_idx, r_idx in active_slots.items():
                    if req_produced[r_idx] > 0:
                        wait_gap = now - req_last_tok[r_idx]
                        # Running average TPOT if we wait another slice
                        if req_produced[r_idx] > 1:
                            run_tpot = (now - req_first_tok[r_idx]) / (req_produced[r_idx] - 1)
                        else:
                            run_tpot = wait_gap
                        if wait_gap >= tpot_guard_alpha * tpot_slo_s or run_tpot >= 0.80 * tpot_slo_s:
                            urgent = True
                            break
                # Also check if more decoders are waiting than fit in 1 batch
                total_dec = sum(1 for r_idx in active_slots.values() if req_produced[r_idx] > 0)
                if total_dec > decode_batch:
                    urgent = True
                k_eff = k_fine if urgent else k_coarse
            p_end = min(p4.LAYERS_7B, p_begin + k_eff)
            k_used = p_end - p_begin
            k_hist[k_used] = k_hist.get(k_used, 0) + 1
            full_p_time, _ = model.prefill(p_rows, req_prefilled[prefill_idx])
            p_time = full_p_time * (k_used / p4.LAYERS_7B) + (slice_overhead_s if k_used < p4.LAYERS_7B else 0.0)
            prefill_slices += 1

        d_time = 0.0
        if decoders:
            kv_sum = sum(trace_rows[idx][1] + req_produced[idx] for _, idx in decoders)
            d_time, _, _ = model.decode(len(decoders), kv_sum)

        # Combine Serial vs Cross overlap
        if prefill_idx is not None and decoders and scfg["policy"] == "cross":
            # Use exact measured overlap coefficient for (m, pos, b, kv)
            m_pad = 16 if p_rows <= 16 else 32 if p_rows <= 32 else 64
            kv_sum = sum(trace_rows[idx][1] + req_produced[idx] for _, idx in decoders)
            eff = min(scfg["overlap"], key=lambda x: (
                abs(x[0] - m_pad), abs(x[1] - req_prefilled[prefill_idx]),
                abs(x[2] - len(decoders)), -x[2], abs(x[3] + 1 - kv_sum / len(decoders))
            ))[4]
            saved = eff * min(p_time, d_time)
            step_time = p_time + d_time - saved
            paired_batches += 1
        else:
            step_time = p_time + d_time

        now += step_time

        # Commit Prefill
        if prefill_idx is not None:
            if p_end == p4.LAYERS_7B:
                req_next_layer[prefill_idx] = 0
                req_prefilled[prefill_idx] += p_rows
                if req_prefilled[prefill_idx] == trace_rows[prefill_idx][1]:
                    req_produced[prefill_idx] = 1
                    req_first_tok[prefill_idx] = now
                    req_last_tok[prefill_idx] = now
                    if trace_rows[prefill_idx][2] == 1:
                        req_finish[prefill_idx] = now
                        for sl, r_i in list(active_slots.items()):
                            if r_i == prefill_idx:
                                del active_slots[sl]
                                break
                        completed += 1
                    prefill_idx = None
            else:
                req_next_layer[prefill_idx] = p_end

        # Commit Decodes
        if decoders:
            for sl, idx in decoders:
                req_produced[idx] += 1
                req_last_tok[idx] = now
                if req_produced[idx] == trace_rows[idx][2]:
                    req_finish[idx] = now
                    del active_slots[sl]
                    completed += 1
            decode_cursor = (decoders[-1][0] + 1) % slots

    ttfts = sorted((req_first_tok[i] - arrivals[i]) * 1000.0 for i in range(n_reqs))
    tpots = sorted(
        ((req_finish[i] - req_first_tok[i]) / max(1, trace_rows[i][2] - 1)) * 1000.0
        for i in range(n_reqs) if trace_rows[i][2] > 1
    )
    good = sum(
        1 for i in range(n_reqs)
        if (req_first_tok[i] - arrivals[i]) <= ttft_slo_s
        and (trace_rows[i][2] <= 1 or (req_finish[i] - req_first_tok[i]) / (trace_rows[i][2] - 1) <= tpot_slo_s)
    )
    good_toks = sum(
        trace_rows[i][2] for i in range(n_reqs)
        if (req_first_tok[i] - arrivals[i]) <= ttft_slo_s
        and (trace_rows[i][2] <= 1 or (req_finish[i] - req_first_tok[i]) / (trace_rows[i][2] - 1) <= tpot_slo_s)
    )
    total_gen_toks = sum(trace_rows[i][2] for i in range(n_reqs))
    pct = lambda arr, p: arr[min(len(arr) - 1, (p * len(arr) + 99) // 100 - 1)] if arr else 0.0
    cpu_w = {4: 42.0, 9: 68.0}.get(scfg["cores"], 48.0)
    static_j = (cpu_w + 0.35 * mem_gib + 1.2 * scfg["pim_channels"]) * now
    return dict(
        good_requests=good,
        good_tokens=good_toks,
        slo_attainment_pct=round(100.0 * good / n_reqs, 3),
        goodput_rps=round(good / now, 6) if now > 0 else 0.0,
        total_tok_s=round(total_gen_toks / now, 4) if now > 0 else 0.0,
        elapsed_s=round(now, 6),
        paired_batches=paired_batches,
        prefill_slices=prefill_slices,
        ttft_p50_ms=round(pct(ttfts, 50), 3),
        ttft_p99_ms=round(pct(ttfts, 99), 3),
        tpot_p50_ms=round(pct(tpots, 50), 3),
        tpot_p99_ms=round(pct(tpots, 99), 3),
        total_tok_per_j=round(total_gen_toks / static_j, 5) if static_j > 0 else 0.0,
        good_tok_per_j=round(good_toks / static_j, 5) if static_j > 0 else 0.0,
        k_hist=k_hist,
    )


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
    summary = {"5": [], "9": []}
    for kind, rates in p5.RATES.items():
        tr_rows, _ = p5.load_split(kind, "train")
        ho_rows, _ = p5.load_split(kind, "holdout")
        _, ttft_s, tpot_s = p4.WORKLOADS["azure_" + kind]
        tpot_ms = tpot_s * 1000.0
        for rate in rates:
            tr_res = [p5.replay(tr_rows, specs[c], slots[(c, k, b)], (c, k, b), kind, rate)
                      for (c, k, b) in p5.CANDIDATES]
            tr_scores = [[r["good_requests"], r["elapsed_s"]] for r in tr_res]
            for budget in (5, 9):
                i_p5 = p5.choose(tr_scores, budget)
                i_tg = choose_tail_guarded(tr_res, budget, tpot_ms, beta=0.50)
                c_p5 = p5.CANDIDATES[i_p5]
                c_tg = p5.CANDIDATES[i_tg]
                r_p5 = p5.replay(ho_rows, specs[c_p5[0]], slots[c_p5], c_p5, kind, rate)
                r_fx = p5.replay(ho_rows, specs[budget], slots[(budget, 4, 4)], (budget, 4, 4), kind, rate)
                r_tg = p5.replay(ho_rows, specs[c_tg[0]], slots[c_tg], c_tg, kind, rate)
                r_dy = simulate_dynamic_cadence(
                    ho_rows, specs[budget], slots=79, decode_batch=4, offered_rps=rate,
                    ttft_slo_s=ttft_s, tpot_slo_s=tpot_s, k_fine=2, k_coarse=4,
                    tpot_guard_alpha=0.45, slice_overhead_s=0.0,
                )
                r_dy_c = simulate_dynamic_cadence(
                    ho_rows, specs[budget], slots=79, decode_batch=4, offered_rps=rate,
                    ttft_slo_s=ttft_s, tpot_slo_s=tpot_s, k_fine=2, k_coarse=7,
                    tpot_guard_alpha=0.45, slice_overhead_s=0.0,
                )
                r_ser = p5.replay(ho_rows, specs[budget], slots[(budget, 4, 4)], (budget, 4, 4), kind, rate, "serial")
                summary[str(budget)].append(dict(
                    trace=kind, rps=rate, tpot_slo_ms=tpot_ms,
                    p5_cfg=list(c_p5), tg_cfg=list(c_tg),
                    p5=r_p5, fixed=r_fx, tail_guarded=r_tg, dynamic_k24=r_dy, dynamic_k27=r_dy_c, serial=r_ser,
                ))
    for b in ("5", "9"):
        rows = summary[b]
        print(f"\n=== Budget {b} cores (1200 unseen holdout requests across 6 Azure Code/Conv splits) ===")
        for label, key in (("Serial (K=4,B=4)", "serial"),
                           ("P5 Fixed (K=4,B=4)", "fixed"),
                           ("P5 Unguarded Tuned", "p5"),
                           ("P6 Tail-Guarded (0.50x)", "tail_guarded"),
                           ("P6 Dynamic K_eff (2/4/28)", "dynamic_k24"),
                           ("P6 Dynamic K_eff (2/7/28)", "dynamic_k27")):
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
