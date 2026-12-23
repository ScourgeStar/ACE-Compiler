"""P7 Joint-Calibrated 28-Layer Qwen2.5-7B Analytical Service Projection & Fresh Unseen Holdout.

IMPORTANT PROVENANCE NOTICE:
All 28-layer Qwen2.5-7B service tables produced by this script are ANALYTICAL PROJECTIONS
(14x direct measured 2-layer O3 anchors + direct measured full-vocabulary V=152,064 lm_head O3
with AVX-512F Argmax), NOT full 28-layer gem5 O3 simulations.

Key P7 improvements over frozen P6 service eval (p6_qwen7b_service_eval.py, kept untouched):
1. Joint (M, pos, B, S) O3 calibration covering M in {16, 32, 64}, pos in {0, 320, 448, 960},
   B in {1, 2, 3, 4}, and S in {128, 1280, 2048, 4032} with P7 0-ULP AVX-512F Softmax.
2. Direct measured B1-B4 full-vocab PIM lm_head (p7_lmhead_avx512.json: 2.71/2.95/4.42/5.89 ms).
3. Three shared-DDR contention tiers on the SAME joint grid:
   - Single-RB Legacy (div=8, phase_mode=0)
   - Single-RB AW-PIM (Zero-Hardware-Cost Attention-Window Phase-Aware PIM dispatch)
   - Dual-RB Co-Design (full B1..4 & M16..64 coverage + explicit DRAM area/power overhead model)
4. Split-EMA Dynamic Cadence (cadence_p7.h) separating Prefill layer duration from Decode+sampling.
5. Evaluation on TWO completely fresh, never-before-inspected Azure trace intervals:
   - Fresh Holdout A: rows [1600, 1800)
   - Fresh Holdout B: rows [3000, 3200)
   (Explicitly verified disjoint from [0, 200), [1200, 1600), and all p5_windows O3 bursts!)
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))

from ace_compiler import deployment
from ace_compiler.framework import read, require
from ace_compiler.weights import normalize_config
import p3_qwen7b_azure_sim as p3
import p4_qwen7b_azure_eval as p4
import p5_trace_tuning as p5
import p6_adaptive_tuning as p6t

SLO_STD = {"code": (120.0, 0.500), "conv": (60.0, 0.400)}
SLO_TIGHT = {"code": (120.0, 0.250), "conv": (60.0, 0.200)}
RATES_P5 = p5.RATES
RATES_STRESS = {"code": (0.008, 0.016, 0.024), "conv": (0.014, 0.024, 0.036)}
RATES_HIGH = {"code": (0.016, 0.024, 0.032), "conv": (0.024, 0.036, 0.048)}
FRESH_SPLITS = {
    "fresh_a_1600_1800": (1600, 1800),
    "fresh_b_3000_3200": (3000, 3200),
}

# Dual-RB hardware cost sensitivity parameters (NeuPIMs ASPLOS'24 / HBM-PIM literature):
# +3.5%..5% DRAM die area -> modeled as +20% DRAM static power (0.35 -> 0.42 W/GiB),
# +15% PIM channel static power (1.20 -> 1.38 W/ch), +15% PIM dynamic burst energy.
DUAL_RB_POWER_PENALTY = dict(
    dram_w_per_gib=0.42,
    pim_w_per_ch=1.38,
    pim_pj_per_byte=4.5 * 1.15,
    modeled_die_area_overhead_pct=4.0,
)


def load_fresh_split(kind, lo, hi):
    """Load a completely disjoint fresh Azure trace slice and assert zero overlap with P3-P6."""
    require(lo >= 1600 and hi - lo == 200, "fresh split must be 200 rows outside [0, 1600)")
    windows = read(HERE / "p5_windows.json")["summary"]["trace_meta"]
    for name, meta in windows.items():
        if name.startswith(kind + "_"):
            a, b = meta["window_start_idx"], meta["window_stop_idx"]
            require(b <= lo or a >= hi, f"fresh split [{lo},{hi}) overlaps O3 window {name} [{a},{b})")
    path = ROOT / f"experiments/traces/AzureLLMInferenceTrace_{kind}.csv"
    rows = p3.load_azure_trace(path, hi, max_gen=p5.MAX_GEN)[lo:]
    require(len(rows) == hi - lo and rows[-1][0] > rows[0][0], "incomplete fresh split")
    return rows


def _index(rows):
    d = {r["tag"]: r for r in rows}
    require(len(d) == len(rows), "duplicate tag in P7 archive")
    return d


def _interp1(pts, x):
    """Piecewise-linear interpolation/extrapolation on sorted [(x, val), ...]."""
    pts = sorted(pts)
    if x <= pts[0][0]:
        return pts[0][1]
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    slope = max(0.0, (y1 - y0) / (x1 - x0))
    return y1 + slope * (x - x1)


def _interp_cost(pts, x):
    """Piecewise-linear interpolation on [(x, (ns, host_gb, pim_gb)), ...]."""
    return tuple(_interp1([(px, c[j]) for px, c in pts], x) for j in range(len(pts[0][1])))


class JointP7Model:
    """28-layer analytical projection backed by P7 joint (M, pos, B, S) O3 anchors."""

    def __init__(self, aw_rows, cal_rows, p6_v2_rows, p6_anc_rows, lmhead_data,
                 mode="aw_pim", power_penalty=None):
        require(mode in ("serial", "legacy", "aw_pim", "dual_rb"), "unknown P7 contention mode")
        self.mode = mode
        self.power_penalty = power_penalty or {}
        aw = _index(aw_rows)
        cal = _index(cal_rows)
        v2 = _index(p6_v2_rows)
        anc = _index(p6_anc_rows)

        # 1. Exact measured B1..B4 full-vocab PIM lm_head (2.71 / 2.95 / 4.42 / 5.89 ms)
        self.head_cost = {}
        for row in lmhead_data["rows"]:
            b = int(row["batch"])
            ns = int(round(row["roi_ms"] * 1e6))
            host_gb = row["dram_rd_mib"] * (1024.0 ** 2) / 1e9
            pim_gb = row["pim_burst_mib"] * (1024.0 ** 2) / 1e9
            self.head_cost[b] = (ns, host_gb, pim_gb)
        require(set(self.head_cost) == {1, 2, 3, 4}, "missing B1..B4 lm_head O3 rows")

        # 2. Joint 28L Prefill curves: p4._cost already scales 2L -> 28L (seconds, decimal GB)
        def pre_cost(row):
            sec, hgb, _ = p4._cost(row)
            return (sec * 1e9, hgb)

        p64_0 = pre_cost(v2["pre_v2_hyb8p_m64_pos0"])
        p64_320 = pre_cost(aw["p7_pos320_b1_s1280_prefill"])
        p64_448 = pre_cost(aw["p7_pos448_b2_s1280_prefill"])
        p64_960 = pre_cost(aw["p7_pos960_b1_s4032_prefill"])
        self.pre64_pts = [(0, p64_0), (320, p64_320), (448, p64_448), (960, p64_960)]

        # 3. Joint 28L Decode curves with P7 0-ULP AVX-512F Softmax: p4._cost -> (ns, hgb, pgb)
        def dec_cost(row):
            sec, hgb, pgb = p4._cost(row)
            return (sec * 1e9, hgb, pgb)

        # Tail M=32 & M=16 at pos=0 (from P6 v2 serial - decode) and direct measured pos=448
        d4_128_28l = dec_cost(v2["dec_v2_b4_s128_legacy"])
        p32_0_raw = dec_cost(anc["anc_hyb8p_m32_b4_s128_serial"])
        p16_0_raw = dec_cost(anc["anc_hyb8p_m16_b4_s128_serial"])
        p32_0 = (p32_0_raw[0] - d4_128_28l[0], p32_0_raw[1] - d4_128_28l[1])
        p16_0 = (p16_0_raw[0] - d4_128_28l[0], p16_0_raw[1] - d4_128_28l[1])
        p32_448 = pre_cost(cal["cal_m32_pos448_b2_s1280_prefill"])
        p16_448 = pre_cost(cal["cal_m16_pos448_b1_s1280_prefill"])
        self.pre_pts = {
            64: self.pre64_pts,
            32: [(0, p32_0), (448, p32_448)],
            16: [(0, p16_0), (448, p16_448)],
        }

        d1_128 = dec_cost(anc["anc_dec_shared_b1_s128"])
        d2_128 = dec_cost(anc["anc_dec_shared_b2_s128"])
        d3_128 = dec_cost(anc["anc_dec_shared_b3_s128"])
        d1_1280 = dec_cost(aw["p7_pos320_b1_s1280_decode"])
        d2_1280 = dec_cost(aw["p7_pos448_b2_s1280_decode"])
        d4_1280 = dec_cost(cal["cal_pos448_b4_s1280_decode"])
        d1_4032 = dec_cost(aw["p7_pos960_b1_s4032_decode"])
        d2_4032 = dec_cost(cal["cal_pos960_b2_s4032_decode"])
        d4_2048 = dec_cost(v2["dec_v2_b4_s2048_legacy"])

        # Interpolate B3 at S=1280/4032 linearly between direct measured B2 and B4
        d3_1280 = tuple(0.5 * (a + b) for a, b in zip(d2_1280, d4_1280))
        # B4 at S=4032: scale measured (d2_4032 - d2_1280) by 2x onto measured d4_1280
        d4_4032 = tuple(d4_1280[j] + 2.0 * max(0.0, d2_4032[j] - d2_1280[j]) for j in range(3))
        d3_4032 = tuple(0.5 * (a + b) for a, b in zip(d2_4032, d4_4032))

        self.dec_pts = {
            1: [(128, d1_128), (1280, d1_1280), (4032, d1_4032)],
            2: [(128, d2_128), (1280, d2_1280), (4032, d2_4032)],
            3: [(128, d3_128), (1280, d3_1280), (4032, d3_4032)],
            4: [(128, d4_128_28l), (1280, d4_1280), (2048, d4_2048), (4032, d4_4032)],
        }

        # 4. Joint Overlap Efficiency Table across (M, pos, B, S) for Legacy / AW-PIM / Dual-RB
        def eff_from(ser_row, crs_row, dec_row):
            s_us = ser_row["roi_2l_us"]
            c_us = crs_row["roi_2l_us"]
            d_us = dec_row["roi_2l_us"]
            p_us = max(1.0, s_us - d_us)
            return max(0.0, min(1.0, (s_us - c_us) / min(p_us, d_us)))

        # Build overlap anchors: (m, pos, b, s_kv, eff)
        self.ovlp_anchors = []
        if mode != "serial":
            arm_suffix = {"legacy": "cross_legacy", "aw_pim": "cross_awpim", "dual_rb": "cross_drb"}[mode]
            # 3 p7_aw_pim shapes
            for b, pos, kv in ((1, 320, 1280), (2, 448, 1280), (1, 960, 4032)):
                pfx = f"p7_pos{pos}_b{b}_s{kv}"
                self.ovlp_anchors.append((64, pos, b, kv, eff_from(
                    aw[f"{pfx}_serial"], aw[f"{pfx}_{arm_suffix}"], aw[f"{pfx}_decode"])))
            # p7_joint_cal shapes
            self.ovlp_anchors.append((64, 448, 4, 1280, eff_from(
                cal["cal_pos448_b4_s1280_serial"], cal[f"cal_pos448_b4_s1280_{arm_suffix}"],
                cal["cal_pos448_b4_s1280_decode"])))
            self.ovlp_anchors.append((64, 960, 2, 4032, eff_from(
                cal["cal_pos960_b2_s4032_serial"], cal[f"cal_pos960_b2_s4032_{arm_suffix}"],
                cal["cal_pos960_b2_s4032_decode"])))
            self.ovlp_anchors.append((32, 448, 2, 1280, eff_from(
                cal["cal_m32_pos448_b2_s1280_serial"], cal[f"cal_m32_pos448_b2_s1280_{arm_suffix}"],
                aw["p7_pos448_b2_s1280_decode"])))
            self.ovlp_anchors.append((16, 448, 1, 1280, eff_from(
                cal["cal_m16_pos448_b1_s1280_serial"], cal[f"cal_m16_pos448_b1_s1280_{arm_suffix}"],
                aw["p7_pos320_b1_s1280_decode"])))
            # pos=0 anchors (for AW-PIM, pos=0 uses Single-RB fallback because Attn window < 128)
            for b in (1, 2, 3):
                e0 = eff_from(anc[f"anc_hyb8p_m64_b{b}_s128_serial"],
                              anc[f"anc_hyb8p_m64_b{b}_s128_cross"],
                              anc[f"anc_dec_shared_b{b}_s128"])
                if mode == "dual_rb":
                    # Dual-RB at pos=0 B=4 S=128 measured in v2
                    p0 = v2["pre_v2_hyb8p_m64_pos0"]["roi_2l_us"]
                    d0 = v2["dec_v2_b4_s128_drb"]["roi_2l_us"]
                    c0 = v2["pair_hyb8p_b4_db1_cross_drb"]["roi_2l_us"]
                    e0 = max(e0, max(0.0, min(1.0, (p0 + d0 - c0) / min(p0, d0))))
                self.ovlp_anchors.append((64, 0, b, 128, e0))
            if mode == "dual_rb":
                p0 = v2["pre_v2_hyb8p_m64_pos0"]["roi_2l_us"]
                d0 = v2["dec_v2_b4_s128_drb"]["roi_2l_us"]
                c0 = v2["pair_hyb8p_b4_db1_cross_drb"]["roi_2l_us"]
                self.ovlp_anchors.append((64, 0, 4, 128, max(0.0, min(1.0, (p0 + d0 - c0) / min(p0, d0)))))
            else:
                # Single-RB B=4 pos=0 from v2 db1
                self.ovlp_anchors.append((64, 0, 4, 128, 0.321))

    def prefill_28l(self, m, pos):
        mb = 16 if m <= 16 else (32 if m <= 32 else 64)
        return _interp_cost(self.pre_pts[mb], pos)

    def decode_28l(self, b, mean_kv):
        return _interp_cost(self.dec_pts[b], mean_kv)

    def overlap_eff(self, m, pos, b, mean_kv):
        if self.mode == "serial" or not self.ovlp_anchors:
            return 0.0
        mb = 16 if m <= 16 else (32 if m <= 32 else 64)
        # Nearest-neighbor in normalized (M, pos, B, S) space, strictly separating pos<128 vs pos>=128 for AW-PIM
        best_e, best_d = 0.0, float("inf")
        for am, apos, ab, akv, eff in self.ovlp_anchors:
            if self.mode == "aw_pim" and ((pos < 128) != (apos < 128)):
                continue
            dist = (abs(mb - am) / 32.0) * 1.5 + (abs(pos - apos) / 400.0) + (abs(b - ab) / 2.0) + (abs(mean_kv - akv) / 2000.0)
            if dist < best_d:
                best_d, best_e = dist, eff
        return best_e


def simulate_p7(trace, model, *, slots=79, mem_gib=32, slice_k=4, dynamic=False,
                k_fine=2, k_coarse=4, split_ema=True, offered_rps=0.024,
                ttft_slo_s=60.0, tpot_slo_s=0.400, slice_overhead_ns=200_000):
    """Queue-faithful 28L serving simulator matching p6_adaptive_tuning semantics + Split-EMA."""
    n = len(trace)
    if slots <= 0:
        return dict(oom=True, good_requests=0, slo_attainment_pct=0.0)
    raw_span = trace[-1][0] - trace[0][0]
    scale = (n / offered_rps) / raw_span if (offered_rps > 0 and raw_span > 0) else 1.0
    reqs = [dict(idx=i, arr_ns=int(round((t - trace[0][0]) * scale * 1e9)),
                 prompt=int(c), max_new=int(g), slot=-1, prefilled=0, next_layer=0,
                 produced=0, last_tok_ns=0, ttft_ns=0, finish_ns=0, itls=[])
            for i, (t, c, g) in enumerate(trace)]

    free_slots = list(range(slots))
    active_pre = None
    dec_ready = []
    cursor = 0
    next_arr = 0
    done = 0
    now_ns = 0
    pre_1l_ema = 0
    dec_ema = 0
    tpot_ns = int(round(tpot_slo_s * 1e9))
    ttft_ns = int(round(ttft_slo_s * 1e9))

    host_gb = 0.0
    pim_gb = 0.0
    dense_macs = 0.0
    k_hist = Counter()
    batch_hist = Counter()
    saved_ns_total = 0

    def ema_update(old, sample):
        return (old * 3 + sample) // 4 if old else sample

    def choose_k(ndec, age_ns, wait_ns):
        if not ndec:
            return 28
        dec_est = dec_ema if dec_ema else tpot_ns // 4
        if age_ns >= tpot_ns - tpot_ns // 2 or dec_est >= tpot_ns - age_ns:
            return k_fine
        budget = tpot_ns - age_ns - dec_est
        if ttft_ns and wait_ns * 10 < ttft_ns * 7:
            if budget <= tpot_ns // 10:
                return k_fine
            budget -= tpot_ns // 10
        if not pre_1l_ema:
            return k_coarse
        fit = budget // pre_1l_ema
        return max(k_fine, min(k_coarse, int(fit)))

    while done < n:
        # Admit arriving requests into free slots (at most one active Prefill at a time)
        while next_arr < n and reqs[next_arr]["arr_ns"] <= now_ns and free_slots and active_pre is None:
            r = reqs[next_arr]
            r["slot"] = free_slots.pop(0)
            active_pre = r
            next_arr += 1

        if active_pre is None and not dec_ready:
            if next_arr < n:
                now_ns = max(now_ns, reqs[next_arr]["arr_ns"])
                continue
            break

        # Pick Decode batch (up to 4, fair round-robin by slot matching p6_adaptive_tuning)
        dec_batch = sorted(dec_ready, key=lambda x: (x["slot"] - cursor) % slots)[:4]
        ndec = len(dec_batch)
        if ndec:
            cursor = (dec_batch[-1]["slot"] + 1) % slots
            batch_hist[ndec] += 1

        # Determine Prefill slice width K
        pre_layers = 0
        chunk_m = 0
        pre_pos = 0
        is_final_chunk = False
        if active_pre is not None:
            chunk_m = min(64, active_pre["prompt"] - active_pre["prefilled"])
            pre_pos = active_pre["prefilled"]
            if dynamic:
                age = max((max(0, now_ns - r["last_tok_ns"]) for r in dec_ready), default=0)
                wait = max(0, now_ns - active_pre["arr_ns"])
                k_req = choose_k(len(dec_ready), age, wait)
            else:
                k_req = slice_k if slice_k > 0 else 28
            rem_l = 28 - active_pre["next_layer"]
            pre_layers = min(rem_l, k_req)
            k_hist[pre_layers] += 1
            is_final_chunk = (active_pre["next_layer"] + pre_layers == 28 and
                              active_pre["prefilled"] + chunk_m == active_pre["prompt"])

        # Compute layer costs
        pre_ns = 0
        pre_hgb = 0.0
        if pre_layers:
            p28_ns, p28_hgb = model.prefill_28l(chunk_m, pre_pos)
            frac = pre_layers / 28.0
            pre_ns = int(round(p28_ns * frac))
            pre_hgb = p28_hgb * frac
            host_gb += pre_hgb
            dense_macs += (28 * frac) * (16 if chunk_m <= 16 else (32 if chunk_m <= 32 else 64)) * 233_046_016

        dec_ns = 0
        dec_hgb = 0.0
        dec_pgb = 0.0
        mean_kv = 0.0
        if ndec:
            mean_kv = sum(r["prompt"] + r["produced"] - 1 for r in dec_batch) / ndec
            d28_ns, d28_hgb, d28_pgb = model.decode_28l(ndec, mean_kv)
            dec_ns = int(round(d28_ns))
            dec_hgb = d28_hgb
            dec_pgb = d28_pgb
            host_gb += dec_hgb
            pim_gb += dec_pgb
            dense_macs += 28 * ndec * 233_046_016

        # Overlap saving on paired epochs
        saved_ns = 0
        if pre_layers and ndec:
            eff = model.overlap_eff(chunk_m, pre_pos, ndec, mean_kv)
            saved_ns = int(round(eff * min(pre_ns, dec_ns)))
            saved_ns_total += saved_ns

        # Sampling / lm_head (outside overlap)
        head_ns = 0
        if ndec:
            h_ns, h_hgb, h_pgb = model.head_cost[ndec]
            head_ns += h_ns
            host_gb += h_hgb
            pim_gb += h_pgb
            dense_macs += ndec * 544_997_376
        if is_final_chunk:
            h_ns, h_hgb, h_pgb = model.head_cost[1]
            head_ns += h_ns
            host_gb += h_hgb
            pim_gb += h_pgb
            dense_macs += 544_997_376

        ovh_ns = slice_overhead_ns if (pre_layers > 0 and pre_layers < 28) else 0
        epoch_ns = pre_ns + dec_ns - saved_ns + head_ns + ovh_ns
        now_ns += epoch_ns

        # Update Dynamic Cadence EMA (P7 Split-EMA vs P6 Combined-EMA)
        if dynamic:
            if split_ema:
                if pre_layers:
                    pre_1l_ema = ema_update(pre_1l_ema, max(1, pre_ns // pre_layers))
                if ndec:
                    dec_ema = ema_update(dec_ema, dec_ns + model.head_cost[ndec][0])
            else:
                if pre_layers:
                    pre_1l_ema = ema_update(pre_1l_ema, max(1, epoch_ns // pre_layers))
                    if ndec and not dec_ema:
                        dec_ema = epoch_ns // 2
                elif ndec:
                    dec_ema = ema_update(dec_ema, epoch_ns)

        # Commit Decode tokens
        for r in dec_batch:
            r["itls"].append(now_ns - r["last_tok_ns"])
            r["last_tok_ns"] = now_ns
            r["produced"] += 1
            if r["produced"] >= r["max_new"]:
                r["finish_ns"] = now_ns
                dec_ready.remove(r)
                free_slots.append(r["slot"])
                done += 1

        # Commit Prefill progress
        if active_pre is not None:
            active_pre["next_layer"] += pre_layers
            if active_pre["next_layer"] == 28:
                active_pre["next_layer"] = 0
                active_pre["prefilled"] += chunk_m
                if active_pre["prefilled"] >= active_pre["prompt"]:
                    active_pre["ttft_ns"] = now_ns - active_pre["arr_ns"]
                    active_pre["last_tok_ns"] = now_ns
                    active_pre["produced"] = 1
                    if active_pre["produced"] >= active_pre["max_new"]:
                        active_pre["finish_ns"] = now_ns
                        free_slots.append(active_pre["slot"])
                        done += 1
                    else:
                        dec_ready.append(active_pre)
                    active_pre = None

    # Compute SLO, latency percentiles & energy
    elapsed_s = now_ns / 1e9
    ttfts_ms = sorted(r["ttft_ns"] / 1e6 for r in reqs)
    tpots_ms = sorted(((r["finish_ns"] - (r["arr_ns"] + r["ttft_ns"])) / max(1, r["produced"] - 1)) / 1e6
                      for r in reqs if r["produced"] > 1)
    all_itls = sorted(x / 1e6 for r in reqs for x in r["itls"])
    good = sum(1 for r in reqs
               if r["ttft_ns"] <= ttft_ns and
               (r["produced"] <= 1 or
                (r["finish_ns"] - (r["arr_ns"] + r["ttft_ns"])) <= (r["produced"] - 1) * tpot_ns))
    out_toks = sum(r["produced"] for r in reqs)

    dram_w_gib = model.power_penalty.get("dram_w_per_gib", 0.35)
    pim_w_ch = model.power_penalty.get("pim_w_per_ch", 1.2)
    pim_pj_b = model.power_penalty.get("pim_pj_per_byte", 4.5)
    static_w = 68.0 + mem_gib * dram_w_gib + 4 * pim_w_ch
    dyn_j = host_gb * 1e9 * 24e-12 + pim_gb * 1e9 * (pim_pj_b * 1e-12) + dense_macs * 0.4e-12
    total_j = static_w * elapsed_s + dyn_j

    def pctl(arr, p):
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, int(math.ceil(p * len(arr))) - 1)
        return arr[max(0, idx)]

    return dict(
        oom=False, good_requests=good, total_requests=n,
        slo_attainment_pct=100.0 * good / n,
        goodput_rps=good / elapsed_s if elapsed_s > 0 else 0.0,
        output_tok_s=out_toks / elapsed_s if elapsed_s > 0 else 0.0,
        ttft_p50_ms=pctl(ttfts_ms, 0.50), ttft_p99_ms=pctl(ttfts_ms, 0.99),
        tpot_p50_ms=pctl(tpots_ms, 0.50), tpot_p99_ms=pctl(tpots_ms, 0.99),
        itl_p99_ms=pctl(all_itls, 0.99),
        output_tok_per_j=out_toks / total_j if total_j > 0 else 0.0,
        saved_ms=saved_ns_total / 1e6,
        elapsed_s=elapsed_s,
        k_hist=dict(k_hist), batch_hist=dict(batch_hist),
    )


def run_eval():
    aw = read(HERE / "p7_7b_aw_pim.json")
    cal = read(HERE / "p7_7b_joint_cal.json")
    v2 = read(HERE / "p6_7b_p0_contention_v2.json")
    anc = read(HERE / "p6_7b_p2_7b_anchors.json")
    lmh = read(HERE / "p7_lmhead_avx512.json")

    models = {
        "serial":        JointP7Model(aw, cal, v2, anc, lmh, mode="serial"),
        "legacy":        JointP7Model(aw, cal, v2, anc, lmh, mode="legacy"),
        "aw_pim":        JointP7Model(aw, cal, v2, anc, lmh, mode="aw_pim"),
        "dual_rb_ideal": JointP7Model(aw, cal, v2, anc, lmh, mode="dual_rb"),
        "dual_rb_cost":  JointP7Model(aw, cal, v2, anc, lmh, mode="dual_rb",
                                      power_penalty=DUAL_RB_POWER_PENALTY),
    }

    policies = (
        ("p7_serial_k4",         "serial",        4, False, 2, 4, True),
        ("p7_legacy_k4",         "legacy",        4, False, 2, 4, True),
        ("p7_awpim_k4",          "aw_pim",        4, False, 2, 4, True),
        ("p7_awpim_dyn_k2_4",    "aw_pim",        4, True,  2, 4, True),
        ("p7_awpim_dyn_k2_7",    "aw_pim",        4, True,  2, 7, True),
        ("p7_awpim_dyn_comb_k27","aw_pim",        4, True,  2, 7, False),
        ("p7_awpim_dyn_k1_4",    "aw_pim",        4, True,  1, 4, True),
        ("p7_drb_ideal_k4",      "dual_rb_ideal", 4, False, 2, 4, True),
        ("p7_drb_k4",            "dual_rb_cost",  4, False, 2, 4, True),
        ("p7_drb_dyn_k2_4",      "dual_rb_cost",  4, True,  2, 4, True),
        ("p7_drb_dyn_k2_7",      "dual_rb_cost",  4, True,  2, 7, True),
    )

    out = dict(
        version=1,
        scope="Analytical 28-layer Qwen2.5-7B projections (14x measured 2L O3 + direct V=152064 lm_head O3) on fresh unseen Azure slices [1600,1800) and [3000,3200).",
        dual_rb_cost_model=DUAL_RB_POWER_PENALTY,
        ovlp_anchors={m: models[m].ovlp_anchors for m in ("legacy", "aw_pim", "dual_rb_ideal")},
        splits={},
    )

    for sname, (lo, hi) in FRESH_SPLITS.items():
        traces = {kind: load_fresh_split(kind, lo, hi) for kind in ("code", "conv")}
        out["splits"][sname] = {}
        for regime, rates_map, slo_map in (
            ("p5_rates_std_slo", RATES_P5, SLO_STD),
            ("stress_rates_std_slo", RATES_STRESS, SLO_STD),
            ("stress_rates_tight_tpot", RATES_STRESS, SLO_TIGHT),
            ("high_rates_std_slo", RATES_HIGH, SLO_STD),
        ):
            reg_res = {}
            for pid, mkey, sk, dyn, kf, kc, sema in policies:
                runs = []
                for kind, rates in rates_map.items():
                    ttft_s, tpot_s = slo_map[kind]
                    for rps in rates:
                        r = simulate_p7(traces[kind], models[mkey], slots=79, mem_gib=32,
                                        slice_k=sk, dynamic=dyn, k_fine=kf, k_coarse=kc,
                                        split_ema=sema, offered_rps=rps,
                                        ttft_slo_s=ttft_s, tpot_slo_s=tpot_s)
                        runs.append(dict(trace=kind, rps=rps, **r))
                good = sum(r["good_requests"] for r in runs)
                reg_res[pid] = dict(
                    good_of_1200=good, slo_pct=100.0 * good / 1200.0,
                    worst_ttft_p99_ms=max(r["ttft_p99_ms"] for r in runs),
                    worst_tpot_p99_ms=max(r["tpot_p99_ms"] for r in runs),
                    worst_itl_p99_ms=max(r["itl_p99_ms"] for r in runs),
                    mean_tok_per_j=sum(r["output_tok_per_j"] for r in runs) / len(runs),
                    total_saved_s=sum(r["saved_ms"] for r in runs) / 1000.0,
                    splits=runs,
                )
            out["splits"][sname][regime] = reg_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "p7_qwen7b_service_eval.json")
    args = ap.parse_args()
    res = run_eval()
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")
    for sname, regs in res["splits"].items():
        print(f"\n=== {sname} ===")
        for regime, pols in regs.items():
            print(f"  [{regime}]")
            for pid, row in pols.items():
                print(f"    {pid:24s} {row['good_of_1200']:4d}/1200 ({row['slo_pct']:5.2f}%) "
                      f"wTTFT99={row['worst_ttft_p99_ms']/1e3:6.1f}s "
                      f"wTPOT99={row['worst_tpot_p99_ms']:6.1f}ms "
                      f"tok/J={row['mean_tok_per_j']:.4f} saved={row['total_saved_s']:.1f}s")


if __name__ == "__main__":
    main()
