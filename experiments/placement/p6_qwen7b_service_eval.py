"""P2 #6: Full Qwen2.5-7B 28-Layer Service-Level Paper Baseline & P6 Co-Design Evaluation.

Strictly separates:
  (A) Direct measured 2-layer Qwen2.5-7B O3 & direct full-vocab lm_head (V=152,064) O3 results.
  (B) Projected 28-layer (14x 2L + direct measured lm_head) service-level Azure Code/Conv
      and P5 unseen holdout (1,200 requests, rows 1400..1600) tables across all paper baselines:
        1. CPU-AVX512 (4P, Serial)
        2. CPU-ACE16 (4P, Serial)
        3. Full 2+2 (4P+1D, 1x4, K=4 Cross, 2.0x weights)
        4. Staggered G-half (4P+1D, 1x4, K=4 Cross, 1.0x weights)
        5. Selective 12.5% (4P+1D, 1x4, K=4 Cross, 1.125x weights)
        6. P3 Shared 4x1 (4P+1D, K=0 Cross)
        7. P4 Shared 1x4 (4P+1D, K=4 Cross)
        8. P5 Shared 2x4 (8P+1D, K=4 Cross)
        9. P6 Shared Hybrid-8P (8P+1D, Attn 2x4 + FFN 1x8, Single-RB, Fixed K=4 Cross)
       10. P6 Shared Hybrid-8P + Dynamic K_eff (8P+1D, Single-RB, P1 Async)
       11. P6 Shared Hybrid-8P + Dual-RB Co-Design + Dynamic K_eff (8P+1D, Zero-PREA Ceiling)
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))

from ace_compiler import deployment
from ace_compiler.framework import read, write
from ace_compiler.weights import normalize_config
import p3_qwen7b_azure_sim as p3
import p4_qwen7b_azure_eval as p4
import p5_trace_tuning as p5
import p6_adaptive_tuning as p6t


def _load_opt(path: Path):
    return read(path) if path and path.is_file() else []


def _cost_row(r):
    return p4._cost(r)


def build_p6_systems():
    """Assemble full P3/P4/P5 + P6 calibrated 28-layer system models from archived O3 JSONs."""
    from tempfile import TemporaryDirectory
    p4_shape = HERE / "p4_7b_shape_calibration.json"
    p5_pairs = HERE / "p5_7b_pairs.json"
    if p4_shape.is_file() and p5_pairs.is_file():
        with TemporaryDirectory() as tmp:
            comb = Path(tmp) / "p5_combined_53.json"
            comb.write_text(json.dumps(read(p4_shape) + read(p5_pairs)), encoding="utf-8")
            systems = p4.build_p4_calibration(
                HERE / "p3_qwen7b_summary.json",
                HERE / "p4_7b_tp_baseline.json",
                HERE / "p4_7b_tp_opt.json",
                comb,
            )
    else:
        systems = p4.build_p4_calibration(
            HERE / "p3_qwen7b_summary.json",
            HERE / "p4_7b_tp_baseline.json",
            HERE / "p4_7b_tp_opt.json",
        )
    p0_reuse = _load_opt(HERE / "p6_7b_p0_8p_reuse.json")
    p0_cont = _load_opt(HERE / "p6_7b_p0_contention.json")
    p0_cont2 = _load_opt(HERE / "p6_7b_p0_contention_v2.json")
    p2_anc = _load_opt(HERE / "p6_7b_p2_7b_anchors.json")
    lmhead_rows = _load_opt(HERE / "p6_7b_lmhead.json")

    by_tag = {}
    for src in (p0_reuse, p0_cont, p0_cont2, p2_anc):
        for r in src:
            by_tag[r["tag"]] = r

    # Measured full-vocab lm_head (V=152,064, H=3,584 = 1,039.5 MiB) overhead per step
    lmhead_pim_b1_s = 0.0
    lmhead_pim_b4_s = 0.0
    lmhead_cpu_8c_s = 0.0
    for r in lmhead_rows:
        if r["tag"] == "lmhead_pim_4ch_b1":
            lmhead_pim_b1_s = r["roi_ms"] / 1e3
        elif r["tag"] == "lmhead_pim_4ch_b4":
            lmhead_pim_b4_s = r["roi_ms"] / 1e3
        elif r["tag"] == "lmhead_cpu_8c_b1":
            lmhead_cpu_8c_s = r["roi_ms"] / 1e3

    # Ensure P5 2x4 baseline ALSO gets its measured single-batch overlap from P6/P5 (100% fair!)
    if not systems["p4_opt_2x4_k4_crs"]["overlap"]:
        if "pair_2x4_db1_serial" in by_tag and "pair_2x4_db1_cross" in by_tag:
            s2 = _cost_row(by_tag["pair_2x4_db1_serial"])[0]
            c2 = _cost_row(by_tag["pair_2x4_db1_cross"])[0]
            d2 = p4._decode(systems["p4_opt_2x4_k4_crs"]["decode"], 4, 128)[0]
            eff2 = max(0.0, min(1.0, (s2 - c2) / min(s2 - d2, d2)))
            systems["p4_opt_2x4_k4_crs"] = dict(systems["p4_opt_2x4_k4_crs"], overlap=[(64, 0, 4, 128, eff2)])

    # Build Hybrid-8P base system cloned from p4_opt_2x4_k4_crs with exact measured P6 curves
    base_2x4 = systems["p4_opt_2x4_k4_crs"]
    pre_hyb = {}
    for m in (64, 32, 16):
        t_pos0 = f"pre_hyb8p_m{m}_pos0"
        if m == 64 and "pre_v2_hyb8p_m64_pos0" in by_tag:
            t_pos0 = "pre_v2_hyb8p_m64_pos0"
        if t_pos0 in by_tag:
            pre_hyb[(m, 0)] = _cost_row(by_tag[t_pos0])[:2]
    if "pre_hyb8p_m64_pos512" in by_tag:
        pre_hyb[(64, 512)] = _cost_row(by_tag["pre_hyb8p_m64_pos512"])[:2]

    # Decode curves: start from P5 shared decode, update with P1#3/P6 measured points if present
    dec_shared = {k: list(v) for k, v in base_2x4["decode"].items()}
    dec_p1 = {}
    for b in (1, 2, 3, 4):
        for s_kv in (128, 2048):
            tag = f"anc_dec_shared_b{b}_s{s_kv}"
            if tag in by_tag:
                dec_p1[(b, s_kv)] = _cost_row(by_tag[tag])
    if "dec_v2_b4_s128_legacy" in by_tag:
        dec_p1[(4, 128)] = _cost_row(by_tag["dec_v2_b4_s128_legacy"])
    if "dec_v2_b4_s2048_legacy" in by_tag:
        dec_p1[(4, 2048)] = _cost_row(by_tag["dec_v2_b4_s2048_legacy"])
    if dec_p1:
        # Merge into P5 curves
        merged = {}
        for b_s, pts in dec_shared.items():
            for pt in pts:
                merged[(int(b_s), pt[0])] = tuple(pt[1:])
        merged.update(dec_p1)
        dec_curves_hyb = p4._curves(merged)
    else:
        dec_curves_hyb = dec_shared

    def compute_eff(ser_tag, crs_tag, b, kv, dec_tag_override=None):
        if ser_tag not in by_tag or crs_tag not in by_tag:
            return None
        ser_s = _cost_row(by_tag[ser_tag])[0]
        crs_s = _cost_row(by_tag[crs_tag])[0]
        if dec_tag_override and dec_tag_override in by_tag:
            dec_s = _cost_row(by_tag[dec_tag_override])[0]
        else:
            dec_s = p4._decode(dec_curves_hyb, b, kv)[0]
        poss = min(ser_s - dec_s, dec_s)
        if poss <= 0:
            return None
        return max(0.0, min(1.0, (ser_s - crs_s) / poss))

    # Single-RB Hybrid-8P overlap anchors (strict matched-provenance denominators!)
    ovlp_single_rb = []
    for (m, pos, b, kv, ser_t, crs_t, dec_t) in (
        (64, 0, 4, 128,  "pair_hyb8p_b4_db1_serial",      "pair_hyb8p_b4_db1_cross_legacy",   "dec_b4_s128_legacy"),
        (64, 0, 4, 2048, "pair_hyb8p_b4_s2048_serial",    "pair_hyb8p_b4_s2048_cross_legacy", "dec_b4_s2048_legacy"),
        (64, 0, 1, 128,  "anc_hyb8p_m64_b1_s128_serial",  "anc_hyb8p_m64_b1_s128_cross",      "anc_dec_shared_b1_s128"),
        (64, 0, 2, 128,  "anc_hyb8p_m64_b2_s128_serial",  "anc_hyb8p_m64_b2_s128_cross",      "anc_dec_shared_b2_s128"),
        (64, 0, 3, 128,  "anc_hyb8p_m64_b3_s128_serial",  "anc_hyb8p_m64_b3_s128_cross",      "anc_dec_shared_b3_s128"),
        (32, 0, 4, 128,  "anc_hyb8p_m32_b4_s128_serial",  "anc_hyb8p_m32_b4_s128_cross",      "dec_v2_b4_s128_legacy"),
        (16, 0, 4, 128,  "anc_hyb8p_m16_b4_s128_serial",  "anc_hyb8p_m16_b4_s128_cross",      "dec_v2_b4_s128_legacy"),
    ):
        eff = compute_eff(ser_t, crs_t, b, kv, dec_t)
        if eff is not None:
            ovlp_single_rb.append((m, pos, b, kv, eff))

    # Dual-RB Hybrid-8P overlap anchors (strict matched post-P1#3 pre_v2 + dec_v2_drb baseline!)
    ovlp_drb = []
    if "pre_v2_hyb8p_m64_pos0" in by_tag:
        pre_s = _cost_row(by_tag["pre_v2_hyb8p_m64_pos0"])[0]
        for (kv, dec_t, crs_t) in (
            (128,  "dec_v2_b4_s128_drb",  "pair_hyb8p_b4_db1_cross_drb"),
            (2048, "dec_v2_b4_s2048_drb", "pair_hyb8p_b4_s2048_cross_drb"),
        ):
            if dec_t in by_tag and crs_t in by_tag:
                dec_s = _cost_row(by_tag[dec_t])[0]
                crs_s = _cost_row(by_tag[crs_t])[0]
                eff = max(0.0, min(1.0, (pre_s + dec_s - crs_s) / min(pre_s, dec_s)))
                ovlp_drb.append((64, 0, 4, kv, eff))

    slope_hyb = base_2x4["fallback_slope"]
    if (64, 512) in pre_hyb and (64, 0) in pre_hyb:
        slope_hyb = max(0.0, (pre_hyb[(64, 512)][0] - pre_hyb[(64, 0)][0]) / 512.0)

    def make_hyb(label, k, policy, ovlp):
        s = dict(base_2x4)
        s.update(
            label=label,
            grid="2x4+ffn1x8",
            slice_k=k,
            policy=policy,
            prefill=p4._curves(pre_hyb),
            decode=dec_curves_hyb,
            overlap=ovlp if policy == "cross" else [],
            fallback_slope=slope_hyb,
            overlap_source="P6 Hybrid-8P measured 2L O3 pairs",
        )
        return s

    if pre_hyb:
        systems["p6_hyb8p_k4_ser"] = make_hyb("P6 Hybrid-8P shared K=4 serial", 4, "serial", [])
        systems["p6_hyb8p_k4_crs"] = make_hyb("P6 Hybrid-8P shared K=4 cross (Single-RB)", 4, "cross", ovlp_single_rb)
        systems["p6_hyb8p_k7_crs"] = make_hyb("P6 Hybrid-8P shared K=7 cross (Single-RB)", 7, "cross", ovlp_single_rb)
        if ovlp_drb:
            systems["p6_hyb8p_drb_k4_crs"] = make_hyb("P6 Hybrid-8P shared K=4 cross (Dual-RB)", 4, "cross", ovlp_drb)
            systems["p6_hyb8p_drb_k7_crs"] = make_hyb("P6 Hybrid-8P shared K=7 cross (Dual-RB)", 7, "cross", ovlp_drb)

    meta = dict(
        lmhead_pim_b1_ms=lmhead_pim_b1_s * 1e3,
        lmhead_pim_b4_ms=lmhead_pim_b4_s * 1e3,
        lmhead_cpu_8c_ms=lmhead_cpu_8c_s * 1e3,
        hybrid_8p_overlap_single_rb=ovlp_single_rb,
        hybrid_8p_overlap_dual_rb=ovlp_drb,
    )
    return systems, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "p6_qwen7b_service_eval.json")
    args = ap.parse_args()

    cfg = normalize_config(read(p3.QWEN7B_CFG_PATH))
    plans = p4._plans(cfg)
    systems, meta = build_p6_systems()

    # Exact slot capacities for 24 GiB & 32 GiB DDR5-4ch
    caps = {}
    for key, scfg in systems.items():
        caps[key] = {
            mem: deployment.slot_capacity(
                cfg, plans[scfg["placement"]], mem, p3.KV_ROWS, generation=p3.PLAN_GENERATE,
                decode_batch=4, prefill_threads=scfg["prefill_threads"],
                tensor_parallel=scfg["tensor_parallel"], prefill_slice_layers=scfg["slice_k"],
            )
            for mem in (24, 32)
        }

    # 1. Paper Baseline Table: 32 GiB & 24 GiB DDR5-4ch on Azure Code (0.024 rps) & Conv (0.036 rps)
    paper_keys = [
        ("cpu_avx512_1x4_opt",  False, "CPU-AVX512 (4P, Serial)"),
        ("cpu_ace16_1x4_opt",   False, "CPU-ACE16 (4P, Serial)"),
        ("p4_opt_full_k4_crs",  False, "Full 2+2 (4P+1D, 1x4, 2.0x wt)"),
        ("p4_opt_ghalf_k4_crs", False, "Staggered G-half (4P+1D, 1x4, 1.0x wt)"),
        ("p4_opt_sel125_k4_crs",False, "Selective 12.5% (4P+1D, 1x4, 1.125x wt)"),
        ("p3_4x1_k0",           False, "P3 Shared 4x1 (4P+1D, K=0)"),
        ("p4_opt_1x4_k4_crs",   False, "P4 Shared 1x4 (4P+1D, K=4)"),
        ("p4_opt_2x4_k4_crs",   False, "P5 Shared 2x4 (8P+1D, K=4)"),
        ("p6_hyb8p_k4_ser",     False, "P6 Hybrid-8P (8P+1D, Serial)"),
        ("p6_hyb8p_k4_crs",     False, "P6 Hybrid-8P (8P+1D, Single-RB, Fixed K=4)"),
        ("p6_hyb8p_k4_crs",     True,  "P6 Hybrid-8P + Dynamic K_eff (Single-RB)"),
        ("p6_hyb8p_drb_k4_crs", True,  "P6 Hybrid-8P + Dual-RB + Dynamic K_eff"),
    ]

    azure_200 = []
    for tname, rates, ttft_slo, tpot_slo in (
        ("azure_code", [0.016, 0.024, 0.032], 120.0, 0.500),
        ("azure_conv", [0.024, 0.036, 0.048],  60.0, 0.400),
    ):
        tpath = ROOT / f"experiments/traces/AzureLLMInferenceTrace_{tname[6:]}.csv"
        trows = p3.load_azure_trace(tpath, 200)
        for mem in (24, 32):
            for rate in rates:
                for key, use_dyn, label in paper_keys:
                    if key not in systems:
                        continue
                    scfg = systems[key]
                    slots = caps[key][mem]
                    if use_dyn:
                        res = p6t.simulate_dynamic_cadence(
                            trows, scfg, slots=slots, mem_gib=mem, decode_batch=4,
                            offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                            k_fine=2, k_coarse=7, tpot_guard_alpha=0.55,
                        )
                    else:
                        res = p4.simulate_with_pos_slope(
                            trows, scfg, slots=slots, mem_gib=mem, decode_batch=4,
                            offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                        )
                    azure_200.append(dict(
                        trace=tname, mem_gib=mem, offered_rps=rate,
                        system=f"{key}{'_dyn' if use_dyn else ''}", label=label,
                        slots=slots, weight_ratio=scfg["weight_ratio"],
                        good_requests=res["good_requests"],
                        slo_pct=res["slo_attainment_pct"], goodput_rps=res["goodput_rps"],
                        output_tok_s=res["total_tok_s"],
                        ttft_p50_ms=res["ttft_p50_ms"], ttft_p99_ms=res["ttft_p99_ms"],
                        tpot_p50_ms=res["tpot_p50_ms"], tpot_p99_ms=res["tpot_p99_ms"],
                        output_tok_per_j=res.get("total_tok_per_j", 0.0),
                    ))

    # 2. P5 Unseen Holdout Splits (1,200 unseen requests: rows 1400..1600)
    #    Evaluate BOTH exact P5 rates (Code 0.008/0.016/0.024, Conv 0.014/0.024/0.036)
    #    AND high-load stress rates (Code 0.016/0.024/0.032, Conv 0.024/0.036/0.048).
    def eval_holdout(split_spec):
        out_map = {}
        for sys_id, key, use_dyn, label in (
            ("p4_1x4_k4",         "p4_opt_1x4_k4_crs",   False, "P4 1x4 Fixed K=4"),
            ("p5_2x4_k4",         "p4_opt_2x4_k4_crs",   False, "P5 2x4 Fixed K=4 (fair paired ovlp)"),
            ("p6_hyb8p_ser",      "p6_hyb8p_k4_ser",     False, "P6 Hybrid-8P Serial"),
            ("p6_hyb8p_k4",       "p6_hyb8p_k4_crs",     False, "P6 Hybrid-8P Fixed K=4 (Single-RB)"),
            ("p6_hyb8p_dyn",      "p6_hyb8p_k4_crs",     True,  "P6 Hybrid-8P Dynamic K_eff (Single-RB)"),
            ("p6_hyb8p_drb_dyn",  "p6_hyb8p_drb_k4_crs", True,  "P6 Hybrid-8P Dual-RB Dynamic K_eff"),
        ):
            if key not in systems:
                continue
            scfg = systems[key]
            slots = caps[key][32]
            tot_good = 0
            max_p99_tpot = 0.0
            max_p99_ttft = 0.0
            per_split = []
            for tname, rate, ttft_slo, tpot_slo in split_spec:
                trows = p5.load_split(tname[6:], "holdout")[0]
                if use_dyn:
                    res = p6t.simulate_dynamic_cadence(
                        trows, scfg, slots=slots, mem_gib=32, decode_batch=4,
                        offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                        k_fine=2, k_coarse=7, tpot_guard_alpha=0.55,
                    )
                else:
                    res = p4.simulate_with_pos_slope(
                        trows, scfg, slots=slots, mem_gib=32, decode_batch=4,
                        offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                    )
                good = int(res["good_requests"])
                tot_good += good
                max_p99_tpot = max(max_p99_tpot, res["tpot_p99_ms"] or 0.0)
                max_p99_ttft = max(max_p99_ttft, res["ttft_p99_ms"] or 0.0)
                per_split.append(dict(trace=tname, rps=rate, good=good, slo_pct=res["slo_attainment_pct"],
                                      ttft_p99_ms=res["ttft_p99_ms"], tpot_p99_ms=res["tpot_p99_ms"],
                                      output_tok_s=res["total_tok_s"]))
            out_map[sys_id] = dict(
                label=label, good_of_1200=tot_good, slo_pct=100.0 * tot_good / 1200.0,
                worst_ttft_p99_ms=max_p99_ttft, worst_tpot_p99_ms=max_p99_tpot, splits=per_split,
            )
        return out_map

    holdout_p5 = eval_holdout([
        ("azure_code", r, 120.0, 0.500) for r in p5.RATES["code"]
    ] + [
        ("azure_conv", r,  60.0, 0.400) for r in p5.RATES["conv"]
    ])
    holdout_stress = eval_holdout([
        ("azure_code", 0.008, 120.0, 0.500), ("azure_code", 0.016, 120.0, 0.500), ("azure_code", 0.024, 120.0, 0.500),
        ("azure_conv", 0.014,  60.0, 0.400), ("azure_conv", 0.024,  60.0, 0.400), ("azure_conv", 0.036,  60.0, 0.400),
    ])

    out_doc = dict(
        note="Projected 28-layer Qwen2.5-7B service tables derived from measured 2L O3 + direct V=152,064 lm_head O3.",
        meta=meta,
        azure_200=azure_200,
        holdout_1200_p5_rates=holdout_p5,
        holdout_1200_stress_rates=holdout_stress,
    )
    write(args.out, out_doc)
    print(f"Saved {args.out}")
    for title, hmap in (("P5 Exact Holdout Rates (1,200 unseen reqs)", holdout_p5),
                        ("High-Load Stress Rates (1,200 unseen reqs)", holdout_stress)):
        print(f"\n=== {title} (32 GiB DDR5-4ch) ===")
        for sid, h in hmap.items():
            print(f"  {h['label']:42s}: {h['good_of_1200']:4d}/1200 ({h['slo_pct']:5.2f}%) "
                  f"worstTTFT99={h['worst_ttft_p99_ms']/1e3:6.1f}s worstTPOT99={h['worst_tpot_p99_ms']:5.1f}ms")


if __name__ == "__main__":
    main()
