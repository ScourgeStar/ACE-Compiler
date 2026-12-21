"""Step 4 Full 28-Layer Qwen2.5-7B Calibrated Evaluation (P3 -> P4 Progression).

Calibrates directly from cycle-accurate gem5.fast O3 2-layer Qwen2.5-7B runs:
  - p3_qwen7b_summary.json: CPU-AVX512, CPU-ACE16, PIM-4ch/2ch standalone Decode (S=128/512)
  - p4_7b_tp_baseline.json: P4 baseline 4x1, 2x2, 1x4, 2x4, pos=0 & pos=512, db1/db2/db4
  - p4_7b_tp_opt.json:      P4 Step 2 optimized (nBlock=256, kTail k_blk=512, AVX-512 TP red,
                            0-ULP block-tiled AVX-512 causal attention)

Evaluates 200-request Azure Code & Conv traces with:
  - Exact prepare_batch() physical BF16 KV slot capacities (224 MiB/slot for 4K context)
  - Empirical Prefill context-length attention slope from measured pos=0 vs pos=512 O3 runs
  - Fixed absolute offered arrival rates and fixed absolute SLOs across all architectures
    (no bandwidth-rescaled load/SLO distortion).
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "placement"))
from ace_compiler.framework import digest, read, write
from ace_compiler.weights import normalize_config
import p3_qwen7b_azure_sim as p3

LAYERS_7B = 28
SCALE = LAYERS_7B / 2.0


def build_p4_calibration(p3_path: Path, base_path: Path, opt_path: Path):
    p3_rows = {r["tag"]: r for r in read(p3_path)}
    base_rows = {r["tag"]: r for r in read(base_path)}
    opt_rows = {r["tag"]: r for r in read(opt_path)}

    def s28(rows, tag):
        return rows[tag]["roi_2l_us"] * SCALE * 1e-6

    def gb28(rows, tag, key="dram_rd_mib"):
        val = rows[tag].get(key, rows[tag].get("dram_rd_mb", 0.0))
        return val * (1048576.0 / 1e9) * SCALE

    # Decode calibration (28L) from P3 standalone O3 runs
    def dec_params(t128, t512):
        d128 = s28(p3_rows, t128)
        d512 = s28(p3_rows, t512)
        slope = max(0.0, (d512 - d128) / (4.0 * (512.0 - 128.0)))
        base = max(0.0, d128 - 4.0 * 128.0 * slope)
        return base, slope

    d_avx_b, d_avx_s = dec_params("dec_b4_s128_cpu_avx512", "dec_b4_s512_cpu_avx512")
    d_ace_b, d_ace_s = dec_params("dec_b4_s128_cpu_ace16", "dec_b4_s512_cpu_ace16")
    d_4ch_b, d_4ch_s = dec_params("dec_b4_s128_pim_4ch", "dec_b4_s512_pim_4ch")
    d_2ch_b, d_2ch_s = dec_params("dec_b4_s128_pim_2ch", "dec_b4_s512_pim_2ch")

    # Empirical attention context slope (seconds per M=64 chunk per pos_offset token, 28L)
    attn_slope_base = max(0.0, (s28(base_rows, "pre_1x4_pos512") - s28(base_rows, "pre_1x4")) / 512.0)
    attn_slope_opt = max(0.0, (s28(opt_rows, "pre_1x4_pos512") - s28(opt_rows, "pre_1x4")) / 512.0)

    def emp_ovlp(rows, bname, dec_tag):
        ser = rows[f"pair_1x4_{bname}_serial"]["roi_2l_us"]
        crs = rows[f"pair_1x4_{bname}_cross"]["roi_2l_us"]
        dec = p3_rows[dec_tag]["roi_2l_us"]
        return (ser - crs) / max(dec, 1.0)

    ovlp_base_sh = emp_ovlp(base_rows, "shared_t4", "dec_b4_s128_pim_4ch")
    ovlp_opt_sh = emp_ovlp(opt_rows, "shared_t4", "dec_b4_s128_pim_4ch")
    ovlp_opt_gh = emp_ovlp(opt_rows, "ghalf_t4", "dec_b4_s128_pim_2ch")
    ovlp_opt_full = emp_ovlp(opt_rows, "full_t4", "dec_b4_s128_pim_2ch")

    # Multi-batch empirical overlap factor from db4 runs (shared_t4)
    if "pair_1x4_shared_db4_cross" in opt_rows and "pair_1x4_shared_db4_serial" in opt_rows:
        db4_saved = (opt_rows["pair_1x4_shared_db4_serial"]["roi_2l_us"]
                     - opt_rows["pair_1x4_shared_db4_cross"]["roi_2l_us"])
        ovlp_opt_sh_mb = db4_saved / max(4.0 * p3_rows["dec_b4_s128_pim_4ch"]["roi_2l_us"], 1.0)
    else:
        ovlp_opt_sh_mb = ovlp_opt_sh

    pim_rd_gb = gb28(p3_rows, "dec_b4_s128_pim_4ch", "dram_rd_mb")
    pim_burst_gb = gb28(p3_rows, "dec_b4_s128_pim_4ch", "pim_burst_mb")
    pre16_ratio = p3_rows["pre_m16_1p_shared"]["roi_2l_us"] / max(p3_rows["pre_m64_4p_shared"]["roi_2l_us"], 1.0)

    def make_sys(label, place, policy, wr, pim_ch, cores, pre64_s, attn_s, dec_b, dec_s,
                 ovlp, dram_pre_gb, dram_dec_gb, pim_b_gb, slice_k, skew=0):
        return {
            "label": label, "placement": place, "policy": policy, "layer_skew": skew,
            "weight_ratio": wr, "pim_channels": pim_ch, "cores": cores,
            "pre64_s": pre64_s, "pre16_s": pre64_s * min(0.75, pre16_ratio * 0.85),
            "attn_slope_s_per_pos": attn_s,
            "dec_b4_base_s": dec_b, "dec_kv_s_per_tok": dec_s,
            "emp_ovlp_frac": ovlp,
            "dram_rd_gb_per_pre64": dram_pre_gb, "dram_rd_gb_per_pre16": dram_pre_gb * 0.4,
            "dram_rd_gb_per_dec4": dram_dec_gb, "pim_burst_gb_per_dec4": pim_b_gb,
            "slice_k": slice_k,
        }

    p_4x1_base = s28(base_rows, "pre_4x1_fused")
    p_1x4_base = s28(base_rows, "pre_1x4")
    p_1x4_opt = s28(opt_rows, "pre_1x4")
    p_2x4_opt = s28(opt_rows, "pre_2x4_8p")
    # 2-channel Prefill latencies for g_half and full (subtracting standalone 2-ch Decode from serial pair)
    p_gh_opt = max(p_1x4_opt, s28(opt_rows, "pair_1x4_ghalf_t4_serial") - s28(p3_rows, "dec_b4_s128_pim_2ch"))
    p_full_opt = max(p_1x4_opt, s28(opt_rows, "pair_1x4_full_t4_serial") - s28(p3_rows, "dec_b4_s128_pim_2ch"))

    return {
        "cpu_avx512_4x1": make_sys(
            "CPU-AVX512 (4x1 Baseline)", "cpu", "serial", 1.0, 0, 4,
            p_4x1_base, attn_slope_base, d_avx_b, d_avx_s, 0.0,
            gb28(base_rows, "pre_4x1_fused"), gb28(p3_rows, "dec_b4_s128_cpu_avx512", "dram_rd_mb"), 0.0, 0),
        "cpu_ace16_1x4_opt": make_sys(
            "CPU-ACE16 (1x4 Opt Prefill)", "cpu_ace", "serial", 1.0, 0, 4,
            p_1x4_opt, attn_slope_opt, d_ace_b, d_ace_s, 0.0,
            gb28(opt_rows, "pre_1x4"), gb28(p3_rows, "dec_b4_s128_cpu_ace16", "dram_rd_mb"), 0.0, 0),
        "p3_4x1_k0": make_sys(
            "P3 4x1 Shared K=0 (1.0x)", "shared", "cross", 1.0, 4, 5,
            p_4x1_base, attn_slope_base, d_4ch_b, d_4ch_s, 0.329,
            gb28(base_rows, "pre_4x1_fused"), pim_rd_gb, pim_burst_gb, 0),
        "p4_base_1x4_k4": make_sys(
            "P4 Base 1x4 Shared K=4 (1.0x)", "shared", "cross", 1.0, 4, 5,
            p_1x4_base, attn_slope_base, d_4ch_b, d_4ch_s, ovlp_base_sh,
            gb28(base_rows, "pre_1x4"), pim_rd_gb, pim_burst_gb, 4),
        "p4_opt_1x4_k0_ser": make_sys(
            "P4 Opt 1x4 Shared K=0 Serial", "shared", "serial", 1.0, 4, 5,
            p_1x4_opt, attn_slope_opt, d_4ch_b, d_4ch_s, 0.0,
            gb28(opt_rows, "pre_1x4"), pim_rd_gb, pim_burst_gb, 0),
        "p4_opt_1x4_k4_ser": make_sys(
            "P4 Opt 1x4 Shared K=4 Serial", "shared", "serial", 1.0, 4, 5,
            p_1x4_opt, attn_slope_opt, d_4ch_b, d_4ch_s, 0.0,
            gb28(opt_rows, "pre_1x4"), pim_rd_gb, pim_burst_gb, 4),
        "p4_opt_1x4_k4_crs": make_sys(
            "P4 Opt 1x4 Shared K=4 Cross (1.0x)", "shared", "cross", 1.0, 4, 5,
            p_1x4_opt, attn_slope_opt, d_4ch_b, d_4ch_s, max(ovlp_opt_sh, ovlp_opt_sh_mb),
            gb28(opt_rows, "pre_1x4"), pim_rd_gb, pim_burst_gb, 4),
        "p4_opt_2x4_k4_crs": make_sys(
            "P4 Opt 2x4 Shared K=4 Cross (8P+1D)", "shared", "cross", 1.0, 4, 9,
            p_2x4_opt, attn_slope_opt * 0.5, d_4ch_b, d_4ch_s, max(ovlp_opt_sh, ovlp_opt_sh_mb),
            gb28(opt_rows, "pre_2x4_8p"), pim_rd_gb, pim_burst_gb, 4),
        "p4_opt_ghalf_k4_crs": make_sys(
            "P4 Opt 1x4 Half-Depth G=14 K=4 (1.0x)", "g_half", "cross", 1.0, 4, 5,
            p_gh_opt, attn_slope_opt, d_2ch_b, d_2ch_s, ovlp_opt_gh,
            gb28(opt_rows, "pair_1x4_ghalf_t4_cross"), pim_rd_gb, pim_burst_gb, 4, skew=14),
        "p4_opt_full_k4_crs": make_sys(
            "P4 Opt 1x4 Full 2+2 K=4 (2.0x)", "full", "cross", 2.0, 2, 5,
            p_full_opt, attn_slope_opt, d_2ch_b, d_2ch_s, ovlp_opt_full,
            gb28(opt_rows, "pair_1x4_full_t4_cross"), pim_rd_gb, pim_burst_gb, 4),
    }


def simulate_with_pos_slope(trace_rows, scfg, *, slots, mem_gib, bw_scale,
                            dram_w_per_gib, pim_w_per_ch, pim_ch_mult,
                            offered_rps, ttft_slo_s, tpot_slo_s):
    """Exact discrete-event replay incorporating measured pos-dependent attention time."""
    if slots <= 0:
        return {"oom": True, "slo_attainment_pct": 0.0, "goodput_rps": 0.0,
                "total_tok_s": 0.0, "ttft_p99_ms": None, "tpot_p99_ms": None,
                "total_tok_per_j": 0.0, "good_tok_per_j": 0.0}
    width = scfg["slice_k"] or LAYERS_7B
    raw_span = max(1e-6, trace_rows[-1][0] - trace_rows[0][0])
    t_mult = (len(trace_rows) / offered_rps) / raw_span
    reqs = [
        {"id": i + 1, "arr": (t - trace_rows[0][0]) * t_mult, "ctx": c, "gen": g,
         "prefilled": 0, "produced": 0, "first_t": None, "finish_t": None}
        for i, (t, c, g) in enumerate(trace_rows)
    ]
    now = 0.0
    next_idx = 0
    active = {}
    prefill_req = None
    cursor = 0
    layer_begin = 0
    completed = 0
    total_host_gb = total_pim_gb = total_macs = 0.0
    MACS_PER_DEC_TOK = 28.0 * 233_046_016.0

    while completed < len(reqs):
        if not active:
            now = max(now, reqs[next_idx]["arr"])
        if prefill_req is None and len(active) < slots and next_idx < len(reqs) and reqs[next_idx]["arr"] <= now:
            slot = next(i for i in range(slots) if i not in active)
            prefill_req = active[slot] = reqs[next_idx]
            prefill_req["slot"] = slot
            next_idx += 1

        dec_batch = []
        for slot in sorted(active, key=lambda s: (s - cursor) % slots):
            if active[slot]["produced"]:
                dec_batch.append(active[slot])
                if len(dec_batch) == 4:
                    break
        if dec_batch:
            cursor = (dec_batch[-1]["slot"] + 1) % slots

        t_pre = 0.0
        layer_end = prefill_chunk = 0
        if prefill_req is not None:
            prefill_chunk = min(64, prefill_req["ctx"] - prefill_req["prefilled"])
            layer_end = min(LAYERS_7B, layer_begin + width)
            frac = (layer_end - layer_begin) / LAYERS_7B
            base_c = (scfg["pre16_s"] if prefill_chunk <= 16
                      else scfg["pre64_s"] * (prefill_chunk / 64.0))
            pos_extra = scfg["attn_slope_s_per_pos"] * prefill_req["prefilled"] * (prefill_chunk / 64.0)
            t_pre = ((base_c / bw_scale) + pos_extra) * frac
            total_host_gb += scfg["dram_rd_gb_per_pre64"] * (prefill_chunk / 64.0) * frac

        t_dec = 0.0
        if dec_batch:
            b = len(dec_batch)
            mean_kv = sum(r["prefilled"] + r["produced"] for r in dec_batch) / b
            wf = (0.72 + 0.0933 * (b - 1)) if scfg["pim_channels"] > 0 else (0.45 + 0.1833 * (b - 1))
            t_dec = (scfg["dec_b4_base_s"] * wf + b * mean_kv * scfg["dec_kv_s_per_tok"]) / bw_scale
            total_host_gb += scfg["dram_rd_gb_per_dec4"]
            total_pim_gb += scfg["pim_burst_gb_per_dec4"]
            total_macs += MACS_PER_DEC_TOK * b

        skew = scfg["layer_skew"]
        if prefill_req is not None and dec_batch and scfg["policy"] == "cross" and layer_begin + skew < LAYERS_7B:
            ovlp = scfg["emp_ovlp_frac"]
            saved = min(t_pre, t_dec) * ovlp if ovlp >= 0 else t_dec * ovlp
            dt = t_pre + t_dec - saved
        else:
            dt = t_pre + t_dec

        now += dt
        if prefill_req is not None:
            layer_begin = layer_end
            if layer_end == LAYERS_7B:
                layer_begin = 0
                prefill_req["prefilled"] += prefill_chunk
                if prefill_req["prefilled"] == prefill_req["ctx"]:
                    prefill_req["produced"] = 1
                    prefill_req["first_t"] = now
                    if prefill_req["gen"] == 1:
                        prefill_req["finish_t"] = now
                        del active[prefill_req["slot"]]
                        completed += 1
                    prefill_req = None
        for r in dec_batch:
            r["produced"] += 1
            if r["produced"] == r["gen"]:
                r["finish_t"] = now
                del active[r["slot"]]
                completed += 1

    elapsed = max(r["finish_t"] for r in reqs)
    ttfts = sorted(r["first_t"] - r["arr"] for r in reqs)
    tpots = sorted((r["finish_t"] - r["first_t"]) / (r["gen"] - 1) for r in reqs if r["gen"] > 1)
    tot_tok = sum(r["gen"] for r in reqs)
    good = sum(1 for r in reqs
               if (r["first_t"] - r["arr"]) <= ttft_slo_s
               and ((r["finish_t"] - r["first_t"]) / max(1, r["gen"] - 1)) <= tpot_slo_s)
    good_tok = sum(r["gen"] for r in reqs
                   if (r["first_t"] - r["arr"]) <= ttft_slo_s
                   and ((r["finish_t"] - r["first_t"]) / max(1, r["gen"] - 1)) <= tpot_slo_s)

    def pct(arr, p):
        return arr[min(len(arr) - 1, (p * len(arr) + 99) // 100 - 1)]

    cpu_w = {4: 42.0, 5: 48.0, 9: 68.0}.get(scfg["cores"], 48.0)
    dyn_j = total_host_gb * 1e9 * 24e-12 + total_pim_gb * 1e9 * 4.5e-12 + total_macs * 0.4e-12
    tot_j = (cpu_w + dram_w_per_gib * mem_gib + pim_w_per_ch * scfg["pim_channels"] * pim_ch_mult) * elapsed + dyn_j
    return {
        "oom": False, "elapsed_s": elapsed, "offered_rps": offered_rps,
        "slo_attainment_pct": 100.0 * good / len(reqs),
        "goodput_rps": good / elapsed, "goodput_tok_s": good_tok / elapsed,
        "total_tok_s": tot_tok / elapsed,
        "ttft_p50_ms": pct(ttfts, 50) * 1e3, "ttft_p99_ms": pct(ttfts, 99) * 1e3,
        "tpot_p50_ms": pct(tpots, 50) * 1e3 if tpots else 0.0,
        "tpot_p99_ms": pct(tpots, 99) * 1e3 if tpots else 0.0,
        "energy_j": tot_j, "total_tok_per_j": tot_tok / tot_j, "good_tok_per_j": good_tok / tot_j,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3-json", type=Path, default=ROOT / "experiments/placement/p3_qwen7b_summary.json")
    ap.add_argument("--base-json", type=Path, required=True)
    ap.add_argument("--opt-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-reqs", type=int, default=200)
    args = ap.parse_args()

    cfg = normalize_config(read(p3.QWEN7B_CFG_PATH))
    cal = build_p4_calibration(args.p3_json, args.base_json, args.opt_json)
    caps = {
        pol: {mem: p3.qwen7b_slot_capacity(cfg, pol, mem) for mem in (24, 32, 64)}
        for pol in ("cpu", "cpu_ace", "shared", "g_half", "g4", "selective_12.5", "full")
    }
    traces = {
        f"azure_{s}": p3.load_azure_trace(ROOT / f"experiments/traces/AzureLLMInferenceTrace_{s}.csv", args.max_reqs)
        for s in ("code", "conv")
    }
    # Fixed offered loads and fixed absolute SLOs across ALL memory profiles!
    profiles = [
        (24, "ddr5_4ch", 1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "ddr5_4ch", 1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "lpddr5x_8ch", 1.45, 0.22, 0.8, 2, 5.5, 3.5),
    ]
    rows = []
    for tname, trows in traces.items():
        if tname == "azure_code":
            rates, ttft_slo, tpot_slo = [0.008, 0.016, 0.024, 0.032], 120.0, 0.500
        else:
            rates, ttft_slo, tpot_slo = [0.014, 0.024, 0.036, 0.048], 60.0, 0.400
        for mem, dram, bw, dw, pw, pm, dc, pc in profiles:
            for key, scfg in cal.items():
                slots = caps[scfg["placement"]][mem]
                cost = 100.0 + dc * mem + pc * scfg["pim_channels"] * pm
                for r in rates:
                    res = simulate_with_pos_slope(
                        trows, scfg, slots=slots, mem_gib=mem, bw_scale=bw,
                        dram_w_per_gib=dw, pim_w_per_ch=pw, pim_ch_mult=pm,
                        offered_rps=r, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                    )
                    rows.append(dict(trace=tname, mem_gib=mem, dram=dram, system=key,
                                     label=scfg["label"], slots=slots, cost=cost,
                                     slice_k=scfg["slice_k"], **res))

    out_obj = {
        "sources": {
            "p3_sha256": digest(args.p3_json),
            "base_sha256": digest(args.base_json),
            "opt_sha256": digest(args.opt_json),
        },
        "calibration": cal,
        "capacities_4k": caps,
        "runs": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, out_obj)
    print(f"Saved P4 28L Qwen2.5-7B Azure projection to {args.out}")
    for tname in ("azure_conv", "azure_code"):
        ref_r = 0.024 if tname == "azure_conv" else 0.016
        print(f"\n=== {tname} @ 32 GiB DDR5-4ch (Fixed rate={ref_r} rps) ===")
        for x in rows:
            if x["trace"] == tname and x["mem_gib"] == 32 and x["dram"] == "ddr5_4ch" and abs(x["offered_rps"] - ref_r) < 1e-6:
                p99t = (x["ttft_p99_ms"] or 0.0) / 1e3
                p99d = x["tpot_p99_ms"] or 0.0
                print(
                    f"{x['system']:20s} K={x['slice_k']} slots={x['slots']:2d} "
                    f"slo={x['slo_attainment_pct']:5.1f}% good={x['goodput_rps']:.4f} "
                    f"tok/s={x['total_tok_s']:5.2f} p99T={p99t:6.1f}s p99D={p99d:6.1f}ms "
                    f"tok/J={x['total_tok_per_j']:.4f}"
                )


if __name__ == "__main__":
    main()
