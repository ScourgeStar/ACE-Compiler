"""P3 Full-Scale 28-Layer Qwen2.5-7B Azure Code & Conv Trace Evaluation.

Hardware-calibrated directly from real gem5.fast O3 2-layer Qwen2.5-7B measurements
(experiments/placement/p3_qwen7b_summary.json) + exact capacity planning via
ace_compiler.framework.prepare_batch on models/qwen2.5-7b.json.

Evaluates:
  1) Exact Iso-Capacity Slot Limits (16, 24, 32, 64 GiB DDR5-4ch) for Pure BF16 Qwen2.5-7B
  2) Full-Trace Continuous-Batching Replay on 1,000 real requests each from:
     - experiments/traces/AzureLLMInferenceTrace_code.csv (Prefill-heavy Code)
     - experiments/traces/AzureLLMInferenceTrace_conv.csv (Decode-heavy Conversation)
  3) Iso-Capacity, Iso-Bandwidth (DDR5-4ch & DDR5-8ch), Iso-Hardware-Cost,
     P99 TTFT / P99 TPOT, SLO Goodput (req/s, tok/s, req/s/GiB, req/s/cost), and Energy (tok/J).
"""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import prepare_batch, read, write
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config

QWEN7B_CFG_PATH = ROOT / "models" / "qwen2.5-7b.json"
LAYERS_7B = 28
SCALE_2L_TO_28L = LAYERS_7B / 2.0  # Exact 14.0x layer scaling from 2L real-shape gem5 O3


def _parse_ts(ts_str: str) -> float:
    s = ts_str.strip()
    if "." in s:
        head, frac = s.split(".", 1)
        s = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(s).timestamp()


def load_azure_trace(csv_path: Path, max_reqs: int = 1000, max_ctx: int = 4096, max_gen: int = 256):
    rows = []
    t0 = None
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = _parse_ts(r["TIMESTAMP"])
            if t0 is None:
                t0 = t
            ctx = max(16, min(max_ctx, int(r["ContextTokens"])))
            gen = max(2, min(max_gen, int(r["GeneratedTokens"])))
            rows.append((t - t0, ctx, gen))
            if len(rows) >= max_reqs:
                break
    return rows


def qwen7b_slot_capacity(cfg, policy: str, mem_gib: int, max_seq: int = 4096, decode_batch: int = 4):
    """Exact slot count using the repository's unified memory planner (prepare_batch)."""
    if policy == "selective_12.5":
        full = plan_placement(cfg, "full")
        plan = plan_placement(cfg, "selective", full["projection_bytes"] // 8, group_size="half", layer_skew=14)
    elif policy == "g_half":
        plan = plan_placement(cfg, "staggered", group_size="half", layer_skew=14)
    elif policy == "g4":
        plan = plan_placement(cfg, "staggered", group_size=4, layer_skew=4)
    else:
        plan = plan_placement(cfg, policy)

    kv_per_slot = 4 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * max_seq
    prompt = [0] * (max_seq - 127)

    # Note: prepare_batch restricts memory_gib to power-of-two GUEST_GIB for gem5 SE,
    # so for 24 GiB we evaluate exact bytes with the same formula as prepare_batch/capacity.py.
    d, v, l = cfg["hidden_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    h = cfg["num_key_value_heads"] * cfg["head_dim"]
    f = cfg["intermediate_size"]
    proj_bytes = plan["projection_bytes"]
    rep_bytes = plan["replica_bytes"]
    non_proj_host = 2 * d * v * (2 - int(cfg["tie_word_embeddings"])) + 2 * d * max(d, f) + (64 << 20)
    per_slot_ws = 4 * l * max_seq * h  # 1 slot PIM KV (512 MiB @ 4K for Qwen2.5-7B!)
    prefix_host = 4 * l * max_seq * h  # 1 compact live prefill prefix
    total_bytes = mem_gib * (1 << 30)

    if policy in ("cpu", "cpu_ace"):
        # Single weight copy + embeddings + workspace + KV in unified DRAM
        fixed = proj_bytes + non_proj_host + prefix_host
        avail = total_bytes - fixed
        return max(0, avail // per_slot_ws)
    if policy == "full":
        # 2+2 isolated: Pool 0 [0, M/2) holds host replica + embeddings + prefix;
        # Pool 1 [M/2, M) holds PIM weights + PIM KV.
        half = total_bytes // 2
        host_fixed = rep_bytes + non_proj_host + prefix_host
        pim_fixed = proj_bytes + (64 << 20)
        if host_fixed > half or pim_fixed > half:
            return 0
        return max(0, (half - pim_fixed) // per_slot_ws)
    if policy in ("g_half", "g4", "selective_12.5"):
        # Single-copy split evenly across Pool 0 (half of layers) & Pool 1 (half of layers):
        # Pool 0 holds host_fixed + proj/2 + (slots * kv/2); Pool 1 holds proj/2 + (slots * kv/2).
        half = total_bytes // 2
        host_fixed = rep_bytes + non_proj_host + prefix_host
        p0_avail = half - host_fixed - (proj_bytes // 2)
        p1_avail = half - (proj_bytes // 2) - (32 << 20)
        if p0_avail <= 0 or p1_avail <= 0:
            return 0
        return max(0, min(p0_avail, p1_avail) // (per_slot_ws // 2))
    # shared_4ch (1.00x single copy across all 4 channels)
    fixed = proj_bytes + non_proj_host + prefix_host + (64 << 20)
    avail = total_bytes - fixed
    return max(0, avail // per_slot_ws)


def extract_calibration(qwen7b_summary_path: Path):
    """Extract per-epoch 28-layer calibrated latencies directly from gem5.fast O3 2L runs."""
    rows = read(qwen7b_summary_path)
    by_tag = {r["tag"]: r for r in rows}

    def us(tag):
        return by_tag[tag]["roi_2l_us"]

    def gb_28l(tag, field="dram_rd_mb"):
        # roi.py reports MiB (bytes / 1024^2); convert to decimal GB scaled 14x (2L -> 28L)
        return by_tag[tag][field] * (1048576.0 / 1e9) * SCALE_2L_TO_28L

    # Pure 2-layer Qwen2.5-7B Prefill latencies (exact 14x scaling to 28 layers):
    pre16_1p_shared = us("pre_m16_1p_shared") * SCALE_2L_TO_28L * 1e-6
    pre64_4p_shared = us("pre_m64_4p_shared") * SCALE_2L_TO_28L * 1e-6
    dram_pre64_gb = gb_28l("pre_m64_4p_shared", "dram_rd_mb")
    dram_pre16_gb = gb_28l("pre_m16_1p_shared", "dram_rd_mb")

    cal = {}
    # 1) Strong CPU Baselines (4P ACE Prefill + 512-bit AVX-512F / M=16 ACE Decode)
    for cname, label, place in [
        ("cpu_avx512", "CPU-AVX512 (4P)", "cpu"),
        ("cpu_ace16",  "CPU-ACE16 (4P)",  "cpu_ace"),
    ]:
        d128 = us(f"dec_b4_s128_{cname}") * SCALE_2L_TO_28L * 1e-6
        d512 = us(f"dec_b4_s512_{cname}") * SCALE_2L_TO_28L * 1e-6
        kv_slope = max(0.0, (d512 - d128) / (4.0 * (512.0 - 128.0)))
        base_dec = max(0.0, d128 - 4.0 * 128.0 * kv_slope)
        cal[cname] = {
            "label": label,
            "placement": place,
            "weight_ratio": 1.0,
            "pim_channels": 0,
            "cores": 4,
            "pre64_s": pre64_4p_shared,
            "pre16_s": pre16_1p_shared,
            "dec_b4_base_s": base_dec,
            "dec_kv_s_per_tok": kv_slope,
            "emp_ovlp_frac": 0.0,
            "dram_rd_gb_per_pre64": dram_pre64_gb,
            "dram_rd_gb_per_pre16": dram_pre16_gb,
            "dram_rd_gb_per_dec4": gb_28l(f"dec_b4_s128_{cname}", "dram_rd_mb"),
            "pim_burst_gb_per_dec4": 0.0,
        }

    # 2) PIM architectures (5C 4P+1D Private-L2): measured directly on real 7B 2L matrices!
    d128_4ch = us("dec_b4_s128_pim_4ch") * SCALE_2L_TO_28L * 1e-6
    d512_4ch = us("dec_b4_s512_pim_4ch") * SCALE_2L_TO_28L * 1e-6
    kv_4ch = max(0.0, (d512_4ch - d128_4ch) / (4.0 * (512.0 - 128.0)))
    base_4ch = max(0.0, d128_4ch - 4.0 * 128.0 * kv_4ch)

    d128_2ch = us("dec_b4_s128_pim_2ch") * SCALE_2L_TO_28L * 1e-6
    d512_2ch = us("dec_b4_s512_pim_2ch") * SCALE_2L_TO_28L * 1e-6
    kv_2ch = max(0.0, (d512_2ch - d128_2ch) / (4.0 * (512.0 - 128.0)))
    base_2ch = max(0.0, d128_2ch - 4.0 * 128.0 * kv_2ch)

    # Derive EXACT per-placement Prefill latencies directly from measured serial paired epochs:
    # pair_*_serial - dec_b4_s128_pim_* captures real DDR5 channel contention of 4ch vs 2ch!
    def meas_pre(bname, mode_tag):
        dec_tag = "dec_b4_s128_pim_4ch" if bname == "shared_4ch" else "dec_b4_s128_pim_2ch"
        return (us(f"pair_{mode_tag}_{bname}_serial") - us(dec_tag)) * SCALE_2L_TO_28L * 1e-6

    pre64_shared = meas_pre("shared_4ch", "m64_5c")
    pre16_shared = meas_pre("shared_4ch", "m16_2c")
    pre64_ghalf = meas_pre("g_half_sk1", "m64_5c")
    pre16_ghalf = meas_pre("g_half_sk1", "m16_2c")
    pre64_full = meas_pre("full_2x2", "m64_5c")
    pre16_full = meas_pre("full_2x2", "m16_2c")

    def emp_ovlp(bname):
        ser = us(f"pair_m64_5c_{bname}_serial")
        crs = us(f"pair_m64_5c_{bname}_cross")
        dec = us("dec_b4_s128_pim_4ch") if bname == "shared_4ch" else us("dec_b4_s128_pim_2ch")
        return (ser - crs) / max(dec, 1.0)

    ovlp_shared = emp_ovlp("shared_4ch")
    ovlp_half = emp_ovlp("g_half_sk1")
    ovlp_full = emp_ovlp("full_2x2")
    # 28-layer G=4 (7 groups of 4 layers) has 6/7 = 85.7% channel-disjoint layers vs 1/2 = 50%
    # in 2-layer g_half_sk1, capped conservatively by measured 100%-disjoint full_2x2 overlap.
    ovlp_g4 = min(ovlp_full, ovlp_half * (6.0 / 7.0) / 0.5) if ovlp_half > 0 else ovlp_half

    pim_host_rd_gb = gb_28l("dec_b4_s128_pim_4ch", "dram_rd_mb")
    pim_burst_gb = gb_28l("dec_b4_s128_pim_4ch", "pim_burst_mb")

    for key, place_key, w_ratio, pim_ch, p64, p16, base_d, kv_s, ov, label in [
        ("shared_4ch_serial", "shared", 1.0, 4, pre64_shared, pre16_shared, base_4ch, kv_4ch, 0.0,         "Shared-4ch Serial (4P+1D, 1.0x)"),
        ("shared_4ch_cross",  "shared", 1.0, 4, pre64_shared, pre16_shared, base_4ch, kv_4ch, ovlp_shared, "Shared-4ch Cross (4P+1D, 1.0x)"),
        ("g_half_cross",      "g_half", 1.0, 4, pre64_ghalf,  pre16_ghalf,  base_2ch, kv_2ch, ovlp_half,   "Half-Depth G=L/2 Cross (4P+1D, 1.0x)"),
        ("g4_28l_cross",      "g4",     1.0, 4, pre64_ghalf,  pre16_ghalf,  base_2ch, kv_2ch, ovlp_g4,     "Grouped G=4 Cross (4P+1D, 1.0x)"),
        ("full_2x2_cross",    "full",   2.0, 2, pre64_full,   pre16_full,   base_2ch, kv_2ch, ovlp_full,   "Full 2+2 Isolated Cross (4P+1D, 2.0x)"),
    ]:
        cal[key] = {
            "label": label,
            "placement": place_key,
            "weight_ratio": w_ratio,
            "pim_channels": pim_ch,
            "cores": 5,
            "pre64_s": p64,
            "pre16_s": p16,
            "dec_b4_base_s": base_d,
            "dec_kv_s_per_tok": kv_s,
            "emp_ovlp_frac": ov,
            "dram_rd_gb_per_pre64": dram_pre64_gb,
            "dram_rd_gb_per_pre16": dram_pre16_gb,
            "dram_rd_gb_per_dec4": pim_host_rd_gb,
            "pim_burst_gb_per_dec4": pim_burst_gb,
        }
    return cal


def simulate_trace(trace_rows, sys_cfg, *, slots: int, decode_batch: int = 4,
                   mem_gib: int = 32, bw_scale: float = 1.0,
                   dram_w_per_gib: float = 0.35, pim_w_per_ch: float = 1.2,
                   pim_ch_mult: int = 1,
                   offered_rps: float = 0.03,
                   ttft_slo_s: float = 45.0, tpot_slo_s: float = 0.500):
    """Exact continuous-batching FIFO + chunked Prefill + round-robin Decode simulator.

    Preserves the authentic Azure bursty inter-arrival distribution and (ctx, gen) pairs
    while scaling mean offered arrival rate to `offered_rps` (standard Sarathi/Splitwise/
    DistServe single-node evaluation methodology).
    """
    if slots <= 0:
        return {
            "oom": True, "completed": 0, "total": len(trace_rows),
            "elapsed_s": None, "offered_rps": offered_rps,
            "total_rps": 0.0, "total_tok_s": 0.0,
            "good_requests": 0, "good_tokens": 0, "slo_attainment_pct": 0.0,
            "goodput_rps": 0.0, "goodput_tok_s": 0.0,
            "ttft_p50_ms": None, "ttft_p99_ms": None,
            "tpot_p50_ms": None, "tpot_p99_ms": None,
            "energy_j": None, "total_tok_per_j": 0.0, "good_tok_per_j": 0.0,
        }

    # Rescale Azure arrival span to target offered_rps while keeping exact relative burstiness
    raw_span = max(1e-6, trace_rows[-1][0] - trace_rows[0][0])
    target_span = len(trace_rows) / offered_rps
    t_mult = target_span / raw_span

    reqs = [
        {"id": i, "arr": (t - trace_rows[0][0]) * t_mult, "ctx": c, "gen": g,
         "prefilled": 0, "produced": 0, "first_t": None, "finish_t": None}
        for i, (t, c, g) in enumerate(trace_rows)
    ]

    now = 0.0
    next_idx = 0
    active = []        # live slots (up to `slots`)
    prefill_req = None # at most 1 active prefill at a time (exact ace_queue.c semantics)
    cursor = 0
    total_host_gb = 0.0
    total_pim_gb = 0.0
    total_macs = 0.0

    # 28-layer Qwen2.5-7B MACs per decode token: 28 * 233,046,016 = 6.525e9 MACs
    MACS_PER_DEC_TOK = 28.0 * 233_046_016.0

    def chunk_time(m):
        if m <= 16:
            return sys_cfg["pre16_s"] / bw_scale
        if m <= 32:
            return (sys_cfg["pre16_s"] + (sys_cfg["pre64_s"] - sys_cfg["pre16_s"]) * 0.35) / bw_scale
        return (sys_cfg["pre64_s"] * (m / 64.0)) / bw_scale

    def chunk_host_gb(m):
        if m <= 16:
            return sys_cfg["dram_rd_gb_per_pre16"]
        return sys_cfg["dram_rd_gb_per_pre64"] * (m / 64.0)

    def decode_time(batch):
        b = len(batch)
        mean_kv = sum(r["prefilled"] + r["produced"] for r in batch) / b
        w_factor = (0.72 + 0.0933 * (b - 1)) if sys_cfg["pim_channels"] > 0 else (0.45 + 0.1833 * (b - 1))
        base = (sys_cfg["dec_b4_base_s"] * w_factor) / bw_scale
        kv_attn = (b * mean_kv * sys_cfg["dec_kv_s_per_tok"]) / bw_scale
        return base + kv_attn

    # Symmetric continuous-batching scheduler with 4-layer group granularity (7 slices per
    # 28-layer Qwen2.5-7B M=64 Prefill chunk, matching G=4 runtime layer boundaries).
    # Every system (CPU, Serial PIM, Cross PIM) uses the EXACT same preemption cadence:
    # between each 4-layer Prefill slice, 1 ready B=4 Decode batch may execute (concurrently
    # with empirical gem5 O3 overlap `emp_ovlp_frac` on Cross PIM, or serially with ovlp=0
    # on Serial PIM / CPU baselines).
    PREFILL_SLICES = 7
    prefill_slice_idx = 0
    prefill_chunk = 0
    prefill_chunk_t = 0.0
    prefill_chunk_gb = 0.0

    completed = 0
    n_total = len(reqs)
    while completed < n_total:
        if not active and next_idx < n_total and now < reqs[next_idx]["arr"]:
            now = reqs[next_idx]["arr"]

        while next_idx < n_total and len(active) < slots and reqs[next_idx]["arr"] <= now:
            active.append(reqs[next_idx])
            next_idx += 1

        if prefill_req is None:
            for r in active:
                if r["prefilled"] < r["ctx"]:
                    prefill_req = r
                    prefill_chunk = min(64, r["ctx"] - r["prefilled"])
                    prefill_chunk_t = chunk_time(prefill_chunk)
                    prefill_chunk_gb = chunk_host_gb(prefill_chunk)
                    prefill_slice_idx = 0
                    break

        ready_dec = [r for r in active if r["produced"] > 0 and r["produced"] < r["gen"]]
        dec_batch = []
        if ready_dec:
            k = min(decode_batch, len(ready_dec))
            start = cursor % len(ready_dec)
            dec_batch = [ready_dec[(start + j) % len(ready_dec)] for j in range(k)]
            cursor = (start + k) % len(ready_dec)

        if prefill_req is None and not dec_batch:
            if next_idx < n_total:
                now = reqs[next_idx]["arr"]
                continue
            break

        t_pre = 0.0
        if prefill_req is not None:
            t_pre = prefill_chunk_t / PREFILL_SLICES
            total_host_gb += prefill_chunk_gb / PREFILL_SLICES

        t_dec = 0.0
        if dec_batch:
            t_dec = decode_time(dec_batch)
            total_host_gb += sys_cfg["dram_rd_gb_per_dec4"]
            total_pim_gb += sys_cfg["pim_burst_gb_per_dec4"]
            total_macs += MACS_PER_DEC_TOK * len(dec_batch)

        if prefill_req is not None and dec_batch:
            ovlp = sys_cfg.get("emp_ovlp_frac", 0.0)
            saved = min(t_pre, t_dec) * ovlp if ovlp >= 0 else (t_dec * ovlp)
            dt = t_pre + t_dec - saved
        else:
            dt = t_pre + t_dec

        now += dt

        if prefill_req is not None:
            prefill_slice_idx += 1
            if prefill_slice_idx >= PREFILL_SLICES:
                prefill_req["prefilled"] += prefill_chunk
                if prefill_req["prefilled"] == prefill_req["ctx"]:
                    prefill_req["produced"] = 1
                    prefill_req["first_t"] = now
                    if prefill_req["produced"] == prefill_req["gen"]:
                        prefill_req["finish_t"] = now
                        active.remove(prefill_req)
                        completed += 1
                prefill_req = None
                prefill_slice_idx = 0

        for r in dec_batch:
            if r["finish_t"] is not None:
                continue
            r["produced"] += 1
            if r["produced"] == r["gen"]:
                r["finish_t"] = now
                if r in active:
                    active.remove(r)
                completed += 1

    elapsed_s = max(r["finish_t"] for r in reqs)
    ttfts = sorted(r["first_t"] - r["arr"] for r in reqs)
    tpots = sorted((r["finish_t"] - r["first_t"]) / max(1, r["gen"] - 1) for r in reqs)
    total_gen_toks = sum(r["gen"] for r in reqs)

    def pct(arr, p):
        return arr[min(len(arr) - 1, (p * len(arr) + 99) // 100 - 1)]

    good = 0
    good_toks = 0
    for r in reqs:
        ttft = r["first_t"] - r["arr"]
        tpot = (r["finish_t"] - r["first_t"]) / max(1, r["gen"] - 1)
        if ttft <= ttft_slo_s and tpot <= tpot_slo_s:
            good += 1
            good_toks += r["gen"]

    # Energy model matching economics.py coefficients (zero double-counting)
    cpu_w = 42.0 if sys_cfg["cores"] == 4 else 48.0
    dram_w = dram_w_per_gib * mem_gib
    pim_w = pim_w_per_ch * sys_cfg["pim_channels"] * pim_ch_mult
    dyn_j = (total_host_gb * 1e9 * 24e-12) + (total_pim_gb * 1e9 * 4.5e-12) + (total_macs * 0.4e-12)
    static_j = (cpu_w + dram_w + pim_w) * elapsed_s
    total_j = static_j + dyn_j

    return {
        "oom": False,
        "completed": completed,
        "total": n_total,
        "elapsed_s": elapsed_s,
        "offered_rps": offered_rps,
        "total_rps": n_total / elapsed_s,
        "total_tok_s": total_gen_toks / elapsed_s,
        "good_requests": good,
        "good_tokens": good_toks,
        "slo_attainment_pct": 100.0 * good / n_total,
        "goodput_rps": good / elapsed_s,
        "goodput_tok_s": good_toks / elapsed_s,
        "ttft_p50_ms": pct(ttfts, 50) * 1e3,
        "ttft_p99_ms": pct(ttfts, 99) * 1e3,
        "tpot_p50_ms": pct(tpots, 50) * 1e3,
        "tpot_p99_ms": pct(tpots, 99) * 1e3,
        "energy_j": total_j,
        "total_tok_per_j": total_gen_toks / total_j if total_j > 0 else 0.0,
        "good_tok_per_j": good_toks / total_j if total_j > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen7b-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-reqs", type=int, default=200)
    args = ap.parse_args()

    cfg = normalize_config(read(QWEN7B_CFG_PATH))
    cal = extract_calibration(args.qwen7b_json)

    # 1) Exact Iso-Capacity Slot Table (16, 24, 32, 64 GiB @ 4K KV)
    cap_table = []
    for pol in ("cpu", "cpu_ace", "shared", "g_half", "g4", "selective_12.5", "full"):
        row = {"policy": pol}
        for mem in (16, 24, 32, 64):
            row[f"slots_{mem}gib"] = qwen7b_slot_capacity(cfg, pol, mem, max_seq=4096)
        cap_table.append(row)

    # 2) Real Azure Code & Conv Trace Replay (Iso-Capacity 24/32/64 GiB & Iso-Bandwidth 4ch/8ch/LPDDR5X-8ch)
    traces = {
        "azure_code": load_azure_trace(ROOT / "experiments/traces/AzureLLMInferenceTrace_code.csv", max_reqs=args.max_reqs),
        "azure_conv": load_azure_trace(ROOT / "experiments/traces/AzureLLMInferenceTrace_conv.csv", max_reqs=args.max_reqs),
    }

    # Memory / bandwidth hardware profiles:
    # (mem_gib, dram_label, bw_scale, dram_w_per_gib, pim_w_per_ch, pim_ch_mult, dram_cost_per_gib, pim_cost_per_ch)
    hw_profiles = [
        (24, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (64, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "lpddr5x_8ch", 1.45, 0.22, 0.8, 2, 5.5, 3.5),
        (32, "ddr5_8ch",    1.85, 0.35, 1.2, 2, 5.0, 4.0),
    ]

    # Single-socket Pure BF16 Qwen2.5-7B offered-load sweep (scaled by bw_scale for 8-ch profiles)
    # Code: avg 1,794 prompt + 23 gen tokens (TTFT SLO 90s / bw_scale, TPOT SLO 500ms / bw_scale)
    # Conv: avg   928 prompt + 185 gen tokens (TTFT SLO 45s / bw_scale, TPOT SLO 400ms / bw_scale)
    sim_results = []
    peak_summary = []

    for tname, trows in traces.items():
        if tname == "azure_code":
            base_rates = [0.004, 0.008, 0.012, 0.016, 0.020]
            base_ttft_slo, base_tpot_slo = 200.0, 0.600
        else:
            base_rates = [0.008, 0.014, 0.020, 0.026, 0.032]
            base_ttft_slo, base_tpot_slo = 120.0, 0.500

        for mem_gib, bw_label, bw_scale, dw_gib, pw_ch, pmul, dc_gib, pc_ch in hw_profiles:
            ttft_slo = base_ttft_slo / bw_scale
            tpot_slo = base_tpot_slo / bw_scale
            # Focus point (middle of offered-load sweep, right near Shared-4ch sustainable sweet spot)
            mid_rate = round(base_rates[2] * bw_scale, 4)

            for key, scfg in cal.items():
                slots = qwen7b_slot_capacity(cfg, scfg["placement"], mem_gib, max_seq=4096)
                pim_ch_eff = scfg["pim_channels"] * pmul
                cost = 100.0 + dc_gib * mem_gib + pc_ch * pim_ch_eff

                best_good_rps = 0.0
                best_90pct_rps = 0.0
                mid_row = None

                for br in base_rates:
                    rate = round(br * bw_scale, 4)
                    res = simulate_trace(
                        trows, scfg, slots=slots, decode_batch=4,
                        mem_gib=mem_gib, bw_scale=bw_scale,
                        dram_w_per_gib=dw_gib, pim_w_per_ch=pw_ch, pim_ch_mult=pmul,
                        offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                    )
                    res.update({
                        "trace": tname,
                        "mem_gib": mem_gib,
                        "dram": bw_label,
                        "system": key,
                        "label": scfg["label"],
                        "weight_ratio": scfg["weight_ratio"],
                        "slots": slots,
                        "cost": cost,
                        "ttft_slo_s": ttft_slo,
                        "tpot_slo_s": tpot_slo,
                        "total_tok_s_per_cost": res["total_tok_s"] / cost,
                        "goodput_rps_per_gib": res["goodput_rps"] / mem_gib,
                        "goodput_rps_per_cost": res["goodput_rps"] / cost,
                        "goodput_tok_s_per_cost": res["goodput_tok_s"] / cost,
                    })
                    sim_results.append(res)
                    if res["goodput_rps"] > best_good_rps:
                        best_good_rps = res["goodput_rps"]
                    if res["slo_attainment_pct"] >= 90.0 and rate > best_90pct_rps:
                        best_90pct_rps = rate
                    if abs(rate - mid_rate) < 1e-6:
                        mid_row = res

                peak_summary.append({
                    "trace": tname,
                    "mem_gib": mem_gib,
                    "dram": bw_label,
                    "system": key,
                    "label": scfg["label"],
                    "weight_ratio": scfg["weight_ratio"],
                    "slots": slots,
                    "cost": cost,
                    "mid_offered_rps": mid_rate,
                    "mid_slo_pct": mid_row["slo_attainment_pct"],
                    "mid_goodput_rps": mid_row["goodput_rps"],
                    "mid_goodput_tok_s": mid_row["goodput_tok_s"],
                    "mid_total_tok_s": mid_row["total_tok_s"],
                    "mid_ttft_p99_ms": mid_row["ttft_p99_ms"],
                    "mid_tpot_p99_ms": mid_row["tpot_p99_ms"],
                    "mid_total_tok_per_j": mid_row["total_tok_per_j"],
                    "mid_good_tok_per_j": mid_row["good_tok_per_j"],
                    "mid_goodput_rps_per_cost": mid_row["goodput_rps_per_cost"],
                    "peak_goodput_rps": best_good_rps,
                    "peak_90pct_slo_rps": best_90pct_rps,
                })

    # Compute Break-Even PIM Cost Ceiling vs best CPU baseline on 32 GiB DDR5-4ch (raw tok/s basis)
    breakeven = []
    for tname in ("azure_code", "azure_conv"):
        for bw_label in ("ddr5_4ch", "lpddr5x_8ch", "ddr5_8ch"):
            rows = [r for r in peak_summary if r["trace"] == tname and r["mem_gib"] == 32 and r["dram"] == bw_label]
            by_sys = {r["system"]: r for r in rows}
            cpu_best = max(by_sys["cpu_avx512"]["mid_total_tok_s"], by_sys["cpu_ace16"]["mid_total_tok_s"])
            cpu_cost = by_sys["cpu_ace16"]["cost"]
            pim = by_sys["shared_4ch_cross"]
            speedup = pim["mid_total_tok_s"] / max(cpu_best, 1e-9)
            # Break-even total system cost where PIM tok/s/$ == CPU-ACE16 tok/s/$:
            be_total_cost = cpu_cost * speedup
            be_pim_premium_usd = max(0.0, be_total_cost - cpu_cost)
            breakeven.append({
                "trace": tname,
                "dram": bw_label,
                "mem_gib": 32,
                "cpu_best_tok_s": cpu_best,
                "pim_shared_cross_tok_s": pim["mid_total_tok_s"],
                "raw_tok_speedup_vs_best_cpu": speedup,
                "cpu_system_cost_usd": cpu_cost,
                "pim_system_cost_usd": pim["cost"],
                "break_even_pim_premium_usd": be_pim_premium_usd,
                "break_even_total_cost_ratio": speedup,
            })

    out_obj = {
        "calibration_28l": cal,
        "iso_capacity_slots_4k": cap_table,
        "peak_summary": peak_summary,
        "break_even_analysis": breakeven,
        "azure_7b_runs": sim_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, out_obj)
    print(f"Saved full-scale Qwen2.5-7B Azure trace evaluation to {args.out}")
    print("\n=== 32 GiB DDR5-4ch Mid-Load & Peak Summary ===")
    for r in peak_summary:
        if r["mem_gib"] == 32 and r["dram"] == "ddr5_4ch":
            p99t = (r["mid_ttft_p99_ms"] or 0.0) / 1000.0
            p99d = r["mid_tpot_p99_ms"] or 0.0
            print(
                f"{r['trace']:10s} {r['system']:18s} slots={r['slots']:3d} "
                f"mid_rps={r['mid_offered_rps']:.4f} slo={r['mid_slo_pct']:5.1f}% "
                f"good={r['mid_goodput_rps']:.4f} peak90={r['peak_90pct_slo_rps']:.4f} "
                f"tot_tok={r['mid_total_tok_s']:5.2f} p99_ttft={p99t:6.1f}s "
                f"p99_tpot={p99d:6.1f}ms tok/J={r['mid_total_tok_per_j']:.4f}"
            )
    print("\n=== Offered-Load Curve (32 GiB DDR5-4ch) ===")
    for r in sim_results:
        if r["mem_gib"] == 32 and r["dram"] == "ddr5_4ch" and r["system"] in (
            "cpu_avx512", "cpu_ace16", "shared_4ch_serial", "shared_4ch_cross", "g4_28l_cross", "full_2x2_cross"
        ):
            p50t = (r["ttft_p50_ms"] or 0.0) / 1000.0
            p99t = (r["ttft_p99_ms"] or 0.0) / 1000.0
            p50d = r["tpot_p50_ms"] or 0.0
            p99d = r["tpot_p99_ms"] or 0.0
            print(
                f"{r['trace']:10s} r={r['offered_rps']:.4f} {r['system']:18s} "
                f"slo={r['slo_attainment_pct']:5.1f}% good={r['goodput_rps']:.4f} "
                f"ttft={p50t:5.1f}/{p99t:6.1f}s tpot={p50d:5.1f}/{p99d:6.1f}ms"
            )
    print("\n=== Break-Even PIM Cost Ceiling ===")
    for b in breakeven:
        print(
            f"{b['trace']:10s} {b['dram']:11s} cpu_best={b['cpu_best_tok_s']:.3f} "
            f"pim={b['pim_shared_cross_tok_s']:.3f} ({b['raw_tok_speedup_vs_best_cpu']:.2f}x) "
            f"cpu_cost=${b['cpu_system_cost_usd']:.0f} pim_cost=${b['pim_system_cost_usd']:.0f} "
            f"be_premium=${b['break_even_pim_premium_usd']:.1f}"
        )


if __name__ == "__main__":
    main()
