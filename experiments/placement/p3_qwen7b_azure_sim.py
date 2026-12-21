"""Analytical Azure replay for Qwen2.5-7B with configurable Prefill cadence.

Extrapolate two-layer gem5 measurements to 28 layers. Alternative memory
profiles are sensitivity scenarios with assumed bandwidth, power and cost.
Use --prefill-slice-layers 4 --load-mode normalized for the P3 cadence and
load scaling conventions. Physical slot planning and KV limits apply throughout.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GUEST_GIB, digest, prepare_batch, read, write
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config

QWEN7B_CFG_PATH = ROOT / "models" / "qwen2.5-7b.json"
LAYERS_7B = 28
SCALE_2L_TO_28L = LAYERS_7B / 2.0
KV_ROWS = 4096
PLAN_GENERATE = 128


def _parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.strip())


def load_azure_trace(csv_path: Path, max_reqs: int = 1000, max_ctx: int = KV_ROWS,
                     max_gen: int = 256, *, max_seq: int = KV_ROWS, clipping=None):
    """Limit the prompt first when the combined KV reservation would overflow."""
    if max_reqs < 1 or max_ctx < 16 or max_gen < 2 or max_seq < 17:
        raise ValueError("invalid trace limits")
    rows = []
    t0 = None
    stats = dict(prompt_clamped=0, generation_clamped=0, trimmed_for_total=0,
                 prompt_tokens_trimmed_for_total=0)
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = _parse_ts(r["TIMESTAMP"])
            if t0 is None:
                t0 = t
            raw_ctx, raw_gen = int(r["ContextTokens"]), int(r["GeneratedTokens"])
            ctx = max(16, min(max_ctx, raw_ctx))
            gen = max(2, min(max_gen, max_seq - 15, raw_gen))
            stats["prompt_clamped"] += ctx != raw_ctx
            stats["generation_clamped"] += gen != raw_gen
            # The final sampled token is never fed back into the KV store.
            excess = max(0, ctx + gen - 1 - max_seq)
            stats["trimmed_for_total"] += excess > 0
            stats["prompt_tokens_trimmed_for_total"] += excess
            rows.append(((t - t0).total_seconds(), ctx - excess, gen))
            if len(rows) >= max_reqs:
                break
    if not rows:
        raise ValueError("empty Azure trace")
    if clipping is not None:
        clipping.update(stats, requests=len(rows), max_kv_rows=max(c+g-1 for _, c, g in rows))
    return rows


def qwen7b_slot_capacity(cfg, policy: str, mem_gib: int, max_seq: int = KV_ROWS,
                         decode_batch: int = 4, *, prefill_slice_layers: int = 0):
    """Find the maximum concurrent slot count under the runtime's BF16 plan."""
    if mem_gib not in GUEST_GIB and mem_gib != 24:
        raise ValueError("unsupported analytical memory size")
    if type(max_seq) is not int or not 1 <= max_seq <= cfg["max_position_embeddings"]:
        raise ValueError("invalid maximum sequence length")
    if policy == "selective_12.5":
        full = plan_placement(cfg, "full")
        plan = plan_placement(cfg, "selective", full["projection_bytes"] // 8,
                              group_size="half", layer_skew=14)
    elif policy == "g_half":
        plan = plan_placement(cfg, "staggered", group_size="half", layer_skew=14)
    elif policy == "g4":
        plan = plan_placement(cfg, "staggered", group_size=4, layer_skew=4)
    else:
        plan = plan_placement(cfg, policy)

    gen = min(max_seq, PLAN_GENERATE)
    request = {"prompt": range(max_seq - gen + 1), "max_new_tokens": gen}
    kv_bytes = (4 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"]
                * cfg["head_dim"] * (max_seq + max_seq % 2))
    # For 24 GiB, obtain the same byte counts with the next supported guest
    # size and recheck the planner's two pool boundaries at 24 GiB.
    probe_gib = next(gib for gib in GUEST_GIB if gib >= mem_gib)

    def fits(n):
        try:
            layout = prepare_batch(cfg, [request] * n, n, False, decode_batch, probe_gib,
                                   placement=plan, fast_runtime=True, prefill_slice_layers=prefill_slice_layers)
        except ValueError as exc:
            if str(exc).startswith(("guest memory budget exceeded", "addressed PIM needs ")):
                return False
            raise
        if probe_gib == mem_gib:
            return True
        total = mem_gib << 30
        host = layout["host_estimate_bytes"]
        window = layout["window_bytes"]
        if layout["window_base"] is None:  # CPU estimates include the window
            return host <= total
        if layout["memory_map"] == "shared_ddr":
            return host + window <= total
        base = total // 2 - layout.get("split_bytes", 0)
        return host <= base and base + window <= total

    lo, hi = 0, min(65536, (mem_gib << 30) // kv_bytes) + 1
    while hi > lo + 1:
        n = (lo + hi) // 2
        if fits(n):
            lo = n
        else:
            hi = n
    return lo


def extract_calibration(qwen7b_summary_path: Path):
    """Project 28-layer latencies from gem5.fast O3 two-layer runs."""
    rows = read(qwen7b_summary_path)
    by_tag = {r["tag"]: r for r in rows}

    def us(tag):
        return by_tag[tag]["roi_2l_us"]

    def gb_28l(tag, field="dram_rd_mb"):
        # roi.py reports MiB (bytes / 1024^2); convert to decimal GB scaled 14x (2L -> 28L)
        return by_tag[tag][field] * (1048576.0 / 1e9) * SCALE_2L_TO_28L

    # Linear projection for pure Prefill.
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
            "policy": "serial",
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

    # 2) PIM architectures (5C 4P+1D Private-L2), two-layer Qwen shapes.
    d128_4ch = us("dec_b4_s128_pim_4ch") * SCALE_2L_TO_28L * 1e-6
    d512_4ch = us("dec_b4_s512_pim_4ch") * SCALE_2L_TO_28L * 1e-6
    kv_4ch = max(0.0, (d512_4ch - d128_4ch) / (4.0 * (512.0 - 128.0)))
    base_4ch = max(0.0, d128_4ch - 4.0 * 128.0 * kv_4ch)

    d128_2ch = us("dec_b4_s128_pim_2ch") * SCALE_2L_TO_28L * 1e-6
    d512_2ch = us("dec_b4_s512_pim_2ch") * SCALE_2L_TO_28L * 1e-6
    kv_2ch = max(0.0, (d512_2ch - d128_2ch) / (4.0 * (512.0 - 128.0)))
    base_2ch = max(0.0, d128_2ch - 4.0 * 128.0 * kv_2ch)

    # Approximate Prefill by subtracting standalone Decode from serial paired epochs.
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
            "policy": "serial" if key.endswith("_serial") else "cross",
            "layer_skew": {"g_half": 14, "g4": 4}.get(place_key, 0),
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
                   ttft_slo_s: float = 45.0, tpot_slo_s: float = 0.500,
                   prefill_slice_layers: int = 0, events=None):
    """Project arrival replay with one Decode opportunity per Prefill slice.

    A zero slice width means one opportunity per complete chunk. If supplied,
    events collects the per-epoch schedule with 1-based request IDs.
    """
    if type(prefill_slice_layers) is not int or not 0 <= prefill_slice_layers <= LAYERS_7B:
        raise ValueError("prefill_slice_layers must be in [0, 28]")
    if (not trace_rows or type(decode_batch) is not int or not 1 <= decode_batch <= 4
            or type(slots) is not int or slots < 0 or bw_scale <= 0 or offered_rps <= 0):
        raise ValueError("invalid trace or scheduling parameters")
    if any(c < 1 or g < 1 or c+g-1 > KV_ROWS for _, c, g in trace_rows):
        raise ValueError("invalid token length or KV capacity exceeded")
    if any(a[0] > b[0] for a, b in zip(trace_rows, trace_rows[1:])):
        raise ValueError("trace arrivals must be monotonic")
    width = prefill_slice_layers or LAYERS_7B
    counts = dict(prefill_slice_layers=prefill_slice_layers, prefill_chunks=0,
                  prefill_slices=0, decode_batches=0, co_scheduled_batches=0,
                  paired_batches=0, decode_steps=0)
    if slots <= 0:
        return {
            **counts, "oom": True, "completed": 0, "total": len(trace_rows),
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
        {"id": i+1, "arr": (t - trace_rows[0][0]) * t_mult, "ctx": c, "gen": g,
         "prefilled": 0, "produced": 0, "first_t": None, "finish_t": None}
        for i, (t, c, g) in enumerate(trace_rows)
    ]

    now = 0.0
    next_idx = 0
    active = {}  # slot -> live request
    prefill_req = None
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

    # Match ace_queue_offer and select_decodes: a single Prefill request
    # can be live, and Decode rotation uses physical slots even across reuse.
    layer_begin = 0
    completed = 0
    n_total = len(reqs)
    while completed < n_total:
        if not active:
            now = max(now, reqs[next_idx]["arr"])
        if (prefill_req is None and len(active) < slots and next_idx < n_total
                and reqs[next_idx]["arr"] <= now):
            slot = next(i for i in range(slots) if i not in active)
            prefill_req = active[slot] = reqs[next_idx]
            prefill_req["slot"] = slot
            next_idx += 1

        dec_batch = []
        for slot in sorted(active, key=lambda s: (s - cursor) % slots):
            if active[slot]["produced"]:
                dec_batch.append(active[slot])
                if len(dec_batch) == decode_batch:
                    break
        if dec_batch:
            cursor = (dec_batch[-1]["slot"] + 1) % slots
            counts["decode_batches"] += 1
            counts["co_scheduled_batches"] += prefill_req is not None
            counts["decode_steps"] += len(dec_batch)

        t_pre = 0.0
        layer_end = prefill_chunk = 0
        if prefill_req is not None:
            prefill_chunk = min(64, prefill_req["ctx"] - prefill_req["prefilled"])
            counts["prefill_slices"] += 1
            counts["prefill_chunks"] += layer_begin == 0
            layer_end = min(LAYERS_7B, layer_begin + width)
            fraction = (layer_end - layer_begin) / LAYERS_7B
            t_pre = chunk_time(prefill_chunk) * fraction
            total_host_gb += chunk_host_gb(prefill_chunk) * fraction

        t_dec = 0.0
        if dec_batch:
            t_dec = decode_time(dec_batch)
            total_host_gb += sys_cfg["dram_rd_gb_per_dec4"]
            total_pim_gb += sys_cfg["pim_burst_gb_per_dec4"]
            total_macs += MACS_PER_DEC_TOK * len(dec_batch)

        # A staggered slice starting beyond the last legal D[pl+skew]
        # partner is executed serially. Remaining overlap is still estimated.
        skew = sys_cfg.get("layer_skew", 0)
        if (prefill_req is not None and dec_batch and sys_cfg.get("policy") == "cross"
                and layer_begin + skew < LAYERS_7B):
            counts["paired_batches"] += 1
            ovlp = sys_cfg.get("emp_ovlp_frac", 0.0)
            saved = min(t_pre, t_dec) * ovlp if ovlp >= 0 else (t_dec * ovlp)
            dt = t_pre + t_dec - saved
        else:
            dt = t_pre + t_dec

        if events is not None:
            events.append(dict(epoch=len(events), start_s=now, end_s=now+dt,
                               prefill=prefill_req["id"] if prefill_req else 0,
                               chunk=prefill_chunk, layer_begin=layer_begin, layer_end=layer_end,
                               decodes=[r["id"] for r in dec_batch]))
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

    elapsed_s = max(r["finish_t"] for r in reqs)
    ttfts = sorted(r["first_t"] - r["arr"] for r in reqs)
    tpots = sorted((r["finish_t"] - r["first_t"]) / (r["gen"] - 1) for r in reqs if r["gen"] > 1)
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

    # P3 scenario coefficients for static power and estimated dynamic energy.
    cpu_w = 42.0 if sys_cfg["cores"] == 4 else 48.0
    dram_w = dram_w_per_gib * mem_gib
    pim_w = pim_w_per_ch * sys_cfg["pim_channels"] * pim_ch_mult
    dyn_j = (total_host_gb * 1e9 * 24e-12) + (total_pim_gb * 1e9 * 4.5e-12) + (total_macs * 0.4e-12)
    static_j = (cpu_w + dram_w + pim_w) * elapsed_s
    total_j = static_j + dyn_j

    return {
        **counts,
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
        "tpot_p50_ms": pct(tpots, 50) * 1e3 if tpots else None,
        "tpot_p99_ms": pct(tpots, 99) * 1e3 if tpots else None,
        "energy_j": total_j,
        "total_tok_per_j": total_gen_toks / total_j if total_j > 0 else 0.0,
        "good_tok_per_j": good_toks / total_j if total_j > 0 else 0.0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qwen7b-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-reqs", type=int, default=200)
    ap.add_argument("--prefill-slice-layers", type=int, default=0,
                    help="One Decode opportunity per K Prefill layers. 0 means the full 28 layers.")
    ap.add_argument("--load-mode", choices=("fixed", "normalized"), default="fixed",
                    help="Keep arrival rates and SLOs fixed, or normalize both by bandwidth as in P3.")
    args = ap.parse_args(argv)
    if args.max_reqs < 1 or not 0 <= args.prefill_slice_layers <= LAYERS_7B:
        ap.error("expected --max-reqs > 0 and --prefill-slice-layers in [0, 28]")

    cfg = normalize_config(read(QWEN7B_CFG_PATH))
    cal = extract_calibration(args.qwen7b_json)

    # 1) Plan a fixed 4K KV reservation, including room for generation.
    cap_table = []
    for pol in ("cpu", "cpu_ace", "shared", "g_half", "g4", "selective_12.5", "full"):
        row = {"policy": pol}
        for mem in (16, 24, 32, 64):
            row[f"slots_{mem}gib"] = qwen7b_slot_capacity(
                cfg, pol, mem, prefill_slice_layers=args.prefill_slice_layers)
        cap_table.append(row)
    capacities = {row["policy"]: row for row in cap_table}

    # 2) Trace lengths are clipped once and reused for all architectures.
    traces, clipping = {}, {}
    for suffix in ("code", "conv"):
        path = ROOT / f"experiments/traces/AzureLLMInferenceTrace_{suffix}.csv"
        name = f"azure_{suffix}"
        clipping[name] = {"source_sha256": digest(path)}
        traces[name] = load_azure_trace(path, args.max_reqs, clipping=clipping[name])

    # Memory / bandwidth hardware profiles:
    # (mem_gib, dram_label, bw_scale, dram_w_per_gib, pim_w_per_ch, pim_ch_mult, dram_cost_per_gib, pim_cost_per_ch)
    hw_profiles = [
        (24, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (64, "ddr5_4ch",    1.00, 0.35, 1.2, 1, 5.0, 4.0),
        (32, "lpddr5x_8ch", 1.45, 0.22, 0.8, 2, 5.5, 3.5),
        (32, "ddr5_8ch",    1.85, 0.35, 1.2, 2, 5.0, 4.0),
    ]

    # Absolute offered loads and SLOs are common across hardware by default.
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
            load_scale = bw_scale if args.load_mode == "normalized" else 1.0
            ttft_slo = base_ttft_slo / load_scale
            tpot_slo = base_tpot_slo / load_scale
            mid_rate = round(base_rates[2] * load_scale, 4)

            for key, scfg in cal.items():
                slots = capacities[scfg["placement"]][f"slots_{mem_gib}gib"]
                pim_ch_eff = scfg["pim_channels"] * pmul
                cost = 100.0 + dc_gib * mem_gib + pc_ch * pim_ch_eff

                best_good_rps = 0.0
                best_90pct_rps = 0.0
                mid_row = None

                for br in base_rates:
                    rate = round(br * load_scale, 4)
                    res = simulate_trace(
                        trows, scfg, slots=slots, decode_batch=4,
                        mem_gib=mem_gib, bw_scale=bw_scale,
                        dram_w_per_gib=dw_gib, pim_w_per_ch=pw_ch, pim_ch_mult=pmul,
                        offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo,
                        prefill_slice_layers=args.prefill_slice_layers,
                    )
                    res.update({
                        "trace": tname,
                        "load_mode": args.load_mode,
                        "bw_scale": bw_scale,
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
                    "prefill_slice_layers": args.prefill_slice_layers,
                    "load_mode": args.load_mode,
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
        "assumptions": {
            "kind": "analytical_projection",
            "calibration_sha256": digest(args.qwen7b_json),
            "precision": "BF16",
            "source_layers": 2, "projected_layers": LAYERS_7B,
            "time_multiplier": SCALE_2L_TO_28L,
            "prefill_slice_layers": args.prefill_slice_layers,
            "prefill_chunk_rows": 64, "decode_batch": 4,
            "load_mode": args.load_mode,
            "capacity": {
                "planner": "prepare_batch", "fast_runtime": True, "capture": False,
                "kv_rows": KV_ROWS, "planned_generation": PLAN_GENERATE,
                "kv_bytes_per_slot": 4 * LAYERS_7B * cfg["num_key_value_heads"] * cfg["head_dim"] * KV_ROWS,
                "24_gib": "Analytical pool bounds using 32 GiB planner byte counts. No 24 GiB gem5 guest.",
            },
            "trace_policy": "Clamp prompt to 16..4096 and generation to 2..256, then trim prompt for KV.",
            "trace_clipping": clipping,
            "profiles": [
                dict(mem_gib=mem, dram=name, bw_scale=bw, dram_w_per_gib=dw, pim_w_per_ch=pw,
                     pim_ch_mult=mult, dram_cost_per_gib=dc, pim_cost_per_ch=pc)
                for mem, name, bw, dw, pw, mult, dc, pc in hw_profiles
            ],
            "limitations": [
                "Uniform layer costs and estimated overlap per slice. No boundary overhead calibration.",
                "Prefill history dependence and tail, Decode batch and KV costs remain approximate.",
                "8-channel profiles scale all latencies by inverse bandwidth, reusing DDR5 placement.",
                "Power and prices are scenario inputs. No hardware energy measurements.",
            ],
        },
        "calibration_28l": cal,
        "iso_capacity_slots_4k": cap_table,
        "peak_summary": peak_summary,
        "break_even_analysis": breakeven,
        "azure_7b_runs": sim_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, out_obj)
    print(f"Saved analytical Qwen2.5-7B Azure projection to {args.out}")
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
