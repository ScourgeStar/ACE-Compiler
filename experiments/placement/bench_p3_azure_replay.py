"""P3 Direct Cycle-Accurate gem5.fast O3 Replay of Real Azure Code & Conv Trace Bursts.

Extracts real high-concurrency arrival bursts from:
  - experiments/traces/AzureLLMInferenceTrace_code.csv (Prefill-heavy Code)
  - experiments/traces/AzureLLMInferenceTrace_conv.csv (Decode-heavy Conversation)
preserving authentic burstiness, inter-arrival structure, and prompt/decode ratios,
scaled proportionally to fit the 8-layer 3.0 MiB (6x L2) model on gem5.fast O3.

Audits every replay directly through experiments/placement/economics.py for:
  - Mean / P50 / P95 / P99 TTFT and TPOT
  - Joint SLO Goodput (req/s, tok/s, req/s/GiB)
  - Iso-Capacity / Iso-Bandwidth / Iso-Cost comparison & Energy (J/req, good tok/J)

Run on 13950hx E-cores:
  taskset -c 16-31 python3 -B experiments/placement/bench_p3_azure_replay.py --out build/p3-azure --jobs 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "placement"))
from ace_compiler.framework import GEM5, build, read, write
from ace_compiler.replay import replay
import economics

# Canonical 8-layer GQA-4x out-of-L2 model (3.0 MiB = 6x 512 KiB L2, matching P1 & P2)
MODEL_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-8L-GQA4-3MiB",
    "hidden_size": 128,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 384,
    "num_hidden_layers": 8,
    "vocab_size": 256,
    "max_position_embeddings": 512,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "qkv_bias": True,
}

# Literature-grounded DDR5-4400 + x86 server core + DIMM-PIM power/energy coefficients
# (passed explicitly to economics.py with zero double-counting of DRAM/PIM bursts).
PRICES_CPU = {"cpu": 100.0, "dram_per_gib": 5.0, "pim_per_channel": 0.0}
PRICES_PIM_20PCT = {"cpu": 100.0, "dram_per_gib": 5.0, "pim_per_channel": 4.0}
ENERGY_1C = {
    "cpu_w": 18.0,
    "dram_w_per_gib": 0.35,
    "pim_w_per_channel": 1.2,
    "dram_pj_per_byte": 24.0,
    "pim_burst_pj_per_byte": 4.5,
    "pim_dq_pj_per_byte": 12.0,
    "pim_pj_per_mac": 0.4,
}
ENERGY_2C = dict(ENERGY_1C, cpu_w=26.0)
ENERGY_4C = dict(ENERGY_1C, cpu_w=42.0)
ENERGY_5C = dict(ENERGY_1C, cpu_w=48.0)

BUNDLES = [
    ("shared_4ch",  dict(placement="shared")),
    ("g2_skew2",    dict(placement="staggered", group_size=2, layer_skew=2)),
    ("g4_half_sk4", dict(placement="staggered", group_size="half", layer_skew=4)),
    ("sel_g4_l0",   dict(placement="selective", replica_budget_bytes=393216, group_size="half", layer_skew=4)),
    ("full_2x2",    dict(placement="full")),
    ("cpu_avx512",  dict(placement="cpu")),
    ("cpu_ace16",   dict(placement="cpu_ace")),
]


def _parse_ts(ts_str: str) -> float:
    # Handle 7-digit fractional seconds in Azure CSVs (e.g. 2023-11-16 18:17:03.9799600)
    s = ts_str.strip()
    if "." in s:
        head, frac = s.split(".", 1)
        s = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(s).timestamp()


def extract_azure_burst(csv_path: Path, *, kind: str, n_reqs: int = 10):
    """Extract an authentic 10-request burst from Azure Code or Conv trace."""
    raw = []
    with csv_path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            t = _parse_ts(row["TIMESTAMP"])
            c = int(row["ContextTokens"])
            g = int(row["GeneratedTokens"])
            raw.append((t, c, g))
            if len(raw) >= 400:
                break

    # Pick the densest real burst window of length n_reqs (authentic burstiness)
    best_i = 0
    best_span = 1e18
    for i in range(len(raw) - n_reqs):
        span = raw[i + n_reqs - 1][0] - raw[i][0]
        if span > 0.05 and span < best_span:
            best_span = span
            best_i = i
    window = raw[best_i : best_i + n_reqs]
    t0 = window[0][0]
    span = max(window[-1][0] - t0, 1e-3)

    # Preserve exact relative inter-arrival ratios and prompt/decode shape ratios,
    # scaled into [0, target_span_ns] for cycle-accurate gem5 O3 closed-loop replay.
    if kind == "code":
        # Code: Prefill-heavy prompts (16..192), short-medium decode (6..16), tight burst (15 ms)
        target_span_ns = 15_000_000
        p_scale, p_min, p_max = 1.0 / 40.0, 16, 192
        g_scale, g_min, g_max = 0.5, 6, 16
    else:
        # Conv: Balanced/Decode-heavy prompts (16..96), longer decode (10..24), tight burst (12 ms)
        target_span_ns = 12_000_000
        p_scale, p_min, p_max = 1.0 / 25.0, 16, 96
        g_scale, g_min, g_max = 0.2, 10, 24

    reqs = []
    for idx, (t, ctx, gen) in enumerate(window):
        arr_ns = int(((t - t0) / span) * target_span_ns)
        p_len = max(p_min, min(p_max, int(round(ctx * p_scale))))
        g_len = max(g_min, min(g_max, int(round(gen * g_scale))))
        reqs.append({
            "id": idx + 1,
            "prompt": [(19 * k + 11 * idx + 7) % 256 for k in range(p_len)],
            "max_new_tokens": g_len,
            "arrival_ns": arr_ns,
        })
    return reqs, {
        "source_csv": csv_path.name,
        "window_start_idx": best_i,
        "raw_span_s": span,
        "raw_ctx": [x[1] for x in window],
        "raw_gen": [x[2] for x in window],
        "scaled_prompts": [len(r["prompt"]) for r in reqs],
        "scaled_gens": [r["max_new_tokens"] for r in reqs],
    }


def build_bundles(root: Path, cfg_path: Path):
    paths = {}
    for name, kw in BUNDLES:
        b = root / f"bundle_{name}"
        if not (b / "manifest.json").is_file():
            build(cfg_path, None, b, fast_runtime=True, tail_tiles=True, **kw)
        paths[name] = b
    return paths


def run_case(args):
    root, bdir, trace_name, name, topo_tag, nc, pl2, pt, dt, policy, req_path, ttft_slo, tpot_slo = args
    out = root / "runs" / trace_name / f"{name}_{topo_tag}_{policy}"
    if not (out / "result.json").is_file():
        if out.exists():
            shutil.rmtree(out)
        replay(
            bdir, req_path, out, engine="gem5", slots=6, decode_batch=4,
            policy=policy, pim_detail=True, stable_argv=True,
            pim_quantum_divisor=8, pim_cacheable_io=True,
            num_cores=nc, private_l2=pl2, prefill_threads=pt, decode_thread=dt,
            max_ticks=500_000_000_000, simulator=GEM5,
        )
    report, roi = economics.load_replay(out / "result.json")
    raw = read(out / f"gem5-{policy}" / "gem5" / "summary.json")
    is_cpu = name in ("cpu_avx512", "cpu_ace16")
    pim_ch = 0 if is_cpu else (2 if name == "full_2x2" else 4)
    prices = PRICES_CPU if is_cpu else PRICES_PIM_20PCT
    energy_cfg = {1: ENERGY_1C, 2: ENERGY_2C, 4: ENERGY_4C, 5: ENERGY_5C}.get(nc, ENERGY_2C)
    ev = economics.evaluate(
        report, ttft_ns=ttft_slo, tpot_ns=tpot_slo, roi=roi,
        pim_channels=pim_ch, prices=prices, energy=energy_cfg,
    )
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    m = report["metrics"]
    return {
        "trace": trace_name,
        "name": name,
        "topo": topo_tag,
        "num_cores": nc,
        "policy": policy,
        "elapsed_ms": report["execution"]["elapsed_ns"] / 1e6,
        "roi_ms": raw["roi_us"] / 1e3,
        "ttft_mean_ms": m["ttft_ns"]["mean"] / 1e6,
        "ttft_p99_ms": m["ttft_ns"]["p99"] / 1e6,
        "tpot_mean_ms": m["tpot_ns"]["mean"] / 1e6,
        "tpot_p99_ms": m["tpot_ns"]["p99"] / 1e6,
        "good_requests": ev["good_requests"],
        "total_requests": ev["total"],
        "goodput_rps": ev["goodput_rps"],
        "goodput_tok_s": ev["goodput_tokens_per_s"],
        "goodput_rps_per_cost": ev["estimated_cost"]["goodput_rps_per_unit"],
        "energy_j": ev["estimated_energy_j"]["total"],
        "good_tok_per_j": ev["estimated_energy_j"]["good_tokens_per_j"],
        "pre_ovlp_us": rc.get("pimPrefillOverlapTicks", 0) / 1e6,
        "host_blk": int(rm.get("host_pkts_blocked_by_pim", 0)),
        "row_conf": int(rm.get("pim_row_conflicts_caused", 0)),
        "l2_wb": int(rm.get("l2_writebacks", 0)),
        "dram_rd_mb": rm.get("dram_read_bytes_total", 0.0) / (1024.0 * 1024.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "model_8l.json"
    write(cfg_path, MODEL_CFG)
    bundles = build_bundles(root, cfg_path)

    traces_dir = ROOT / "experiments" / "traces"
    code_reqs, code_meta = extract_azure_burst(traces_dir / "AzureLLMInferenceTrace_code.csv", kind="code")
    conv_reqs, conv_meta = extract_azure_burst(traces_dir / "AzureLLMInferenceTrace_conv.csv", kind="conv")
    write(root / "azure_code_burst.json", code_reqs)
    write(root / "azure_conv_burst.json", conv_reqs)
    write(root / "azure_burst_meta.json", {"code": code_meta, "conv": conv_meta})

    # Tight realistic SLO thresholds for 8L 3MiB scaled Azure bursts (differentiating CPU vs PIM & 1C vs 5C)
    trace_specs = [
        ("azure_code", root / "azure_code_burst.json", 35_000_000, 2_500_000),   # TTFT<=35ms, TPOT<=2.5ms
        ("azure_conv", root / "azure_conv_burst.json", 16_000_000, 1_200_000),   # TTFT<=16ms, TPOT<=1.2ms
    ]

    tasks = []
    for tname, rpath, ttft_slo, tpot_slo in trace_specs:
        # Strong CPU baselines (1C & 4C 4P)
        for cname in ("cpu_avx512", "cpu_ace16"):
            tasks.append((root, bundles[cname], tname, cname, "1c", 1, False, 1, False, "cross", rpath, ttft_slo, tpot_slo))
            tasks.append((root, bundles[cname], tname, cname, "4c_4p", 4, True, 4, False, "cross", rpath, ttft_slo, tpot_slo))
        # Single-core adaptive baseline
        tasks.append((root, bundles["shared_4ch"], tname, "shared_4ch", "1c", 1, False, 1, False, "adaptive", rpath, ttft_slo, tpot_slo))
        # Multi-core 2C (1P+1D) & 5C (4P+1D) Private-L2 across all placements
        for pname in ("shared_4ch", "g2_skew2", "g4_half_sk4", "sel_g4_l0", "full_2x2"):
            for topo_tag, nc, pl2, pt, dt in [("2c_1p1d", 2, True, 1, True), ("5c_4p1d", 5, True, 4, True)]:
                for pol in ("serial", "cross"):
                    if pname in ("g2_skew2", "sel_g4_l0") and pol == "serial":
                        continue
                    tasks.append((root, bundles[pname], tname, pname, topo_tag, nc, pl2, pt, dt, pol, rpath, ttft_slo, tpot_slo))

    print(f"Launching {len(tasks)} Azure Code/Conv gem5 O3 replay runs with --jobs {args.jobs}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[{len(results):2d}/{len(tasks)}] {r['trace']:10s} {r['name']:11s} {r['topo']:7s} "
                  f"{r['policy']:8s} elap={r['elapsed_ms']:6.2f}ms p99T={r['ttft_p99_ms']:5.2f} "
                  f"p99D={r['tpot_p99_ms']:5.2f} good={r['good_requests']:2d}/{r['total_requests']} "
                  f"rps={r['goodput_rps']:6.1f} tok/J={r['good_tok_per_j']:6.1f}", flush=True)

    summary_path = root / "p3_azure_replay_summary.json"
    summary_path.write_text(json.dumps({"meta": {"code": code_meta, "conv": conv_meta}, "runs": results}, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
