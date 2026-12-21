"""Step 3 & Step 4 Direct gem5.fast O3 Benchmark:
  Part A: 8-Layer Out-of-L2 (9.0 MiB = 18x L2) Tensor Grid (4x1 vs 1x4 vs 2x4) x
          Prefill Slice Cadence (K in {0, 1, 2, 4}) x Placement (shared, g2, ghalf, selective, full)
          measuring real Step 3 pool-disjoint opposite-pool overlap and recalibrated adaptive policy.
  Part B: Scaled, disjoint Azure Code & Conv O3 Replay (3 distinct arrival windows per trace)
          audited via economics.py for TTFT, TPOT, SLO Goodput, Iso-Cost and Energy.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "placement"))
from ace_compiler.framework import GEM5, build, digest, read, write
from ace_compiler.placement import plan_placement
import p4_provenance as cache
from ace_compiler.replay import replay
import economics

# 8-layer GQA-2x out-of-L2 model (9.0 MiB = 18x 512 KiB L2) supporting TP=1, 2, 4 cleanly!
MODEL_8L_TP4 = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-8L-TP4-9MiB",
    "hidden_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "vocab_size": 256,
    "max_position_embeddings": 512,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "qkv_bias": True,
}

PRICES_CPU = {"cpu": 100.0, "dram_per_gib": 5.0, "pim_per_channel": 0.0}
PRICES_PIM = {"cpu": 100.0, "dram_per_gib": 5.0, "pim_per_channel": 4.0}
ENERGY_BASE = {
    "cpu_w": 42.0,
    "dram_w_per_gib": 0.35,
    "pim_w_per_channel": 1.2,
    "dram_pj_per_byte": 24.0,
    "pim_burst_pj_per_byte": 4.5,
    "pim_dq_pj_per_byte": 12.0,
    "pim_pj_per_mac": 0.4,
}


def _parse_ts(ts_str: str) -> float:
    s = ts_str.strip()
    if "." in s:
        head, frac = s.split(".", 1)
        s = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def extract_multi_windows(csv_path: Path, *, kind: str, n_reqs: int = 8):
    """Extract 3 non-overlapping real burst windows (early/mid/late) from Azure CSV."""
    raw = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw.append((_parse_ts(row["TIMESTAMP"]), int(row["ContextTokens"]), int(row["GeneratedTokens"])))
    # The original P3 and P4 bursts, plus the 200-row analytic replays,
    # all used the first 1200 rows. Hold out that entire calibration prefix.
    skip = 1200
    if n_reqs < 2 or len(raw) - skip < 3 * n_reqs:
        raise ValueError("insufficient unseen rows for three disjoint windows")
    windows = []
    source_hash = digest(csv_path)
    for wi in range(3):
        start = skip + (len(raw) - skip) * wi // 3
        end = skip + (len(raw) - skip) * (wi + 1) // 3
        candidates = ((raw[i+n_reqs-1][0] - raw[i][0], i)
                      for i in range(start, end - n_reqs + 1))
        best = min((item for item in candidates if item[0] > 0.05), default=None)
        if best is None:
            raise ValueError(f"no valid burst in [{start}, {end})")
        _, best_i = best
        win = raw[best_i : best_i + n_reqs]
        t0 = win[0][0]
        span = max(win[-1][0] - t0, 1e-3)
        if kind == "code":
            target_span_ns = 12_000_000
            p_scale, p_min, p_max = 1.0 / 32.0, 16, 192
            g_scale, g_min, g_max = 0.5, 6, 14
        else:
            target_span_ns = 10_000_000
            p_scale, p_min, p_max = 1.0 / 24.0, 16, 96
            g_scale, g_min, g_max = 0.18, 8, 20
        reqs = []
        for idx, (t, ctx, gen) in enumerate(win):
            arr_ns = int(((t - t0) / span) * target_span_ns)
            p_len = max(p_min, min(p_max, int(round(ctx * p_scale))))
            g_len = max(g_min, min(g_max, int(round(gen * g_scale))))
            reqs.append({
                "id": idx + 1,
                "prompt": [(19 * k + 11 * idx + 7 + wi) % 256 for k in range(p_len)],
                "max_new_tokens": g_len,
                "arrival_ns": arr_ns,
            })
        windows.append((f"{kind}_w{wi}", reqs, {
            "source_csv": csv_path.name, "source_sha256": source_hash,
            "window_start_idx": best_i, "window_stop_idx": best_i + n_reqs,
            "selection": "minimum span above 50 ms in each third after row 1199",
            "raw_span_s": span, "scaled_span_ns": target_span_ns,
            "requests_hash": cache.fingerprint(reqs),
            "prompts": [len(r["prompt"]) for r in reqs], "gens": [r["max_new_tokens"] for r in reqs],
        }))
    return windows


def parse_extra(stats_path: Path):
    text = stats_path.read_text(errors="replace")
    parts = text.split("---------- Begin Simulation Statistics ----------")
    if len(parts) < 2:
        return {}
    roi = parts[1].split("---------- End Simulation Statistics", 1)[0]
    bus = [float(v) for v in re.findall(r"^board\.memory\.mem_ctrl\d+\.dram\.busUtil\s+(\S+)", roi, re.M)]
    qlat = [float(v) for v in re.findall(r"^board\.memory\.mem_ctrl\d+\.dram\.avgQLat\s+(\S+)", roi, re.M)]
    return {
        **cache.timing_counters(roi),
        "bus_util_pct": (sum(bus) / len(bus)) if bus else 0.0,
        "avg_q_lat_ns": (sum(qlat) / len(qlat) / 1000.0) if qlat else 0.0,
    }


def run_one(args):
    (root, tag, suite, bdir, bname, grid, nc, pt, dt, aord, k, policy,
     req_path, ttft_slo, tpot_slo, slots, db) = args
    out = root / "runs" / tag
    inputs = dict(bundle=digest(bdir / "receipt.json"), elf=digest(bdir / "ace-gem5"),
                  requests=digest(req_path), grid=grid, cores=nc, threads=pt, decode_thread=dt,
                  attention=aord, k=k, policy=policy, ttft=ttft_slo, tpot=tpot_slo, slots=slots, batch=db)
    files = ["result.json", *(f"gem5-{policy}/gem5/{name}" for name in ("summary.json", "stats.txt", "config.ini"))]
    reused = cache.reuse(out, inputs, files)
    if not reused:
        replay(
            bdir, req_path, out, engine="gem5", slots=slots, decode_batch=db,
            policy=policy, pim_detail=True, stable_argv=True,
            pim_quantum_divisor=8, pim_cacheable_io=True,
            num_cores=nc, private_l2=True, prefill_threads=pt, decode_thread=dt,
            prefill_slice_layers=k, attention_order=aord,
            max_ticks=800_000_000_000, simulator=GEM5,
        )
    report, roi = economics.load_replay(out / "result.json")
    raw = read(out / f"gem5-{policy}" / "gem5" / "summary.json")
    extra = parse_extra(out / f"gem5-{policy}" / "gem5" / "stats.txt")
    is_cpu = bname.startswith("cpu_")
    pim_ch = 0 if is_cpu else (2 if "full" in bname else 4)
    prices = PRICES_CPU if is_cpu else PRICES_PIM
    ecfg = dict(ENERGY_BASE, cpu_w=(42.0 if nc == 4 else 48.0 if nc == 5 else 68.0))
    ev = economics.evaluate(report, ttft_ns=ttft_slo, tpot_ns=tpot_slo, roi=roi,
                            pim_channels=pim_ch, prices=prices, energy=ecfg)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    m = report["metrics"]
    ex = report["execution"]
    act = rc.get("pimActiveWindowTicks", 0) / 1e6
    pov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    if (report["policy"] != policy or raw["num_cores"] != nc or not raw["private_l2"]
            or raw["roi_us"] <= 0 or not extra):
        raise ValueError(f"unexpected policy, cores or ROI for {tag}")
    placement = read(bdir / "plan.json")["placement"]
    if not reused:
        cache.finish(out, inputs, files)
    return {
        "receipt_sha256": digest(out / "receipt.json"),
        "max_quantum_ns": extra["max_quantum_ns"],
        "refresh_deadline_misses": extra["refresh_deadline_misses"],
        "kv_visibility_ticks": raw["detail_counters"]["pimKvVisibilityTicks"],
        "request_sha256": inputs["requests"], "elf_sha256": inputs["elf"],
        "replica_bytes": placement["replica_bytes"], "projection_bytes": placement["projection_bytes"],
        "replica_masks": placement["masks"], "ttft_slo_ns": ttft_slo, "tpot_slo_ns": tpot_slo,
        "tag": tag, "suite": suite, "bundle": bname, "grid": grid, "num_cores": nc,
        "attn_order": aord, "slice_k": k, "policy": policy,
        "elapsed_ms": ex["elapsed_ns"] / 1e6,
        "roi_ms": raw["roi_us"] / 1e3,
        "paired_steps": ex["paired_steps"],
        "decode_steps": ex["decode_steps"],
        "ttft_mean_ms": m["ttft_ns"]["mean"] / 1e6,
        "ttft_p99_ms": m["ttft_ns"]["p99"] / 1e6,
        "tpot_mean_ms": m["tpot_ns"]["mean"] / 1e6 if m["tpot_ns"]["mean"] else 0.0,
        "tpot_p99_ms": m["tpot_ns"]["p99"] / 1e6 if m["tpot_ns"]["p99"] else 0.0,
        "good_requests": ev["good_requests"], "total_requests": ev["total"],
        "goodput_rps": ev["goodput_rps"],
        "goodput_rps_per_cost": ev["estimated_cost"]["goodput_rps_per_unit"],
        "energy_j": ev["estimated_energy_j"]["total"],
        "good_tok_per_j": ev["estimated_energy_j"]["good_tokens_per_j"],
        "active_us": act, "pre_ovlp_us": pov,
        "pre_ovlp_pct": (100.0 * pov / act) if act > 0 else 0.0,
        "host_blk": int(rm.get("host_pkts_blocked_by_pim", 0)),
        "row_conf": int(rm.get("pim_row_conflicts_caused", 0)),
        "dram_rd_mib": rm.get("dram_read_bytes_total", 0.0) / (1024.0 * 1024.0),
        "dram_wr_mib": rm.get("dram_write_bytes_total", 0.0) / (1024.0 * 1024.0),
        "bus_util_pct": extra["bus_util_pct"],
        "avg_q_lat_ns": extra["avg_q_lat_ns"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--fresh", action="store_true", help="build and replay in a new directory")
    ap.add_argument("--only", help="regular expression matching full case tags")
    ap.add_argument("--list", action="store_true", help="list selected cases without building or replaying")
    args = ap.parse_args()
    traces_dir = ROOT / "experiments" / "traces"
    paths = [traces_dir / f"AzureLLMInferenceTrace_{kind}.csv" for kind in ("code", "conv")]
    root = args.out if args.list else cache.experiment(
        args.out, "cadence", __file__, [*paths, Path(economics.__file__).resolve(),
                                        ROOT / "experiments/calibration/roi.py"], fresh=args.fresh)
    cfg_path = root / "model_8l_tp4.json"
    projection = plan_placement(MODEL_8L_TP4, "shared")["projection_bytes"]

    bundle_specs = [
        ("shared_t1",   dict(placement="shared", tensor_parallel=1)),
        ("shared_t4",   dict(placement="shared", tensor_parallel=4)),
        ("g2_t4",       dict(placement="staggered", group_size=2, layer_skew=2, tensor_parallel=4)),
        ("ghalf_t4",    dict(placement="staggered", group_size="half", layer_skew=4, tensor_parallel=4)),
        ("sel125_t4",   dict(placement="selective", replica_budget_bytes=projection // 8, group_size="half", layer_skew=4, tensor_parallel=4)),
        ("full_t4",     dict(placement="full", tensor_parallel=4)),
        ("cpu_ace16",   dict(placement="cpu_ace", tensor_parallel=1)),
    ]
    bundles = {name: root / f"bundle_{name}" for name, _ in bundle_specs}

    # Workload A: Controlled steady-state cadence workload (5 concurrent requests: 2 short prompts
    # that enter Decode immediately + 3 long 128-token prompts exercising multi-batch Decode cadence)
    cad_reqs = [
        dict(id=1, prompt=[(i * 7 + 1) % 256 for i in range(16)], max_new_tokens=18, arrival_ns=0),
        dict(id=2, prompt=[(i * 11 + 2) % 256 for i in range(16)], max_new_tokens=18, arrival_ns=0),
        dict(id=3, prompt=[(i * 13 + 3) % 256 for i in range(128)], max_new_tokens=10, arrival_ns=0),
        dict(id=4, prompt=[(i * 17 + 4) % 256 for i in range(128)], max_new_tokens=8, arrival_ns=0),
        dict(id=5, prompt=[(i * 19 + 5) % 256 for i in range(128)], max_new_tokens=6, arrival_ns=0),
    ]
    cad_path = root / "cadence_workload.json"
    workloads = {cad_path: cad_reqs}

    tasks = []

    def add(tag, suite, bname, grid, nc, pt, dt, aord, k, policy, rpath, ttft_slo, tpot_slo, slots=5, db=4):
        tasks.append((root, tag, suite, bundles[bname], bname, grid, nc, pt, dt, aord, k, policy,
                      rpath, ttft_slo, tpot_slo, slots, db))

    # --- Part A: Cadence K in {0, 1, 2, 4} x Placements + Adaptive + 4x1 vs 1x4 vs 2x4 ---
    # 1. Grid baseline comparison (K=0 and K=2, shared)
    add("cad_4x1_fused_k0",  "cadence", "shared_t1", "4x1", 5, 4, True, "fused",  0, "cross", cad_path, 40_000_000, 3_000_000)
    add("cad_4x1_zigzag_k0", "cadence", "shared_t1", "4x1", 5, 4, True, "zigzag", 0, "cross", cad_path, 40_000_000, 3_000_000)
    add("cad_2x4_k2",        "cadence", "shared_t4", "2x4", 9, 8, True, "fused",  2, "cross", cad_path, 40_000_000, 3_000_000)
    # 2. 1x4 Cadence sweep K in {0, 1, 2, 4} across shared, g2, ghalf, sel125, full
    for k in (0, 1, 2, 4):
        add(f"cad_1x4_shared_k{k}_ser", "cadence", "shared_t4", "1x4", 5, 4, True, "fused", k, "serial", cad_path, 40_000_000, 3_000_000)
        add(f"cad_1x4_shared_k{k}_crs", "cadence", "shared_t4", "1x4", 5, 4, True, "fused", k, "cross",  cad_path, 40_000_000, 3_000_000)
    add("cad_1x4_shared_k2_adp", "cadence", "shared_t4", "1x4", 5, 4, True, "fused", 2, "adaptive", cad_path, 40_000_000, 3_000_000)
    for bname in ("g2_t4", "ghalf_t4", "sel125_t4", "full_t4"):
        for k in (0, 2):
            add(f"cad_1x4_{bname}_k{k}_ser", "cadence", bname, "1x4", 5, 4, True, "fused", k, "serial", cad_path, 40_000_000, 3_000_000)
            add(f"cad_1x4_{bname}_k{k}_crs", "cadence", bname, "1x4", 5, 4, True, "fused", k, "cross",  cad_path, 40_000_000, 3_000_000)

    # --- Part B: Scaled, disjoint Azure Code & Conv (3 windows each = 6 windows) ---
    meta = {}
    for kind, ttft_slo, tpot_slo in (("code", 35_000_000, 2_200_000), ("conv", 22_000_000, 1_500_000)):
        wins = extract_multi_windows(traces_dir / f"AzureLLMInferenceTrace_{kind}.csv", kind=kind, n_reqs=8)
        for wname, reqs, wmeta in wins:
            meta[wname] = wmeta
            wpath = root / f"{wname}.json"
            workloads[wpath] = reqs
            # Compare CPU-ACE16 (4P), 4x1 K=0, 1x4 K=0, 1x4 K=2 (cross & adaptive), ghalf K=2
            add(f"{wname}_cpu_ace16",      wname, "cpu_ace16", "4x1", 4, 4, False, "fused", 0, "cross",    wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_4x1_k0_crs",     wname, "shared_t1", "4x1", 5, 4, True,  "fused", 0, "cross",    wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_1x4_k0_crs",     wname, "shared_t4", "1x4", 5, 4, True,  "fused", 0, "cross",    wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_1x4_k2_ser",     wname, "shared_t4", "1x4", 5, 4, True,  "fused", 2, "serial",   wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_1x4_k2_crs",     wname, "shared_t4", "1x4", 5, 4, True,  "fused", 2, "cross",    wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_1x4_k2_adp",     wname, "shared_t4", "1x4", 5, 4, True,  "fused", 2, "adaptive", wpath, ttft_slo, tpot_slo, slots=6, db=4)
            add(f"{wname}_ghalf_k2_crs",   wname, "ghalf_t4",  "1x4", 5, 4, True,  "fused", 2, "cross",    wpath, ttft_slo, tpot_slo, slots=6, db=4)

    tasks = cache.select(tasks, args.only)
    if args.list:
        print(*(task[1] for task in tasks), sep="\n")
        return
    write(cfg_path, MODEL_8L_TP4)
    for path, rows in workloads.items():
        write(path, rows)
    for bname, kw in bundle_specs:
        bdir = bundles[bname]
        if not any(task[3] == bdir for task in tasks):
            continue
        inputs = dict(provenance=digest(root / "provenance.json"), config=digest(cfg_path), build=kw)
        files = ["manifest.json", "config.json", "plan.json", "ace-gem5", "ace-sde", "ace-host", "weights.bin"]
        if not cache.reuse(bdir, inputs, files):
            build(cfg_path, None, bdir, fast_runtime=True, tail_tiles=True, **kw)
            cache.finish(bdir, inputs, files)

    print(f"Launching {len(tasks)} P4 Cadence & Multi-Window Azure gem5 O3 runs (--jobs {args.jobs})", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_one, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(
                f"[{len(results):2d}/{len(tasks)}] {r['tag']:26s} {r['grid']:3s} K={r['slice_k']} {r['policy']:8s} "
                f"elap={r['elapsed_ms']:6.2f}ms p99T={r['ttft_p99_ms']:5.2f} p99D={r['tpot_p99_ms']:5.2f} "
                f"good={r['good_requests']}/{r['total_requests']} rps={r['goodput_rps']:5.1f} "
                f"ovlp={r['pre_ovlp_pct']:4.1f}% rd={r['dram_rd_mib']:5.0f} wr={r['dram_wr_mib']:4.0f} blk={r['host_blk']:6d}",
                flush=True,
            )

    results.sort(key=lambda x: x["tag"])
    out_json = cache.result_path(root, "p4_cadence_azure_summary", tasks)
    write(out_json, dict(provenance=read(root / "provenance.json"), meta=meta, runs=results))
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
