"""P3 Multi-Core ACE Scaling & Private-L2 Core Specialization Benchmark.

Evaluates:
  1) Breaking the Single-Core Shared-L2 Wall (1C vs 2C 1P+1D Private-L2 on bal16 & m64_b4)
  2) Multi-Core ACE Prefill Scaling (1P, 2P, 4P + dedicated Decode core: 1C, 2C, 3C, 5C)
  3) Channel-group placement scaling under Private-L2 concurrency:
     shared_4ch (1.0x), g1_skew1 (1.0x), g2_skew2 (1.0x), g4_half_sk4 (L/2, 1.0x),
     sel_g4_l0 (1.125x), full_2x2 (2.0x), plus iso-core strong CPU-AVX512 & CPU-ACE16.

Run on 13950hx E-cores:
  taskset -c 16-31 python3 -B experiments/placement/bench_p3_multicore.py --out build/p3-mt --jobs 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GEM5, build, read, write
from ace_compiler.replay import replay

MODEL_CFG = {
    "model_type": "qwen2",
    "model_name": "ace-8l-real-3mb",
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "vocab_size": 256,
    "max_position_embeddings": 512,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "qkv_bias": True,
}

BUNDLES = [
    ("shared_4ch",  dict(placement="shared")),
    ("g1_skew1",    dict(placement="staggered", group_size=1, layer_skew=1)),
    ("g2_skew2",    dict(placement="staggered", group_size=2, layer_skew=2)),
    ("g4_half_sk4", dict(placement="staggered", group_size="half", layer_skew=4)),
    ("sel_g4_l0",   dict(placement="selective", replica_budget_bytes=393216, group_size="half", layer_skew=4)),
    ("full_2x2",    dict(placement="full")),
    ("cpu_avx512",  dict(placement="cpu")),
    ("cpu_ace16",   dict(placement="cpu_ace")),
]


def make_workloads():
    def reqs(specs):
        return [
            {
                "id": i + 1,
                "prompt": [(17 * k + 13 * i + 5) % 256 for k in range(p)],
                "max_new_tokens": g,
                "arrival_ns": 0,
            }
            for i, (p, g) in enumerate(specs)
        ]

    return {
        "bal16": reqs([(16, 14)] * 6),
        "m64_b4": reqs([(64, 6)] * 5),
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
    root, bdir, wl, name, topo_tag, nc, pl2, pt, dt, policy, req_path = args
    out = root / "runs" / wl / f"{name}_{topo_tag}_{policy}"
    if not (out / "result.json").is_file():
        if out.exists():
            shutil.rmtree(out)
        n_slots = 6 if wl == "bal16" else 5
        replay(
            bdir, req_path, out, engine="gem5", slots=n_slots, decode_batch=4,
            policy=policy, pim_detail=True, stable_argv=True,
            pim_quantum_divisor=8, pim_cacheable_io=True,
            num_cores=nc, private_l2=pl2, prefill_threads=pt, decode_thread=dt,
            max_ticks=500_000_000_000, simulator=GEM5,
        )
    rep = read(out / "result.json")
    raw = read(out / f"gem5-{policy}" / "gem5" / "summary.json")
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    m = rep["metrics"]
    ex = rep["execution"]
    act = rc.get("pimActiveWindowTicks", 0) / 1e6
    pov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    return {
        "wl": wl,
        "name": name,
        "topo": topo_tag,
        "num_cores": nc,
        "private_l2": pl2,
        "prefill_threads": pt,
        "decode_thread": dt,
        "policy": policy,
        "roi_us": raw["roi_us"],
        "ttft_us": m["ttft_ns"]["mean"] / 1e3,
        "tpot_us": m["tpot_ns"]["mean"] / 1e3,
        "p99_ttft_us": m["ttft_ns"]["p99"] / 1e3,
        "p99_tpot_us": m["tpot_ns"]["p99"] / 1e3,
        "paired_steps": ex["paired_steps"],
        "active_us": act,
        "pre_ovlp_us": pov,
        "pre_ovlp_pct": (100.0 * pov / act) if act > 0 else 0.0,
        "host_blk": int(rm.get("host_pkts_blocked_by_pim", 0)),
        "row_conf": int(rm.get("pim_row_conflicts_caused", 0)),
        "l2_wb": int(rm.get("l2_writebacks", 0)),
        "l2_misses": int(rm.get("l2_misses", 0)),
        "dram_rd_kb": rm.get("dram_read_bytes_total", 0.0) / 1024.0,
        "per_core_cycles": rm.get("per_core_cycles", []),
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

    wls = make_workloads()
    req_paths = {}
    for wl, rows in wls.items():
        p = root / f"req_{wl}.json"
        write(p, rows)
        req_paths[wl] = p

    tasks = []
    # 1) bal16: 2C (1P+1D Private-L2) across all PIM placements + 1C strong CPU baselines
    #    (1C PIM baselines already archived in p2_summary.json; keep shared/g4/full 1C here too for self-contained table)
    for name in ("shared_4ch", "g4_half_sk4", "full_2x2"):
        for topo_tag, nc, pl2, pt, dt in [("1c", 1, False, 1, False), ("2c_1p1d", 2, True, 1, True)]:
            for pol in ("serial", "cross"):
                tasks.append((root, bundles[name], "bal16", name, topo_tag, nc, pl2, pt, dt, pol, req_paths["bal16"]))
    for name in ("g1_skew1", "g2_skew2", "sel_g4_l0"):
        tasks.append((root, bundles[name], "bal16", name, "2c_1p1d", 2, True, 1, True, "cross", req_paths["bal16"]))

    # 2) m64_b4: Full multi-core ACE scaling (1C -> 2C 1P+1D -> 3C 2P+1D -> 5C 4P+1D)
    for name in ("shared_4ch", "g4_half_sk4", "full_2x2"):
        for topo_tag, nc, pl2, pt, dt in [
            ("1c", 1, False, 1, False),
            ("2c_1p1d", 2, True, 1, True),
            ("3c_2p1d", 3, True, 2, True),
            ("5c_4p1d", 5, True, 4, True),
        ]:
            for pol in ("serial", "cross"):
                tasks.append((root, bundles[name], "m64_b4", name, topo_tag, nc, pl2, pt, dt, pol, req_paths["m64_b4"]))
    for name in ("g2_skew2",):
        for topo_tag, nc, pl2, pt, dt in [("2c_1p1d", 2, True, 1, True), ("3c_2p1d", 3, True, 2, True), ("5c_4p1d", 5, True, 4, True)]:
            tasks.append((root, bundles[name], "m64_b4", name, topo_tag, nc, pl2, pt, dt, "cross", req_paths["m64_b4"]))
    for name in ("g1_skew1", "sel_g4_l0"):
        for topo_tag, nc, pl2, pt, dt in [("2c_1p1d", 2, True, 1, True), ("5c_4p1d", 5, True, 4, True)]:
            tasks.append((root, bundles[name], "m64_b4", name, topo_tag, nc, pl2, pt, dt, "cross", req_paths["m64_b4"]))

    # 3) Strong CPU baselines (AVX512 & ACE16) scaled across 1P, 2P, 4P on m64_b4 + 1P on bal16
    for name in ("cpu_avx512", "cpu_ace16"):
        tasks.append((root, bundles[name], "bal16", name, "1c", 1, False, 1, False, "cross", req_paths["bal16"]))
        for topo_tag, nc, pl2, pt in [("1c", 1, False, 1), ("2c_2p", 2, True, 2), ("4c_4p", 4, True, 4)]:
            tasks.append((root, bundles[name], "m64_b4", name, topo_tag, nc, pl2, pt, False, "cross", req_paths["m64_b4"]))

    print(f"Launching {len(tasks)} P3 multi-core gem5 O3 runs with --jobs {args.jobs}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[{len(results):2d}/{len(tasks)}] {r['wl']:6s} {r['name']:11s} {r['topo']:7s} "
                  f"{r['policy']:6s} roi={r['roi_us']:8.1f}us ovlp={r['pre_ovlp_pct']:5.1f}% "
                  f"blk={r['host_blk']:6d} rc={r['row_conf']:4d} wb={r['l2_wb']:6d}", flush=True)

    summary_path = root / "p3_multicore_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
