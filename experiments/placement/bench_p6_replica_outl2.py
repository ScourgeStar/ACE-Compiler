"""P1 #4: Out-of-L2 Selective Replication vs Shared Contention Control vs Staggered vs Full 2+2.

Closes the P5_REPLICA.md limitation (which only tested an L2-resident 288 KiB model < 512 KiB L2)
by measuring real gem5 O3 full-inference bursts on an out-of-L2 8-layer model:
  - 8L, H=256, 4Q/4KV, d_h=64, F=1024 -> 8.0 MiB projection weights = 16x 512 KiB private L2!
Compares equal memory budget (2 GiB DDR5-4ch, 4P+1D, 1x4 TP=4, K=2, B=4) across:
  1. shared_legacy:        1.0x weight, shared 4ch, legacy arbitration
  2. shared_p018:          1.0x weight, shared 4ch, Patch 0018 (host_turn=200ns + rank_stagger)
  3. staggered_ghalf:      1.0x weight, G=4 (Pool 0 L0..3, Pool 1 L4..7), skew=4
  4. selective_whole_p1:   1.25x weight (2 MiB replica: whole Pool-1 layers L4..5 mask=127 -> Pool 0,
                           100% disjoint-window-preserving!)
  5. selective_p5_p0:      1.25x weight (2 MiB replica: P5 --preserve-pairing Pool-0 layers L0..1)
  6. full_2x2:             2.0x weight (8 MiB replica: full Pool 0 + Pool 1 copy)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/placement"))
from ace_compiler.framework import build, read, write
from ace_compiler.replay import replay

OUT_L2_MODEL = {
    "model_type": "qwen2",
    "model_name": "qwen-8l-8mib-outl2-tp4",
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "intermediate_size": 1024,
    "num_hidden_layers": 8,
    "vocab_size": 128,
    "max_position_embeddings": 512,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}

# Crisp 5-request out-of-L2 (16 MiB = 32x L2 per layer pass -> 96 MiB total weight stream!)
# Req 1..4 fill B=4 concurrent Decode; Req 5 (128-tok = 2 chunks x 8L) overlaps B=4 Decode
REQUESTS = [
    {"id": 1, "arrival_ns": 0,      "prompt": [(i * 7 + 1) % 128 for i in range(64)],  "max_new_tokens": 5},
    {"id": 2, "arrival_ns": 10_000, "prompt": [(i * 11 + 3) % 128 for i in range(64)], "max_new_tokens": 5},
    {"id": 3, "arrival_ns": 20_000, "prompt": [(i * 13 + 5) % 128 for i in range(64)], "max_new_tokens": 5},
    {"id": 4, "arrival_ns": 30_000, "prompt": [(i * 17 + 7) % 128 for i in range(64)], "max_new_tokens": 5},
    {"id": 5, "arrival_ns": 50_000, "prompt": [(i * 19 + 9) % 128 for i in range(128)],"max_new_tokens": 3},
]

# Layer projection bytes: d*(2d + 2h + 3f)*2 = 256*(512 + 512 + 3072)*2 = 2,097,152 B = 2.0 MiB/layer!
# Wait: 8 layers * 2.0 MiB = 16.0 MiB total weights = 32x 512 KiB private L2!
LAYER_BYTES = 2 * 256 * (2 * 256 + 2 * 256 + 3 * 1024)


def configs():
    # Benefit tables selecting whole Pool-1 layers L4..5 (mask=127) vs Pool-0 layers L0..1
    ben_whole_p1 = [[0]*7]*4 + [[100]*7]*2 + [[0]*7]*2
    ben_p5_p0 = [[100]*7]*2 + [[0]*7]*6
    return [
        ("shared_legacy",      dict(placement="shared"), dict()),
        ("shared_d2_ht1200",   dict(placement="shared"), dict(pim_quantum_divisor=2, pim_host_turn_ns=1200.0)),
        ("shared_drb",         dict(placement="shared"), dict(pim_dual_row_buffer=True)),
        ("staggered_ghalf",    dict(placement="staggered", group_size="half", layer_skew=4), dict()),
        ("staggered_g2",       dict(placement="staggered", group_size=2, layer_skew=2), dict()),
        ("selective_whole_p1", dict(placement="selective", group_size="half", layer_skew=4,
                                    replica_budget_bytes=2 * LAYER_BYTES, benefits=ben_whole_p1), dict()),
        ("selective_p5_p0",    dict(placement="selective", group_size="half", layer_skew=4,
                                    replica_budget_bytes=2 * LAYER_BYTES, benefits=ben_p5_p0), dict()),
        ("full_2x2",           dict(placement="full"), dict()),
    ]


def run_one(root, name, bkw, rkw, req_p, policy):
    bundle = root / f"bundle_{name}"
    out = root / "runs" / f"{name}_{policy}"
    if (out / "result.json").is_file():
        rep = read(out / "result.json")
    else:
        kw = dict(pim_quantum_divisor=8)
        kw.update(rkw)
        rep = replay(
            bundle, req_p, out, engine="gem5", slots=5, decode_batch=4, policy=policy,
            memory_gib=2, pim_detail=True, pim_cacheable_io=True,
            num_cores=5, private_l2=True, prefill_threads=4, decode_thread=True,
            prefill_slice_layers=2, fast_zero_weights=True, stable_argv=True,
            max_ticks=2_000_000_000_000, **kw,
        )
    raw = read(out / f"gem5-{policy}" / "gem5" / "summary.json")
    rm = raw["roi_metrics"]
    rc = raw.get("ring_counters", {})
    m = rep["metrics"]
    ex = rep["execution"]
    return {
        "name": name,
        "policy": policy,
        "replica_mib": rep["memory"].get("replica_bytes", 0) / (1024.0 * 1024.0),
        "elapsed_ms": m["elapsed_ns"] / 1e6,
        "roi_ms": raw["roi_us"] / 1e3,
        "ttft_p99_ms": m["ttft_ns"]["p99"] / 1e6,
        "tpot_p99_ms": m["tpot_ns"]["p99"] / 1e6,
        "itl_p99_ms": m["itl_ns"]["p99"] / 1e6,
        "paired_steps": ex["paired_steps"],
        "dispatch_windows": ex["dispatch_windows"],
        "dram_rd_mib": rm["dram_read_bytes_total"] / (1024.0 * 1024.0),
        "host_blk": int(rm["host_pkts_blocked_by_pim"]),
        "row_conf": int(rm["pim_row_conflicts_caused"]),
        "pim_wait_host_ms": rm["pim_wait_host_ticks"] / 1e9,
        "pre_ovlp_ms": rc.get("pimPrefillOverlapTicks", 0) / 1e9,
        "active_ms": rc.get("pimActiveWindowTicks", 0) / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_p = root / "model_outl2.json"
    req_p = root / "requests.json"
    write(cfg_p, OUT_L2_MODEL)
    write(req_p, REQUESTS)
    cfgs = configs()
    for name, bkw, _ in cfgs:
        bundle = root / f"bundle_{name}"
        if not (bundle / "manifest.json").is_file():
            build(cfg_p, None, bundle, fast_runtime=True, tail_tiles=True,
                  skip_weights=True, tensor_parallel=4, **bkw)
    jobs = []
    for name, bkw, rkw in cfgs:
        jobs.append((name, bkw, rkw, "cross"))
        if name in ("shared_legacy", "staggered_ghalf", "full_2x2"):
            jobs.append((name, bkw, rkw, "serial"))
    print(f"Launching {len(jobs)} out-of-L2 (16 MiB = 32x L2) replication O3 runs (--jobs {args.jobs})", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_one, root, n, b, r, req_p, p): f"{n}_{p}" for n, b, r, p in jobs}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(
                f"[{len(rows):2d}/{len(jobs)}] {r['name']:20s} {r['policy']:6s} "
                f"rep={r['replica_mib']:4.1f}MiB elap={r['elapsed_ms']:6.2f}ms "
                f"ttft99={r['ttft_p99_ms']:6.2f}ms tpot99={r['tpot_p99_ms']:5.2f}ms "
                f"blk={r['host_blk']:7d} rconf={r['row_conf']:6d} "
                f"rd={r['dram_rd_mib']:5.1f}MiB ovlp={r['pre_ovlp_ms']:5.2f}ms",
                flush=True,
            )
    rows.sort(key=lambda x: (x["name"], x["policy"]))
    write(root / "p6_replica_outl2.json", rows)
    print(f"Saved {root / 'p6_replica_outl2.json'}", flush=True)


if __name__ == "__main__":
    main()
