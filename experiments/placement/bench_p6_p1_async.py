"""P1 #3: Continuous Async Multi-Batch Decode & Slice/Barrier Overhead O3 Benchmark.

Measures real gem5 O3 impact of:
  1) Streaming per-(j, kh) GQA_QK -> AVX-512F Softmax -> GQA_PV pipelining
  2) AVX-512F vectorized Decode post-ops (bias-add, FP32->BF16 pack, residual-add)
  3) Lean MMIO fencing in ace_ring_submit (20 -> 3 O3 pipeline fences/cmd)
  4) Bounded C11 atomic spin-assisted Prefill barrier (eliminating futex contention)
  5) Slice cadence overhead (K=1 vs K=2 vs K=4 vs K=8/0) on 8-layer 1x4 TP=4 full inference
     and 2-layer Qwen2.5-7B Decode (B=1,4; S=128,1024,2048) + Hybrid-8P Prefill.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, read, write
from ace_compiler.replay import replay

MODEL_8L = {
    "model_type": "qwen2",
    "model_name": "qwen-8l-p1-async-tp4",
    "hidden_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "vocab_size": 128,
    "max_position_embeddings": 512,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}

# Crisp 5-request burst: Req 1..4 fill B=4 concurrent Decode; Req 5 (128-tok = 2 chunks) overlaps all 4 decoders
REQS = [
    {"id": 1, "arrival_ns": 0,       "prompt": [(i * 3 + 1) % 128 for i in range(64)],  "max_new_tokens": 5},
    {"id": 2, "arrival_ns": 10_000,  "prompt": [(i * 5 + 2) % 128 for i in range(64)],  "max_new_tokens": 5},
    {"id": 3, "arrival_ns": 20_000,  "prompt": [(i * 7 + 3) % 128 for i in range(64)],  "max_new_tokens": 5},
    {"id": 4, "arrival_ns": 30_000,  "prompt": [(i * 11 + 4) % 128 for i in range(64)], "max_new_tokens": 5},
    {"id": 5, "arrival_ns": 50_000,  "prompt": [(i * 13 + 5) % 128 for i in range(128)],"max_new_tokens": 3},
]


def run_one(root: Path, bundle: Path, req_p: Path, tag: str, k: int, policy: str):
    out = root / "runs" / tag
    if (out / "result.json").is_file():
        rep = read(out / "result.json")
    else:
        rep = replay(
            bundle, req_p, out, engine="gem5", slots=5, decode_batch=4, policy=policy,
            memory_gib=2, pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
            num_cores=5, private_l2=True, prefill_threads=4, decode_thread=True,
            prefill_slice_layers=k, fast_zero_weights=True, stable_argv=True,
            max_ticks=2_000_000_000_000,
        )
    raw = read(out / f"gem5-{policy}" / "gem5" / "summary.json")
    rm = raw["roi_metrics"]
    rc = raw.get("ring_counters", {})
    m = rep["metrics"]
    ex = rep["execution"]
    return {
        "tag": tag,
        "slice_k": k,
        "policy": policy,
        "elapsed_ms": m["elapsed_ns"] / 1e6,
        "ttft_p99_ms": m["ttft_ns"]["p99"] / 1e6,
        "tpot_p99_ms": m["tpot_ns"]["p99"] / 1e6,
        "itl_p99_ms": m["itl_ns"]["p99"] / 1e6,
        "epochs": ex["epochs"],
        "paired_steps": ex["paired_steps"],
        "host_blk": int(rm["host_pkts_blocked_by_pim"]),
        "row_conf": int(rm["pim_row_conflicts_caused"]),
        "pre_ovlp_ms": rc.get("pimPrefillOverlapTicks", 0) / 1e9,
        "active_ms": rc.get("pimActiveWindowTicks", 0) / 1e9,
        "host_wait_ms": rc.get("pimHostWaitTicks", 0) / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="opt")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_p = root / "model_8l.json"
    req_p = root / "reqs.json"
    write(cfg_p, MODEL_8L)
    write(req_p, REQS)
    bundle = root / f"bundle_shared_t4_{args.label}"
    if not (bundle / "manifest.json").is_file():
        build(cfg_p, None, bundle, placement="shared", fast_runtime=True,
              tail_tiles=True, skip_weights=True, tensor_parallel=4)
    cases = [
        (f"{args.label}_k0_serial", 0, "serial"),
        (f"{args.label}_k0_cross",  0, "cross"),
        (f"{args.label}_k4_cross",  4, "cross"),
        (f"{args.label}_k2_cross",  2, "cross"),
        (f"{args.label}_k1_cross",  1, "cross"),
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_one, root, bundle, req_p, *c): c[0] for c in cases}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"[{len(rows)}/{len(cases)}] {r['tag']:18s} elap={r['elapsed_ms']:6.2f}ms "
                  f"ttft99={r['ttft_p99_ms']:5.2f}ms tpot99={r['tpot_p99_ms']:5.2f}ms "
                  f"itl99={r['itl_p99_ms']:5.2f}ms epochs={r['epochs']:3d} "
                  f"ovlp={r['pre_ovlp_ms']:5.2f}ms wait={r['host_wait_ms']:5.2f}ms", flush=True)
    rows.sort(key=lambda x: x["tag"])
    write(root / f"p6_p1_async_{args.label}.json", rows)
    print(f"Saved {root / f'p6_p1_async_{args.label}.json'}")


if __name__ == "__main__":
    main()
