"""P2 #5: Real gem5 O3 Runtime Dynamic K_eff (TTFT/TPOT-Aware Adaptive Slicing) Benchmark.

Evaluates the C runtime closed-form dynamic slice controller (--tpot-slo-ns / --ttft-slo-ns
/ --slice-coarse) against fixed slicing (K=0/8, K=4, K=2) and Serial on a realistic
multi-phase arrival burst (cold Prefill phase -> heavy concurrent Prefill x B=4 Decode burst
-> quiet tail) in real 5-core gem5 O3 with Patch 0018 contention control.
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
    "model_name": "qwen-8l-p2-dynk-tp4",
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

# Crisp multi-phase burst:
#   Phase 1 (t=0): cold Prefill (N_dec=0 -> Dynamic K_eff uses full K=8!)
#   Phase 2: Req 2..4 fill B=3..4 Decode; Req 5 (128-tok = 2 chunks) overlaps active decoders ->
#            Dynamic K_eff tightens to K_fine=2 when ITL nears TPOT SLO and widens to K_coarse=4 when safe!
REQS = [
    {"id": 1, "arrival_ns": 0,      "prompt": [(i * 3 + 1) % 128 for i in range(64)],  "max_new_tokens": 6},
    {"id": 2, "arrival_ns": 10_000, "prompt": [(i * 5 + 2) % 128 for i in range(64)],  "max_new_tokens": 6},
    {"id": 3, "arrival_ns": 20_000, "prompt": [(i * 7 + 3) % 128 for i in range(64)],  "max_new_tokens": 6},
    {"id": 4, "arrival_ns": 30_000, "prompt": [(i * 11 + 4) % 128 for i in range(64)], "max_new_tokens": 6},
    {"id": 5, "arrival_ns": 50_000, "prompt": [(i * 13 + 5) % 128 for i in range(128)],"max_new_tokens": 3},
]


def run_one(root: Path, bundle: Path, req_p: Path, tag: str, policy: str, k_fine: int,
            tpot_slo_ns: int = 0, ttft_slo_ns: int = 0, slice_coarse: int = 0):
    out = root / "runs" / tag
    if (out / "result.json").is_file():
        rep = read(out / "result.json")
    else:
        rep = replay(
            bundle, req_p, out, engine="gem5", slots=5, decode_batch=4, policy=policy,
            memory_gib=2, pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
            num_cores=5, private_l2=True, prefill_threads=4, decode_thread=True,
            prefill_slice_layers=k_fine, fast_zero_weights=True, stable_argv=True,
            tpot_slo_ns=tpot_slo_ns, ttft_slo_ns=ttft_slo_ns, slice_coarse=slice_coarse,
            max_ticks=2_000_000_000_000,
        )
    m = rep["metrics"]
    ex = rep["execution"]
    widths = [r[1] - r[0] for r in ex.get("layer_ranges", []) if r[1] > r[0]]
    width_hist = {}
    for w in widths:
        width_hist[str(w)] = width_hist.get(str(w), 0) + 1
    return {
        "tag": tag,
        "policy": policy,
        "k_fine": k_fine,
        "slice_coarse": slice_coarse,
        "tpot_slo_ns": tpot_slo_ns,
        "elapsed_ms": m["elapsed_ns"] / 1e6,
        "ttft_p50_ms": m["ttft_ns"]["p50"] / 1e6,
        "ttft_p99_ms": m["ttft_ns"]["p99"] / 1e6,
        "tpot_p50_ms": m["tpot_ns"]["p50"] / 1e6,
        "tpot_p99_ms": m["tpot_ns"]["p99"] / 1e6,
        "itl_p99_ms": m["itl_ns"]["p99"] / 1e6,
        "itl_max_ms": m["itl_ns"]["max"] / 1e6,
        "epochs": ex["epochs"],
        "paired_steps": ex["paired_steps"],
        "slice_width_hist": width_hist,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_p = root / "model_8l.json"
    req_p = root / "reqs.json"
    write(cfg_p, MODEL_8L)
    write(req_p, REQS)
    bundle = root / "bundle_shared_t4"
    if not (bundle / "manifest.json").is_file():
        build(cfg_p, None, bundle, placement="shared", fast_runtime=True,
              tail_tiles=True, skip_weights=True, tensor_parallel=4)
    cases = [
        ("serial_k0",      "serial", "0", 0, 0, 0),
        ("cross_k0_fixed", "cross",  "0", 0, 0, 0),
        ("cross_k4_fixed", "cross",  "4", 0, 0, 0),
        ("cross_k2_fixed", "cross",  "2", 0, 0, 0),
        ("cross_dyn_tight","cross",  "2", 1_500_000, 22_000_000, 4),
        ("cross_dyn_bal",  "cross",  "2", 2_600_000, 22_000_000, 4),
    ]
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {
            pool.submit(run_one, root, bundle, req_p, tag, pol, int(kf), tpot, ttft, sc): tag
            for tag, pol, kf, tpot, ttft, sc in cases
        }
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(
                f"[{len(rows)}/{len(cases)}] {r['tag']:16s} elap={r['elapsed_ms']:5.2f}ms "
                f"ttft99={r['ttft_p99_ms']:5.2f}ms tpot99={r['tpot_p99_ms']:5.2f}ms "
                f"itl99={r['itl_p99_ms']:5.2f}ms itlMax={r['itl_max_ms']:5.2f}ms "
                f"ep={r['epochs']:3d} widths={r['slice_width_hist']}",
                flush=True,
            )
    rows.sort(key=lambda x: x["tag"])
    write(root / "p6_p2_dynamic_k_o3.json", rows)
    print(f"Saved {root / 'p6_p2_dynamic_k_o3.json'}")


if __name__ == "__main__":
    main()
