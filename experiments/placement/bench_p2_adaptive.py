#!/usr/bin/env python3
"""P2 Joint Granularity x Skew x Placement x Adaptive Evaluation on gem5 O3.

Evaluates the 3-dimensional compiler scheduling space on the out-of-L2 8-layer
GQA-4 model (3.0 MiB = 6x 512 KiB L2) with fixed-path hygiene (stable_argv=True):
  - Weight placement:  shared (1.0x), grouped/staggered (1.0x), selective-L0 (1.125x), full (2.0x)
  - Group granularity: G in {1, 2, 4 (L/2 half-depth)}
  - Execution policy:  serial, same-layer cross (skew=0), cross-layer staggered (skew=G), adaptive

Workloads:
  1. bal16: Decode-heavy (6 x prompt=16, gen=14, B=4)
  2. mixed: Heterogeneous mixed-length stream (short + long prompts, B=1..4) testing adaptive switching
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "python")]

from ace_compiler.framework import build, read, write
from ace_compiler.replay import replay

SIM = ROOT.parent / "gem5/build/X86/gem5.fast"
TICKS = 1_500_000_000_000

REAL_8L_CFG = {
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
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "hidden_act": "silu",
    "qkv_bias": True,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "num_local_experts": 1,
    "num_experts_per_tok": 1,
}


def make_bal16():
    return [
        dict(id=200 + i, prompt=[((i * 41 + j * 17 + 3) % 240) + 1 for j in range(16)],
             max_new_tokens=14, arrival_ns=0)
        for i in range(6)
    ]


def make_mixed_phase():
    """Mixes long-context seeds (S=64) with short M=16 and M=32 Prefill tails so
    runtime adaptive policy sees both low-KV and high-KV epochs in one stream."""
    specs = [(64, 10), (64, 10), (16, 8), (32, 6), (16, 4), (64, 4)]
    return [
        dict(id=300 + i, prompt=[((i * 29 + j * 11 + 7) % 240) + 1 for j in range(p)],
             max_new_tokens=g, arrival_ns=0)
        for i, (p, g) in enumerate(specs)
    ]


def run_p2(out: Path, sim: Path, jobs: int):
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "qwen_8l.json"
    write(cfg_path, REAL_8L_CFG)
    wls = {
        "bal16": make_bal16(),
        "mixed": make_mixed_phase(),
    }
    wl_paths = {}
    for k, v in wls.items():
        p = out / f"{k}_arr.json"
        write(p, v)
        wl_paths[k] = p

    l0_benefits = [[100] * 7] + [[1] * 7 for _ in range(7)]
    l0_budget = 2 * 128 * (2 * 128 + 2 * 32 + 3 * 384)

    bundles = [
        ("shared_4ch",   dict(placement="shared",    fast_runtime=True, tail_tiles=True)),
        ("g1_skew0",     dict(placement="grouped",   fast_runtime=True, tail_tiles=True, group_size=1, layer_skew=0)),
        ("g1_skew1",     dict(placement="staggered", fast_runtime=True, tail_tiles=True, group_size=1, layer_skew=1)),
        ("g2_skew0",     dict(placement="grouped",   fast_runtime=True, tail_tiles=True, group_size=2, layer_skew=0)),
        ("g2_skew2",     dict(placement="staggered", fast_runtime=True, tail_tiles=True, group_size=2, layer_skew=2)),
        ("g4_half_sk0",  dict(placement="grouped",   fast_runtime=True, tail_tiles=True, group_size=4, layer_skew=0)),
        ("g4_half_sk4",  dict(placement="staggered", fast_runtime=True, tail_tiles=True, group_size=4, layer_skew=4)),
        ("sel_g4_l0",    dict(placement="selective", replica_budget_bytes=l0_budget, benefits=l0_benefits,
                              fast_runtime=True, tail_tiles=True, group_size=4, layer_skew=4)),
        ("full_2x2",     dict(placement="full",      fast_runtime=True, tail_tiles=True)),
    ]

    for name, bkw in bundles:
        bdir = out / "bundles" / name
        if not (bdir / "manifest.json").exists():
            build(cfg_path, None, bdir, **bkw)

    tasks = []
    for wl_name, arr_path in wl_paths.items():
        for name, _ in bundles:
            policies = ("serial", "cross", "adaptive") if name in ("shared_4ch", "g2_skew2", "g4_half_sk4") else ("serial", "cross")
            for pol in policies:
                tasks.append((wl_name, name, pol, out / "bundles" / name, arr_path))

    def worker(t):
        wl_name, name, pol, bdir, arr_path = t
        dest = out / "runs" / wl_name / name / pol
        res_file = dest / "result.json"
        if res_file.exists():
            rep = read(res_file)
        else:
            if dest.exists():
                shutil.rmtree(dest)
            rep = replay(bdir, arr_path, dest, engine="gem5", slots=5, decode_batch=4,
                         policy=pol, memory_gib=2, pim_detail=True, stable_argv=True,
                         pim_quantum_divisor=8, pim_cacheable_io=True,
                         max_ticks=TICKS, simulator=sim)
        dev = rep["device"]
        rc = dev.get("ring_counters", {})
        summary = read(dest / f"gem5-{pol}/gem5/summary.json")
        rm = summary["roi_metrics"]
        act = rc.get("pimActiveWindowTicks", 0) / 1e6
        pre_ov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
        return dict(
            wl=wl_name, name=name, policy=pol,
            roi_us=(dev["roi_end_tick"] - dev["roi_begin_tick"]) / 1e6,
            ttft_us=rep["metrics"]["ttft_ns"]["mean"] / 1000.0,
            tpot_us=(rep["metrics"]["tpot_ns"]["mean"] or 0.0) / 1000.0,
            paired_steps=rep["execution"]["paired_steps"],
            active_us=act,
            pre_ovlp_us=pre_ov,
            pre_ovlp_pct=(100.0 * pre_ov / act) if act > 0 else 0.0,
            host_blk=int(rm.get("host_pkts_blocked_by_pim", 0)),
            row_conf=int(rm.get("pim_row_conflicts_caused", 0)),
            l2_wb=int(rm.get("l2_writebacks", 0)),
            wt_ratio=1.0 + (rep["memory"].get("replica_bytes", 0) / rep["memory"]["projection_bytes"]),
        )

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for fut in as_completed([pool.submit(worker, t) for t in tasks]):
            r = fut.result()
            rows.append(r)
            print(
                f"DONE [{r['wl']:5s}] {r['name']:12s} {r['policy']:8s} "
                f"roi={r['roi_us']:8.1f}us ttft={r['ttft_us']:7.1f}us tpot={r['tpot_us']:6.1f}us "
                f"paired={r['paired_steps']:2d} act={r['active_us']:6.1f}us "
                f"preOvlp={r['pre_ovlp_us']:6.1f}us({r['pre_ovlp_pct']:4.1f}%) "
                f"blk={r['host_blk']:6d} rc={r['row_conf']:4d} l2wb={r['l2_wb']:6d} wt={r['wt_ratio']:.3f}x",
                flush=True,
            )

    write(out / "p2_summary.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--simulator", type=Path, default=SIM)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    run_p2(args.out.resolve(), args.simulator.resolve(), args.jobs)
