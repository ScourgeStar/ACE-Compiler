#!/usr/bin/env python3
"""P1 Phase-Boundary Sweep: 18 Shape Points x 2 Modes (36 Paired gem5 O3 Runs).

Systematically characterizes the Serial vs Cross-Request breakeven boundary on
4-channel single-copy Shared weights (1.0x) using the out-of-L2 8-layer GQA-4
model (3.0 MiB = 6x 512 KiB L2):
  - Prefill chunk M in {16, 32, 64}
  - Decode batch  B in {1, 2, 4}
  - KV length     KV in {short (S=16), long (S=128)}
  - Policy        {serial, cross}

Each point seeds B concurrent decoders at length S and streams 4 pure-Prefill
target requests of length M so all B decoders retire synchronously on the final
paired epoch (zero tail drain). Extracts BOTH full-ROI latency AND exact
steady-state paired-epoch latency (strictly where chunk==M and len(decodes)==B),
together with L2 misses/writebacks, DDR row conflicts, host blocking, and pure
ACE-Prefill x PIM-Decode hardware overlap (pimPrefillOverlapTicks).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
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

M_LIST = (16, 32, 64)
B_LIST = (1, 2, 4)
KV_MAP = {"short": 16, "long": 128}
N_PAIRED = 4


def make_point_requests(m_chunk: int, b_dec: int, s_kv: int, n_paired: int = N_PAIRED):
    """Construct B seed decoders of length s_kv + n_paired target Prefills of length m_chunk.

    With slots = b_dec + 1 and decode_batch = b_dec, all B seed decoders become
    ready before Target 0 enters, execute exactly n_paired steady-state epochs
    with (chunk == m_chunk, len(decodes) == b_dec), and retire simultaneously on
    the final paired epoch with zero drain tail.
    """
    chunks_per_seed = (s_kv + 63) // 64
    reqs = []
    for k in range(b_dec):
        # Seed k decodes while remaining (b_dec - 1 - k) seeds prefill, plus n_paired epochs.
        gen = 1 + (b_dec - 1 - k) * chunks_per_seed + n_paired
        prompt = [((k * 37 + j * 13 + 5) % 240) + 1 for j in range(s_kv)]
        reqs.append(dict(id=100 + k, prompt=prompt, max_new_tokens=gen, arrival_ns=0))
    for t in range(n_paired):
        prompt = [(((b_dec + t) * 41 + j * 17 + 3) % 240) + 1 for j in range(m_chunk)]
        reqs.append(dict(id=200 + t, prompt=prompt, max_new_tokens=1, arrival_ns=0))
    return reqs


def extract_point(m_chunk: int, b_dec: int, kv_name: str, s_kv: int,
                  mode: str, rep: dict, dest: Path, label: str = "shared"):
    dev = rep["device"]
    roi_us = (dev["roi_end_tick"] - dev["roi_begin_tick"]) / 1e6
    rc = dev.get("ring_counters", {})
    summary = read(dest / f"gem5-{mode}/gem5/summary.json")
    rm = summary["roi_metrics"]
    events = rep["execution"]["timed_events"]
    steady = [
        (e["end_ns"] - e["start_ns"]) / 1000.0
        for e in events
        if e["chunk"] == m_chunk and len(e["decodes"]) == b_dec
    ]
    steady_mean = sum(steady) / len(steady) if steady else 0.0
    act_us = rc.get("pimActiveWindowTicks", 0) / 1e6
    tot_ovlp_us = rc.get("pimTrueOverlapTicks", 0) / 1e6
    pre_ovlp_us = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    wait_us = rc.get("pimHostWaitTicks", 0) / 1e6
    return dict(
        label=label, m=m_chunk, b=b_dec, kv=kv_name, s_kv=s_kv, mode=mode,
        roi_us=roi_us,
        steady_epochs=len(steady),
        steady_us=steady_mean,
        ttft_us=rep["metrics"]["ttft_ns"]["mean"] / 1000.0,
        tpot_us=(rep["metrics"]["tpot_ns"]["mean"] or 0.0) / 1000.0,
        active_us=act_us,
        prefill_ovlp_us=pre_ovlp_us,
        prefill_ovlp_pct=(100.0 * pre_ovlp_us / act_us) if act_us > 0 else 0.0,
        intra_dec_ovlp_us=max(0.0, tot_ovlp_us - pre_ovlp_us),
        wait_us=wait_us,
        host_blocked=int(rm.get("host_pkts_blocked_by_pim", 0)),
        row_conflicts=int(rm.get("pim_row_conflicts_caused", 0)),
        l2_hit_rate=rm.get("l2_hit_rate", 0.0),
        l2_misses=int(rm.get("l2_misses", 0)),
        l2_writebacks=int(rm.get("l2_writebacks", 0)),
        dram_rd_kb=round(rm.get("dram_read_bytes_total", 0.0) / 1024.0, 1),
        dram_wr_kb=round(rm.get("dram_write_bytes_total", 0.0) / 1024.0, 1),
        matrix_ops=dev["matrix_ops"],
    )


def run_sweep(out: Path, sim: Path, jobs: int, include_cpu: bool):
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "qwen_8l_gqa4_3mib.json"
    write(cfg_path, REAL_8L_CFG)

    # Single-copy 4-channel Shared bundle (1.0x weight, Depth-64 Async Ring, AVX10.2, Tail M={16,32,64})
    b_shared = out / "bundle_shared"
    if not (b_shared / "manifest.json").exists():
        build(cfg_path, None, b_shared, placement="shared", fast_runtime=True, tail_tiles=True)

    cpu_bundles = {}
    if include_cpu:
        for pol in ("cpu", "cpu_ace"):
            bp = out / f"bundle_{pol}"
            if not (bp / "manifest.json").exists():
                build(cfg_path, None, bp, placement=pol, fast_runtime=True, tail_tiles=True)
            cpu_bundles[pol] = bp

    tasks = []
    for kv_name, s_kv in KV_MAP.items():
        n_paired = N_PAIRED if kv_name == "short" else 2
        for m_chunk in M_LIST:
            for b_dec in B_LIST:
                tag = f"M{m_chunk}_B{b_dec}_{kv_name}"
                arr_path = out / "workloads" / f"{tag}.json"
                arr_path.parent.mkdir(parents=True, exist_ok=True)
                write(arr_path, make_point_requests(m_chunk, b_dec, s_kv, n_paired=n_paired))
                for mode in ("serial", "cross"):
                    tasks.append(("shared", b_shared, m_chunk, b_dec, kv_name, s_kv,
                                  mode, arr_path, b_dec + 1, b_dec,
                                  dict(pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True)))

    if include_cpu:
        # Compare strong AVX-512 batched GEMV & CPU-ACE M=16 Decode at 4 representative corners
        corners = [(16, 1, "short"), (16, 4, "short"), (64, 4, "short"), (16, 4, "long")]
        for pol, bp in cpu_bundles.items():
            for m_chunk, b_dec, kv_name in corners:
                s_kv = KV_MAP[kv_name]
                arr_path = out / "workloads" / f"M{m_chunk}_B{b_dec}_{kv_name}.json"
                tasks.append((pol, bp, m_chunk, b_dec, kv_name, s_kv,
                              "cross", arr_path, b_dec + 1, b_dec,
                              dict(pim_detail=False, pim_quantum_divisor=2, pim_cacheable_io=False)))

    def worker(t):
        label, bdir, m_chunk, b_dec, kv_name, s_kv, mode, arr_path, slots, db, rkw = t
        dest = out / "runs" / label / f"M{m_chunk}_B{b_dec}_{kv_name}" / mode
        res_file = dest / "result.json"
        if res_file.exists():
            rep = read(res_file)
        else:
            if dest.exists():
                shutil.rmtree(dest)
            rep = replay(bdir, arr_path, dest, engine="gem5", slots=slots,
                         decode_batch=db, policy=mode, memory_gib=2,
                         stable_argv=True, max_ticks=TICKS, simulator=sim, **rkw)
        return extract_point(m_chunk, b_dec, kv_name, s_kv, mode, rep, dest, label=label)

    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"DONE [{row['label']:7s}] M={row['m']:2d} B={row['b']} KV={row['kv']:5s} {row['mode']:6s} "
                f"roi={row['roi_us']:9.1f}us steady={row['steady_us']:7.1f}us(n={row['steady_epochs']}) "
                f"act={row['active_us']:6.1f}us preOvlp={row['prefill_ovlp_us']:6.1f}us({row['prefill_ovlp_pct']:4.1f}%) "
                f"blk={row['host_blocked']:5d} rc={row['row_conflicts']:4d} "
                f"l2wb={row['l2_writebacks']:6d} rd={row['dram_rd_kb']:7.1f}KB",
                flush=True,
            )

    write(out / "p1_sweep_summary.json", rows)

    # Print paired Serial vs Cross breakeven table
    by_key = {(r["label"], r["m"], r["b"], r["kv"], r["mode"]): r for r in rows}
    print("\n=== P1 18-POINT SERIAL vs CROSS PHASE BOUNDARY (4-ch Single-Copy Shared) ===")
    print(f"{'Point':16s} {'SerROI':>9s} {'CrsROI':>9s} {'dROI%':>7s} | "
          f"{'SerEp':>8s} {'CrsEp':>8s} {'dEp%':>7s} | "
          f"{'PreOvlp%':>8s} {'Blk(C-S)':>9s} {'RC(C-S)':>8s} {'L2WB(C-S)':>10s}")
    for kv_name in ("short", "long"):
        for m_chunk in M_LIST:
            for b_dec in B_LIST:
                rs = by_key[("shared", m_chunk, b_dec, kv_name, "serial")]
                rc = by_key[("shared", m_chunk, b_dec, kv_name, "cross")]
                droi = 100.0 * (rs["roi_us"] - rc["roi_us"]) / rs["roi_us"]
                dep = 100.0 * (rs["steady_us"] - rc["steady_us"]) / rs["steady_us"] if rs["steady_us"] else 0.0
                print(
                    f"M{m_chunk:2d} B{b_dec} {kv_name:5s}   "
                    f"{rs['roi_us']:9.1f} {rc['roi_us']:9.1f} {droi:+6.2f}% | "
                    f"{rs['steady_us']:8.1f} {rc['steady_us']:8.1f} {dep:+6.2f}% | "
                    f"{rc['prefill_ovlp_pct']:7.1f}% "
                    f"{rc['host_blocked'] - rs['host_blocked']:+9d} "
                    f"{rc['row_conflicts'] - rs['row_conflicts']:+8d} "
                    f"{rc['l2_writebacks'] - rs['l2_writebacks']:+10d}"
                )

    if include_cpu:
        print("\n=== STRONG CPU BASELINE COMPARISON (AVX-512 Batched vs CPU-ACE M=16 vs 4-ch PIM) ===")
        print(f"{'Corner':16s} {'CPU-AVX512':>11s} {'CPU-ACE16':>11s} {'PIM-Best':>10s} {'vs AVX512':>10s} {'vs ACE16':>10s}")
        for m_chunk, b_dec, kv_name in [(16, 1, "short"), (16, 4, "short"), (64, 4, "short"), (16, 4, "long")]:
            c_avx = by_key[("cpu", m_chunk, b_dec, kv_name, "cross")]
            c_ace = by_key[("cpu_ace", m_chunk, b_dec, kv_name, "cross")]
            p_ser = by_key[("shared", m_chunk, b_dec, kv_name, "serial")]
            p_crs = by_key[("shared", m_chunk, b_dec, kv_name, "cross")]
            p_best = min(p_ser["roi_us"], p_crs["roi_us"])
            print(
                f"M{m_chunk:2d} B{b_dec} {kv_name:5s}   "
                f"{c_avx['roi_us']:11.1f} {c_ace['roi_us']:11.1f} {p_best:10.1f} "
                f"{c_avx['roi_us']/p_best:9.2f}x {c_ace['roi_us']/p_best:9.2f}x"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--simulator", type=Path, default=SIM)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--with-cpu", action="store_true",
                   help="also benchmark strong AVX-512 batched GEMV & CPU-ACE M=16 baselines at key corners")
    args = p.parse_args()
    run_sweep(args.out.resolve(), args.simulator.resolve(), args.jobs, args.with_cpu)
