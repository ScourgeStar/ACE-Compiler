#!/usr/bin/env python3
"""End-to-end Phase 1+2 LSCD-ACE verification and CCF-A ablation benchmark on gem5 O3.

Evaluates three complementary workloads with strict NumPy/SDE/gem5 bit-exact gates:
  1. tiny (L=2, D=64, F=128, batch.json): apples-to-apples vs research/ace-placement RESULTS.md
  2. real_8l (L=8, D=128, Hq=8, Hkv=2 GQA-4, F=384, 3.0 MiB = 6x L2, mixed tails [64,80,32,96,16,64]):
     full 9-point ablation (CPU scalar, CPU AVX10+Tail, Legacy Full/Shared/LSCD, V2 Full/Shared/LSCD/Selective-L0)
  3. balanced (L=8 GQA-4, 4 long-context Decoders S=128+ overlapped with tail Prefill M=16):
     balanced Prefill ~= PIM Decode heterogeneous concurrency stress test
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "python")]

from ace_compiler.framework import build, read, require, run, write
from ace_compiler.replay import replay

SIM = ROOT.parent / "gem5/build/X86/gem5.fast"
TICKS = 1_000_000_000_000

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


def make_mixed_tail_requests():
    """6 requests exercising M=64, M=32, and M=16 dynamic tiles with B_dec up to 4."""
    specs = [(64, 6), (80, 6), (32, 6), (96, 6), (16, 6), (64, 6)]
    reqs = []
    for i, (plen, gen) in enumerate(specs):
        prompt = [((i * 37 + j * 13 + 5) % 240) + 1 for j in range(plen)]
        reqs.append(dict(id=100 + i, prompt=prompt, max_new_tokens=gen, arrival_ns=0))
    return reqs


def make_bal16_requests():
    """6 Decode-balanced requests (prompt=16, gen=14) pairing M=16 tail Prefill with B_dec=4."""
    reqs = []
    for i in range(6):
        prompt = [((i * 41 + j * 17 + 3) % 240) + 1 for j in range(16)]
        reqs.append(dict(id=200 + i, prompt=prompt, max_new_tokens=14, arrival_ns=0))
    return reqs


def extract_row(name, rep, mode):
    dev = rep["device"]
    roi_us = (dev["roi_end_tick"] - dev["roi_begin_tick"]) / 1e6
    rc = dev.get("ring_counters", {})
    sim_dir = Path(rep["_dir"]) / f"gem5-{mode}" / "gem5"
    summary = read(sim_dir / "summary.json")
    host_blk = int(summary["roi_metrics"].get("host_pkts_blocked_by_pim", 0))
    row_conf = int(summary["roi_metrics"].get("pim_row_conflicts_caused", 0))
    m_bytes = sum(c["MatrixBytes"] for c in dev["channels"])
    ref_wait = sum(c["WaitRefreshTicks"] for c in dev["channels"]) / 1e6
    act_us = rc.get("pimActiveWindowTicks", 0) / 1e6
    ovlp_us = rc.get("pimTrueOverlapTicks", 0) / 1e6
    pre_ovlp_us = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    return dict(
        case=name, mode=mode, roi_us=roi_us,
        ttft_us=rep["metrics"]["ttft_ns"]["mean"] / 1000.0,
        tpot_us=rep["metrics"]["tpot_ns"]["mean"] / 1000.0,
        tps=rep["metrics"]["output_tokens_per_s"],
        host_blocked=host_blk,
        row_conflicts=row_conf,
        l2_writebacks=int(summary["roi_metrics"].get("l2_writebacks", 0)),
        pim_matrix_kb=m_bytes / 1024.0,
        pim_ref_wait_us=ref_wait,
        active_us=act_us,
        overlap_us=ovlp_us,
        overlap_pct=(100.0 * ovlp_us / act_us) if act_us > 0 else 0.0,
        prefill_overlap_us=pre_ovlp_us,
        prefill_overlap_pct=(100.0 * pre_ovlp_us / act_us) if act_us > 0 else 0.0,
        wait_us=rc.get("pimHostWaitTicks", 0) / 1e6,
        matrix_ops=dev["matrix_ops"],
        commands=rep["execution"]["commands"],
        replica_bytes=rep["memory"].get("replica_bytes", 0),
        proj_bytes=rep["memory"]["projection_bytes"],
    )


def run_suite(out: Path, sim: Path, jobs: int):
    out.mkdir(parents=True, exist_ok=True)

    # Layer-0 boundary selective replication benefits (7 projections/layer x 8 layers)
    # Prioritize L0 (breaks layer-0 serial skew bottleneck) at 1/8 = 12.5% capacity overhead!
    l0_benefits = [[100] * 7] + [[1] * 7 for _ in range(7)]
    l0_budget = 2 * 128 * (2 * 128 + 2 * 32 + 3 * 384)  # exact 1-layer BF16 bytes (376,832 B)

    # --- Part 1: Tiny 2-layer apples-to-apples ---
    tiny_cfg = ROOT / "models/qwen-tiny-cross.json"
    tiny_batch = ROOT / "examples/framework/batch.json"
    tiny_arr = [dict(r, arrival_ns=0) for r in read(tiny_batch)]
    write(out / "tiny_arr.json", tiny_arr)

    tiny_cases = [
        ("tiny_cpu_avx512",        dict(placement="cpu",       fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("tiny_cpu_ace_m16",       dict(placement="cpu_ace",   fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("tiny_legacy_shared",     dict(placement="shared",    fast_runtime=False, tail_tiles=False), dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("tiny_legacy_staggered",  dict(placement="staggered", fast_runtime=False, tail_tiles=False), dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("tiny_v2_shared",         dict(placement="shared",    fast_runtime=True,  tail_tiles=False), dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("tiny_v2_staggered",      dict(placement="staggered", fast_runtime=True,  tail_tiles=False), dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("tiny_v2_tail_shared",    dict(placement="shared",    fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("tiny_v2_tail_lscd",      dict(placement="staggered", fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
    ]

    # --- Part 2 & 3: Realistic 8-layer GQA-4 (3.0 MiB = 6x L2) ---
    real_cfg = out / "qwen_8l_gqa4_3mib.json"
    write(real_cfg, REAL_8L_CFG)
    real_arr = make_mixed_tail_requests()
    write(out / "real_arr.json", real_arr)
    real_batch = [dict(id=r["id"], prompt=r["prompt"], max_new_tokens=r["max_new_tokens"]) for r in real_arr]
    write(out / "real_batch.json", real_batch)

    bal16_arr = make_bal16_requests()
    write(out / "bal16_arr.json", bal16_arr)

    real_cases = [
        ("real_cpu_avx512",        dict(placement="cpu",       fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("real_cpu_ace_m16",       dict(placement="cpu_ace",   fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("real_legacy_full_2x2",   dict(placement="full",      fast_runtime=False, tail_tiles=False), dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("real_legacy_shared",     dict(placement="shared",    fast_runtime=False, tail_tiles=False), dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("real_legacy_staggered",  dict(placement="staggered", fast_runtime=False, tail_tiles=False), dict(pim_quantum_divisor=2, pim_cacheable_io=False)),
        ("real_v2_full_2x2",       dict(placement="full",      fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("real_v2_shared",         dict(placement="shared",    fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("real_v2_staggered_lscd", dict(placement="staggered", fast_runtime=True,  tail_tiles=True),  dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
        ("real_v2_selective_l0",   dict(placement="selective", replica_budget_bytes=l0_budget, benefits=l0_benefits,
                                        fast_runtime=True, tail_tiles=True),                          dict(pim_quantum_divisor=8, pim_cacheable_io=True)),
    ]

    # Build all bundles (resume-safe)
    for name, bkw, _ in tiny_cases:
        if not (out / name / "model/manifest.json").exists():
            build(tiny_cfg, None, out / name / "model", **bkw)
    for name, bkw, _ in real_cases:
        if not (out / name / "model/manifest.json").exists():
            build(real_cfg, None, out / name / "model", **bkw)

    # Gate 1: Bit-exact NumPy + SDE-cross == SDE-serial == gem5-cross on tiny_v2_tail_lscd
    if (out / "tiny_v2_tail_lscd/gate/result.json").exists():
        gate_t = read(out / "tiny_v2_tail_lscd/gate/result.json")
    else:
        gate_t = run(out / "tiny_v2_tail_lscd/model", tiny_batch, out / "tiny_v2_tail_lscd/gate",
                     engine="gem5", slots=3, decode_batch=2, memory_gib=2, verify=True,
                     pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True, simulator=sim)
    require(gate_t["verified"] and gate_t["reference"]["greedy_match"], "tiny v2 tail gate failed")
    print(f"PASS GATE tiny_v2_tail_lscd: max_abs_logits={gate_t['reference']['max_abs_logits']:.2e} "
          f"max_abs_kv={gate_t['reference']['max_abs_kv']:.2e} greedy=100%", flush=True)

    # Gate 2: Bit-exact NumPy + SDE-cross == SDE-serial on real_8L mixed-tail (exercises M=64,32,16!)
    if (out / "real_v2_staggered_lscd/gate_sde/result.json").exists():
        gate_r = read(out / "real_v2_staggered_lscd/gate_sde/result.json")
    else:
        gate_r = run(out / "real_v2_staggered_lscd/model", out / "real_batch.json",
                     out / "real_v2_staggered_lscd/gate_sde",
                     engine="sde", slots=5, decode_batch=4, memory_gib=2, verify=True)
    require(gate_r["verified"] and gate_r["reference"]["greedy_match"], "real 8L v2 tail gate failed")
    print(f"PASS GATE real_8L_v2_tail_lscd: max_abs_logits={gate_r['reference']['max_abs_logits']:.2e} "
          f"max_abs_kv={gate_r['reference']['max_abs_kv']:.2e} greedy=100%", flush=True)

    # Schedule all timed gem5 O3 replays with stable_argv=True (fixed-path experimental hygiene)
    tasks = []
    for name, _, rkw in tiny_cases:
        for mode in ("serial", "cross"):
            tasks.append(("tiny", name, mode, out / name / "model", out / "tiny_arr.json", 3, 2, rkw))
    for name, _, rkw in real_cases:
        for mode in ("serial", "cross"):
            tasks.append(("real_8l", name, mode, out / name / "model", out / "real_arr.json", 5, 4, rkw))
    for name, _, rkw in real_cases:
        if name in ("real_cpu_avx512", "real_cpu_ace_m16", "real_v2_full_2x2",
                    "real_v2_shared", "real_v2_staggered_lscd", "real_v2_selective_l0"):
            for mode in ("serial", "cross"):
                tasks.append(("bal16", name.replace("real_", "bal16_"), mode,
                              out / name / "model", out / "bal16_arr.json", 5, 4, rkw))

    def worker(t):
        import shutil
        grp, name, mode, model_dir, arr, slots, db, rkw = t
        dest = out / f"{grp}_runs" / name / mode
        res_file = dest / "result.json"
        if res_file.exists():
            rep = read(res_file)
            rep["_dir"] = str(dest)
            return grp, extract_row(name, rep, mode)
        if dest.exists():
            shutil.rmtree(dest)
        rep = replay(model_dir, arr, dest, engine="gem5", slots=slots,
                     decode_batch=db, policy=mode, memory_gib=2, pim_detail=True,
                     stable_argv=True, max_ticks=TICKS, simulator=sim, **rkw)
        rep["_dir"] = str(dest)
        return grp, extract_row(name, rep, mode)

    rows = {"tiny": [], "real_8l": [], "bal16": []}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for grp, row in pool.map(worker, tasks):
            rows[grp].append(row)
            print(f"DONE [{grp:8s}] {row['case']:24s} {row['mode']:6s} roi={row['roi_us']:9.2f}us "
                  f"act={row['active_us']:7.2f}us pre_ovlp={row['prefill_overlap_us']:7.2f}us({row['prefill_overlap_pct']:4.1f}%) "
                  f"blk={row['host_blocked']:5d} mops={row['matrix_ops']:7d} ttft={row['ttft_us']:7.1f}us tpot={row['tpot_us']:6.1f}us",
                  flush=True)

    write(out / "summary_v2.json", rows)
    for grp in ("tiny", "real_8l", "bal16"):
        print(f"\n=== {grp.upper()} SUMMARY ===")
        print(f"{'Case':24s} {'Mode':6s} {'ROI(us)':>10s} {'TTFT(us)':>9s} {'TPOT(us)':>8s} "
              f"{'Act(us)':>8s} {'PreOvlp':>8s} {'Pre%':>6s} {'Blk':>6s} {'RowC':>6s} {'MatKB':>8s} {'WtRatio':>7s}")
        for r in rows[grp]:
            wt_ratio = 1.0 + (r["replica_bytes"] / r["proj_bytes"] if r["proj_bytes"] else 0.0)
            print(f"{r['case']:24s} {r['mode']:6s} {r['roi_us']:10.2f} {r['ttft_us']:9.1f} "
                  f"{r['tpot_us']:8.1f} {r['active_us']:8.2f} {r['prefill_overlap_us']:8.2f} {r['prefill_overlap_pct']:5.1f}% "
                  f"{r['host_blocked']:6d} {r['row_conflicts']:6d} {r['pim_matrix_kb']:8.1f} {wt_ratio:6.3f}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--simulator", type=Path, default=SIM)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    run_suite(args.out.resolve(), args.simulator.resolve(), args.jobs)
