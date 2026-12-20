"""P3 Real Qwen2.5-7B 2-Layer Closed-Loop Evaluation on gem5.fast O3.

Compiles 100% authentic Qwen2.5-7B MLIR ACE kernels (H=3584, D_ff=18944, Q=28,
KV=4 GQA-7x, d_h=128, 2 layers = 932.18 MiB BF16 weights = 1,820x 512 KiB L2)
and executes single steady-state epochs directly via qwen7b_epoch_driver.c on
gem5.fast O3 + DDR5-4ch Patch 0016 (--pim-detail, qdiv=8, cacheable-io).

Zero warmup Prefill waste -> completes all real 7B baselines & multi-core scaling
points in ~5-8 minutes on 13950hx E-cores!
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, build, read, write

QWEN7B_2L_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-7B-2L-RealShape",
    "hidden_size": 3584,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 18944,
    "num_hidden_layers": 2,
    "vocab_size": 256,
    "max_position_embeddings": 1024,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}

BUNDLES = [
    ("shared_4ch",  dict(placement="shared")),
    ("g_half_sk1",  dict(placement="staggered", group_size="half", layer_skew=1)),
    ("full_2x2",    dict(placement="full")),
    ("cpu_avx512",  dict(placement="cpu")),
    ("cpu_ace16",   dict(placement="cpu_ace")),
]

# 2 layers = 932.18 MiB weights + KV (B=4, stride=576 -> 9.4 MiB) + ring bufs (~12 MiB) < 1.25 GiB.
# Use 1.25 GiB window inside 4 GiB DRAM (shared_ddr base = 4GiB - 1.25GiB; isolated_ch split = 640MiB).
WIN_BYTES = 1280 * 1024 * 1024  # 1,342,177,280 B (page-aligned)
MEM_GIB = 4
MEM_BYTES = MEM_GIB << 30


def build_drivers(root: Path, cfg_path: Path):
    driver_src = Path(__file__).resolve().parent / "qwen7b_epoch_driver.c"
    bins = {}
    for name, kw in BUNDLES:
        b = root / f"bundle_{name}"
        if not (b / "manifest.json").is_file():
            build(cfg_path, None, b, fast_runtime=True, tail_tiles=True,
                  skip_weights=True, **kw)
        elf = b / "qwen7b-driver-gem5"
        if not elf.is_file() or elf.stat().st_mtime < driver_src.stat().st_mtime:
            modules = ("addressed_pim", "transformer_layer", "scheduler",
                       "decode_progress", "nn_ops", "kv_pool", "doorbell")
            objs = [b / "model.o", b / "tail_m16.o", b / "tail_m32.o", b / "ace_nn_ops_avx10.o"]
            if kw["placement"] == "cpu_ace":
                objs.append(b / "decode_ace_m16.o")
            cmd = [
                "gcc", "-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
                "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
                "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1", "-DACE_TAIL_KERNELS=1",
                "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
                "-include", b / "placement.h",
                "-I", ROOT / "include", "-I", b,
                driver_src,
                *(ROOT / f"runtime/ace_{m}.c" for m in modules),
                *objs, "-lm", "-o", elf,
            ]
            subprocess.run(cmd, check=True)
        bins[name] = (b, elf, kw["placement"])
    return bins


def run_case(args):
    root, tag, name, place, elf, mode, m_chunk, b_dec, s_kv, nc, pl2, pt, dt = args
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    if not summary_p.is_file():
        if outdir.exists():
            shutil.rmtree(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        is_cpu = place in ("cpu", "cpu_ace")
        is_shared = place in ("shared", "cpu", "cpu_ace")
        mem_map = "shared_ddr" if is_shared else "isolated_ch"
        mapping = [
            "--addressed-pim", "--dram", "ddr5_4ch", "--placement", mem_map,
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(WIN_BYTES), "--mem-size", f"{MEM_GIB}GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--max-ticks", "2000000000000",
        ]
        if nc > 1:
            mapping.extend(["--num-cores", str(nc)])
        if pl2:
            mapping.append("--private-l2")
        if is_cpu:
            mapping.append("--cpu-only")
        elif place == "shared":
            mapping.extend(["--pim-window-base", str(MEM_BYTES - WIN_BYTES)])
        elif place == "staggered":
            # Pool 0 [0, 2GiB) holds Layer 0 (~640 MiB at top of Pool 0), Pool 1 [2GiB, 4GiB) holds Layer 1
            # Match framework.py split_bytes: half of window at top of Pool 0, half at bottom of Pool 1.
            mapping.extend(["--pim-window-base", str((MEM_BYTES // 2) - (WIN_BYTES // 2))])
        # Note: place == "full" uses default isolated_ch base = MEM_BYTES // 2 (Pool 1 = [2GiB, 4GiB))
        cmd = [
            str(GEM5), "-d", str(outdir), str(SE), *mapping,
            str(elf), mode, str(m_chunk), str(b_dec), str(s_kv),
            str(pt), str(dt), str(WIN_BYTES),
        ]
        log = outdir / "run.log"
        with log.open("w") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"7B run {tag} failed: {log.read_text(errors='replace')[-600:]}")
    raw = read(summary_p)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    dc = raw.get("detail_counters", {})
    act = rc.get("pimActiveWindowTicks", 0) / 1e6
    pov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    return {
        "tag": tag,
        "name": name,
        "placement": place,
        "mode": mode,
        "m": m_chunk,
        "b": b_dec,
        "s_kv": s_kv,
        "num_cores": nc,
        "prefill_threads": pt,
        "decode_thread": dt,
        "roi_2l_us": raw["roi_us"],
        "proj_28l_ms": raw["roi_us"] * 14.0 / 1e3,
        "active_2l_us": act,
        "pre_ovlp_2l_us": pov,
        "pre_ovlp_pct": (100.0 * pov / act) if act > 0 else 0.0,
        "host_blk": int(rm.get("host_pkts_blocked_by_pim", 0)),
        "row_conf": int(rm.get("pim_row_conflicts_caused", 0)),
        "l2_wb": int(rm.get("l2_writebacks", 0)),
        "dram_rd_mb": rm.get("dram_read_bytes_total", 0.0) / (1024.0 * 1024.0),
        "dram_wr_mb": rm.get("dram_write_bytes_total", 0.0) / (1024.0 * 1024.0),
        "pim_burst_mb": dc.get("pimBurstBytes", 0) / (1024.0 * 1024.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "qwen2.5_7b_2l.json"
    write(cfg_path, QWEN7B_2L_CFG)
    bins = build_drivers(root, cfg_path)

    tasks = []

    def add(tag, name, mode, m, b, s_kv, nc, pl2, pt, dt):
        _, elf, place = bins[name]
        tasks.append((root, tag, name, place, elf, mode, m, b, s_kv, nc, pl2, pt, dt))

    # 1. Pure B=4 Decode (2 Real Qwen2.5-7B Layers = 932 MiB BF16 weights!) at S_kv=128 & S_kv=512:
    #    Strong CPU-AVX512 vs Strong CPU-ACE16 vs PIM Shared-4ch (1.0x) vs PIM 2ch (g_half / full)
    for s_kv in (128, 512):
        add(f"dec_b4_s{s_kv}_cpu_avx512", "cpu_avx512", "decode", 16, 4, s_kv, 1, False, 1, 0)
        add(f"dec_b4_s{s_kv}_cpu_ace16",  "cpu_ace16",  "decode", 16, 4, s_kv, 1, False, 1, 0)
        add(f"dec_b4_s{s_kv}_pim_4ch",    "shared_4ch", "decode", 16, 4, s_kv, 1, False, 1, 0)
        add(f"dec_b4_s{s_kv}_pim_2ch",    "g_half_sk1", "decode", 16, 4, s_kv, 1, False, 1, 0)

    # 2. Pure Prefill Scaling (2 Real Qwen2.5-7B Layers): M=16 (1P) and M=64 (1P, 2P, 4P)
    add("pre_m16_1p_shared", "shared_4ch", "prefill", 16, 4, 128, 1, False, 1, 0)
    add("pre_m64_1p_shared", "shared_4ch", "prefill", 64, 4, 128, 1, False, 1, 0)
    add("pre_m64_2p_shared", "shared_4ch", "prefill", 64, 4, 128, 2, True,  2, 0)
    add("pre_m64_4p_shared", "shared_4ch", "prefill", 64, 4, 128, 4, True,  4, 0)

    # 3. Real Qwen2.5-7B Paired Steady-State Epoch (M=16 + B=4, S=128) on 2C (1P+1D):
    #    Serial vs Cross across shared_4ch (1.0x), g_half_sk1 (1.0x), full_2x2 (2.0x)
    for name in ("shared_4ch", "g_half_sk1", "full_2x2"):
        for mode in ("serial", "cross"):
            add(f"pair_m16_2c_{name}_{mode}", name, mode, 16, 4, 128, 2, True, 1, 1)

    # 4. Real Qwen2.5-7B Multi-Core Paired Steady-State Epoch (M=64 + B=4, S=128) on 5C (4P+1D):
    #    Serial vs Cross across shared_4ch (1.0x), g_half_sk1 (1.0x), full_2x2 (2.0x)
    for name in ("shared_4ch", "g_half_sk1", "full_2x2"):
        for mode in ("serial", "cross"):
            add(f"pair_m64_5c_{name}_{mode}", name, mode, 64, 4, 128, 5, True, 4, 1)

    print(f"Launching {len(tasks)} Real Qwen2.5-7B 2L gem5 O3 runs with --jobs {args.jobs}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[{len(results):2d}/{len(tasks)}] {r['tag']:26s} roi2L={r['roi_2l_us']:9.1f}us "
                  f"(28L={r['proj_28l_ms']:6.1f}ms) ovlp={r['pre_ovlp_pct']:5.1f}% "
                  f"blk={r['host_blk']:6d} rc={r['row_conf']:4d} rd={r['dram_rd_mb']:6.0f}MB "
                  f"pimB={r['pim_burst_mb']:5.0f}MB", flush=True)

    summary_path = root / "p3_qwen7b_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
