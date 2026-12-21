"""Step 1 & 2 Real Qwen2.5-7B 2-Layer Tensor-Parallel Grid & Optimization Profiler.

Benchmarks authentic 2-layer Qwen2.5-7B (H=3584, D_ff=18944, 28Q/4KV, d_h=128,
889 MiB projection weights = 1,778x 512 KiB private L2) across:
  - 4x1 (fused, contiguous, zigzag)
  - 2x2 (TP=2, 2 row groups)
  - 1x4 (TP=4, GQA head-parallel, 1 row group)
  - 2x4 (TP=4, 8P+1D, 2 row groups of M=32)
  - Fresh prompt (pos=0) and long prefix (pos=512)
  - Paired steady-state (M=64 + B=4 Decode, 1-batch and multi-batch 2-batch / 4-batch!)
    across shared_4ch (1.0x), g_half_sk1 (1.0x), and full_2x2 (2.0x).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, build, read, write

QWEN7B_2L_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-7B-2L-TP-Bench",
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
    ("shared_t1", dict(placement="shared", tensor_parallel=1)),
    ("shared_t2", dict(placement="shared", tensor_parallel=2)),
    ("shared_t4", dict(placement="shared", tensor_parallel=4)),
    ("ghalf_t4",  dict(placement="staggered", group_size="half", layer_skew=1, tensor_parallel=4)),
    ("full_t4",   dict(placement="full", tensor_parallel=4)),
]

WIN_BYTES = 1280 * 1024 * 1024  # 1.25 GiB page-aligned window
MEM_GIB = 4
MEM_BYTES = MEM_GIB << 30


def build_drivers(root: Path, cfg_path: Path, force_relink: bool = False):
    driver_src = Path(__file__).resolve().parent / "qwen7b_tp_driver.c"
    rt_files = [
        ROOT / "runtime/ace_tensor.c",
        ROOT / "runtime/ace_transformer_layer.c",
        ROOT / "runtime/ace_nn_ops_avx10.c",
    ]
    newest_src = max([driver_src.stat().st_mtime, *(p.stat().st_mtime for p in rt_files)])
    bins = {}
    for name, kw in BUNDLES:
        b = root / f"bundle_{name}"
        tp = kw["tensor_parallel"]
        if not (b / "manifest.json").is_file():
            build(cfg_path, None, b, fast_runtime=True, tail_tiles=True,
                  skip_weights=True, **kw)
        # Recompile ace_nn_ops_avx10.o if runtime/ace_nn_ops_avx10.c changed!
        avx_obj = b / "ace_nn_ops_avx10.o"
        avx_src = ROOT / "runtime/ace_nn_ops_avx10.c"
        if force_relink or not avx_obj.is_file() or avx_obj.stat().st_mtime < avx_src.stat().st_mtime:
            subprocess.run([
                "gcc", "-O3", "-std=c11", "-ffp-contract=off",
                "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
                *(f"-ffixed-xmm{i}" for i in range(16, 32)),
                "-fno-tree-vectorize", "-I", ROOT / "include", "-c",
                avx_src, "-o", avx_obj,
            ], check=True)
        elf = b / "qwen7b-tp-gem5"
        if force_relink or not elf.is_file() or elf.stat().st_mtime < newest_src:
            modules = ["addressed_pim", "transformer_layer", "scheduler",
                       "decode_progress", "nn_ops", "kv_pool", "doorbell"]
            if tp > 1:
                modules.append("tensor")
                objs = [b / "model.o", b / "tensor_m16.o", b / "tensor_m32.o",
                        b / "tensor_m64.o", avx_obj]
                tp_flags = [f"-DACE_TENSOR_PARALLEL={tp}"]
            else:
                objs = [b / "model.o", b / "tail_m16.o", b / "tail_m32.o", avx_obj]
                tp_flags = ["-DACE_TAIL_KERNELS=1"]
            cmd = [
                "gcc", "-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
                "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
                "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
                "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
                *tp_flags,
                "-include", b / "placement.h",
                "-I", ROOT / "include", "-I", b,
                driver_src,
                *(ROOT / f"runtime/ace_{m}.c" for m in modules),
                *objs, "-lm", "-o", elf,
            ]
            subprocess.run(cmd, check=True)
        bins[name] = (b, elf, kw["placement"], tp)
    return bins


def parse_extra_stats(stats_path: Path):
    text = stats_path.read_text(errors="replace")
    parts = text.split("---------- Begin Simulation Statistics ----------")
    if len(parts) < 2:
        return {}
    roi = parts[1].split("---------- End Simulation Statistics", 1)[0]
    bus = [float(v) for v in re.findall(r"^board\.memory\.mem_ctrl\d+\.dram\.busUtil\s+(\S+)", roi, re.M)]
    qlat = [float(v) for v in re.findall(r"^board\.memory\.mem_ctrl\d+\.dram\.avgQLat\s+(\S+)", roi, re.M)]
    mops = [int(v) for v in re.findall(r"^board\.processor\.cores\d*\.core\.commitStats0\.committedInstType::MatrixOP\s+(\d+)", roi, re.M)]
    return {
        "bus_util_pct_mean": (sum(bus) / len(bus)) if bus else 0.0,
        "avg_q_lat_ns": (sum(qlat) / len(qlat) / 1000.0) if qlat else 0.0,
        "per_core_matrix_ops": mops,
    }


def parse_tp_json(log_path: Path):
    for line in log_path.read_text(errors="replace").splitlines():
        if "ACE_TP_JSON " in line:
            return json.loads(line.split("ACE_TP_JSON ", 1)[1])
    return {}


def run_case(args):
    root, tag, bname, place, tp, elf, mode, m, b_dec, s_kv, pos_off, nc, pt, dt, aord, dbat = args
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    log = outdir / "run.log"
    if not summary_p.is_file():
        if outdir.exists():
            shutil.rmtree(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        mem_map = "shared_ddr" if place == "shared" else "isolated_ch"
        mapping = [
            "--addressed-pim", "--dram", "ddr5_4ch", "--placement", mem_map,
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(WIN_BYTES), "--mem-size", f"{MEM_GIB}GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--num-cores", str(nc), "--private-l2",
            "--max-ticks", "2000000000000",
        ]
        if place == "shared":
            mapping.extend(["--pim-window-base", str(MEM_BYTES - WIN_BYTES)])
        elif place == "staggered":
            mapping.extend(["--pim-window-base", str((MEM_BYTES // 2) - (WIN_BYTES // 2))])
        cmd = [
            str(GEM5), "-d", str(outdir), str(SE), *mapping,
            str(elf), mode, str(m), str(b_dec), str(s_kv), str(pos_off),
            str(pt), str(dt), aord, str(dbat), str(WIN_BYTES),
        ]
        with log.open("w") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"7B TP run {tag} failed: {log.read_text(errors='replace')[-700:]}")
    raw = read(summary_p)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    dc = raw.get("detail_counters", {})
    extra = parse_extra_stats(outdir / "stats.txt")
    tp_j = parse_tp_json(outdir / "guest.bin") if (outdir / "guest.bin").is_file() else parse_tp_json(log)
    act = rc.get("pimActiveWindowTicks", 0) / 1e6
    pov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    pcyc = rm.get("per_core_cycles", [])[:pt]
    mx_mn = (max(pcyc) / min(pcyc)) if (pcyc and min(pcyc) > 0) else 1.0
    mx_avg = (max(pcyc) / (sum(pcyc) / len(pcyc))) if (pcyc and sum(pcyc) > 0) else 1.0
    return {
        "tag": tag,
        "bundle": bname,
        "placement": place,
        "grid": f"{pt // tp}x{tp}",
        "tp": tp,
        "mode": mode,
        "m": m,
        "b": b_dec,
        "s_kv": s_kv,
        "pos_offset": pos_off,
        "num_cores": nc,
        "prefill_threads": pt,
        "decode_thread": dt,
        "attn_order": aord,
        "dec_batches": dbat,
        "roi_2l_us": raw["roi_us"],
        "proj_28l_ms": raw["roi_us"] * 14.0 / 1e3,
        "active_2l_us": act,
        "pre_ovlp_2l_us": pov,
        "pre_ovlp_pct": (100.0 * pov / act) if act > 0 else 0.0,
        "host_blk": int(rm.get("host_pkts_blocked_by_pim", 0)),
        "row_conf": int(rm.get("pim_row_conflicts_caused", 0)),
        "l2_wb": int(rm.get("l2_writebacks", 0)),
        "l2_misses": int(rm.get("l2_misses", 0)),
        "dram_rd_mib": rm.get("dram_read_bytes_total", 0.0) / (1024.0 * 1024.0),
        "dram_wr_mib": rm.get("dram_write_bytes_total", 0.0) / (1024.0 * 1024.0),
        "pim_burst_mib": dc.get("pimBurstBytes", 0) / (1024.0 * 1024.0),
        "bus_util_pct": extra["bus_util_pct_mean"],
        "avg_q_lat_ns": extra["avg_q_lat_ns"],
        "p_cycles": pcyc,
        "p_max_min": mx_mn,
        "p_max_mean": mx_avg,
        "phase_prof": {k: tp_j.get(k, 0.0) for k in (
            "norm_us", "qkv_us", "attn_o_us", "reduce_o_us",
            "ffn_us", "reduce_down_us", "barrier_us", "prefill_us", "decode_us",
        )},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=("baseline", "opt", "all"), default="baseline")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--relink", action="store_true")
    args = ap.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "qwen2.5_7b_2l.json"
    write(cfg_path, QWEN7B_2L_CFG)
    bins = build_drivers(root, cfg_path, force_relink=args.relink)

    tasks = []

    def add(tag, bname, mode, m, b, s_kv, pos, nc, pt, dt, aord="fused", dbat=1):
        _, elf, place, tp = bins[bname]
        tasks.append((root, tag, bname, place, tp, elf, mode, m, b, s_kv, pos, nc, pt, dt, aord, dbat))

    # 1. Pure Prefill Grid & Zig-Zag Comparison (M=64, shared_4ch)
    add("pre_4x1_fused",   "shared_t1", "prefill", 64, 4, 128,   0, 4, 4, 0, "fused",      1)
    add("pre_4x1_contig",  "shared_t1", "prefill", 64, 4, 128,   0, 4, 4, 0, "contiguous", 1)
    add("pre_4x1_zigzag",  "shared_t1", "prefill", 64, 4, 128,   0, 4, 4, 0, "zigzag",     1)
    add("pre_2x2",         "shared_t2", "prefill", 64, 4, 128,   0, 4, 4, 0, "fused",      1)
    add("pre_1x4",         "shared_t4", "prefill", 64, 4, 128,   0, 4, 4, 0, "fused",      1)
    add("pre_2x4_8p",      "shared_t4", "prefill", 64, 4, 128,   0, 8, 8, 0, "fused",      1)
    add("pre_1x4_pos512",  "shared_t4", "prefill", 64, 4, 128, 512, 4, 4, 0, "fused",      1)

    # 2. Paired Steady-State (5C 4P+1D, 1x4 TP=4, M=64 + B=4, S=128) across shared / g_half / full
    for bname in ("shared_t4", "ghalf_t4", "full_t4"):
        for mode in ("serial", "cross"):
            add(f"pair_1x4_{bname}_{mode}", bname, mode, 64, 4, 128, 0, 5, 4, 1, "fused", 1)

    # 3. Multi-batch Decode (2 batches and 4 batches of B=4 Decode inside 1 2L Prefill epoch!)
    for dbat in (2, 4):
        for mode in ("serial", "cross"):
            add(f"pair_1x4_shared_db{dbat}_{mode}", "shared_t4", mode, 64, 4, 128, 0, 5, 4, 1, "fused", dbat)

    print(f"Launching {len(tasks)} Real Qwen2.5-7B 2L TP gem5 O3 runs (--jobs {args.jobs})", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_case, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            pp = r["phase_prof"]
            print(
                f"[{len(results):2d}/{len(tasks)}] {r['tag']:28s} {r['grid']:3s} "
                f"roi={r['roi_2l_us']/1e3:6.2f}ms (28L={r['proj_28l_ms']:6.1f}ms) "
                f"rd={r['dram_rd_mib']:6.0f}MiB wr={r['dram_wr_mib']:5.0f}MiB "
                f"bus={r['bus_util_pct']:4.1f}% qlat={r['avg_q_lat_ns']:4.1f}ns "
                f"blk={r['host_blk']:7d} max/min={r['p_max_min']:.3f} "
                f"bar={pp['barrier_us']/1e3:5.2f}ms red={((pp['reduce_o_us']+pp['reduce_down_us'])/1e3):5.2f}ms",
                flush=True,
            )

    results.sort(key=lambda x: x["tag"])
    out_json = root / f"p4_7b_tp_{args.suite}.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
