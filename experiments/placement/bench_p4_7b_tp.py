"""Step 1 & 2 Zero-timing Qwen2.5-7B 2-Layer Tensor-Parallel Grid & Optimization Profiler.

Benchmarks synthetic timing inputs with 2-layer Qwen2.5-7B (H=3584, D_ff=18944, 28Q/4KV, d_h=128,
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
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/placement"))
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, build, digest, read, write
import p4_provenance as cache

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


def build_drivers(root, cfg_path, names):
    driver_src = Path(__file__).resolve().parent / "qwen7b_tp_driver.c"
    for name, kw in BUNDLES:
        if name not in names:
            continue
        b = root / f"bundle_{name}"
        tp = kw["tensor_parallel"]
        elf = b / "qwen7b-tp-gem5"
        inputs = dict(provenance=digest(root / "provenance.json"), config=digest(cfg_path), build=kw)
        files = ["manifest.json", "config.json", "plan.json", elf.name]
        if not cache.reuse(b, inputs, files):
            build(cfg_path, None, b, fast_runtime=True, tail_tiles=True, skip_weights=True, **kw)
            avx_obj = b / "ace_nn_ops_avx10.o"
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
            cache.finish(b, inputs, files)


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
        **cache.timing_counters(roi),
    }


def parse_tp_json(log_path: Path):
    for line in log_path.read_text(errors="replace").splitlines():
        if "ACE_TP_JSON " in line:
            return json.loads(line.split("ACE_TP_JSON ", 1)[1])
    return {}


def run_case(args, *, read_only=False):
    root, tag, bname, place, tp, elf, mode, m, b_dec, s_kv, pos_off, nc, pt, dt, aord, dbat = args
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    log = outdir / "run.log"
    guest_args = list(map(str, (mode, m, b_dec, s_kv, pos_off, pt, dt, aord, dbat, WIN_BYTES)))
    inputs = dict(bundle=digest(elf.parent / "receipt.json"), elf=digest(elf),
                  guest_args=guest_args, placement=place, cores=nc)
    files = ["summary.json", "stats.txt", "guest.bin", "config.ini"]
    reused = cache.reuse(outdir, inputs, files)
    if not reused:
        if read_only:
            raise ValueError(f"missing completed run {tag}")
        outdir.mkdir(parents=True)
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
        # Match the 46-byte absolute guest path of the retained shared P4
        # driver. Both argv[0] and readlink("/proc/self/exe") affect SE startup.
        # Symlinks resolve to the variable-length working tree path.
        with TemporaryDirectory(dir="/tmp", prefix="ace-tp-calibrated-") as stage:
            guest = Path(stage) / "qwen7b-tp-gem5"
            shutil.copy(elf, guest)
            if len(bytes(guest.resolve())) != 46 or digest(guest) != inputs["elf"]:
                raise ValueError("unexpected staged TP executable or path length")
            cmd = [str(GEM5), "-d", str(outdir), str(SE), *mapping, str(guest), *guest_args]
            with log.open("x") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            context = log.read_text(errors="replace").partition("--- BEGIN LIBC BACKTRACE ---")[0]
            raise RuntimeError(f"7B TP run {tag} failed: {context[-440:]}")
    raw = read(summary_p)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    dc = raw.get("detail_counters", {})
    extra = parse_extra_stats(outdir / "stats.txt")
    tp_j = parse_tp_json(outdir / "guest.bin")
    expected = dict(mode=mode, m=m, b=b_dec, s_kv=s_kv, pos_offset=pos_off, p_threads=pt,
                    d_thread=dt, attn_order=aord, dec_batches=dbat)
    if (any(tp_j.get(k) != v for k, v in expected.items()) or raw["guest_args"] != guest_args
            or raw["num_cores"] != nc or not raw["private_l2"] or raw["dram"] != "ddr5_4ch"
            or raw["roi_us"] <= 0 or raw["roi_us"] != (raw["roi_end_tick"] - raw["roi_begin_tick"]) / 1e6
            or not extra):
        raise ValueError(f"bad guest, ROI or simulator metadata for {tag}")
    if not reused:
        cache.finish(outdir, inputs, files)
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
        "active_grid": None if mode == "decode" else f"{min(pt // tp, m // 16)}x{tp}",
        "receipt_sha256": digest(outdir / "receipt.json"),
        "elf_sha256": inputs["elf"],
        "max_quantum_ns": extra["max_quantum_ns"],
        "refresh_deadline_misses": extra["refresh_deadline_misses"],
        "kv_visibility_ticks": dc["pimKvVisibilityTicks"],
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


def cases(root, matrix):
    tasks = []
    bundles = dict(BUNDLES)

    def add(tag, bname, mode, m, b, s_kv, pos, nc, pt, dt, aord="fused", dbat=1):
        cfg = bundles[bname]
        elf = root / f"bundle_{bname}" / "qwen7b-tp-gem5"
        tasks.append((root, tag, bname, cfg["placement"], cfg["tensor_parallel"], elf,
                      mode, m, b, s_kv, pos, nc, pt, dt, aord, dbat))

    if matrix != "standard":
        contexts = (128, 512, 1024, 2048, 4096) if matrix == "long" else (128, 512)
        for m in (16, 32, 64):
            add(f"cal_pre_1x1_m{m}_pos0", "shared_t1", "prefill", m, 4, 128, 0, 1, 1, 0)
            for pt in (4, 8):
                for pos in (0, *contexts[1:]):
                    add(f"cal_pre_{pt//4}x4_m{m}_pos{pos}", "shared_t4", "prefill",
                        m, 4, 128, pos, pt, pt, 0)
        for b in (1, 2, 3, 4):
            for kv in contexts:
                for bundle in ("shared_t4", "full_t4"):
                    add(f"cal_dec_{bundle}_b{b}_s{kv}", bundle, "decode", 64, b, kv, 0, 5, 4, 1)
                for mode in ("serial", "cross"):
                    for pt in (4, 8):
                        for m in (16, 32, 64):
                            # Preserve the original M64 tag for existing scripts.
                            suffix = "" if m == 64 else f"_m{m}"
                            add(f"cal_pair_{pt//4}x4{suffix}_b{b}_s{kv}_{mode}", "shared_t4",
                                mode, m, b, kv, 0, pt + 1, pt, 1)
        return tasks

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

    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=("baseline", "opt", "current"), default="current",
                    help="label the current build. Historical baseline requires pinned sources and ace-opt")
    ap.add_argument("--matrix", choices=("standard", "calibration", "long"), default="standard")
    ap.add_argument("--only", help="regular expression matching full case tags")
    ap.add_argument("--list", action="store_true", help="list selected tags without building or simulating")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--fresh", "--relink", action="store_true", help="rebuild and rerun in a new directory")
    args = ap.parse_args()
    selected = cache.select(cases(args.out, args.matrix), args.only)
    if args.list:
        print(*(task[1] for task in selected), sep="\n")
        return
    root = cache.experiment(args.out, args.suite, __file__, [Path(__file__).resolve().with_name("qwen7b_tp_driver.c")],
                            fresh=args.fresh)
    cfg_path = root / f"qwen2.5_7b_2l_{args.matrix}.json"
    cfg = dict(QWEN7B_2L_CFG)
    if args.matrix == "long":
        cfg["max_position_embeddings"] = 8192
    if args.matrix != "standard":
        root = root / args.matrix
        root.mkdir(exist_ok=True)
        write(root / "provenance.json", read(root.parent / "provenance.json"))
    write(cfg_path, cfg)
    tasks = cache.select(cases(root, args.matrix), args.only)
    build_drivers(root, cfg_path, {t[2] for t in tasks})

    print(f"Launching {len(tasks)} timing-only Qwen2.5-7B 2L TP gem5 O3 runs (--jobs {args.jobs})", flush=True)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_case, t): t[1] for t in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as exc:
                failures.append(futs[f])
                print(f"FAILED {futs[f]} {exc}", file=sys.stderr, flush=True)
                continue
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
    out_json = cache.result_path(root, f"p4_7b_tp_{args.suite}", tasks)
    if failures:
        partial = out_json.with_suffix(".incomplete.json")
        write(partial, dict(failed=sorted(failures), completed=results))
        raise SystemExit(f"Missing {len(failures)} cases, incomplete report at {partial}")
    write(out_json, results)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
