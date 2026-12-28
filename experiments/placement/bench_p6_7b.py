import os
"""P6 Qwen2.5-7B 2-Layer Performance Optimization Benchmark Runner.

Measures zero-weight gem5 O3 fixtures at Qwen2.5-7B dimensions (889 MiB projections)
for P0 #1 (Decoupled 8P weight-reuse grid: Attn 2x4 + FFN 1x8 vs baseline 1x4 & 2x4)
and P0 #2 (Shared-DDR ACE vs PIM contention control: host-turn window + rank stagger).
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
    "model_name": "Qwen2.5-7B-2L-P6-Bench",
    "hidden_size": 3584,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 18944,
    "num_hidden_layers": 2,
    "vocab_size": 256,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}

BUNDLES = {
    "shared_t4":    dict(placement="shared", tensor_parallel=4, ffn_tensor_parallel=4),
    "shared_t4_f8": dict(placement="shared", tensor_parallel=4, ffn_tensor_parallel=8),
    "ghalf_t4_f8":  dict(placement="staggered", group_size="half", layer_skew=1,
                         tensor_parallel=4, ffn_tensor_parallel=8),
    "sel_l1_t4_f8": dict(placement="selective", group_size="half", layer_skew=1,
                         replica_budget_bytes=466_092_032,
                         benefits=[[0]*7, [100]*7],
                         tensor_parallel=4, ffn_tensor_parallel=8),
    "full_t4_f8":   dict(placement="full", tensor_parallel=4, ffn_tensor_parallel=8),
}

WIN_BYTES = 1280 * 1024 * 1024  # 1.25 GiB page-aligned window
MEM_GIB = 4
MEM_BYTES = MEM_GIB << 30


def build_drivers(root, cfg_path, names, *, tensor_n_block=None, tensor_group_panels=False,
                  tensor_prefer_single_k=False, tensor_auto_plan=False, tensor_align_apack=False,
                  tensor_kv_fusion=True, tensor_fuse_siblings=False, tensor_sw_pipeline=True,
                  tensor_l2_bytes=None):
    driver_src = Path(__file__).resolve().parent / "qwen7b_tp_driver.c"
    for name in sorted(names):
        kw = dict(BUNDLES[name])
        if tensor_prefer_single_k:
            kw["tensor_prefer_single_k"] = tensor_prefer_single_k
        if tensor_group_panels:
            kw["tensor_group_panels"] = tensor_group_panels
        if tensor_n_block is not None:
            kw["tensor_n_block"] = tensor_n_block
        if tensor_auto_plan:
            kw["tensor_auto_plan"] = tensor_auto_plan
        if tensor_align_apack:
            kw["tensor_align_apack"] = tensor_align_apack
        if not tensor_kv_fusion:
            kw["tensor_kv_fusion"] = False
        if tensor_fuse_siblings:
            kw["tensor_fuse_siblings"] = True
        if not tensor_sw_pipeline:
            kw["tensor_sw_pipeline"] = False
        if tensor_l2_bytes is not None:
            kw["tensor_l2_bytes"] = tensor_l2_bytes
        b = root / f"bundle_{name}"
        tp = kw["tensor_parallel"]
        ftp = kw["ffn_tensor_parallel"]
        elf = b / "qwen7b-tp-gem5"
        inputs = dict(provenance=digest(root / "provenance.json"), config=digest(cfg_path), build=kw)
        files = ["manifest.json", "config.json", "plan.json", elf.name]
        has_custom = (not tensor_kv_fusion or tensor_fuse_siblings or not tensor_sw_pipeline
                      or tensor_l2_bytes is not None)
        if tensor_align_apack or tensor_auto_plan or has_custom:
            files.append("tensor_kernels.h")
        if (tensor_n_block is not None or tensor_group_panels or tensor_prefer_single_k
                or tensor_auto_plan or tensor_align_apack or has_custom):
            files.extend(["stage_profile.h", *(f"tensor_m{m}{s}" for m in (16, 32, 64)
                                               for s in (".o", ".opt.mlir"))])
        if not cache.reuse(b, inputs, files):
            build_kw = dict(kw)
            if ftp == tp:
                build_kw.pop("ffn_tensor_parallel")
            build(cfg_path, None, b, fast_runtime=True, tail_tiles=True, skip_weights=True, **build_kw)
            avx_obj = b / "ace_nn_ops_avx10.o"
            modules = ["addressed_pim", "transformer_layer", "scheduler",
                       "decode_progress", "nn_ops", "kv_pool", "doorbell", "tensor"]
            objs = [b / "model.o", b / "tensor_m16.o", b / "tensor_m32.o",
                    b / "tensor_m64.o", avx_obj]
            tp_flags = [f"-DACE_TENSOR_PARALLEL={tp}", f"-DACE_FFN_TENSOR_PARALLEL={ftp}"]
            if (b / "stage_profile.h").exists():
                tp_flags.append("-DACE_HAS_STAGE_PROFILE=1")
            cmd = [
                os.environ.get("ACE_X86_CC", "gcc"), "-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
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


def run_case(args):
    (root, tag, bname, place, tp, ftp, elf, mode, m, b_dec, s_kv, pos_off,
     nc, pt, dt, dbat, sim_extra) = args
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    log = outdir / "run.log"
    guest_args = list(map(str, (mode, m, b_dec, s_kv, pos_off, pt, dt, "fused", dbat, WIN_BYTES)))
    inputs = dict(bundle=digest(elf.parent / "receipt.json"), elf=digest(elf),
                  guest_args=guest_args, placement=place, cores=nc, sim_extra=list(sim_extra))
    files = ["summary.json", "stats.txt", "guest.bin", "config.ini"]
    reused = cache.reuse(outdir, inputs, files)
    if not reused:
        outdir.mkdir(parents=True)
        mem_map = "shared_ddr" if place == "shared" else "isolated_ch"
        mapping = [
            "--addressed-pim", "--dram", "ddr5_4ch", "--placement", mem_map,
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(WIN_BYTES), "--mem-size", f"{MEM_GIB}GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--num-cores", str(nc), "--private-l2",
            "--max-ticks", "2000000000000",
            *sim_extra,
        ]
        if place == "shared":
            mapping.extend(["--pim-window-base", str(MEM_BYTES - WIN_BYTES)])
        elif place in ("staggered", "selective"):
            mapping.extend(["--pim-window-base", str((MEM_BYTES // 2) - (WIN_BYTES // 2))])
        with TemporaryDirectory(dir="/tmp", prefix="ace-p6-calibrated-") as stage:
            guest = Path(stage) / "qwen7b-tp-gem5"
            shutil.copy(elf, guest)
            cmd = [str(GEM5), "-d", str(outdir), str(SE), *mapping, str(guest), *guest_args]
            with log.open("x") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            context = log.read_text(errors="replace").partition("--- BEGIN LIBC BACKTRACE ---")[0]
            raise RuntimeError(f"P6 7B run {tag} failed: {context[-600:]}")
    raw = read(summary_p)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    dc = raw.get("detail_counters", {})
    extra = parse_extra_stats(outdir / "stats.txt")
    tp_j = parse_tp_json(outdir / "guest.bin")
    expected = dict(mode=mode, m=m, b=b_dec, s_kv=s_kv, pos_offset=pos_off,
                    p_threads=pt, d_thread=dt, dec_batches=dbat,
                    independent_decode_requests=0 if mode == "prefill" else b_dec * dbat)
    if any(tp_j.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"missing or inconsistent guest output for {tag}")
    if not reused:
        cache.finish(outdir, inputs, files)
    act = rc.get("pimActiveWindowTicks", 0) / 1e6
    pov = rc.get("pimPrefillOverlapTicks", 0) / 1e6
    pcyc = rm.get("per_core_cycles", [])[:pt]
    mx_mn = (max(pcyc) / min(pcyc)) if (pcyc and min(pcyc) > 0) else 1.0
    grid_lbl = f"{pt//tp}x{tp}+ffn{pt//ftp}x{ftp}" if ftp != tp else f"{pt//tp}x{tp}"
    return {
        "tag": tag,
        "bundle": bname,
        "placement": place,
        "grid": grid_lbl,
        "tp": tp,
        "ffn_tp": ftp,
        "mode": mode,
        "m": m,
        "b": b_dec,
        "s_kv": s_kv,
        "pos_offset": pos_off,
        "num_cores": nc,
        "prefill_threads": pt,
        "decode_thread": dt,
        "dec_batches": dbat,
        "independent_decode_requests": tp_j["independent_decode_requests"],
        "weights": "zero-timing",
        "elf_sha256": inputs["elf"],
        "provenance_sha256": digest(root / "provenance.json"),
        "sim_extra": list(sim_extra),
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
        "max_quantum_ns": extra["max_quantum_ns"],
        "refresh_deadline_misses": extra["refresh_deadline_misses"],
        "per_core_matrix_ops": extra["per_core_matrix_ops"],
        "p_cycles": pcyc,
        "p_max_min": mx_mn,
        "phase_prof": {k: tp_j.get(k, 0.0) for k in (
            "norm_us", "qkv_us", "attn_o_us", "reduce_o_us",
            "ffn_us", "reduce_down_us", "barrier_us", "prefill_us", "decode_us",
        )},
    }


def make_cases(root, suite):
    tasks = []

    def add(tag, bname, mode, m, b, s_kv, pos, nc, pt, dt, dbat=1, sim_extra=()):
        cfg = BUNDLES[bname]
        elf = root / f"bundle_{bname}" / "qwen7b-tp-gem5"
        tasks.append((root, tag, bname, cfg["placement"], cfg["tensor_parallel"],
                      cfg["ffn_tensor_parallel"], elf, mode, m, b, s_kv, pos,
                      nc, pt, dt, dbat, tuple(sim_extra)))

    if suite == "p61_small_batch":
        # Three probes at representative positions and rounded KV lengths. Use
        # identical 9-core topology, thread placement, ELF and controller
        # flags in the four arms. Only the execution mode changes.
        for b, pos, kv in ((1, 320, 1280), (2, 448, 1280), (1, 960, 4032)):
            for mode in ("prefill", "decode", "serial", "cross"):
                tag = f"p61_hyb8p_m64_pos{pos}_b{b}_s{kv}_{mode}"
                add(tag, "shared_t4_f8", mode, 64, b, kv, pos, 9, 8, 1)
    elif suite == "p0_8p_reuse":
        # Direct A/B of baseline 1x4 (4P), baseline 2x4 (8P), and Hybrid-8P (Attn 2x4 + FFN 1x8)
        for m in (64, 32, 16):
            add(f"pre_1x4_m{m}_pos0",     "shared_t4",    "prefill", m, 4, 128, 0,   4, 4, 0)
            add(f"pre_2x4_m{m}_pos0",     "shared_t4",    "prefill", m, 4, 128, 0,   8, 8, 0)
            add(f"pre_hyb8p_m{m}_pos0",   "shared_t4_f8", "prefill", m, 4, 128, 0,   8, 8, 0)
        add("pre_2x4_m64_pos512",         "shared_t4",    "prefill", 64, 4, 128, 512, 8, 8, 0)
        add("pre_hyb8p_m64_pos512",       "shared_t4_f8", "prefill", 64, 4, 128, 512, 8, 8, 0)
        # Paired 8P+1D baseline vs Hybrid-8P (db=1 and db=4, B=4, S=128)
        for dbat in (1, 4):
            for mode in ("serial", "cross"):
                add(f"pair_2x4_db{dbat}_{mode}",   "shared_t4",    mode, 64, 4, 128, 0, 9, 8, 1, dbat)
                add(f"pair_hyb8p_db{dbat}_{mode}", "shared_t4_f8", mode, 64, 4, 128, 0, 9, 8, 1, dbat)
    elif suite == "p0_contention":
        # Surgical P0 #2 Shared-DDR Contention Control Matrix (Patch 0018):
        # 1. Standalone Decode invariance proof (0.00% overhead when host queue empty)
        add("dec_b4_s128_legacy",     "shared_t4", "decode", 64, 4, 128,  0, 5, 4, 1, 1, ())
        add("dec_b4_s128_ht200_stg",  "shared_t4", "decode", 64, 4, 128,  0, 5, 4, 1, 1,
            ("--pim-host-turn-ns", "200", "--pim-rank-stagger"))
        add("dec_b4_s2048_legacy",    "shared_t4", "decode", 64, 4, 2048, 0, 5, 4, 1, 1, ())
        add("dec_b4_s2048_ht200_stg", "shared_t4", "decode", 64, 4, 2048, 0, 5, 4, 1, 1,
            ("--pim-host-turn-ns", "200", "--pim-rank-stagger"))
        # 2. Full mechanism ablation on worst-contention 1x4 db4 (host-turn vs rank-stagger vs combined)
        add("pair_1x4_b4_db4_serial", "shared_t4", "serial", 64, 4, 128, 0, 5, 4, 1, 4)
        for cname, flags in (
            ("legacy",    ()),
            ("ht200",     ("--pim-host-turn-ns", "200")),
            ("ht320",     ("--pim-host-turn-ns", "320")),
            ("stag",      ("--pim-rank-stagger",)),
            ("ht200_stg", ("--pim-host-turn-ns", "200", "--pim-rank-stagger")),
        ):
            add(f"pair_1x4_b4_db4_cross_{cname}", "shared_t4", "cross", 64, 4, 128, 0, 5, 4, 1, 4, flags)
        # 3. 1x4 db1 (B=4, S=128) & long-context S=2048
        add("pair_1x4_b4_db1_serial",          "shared_t4", "serial", 64, 4, 128,  0, 5, 4, 1, 1)
        add("pair_1x4_b4_db1_cross_legacy",    "shared_t4", "cross",  64, 4, 128,  0, 5, 4, 1, 1, ())
        add("pair_1x4_b4_db1_cross_ht200_stg", "shared_t4", "cross",  64, 4, 128,  0, 5, 4, 1, 1,
            ("--pim-host-turn-ns", "200", "--pim-rank-stagger"))
        # 4. Hybrid-8P (Attn 2x4 + FFN 1x8) across db1, db4, and S=2048 (serial/legacy vs Patch 0018)
        for dbat in (1, 4):
            add(f"pair_hyb8p_b4_db{dbat}_serial", "shared_t4_f8", "serial", 64, 4, 128, 0, 9, 8, 1, dbat)
            for cname, flags in (
                ("legacy",    ()),
                ("ht200",     ("--pim-host-turn-ns", "200")),
                ("ht200_stg", ("--pim-host-turn-ns", "200", "--pim-rank-stagger")),
            ):
                add(f"pair_hyb8p_b4_db{dbat}_cross_{cname}", "shared_t4_f8", "cross",
                    64, 4, 128, 0, 9, 8, 1, dbat, flags)
        add("pair_hyb8p_b4_s2048_serial",          "shared_t4_f8", "serial", 64, 4, 2048, 0, 9, 8, 1, 1)
        add("pair_hyb8p_b4_s2048_cross_legacy",    "shared_t4_f8", "cross",  64, 4, 2048, 0, 9, 8, 1, 1, ())
        add("pair_hyb8p_b4_s2048_cross_ht200_stg", "shared_t4_f8", "cross",  64, 4, 2048, 0, 9, 8, 1, 1,
            ("--pim-host-turn-ns", "200", "--pim-rank-stagger"))
    elif suite == "p0_contention_v2":
        # P0 #2 v2 + P1 #3 7B A/B: Demand-Read-Only Coarse Quantum + NeuPIMs Dual-Row-Buffer Ceiling
        # 1. Standalone Decode & Prefill A/B (captures P1 #3 streaming Decode + atomic barrier speedup + 0% v2 overhead!)
        add("dec_v2_b4_s128_legacy",    "shared_t4", "decode", 64, 4, 128,  0, 5, 4, 1, 1, ())
        add("dec_v2_b4_s128_ht1200_d2", "shared_t4", "decode", 64, 4, 128,  0, 5, 4, 1, 1,
            ("--pim-quantum-divisor", "2", "--pim-host-turn-ns", "1200"))
        add("dec_v2_b4_s128_drb",       "shared_t4", "decode", 64, 4, 128,  0, 5, 4, 1, 1,
            ("--pim-dual-row-buffer",))
        add("dec_v2_b4_s2048_legacy",   "shared_t4", "decode", 64, 4, 2048, 0, 5, 4, 1, 1, ())
        add("dec_v2_b4_s2048_drb",      "shared_t4", "decode", 64, 4, 2048, 0, 5, 4, 1, 1,
            ("--pim-dual-row-buffer",))
        add("pre_v2_hyb8p_m64_pos0",    "shared_t4_f8", "prefill", 64, 4, 128, 0, 8, 8, 0, 1, ())
        # 2. Single-RB Coarse Quantum + Row-Amortized Host-Burst Coalescing on heavy db4
        add("pair_1x4_b4_db4_cross_d2",          "shared_t4",    "cross", 64, 4, 128, 0, 5, 4, 1, 4,
            ("--pim-quantum-divisor", "2"))
        add("pair_1x4_b4_db4_cross_d2_ht1200",   "shared_t4",    "cross", 64, 4, 128, 0, 5, 4, 1, 4,
            ("--pim-quantum-divisor", "2", "--pim-host-turn-ns", "1200"))
        add("pair_hyb8p_b4_db4_serial_p1",       "shared_t4_f8", "serial", 64, 4, 128, 0, 9, 8, 1, 4, ())
        add("pair_hyb8p_b4_db4_cross_legacy_p1", "shared_t4_f8", "cross", 64, 4, 128, 0, 9, 8, 1, 4, ())
        add("pair_hyb8p_b4_db4_cross_d2",        "shared_t4_f8", "cross", 64, 4, 128, 0, 9, 8, 1, 4,
            ("--pim-quantum-divisor", "2"))
        add("pair_hyb8p_b4_db4_cross_d2_ht1200", "shared_t4_f8", "cross", 64, 4, 128, 0, 9, 8, 1, 4,
            ("--pim-quantum-divisor", "2", "--pim-host-turn-ns", "1200"))
        # 3. NeuPIMs-Style Dual-Row-Buffer Hardware Co-Design Ceiling (zero PREA, shared CA/DQ bus)
        add("pair_1x4_b4_db1_cross_drb",         "shared_t4",    "cross", 64, 4, 128,  0, 5, 4, 1, 1,
            ("--pim-dual-row-buffer",))
        add("pair_1x4_b4_db4_cross_drb",         "shared_t4",    "cross", 64, 4, 128,  0, 5, 4, 1, 4,
            ("--pim-dual-row-buffer",))
        add("pair_hyb8p_b4_db1_cross_drb",       "shared_t4_f8", "cross", 64, 4, 128,  0, 9, 8, 1, 1,
            ("--pim-dual-row-buffer",))
        add("pair_hyb8p_b4_db4_cross_drb",       "shared_t4_f8", "cross", 64, 4, 128,  0, 9, 8, 1, 4,
            ("--pim-dual-row-buffer",))
        add("pair_hyb8p_b4_s2048_cross_drb",     "shared_t4_f8", "cross", 64, 4, 2048, 0, 9, 8, 1, 1,
            ("--pim-dual-row-buffer",))
    elif suite == "p2_7b_anchors":
        # Exact missing Hybrid-8P calibration anchors (B=1,2,3 and M=16,32; B=4 S=128/2048 already measured in p0_contention!)
        for b in (1, 2, 3):
            add(f"anc_dec_shared_b{b}_s128", "shared_t4_f8", "decode", 64, b, 128, 0, 9, 8, 1, 1)
            for mode in ("serial", "cross"):
                add(f"anc_hyb8p_m64_b{b}_s128_{mode}", "shared_t4_f8", mode, 64, b, 128, 0, 9, 8, 1, 1)
        for m in (16, 32):
            for mode in ("serial", "cross"):
                add(f"anc_hyb8p_m{m}_b4_s128_{mode}", "shared_t4_f8", mode, m, 4, 128, 0, 9, 8, 1, 1)
    elif suite == "p1_7b_replica":
        # Out-of-L2 (889 MiB = 1,778x L2) 2L Qwen2.5-7B replication comparison on Hybrid-8P (db1 serial/cross + db4 cross)
        for bname in ("ghalf_t4_f8", "sel_l1_t4_f8", "full_t4_f8"):
            for mode in ("serial", "cross"):
                add(f"rep7b_{bname}_db1_{mode}", bname, mode, 64, 4, 128, 0, 9, 8, 1, 1)
            add(f"rep7b_{bname}_db4_cross", bname, "cross", 64, 4, 128, 0, 9, 8, 1, 4)
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=("p61_small_batch", "p0_8p_reuse", "p0_contention", "p0_contention_v2", "p1_7b_replica", "p2_7b_anchors"), required=True)
    ap.add_argument("--only", help="regex matching full case tags")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    root = cache.experiment(args.out, "current", __file__,
                            [Path(__file__).resolve().with_name("qwen7b_tp_driver.c")],
                            fresh=args.fresh)
    cfg_path = root / f"qwen2.5_7b_2l_{args.suite}.json"
    write(cfg_path, QWEN7B_2L_CFG)
    tasks = cache.select(make_cases(root, args.suite), args.only)
    build_drivers(root, cfg_path, {t[2] for t in tasks})
    print(f"Launching {len(tasks)} P6 7B gem5 O3 runs ({args.suite}, --jobs {args.jobs})", flush=True)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_case, t): t[1] for t in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as exc:
                failures.append(futs[f])
                print(f"FAILED {futs[f]}: {exc}", file=sys.stderr, flush=True)
                continue
            results.append(r)
            pp = r["phase_prof"]
            print(
                f"[{len(results):2d}/{len(tasks)}] {r['tag']:34s} {r['grid']:11s} "
                f"roi={r['roi_2l_us']/1e3:6.2f}ms ffn={pp['ffn_us']/1e3:5.2f}ms "
                f"rd={r['dram_rd_mib']:6.0f}MiB bus={r['bus_util_pct']:4.1f}% "
                f"qlat={r['avg_q_lat_ns']:4.1f}ns blk={r['host_blk']:8d} "
                f"rconf={r['row_conf']:6d} ovlp={r['pre_ovlp_pct']:5.1f}%",
                flush=True,
            )
    results.sort(key=lambda x: x["tag"])
    stem = f"p6_7b_{args.suite}"
    out_json = cache.result_path(root, stem, tasks) if args.only else root / f"{stem}.json"
    if failures:
        write(out_json.with_suffix(".incomplete.json"), dict(failed=sorted(failures), completed=results))
        raise SystemExit(f"Missing {len(failures)} cases")
    write(out_json, results)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
