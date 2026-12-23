"""P7 Contention Control (AW-PIM), Joint 7B O3 Calibration & Independent-Request Replication Runner.

Enforces Gracemont E-core pinning (taskset -c 16-31) on 13950hx to prevent
Raptor Lake P-core (0-15) MCEs/instability under concurrent gem5 O3 loads.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/placement"))
import bench_p6_7b as p6
from ace_compiler.framework import GEM5, SE, digest, read, write
import p4_provenance as cache

ECORE_RANGE = os.environ.get("ACE_ECORE_CPUS", "16-31")


def _taskset_prefix():
    if shutil.which("taskset") and ECORE_RANGE:
        return ["taskset", "-c", ECORE_RANGE]
    return []


def run_case_p7(args):
    (root, tag, bname, place, tp, ftp, elf, mode, m, b_dec, s_kv, pos_off,
     nc, pt, dt, dbat, phase_mode, sim_extra) = args
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    log = outdir / "run.log"
    guest_args = list(map(str, (mode, m, b_dec, s_kv, pos_off, pt, dt, "fused",
                                dbat, p6.WIN_BYTES, phase_mode)))
    inputs = dict(bundle=digest(elf.parent / "receipt.json"), elf=digest(elf),
                  guest_args=guest_args, placement=place, cores=nc,
                  phase_mode=phase_mode, sim_extra=list(sim_extra))
    files = ["summary.json", "stats.txt", "guest.bin", "config.ini"]
    reused = cache.reuse(outdir, inputs, files)
    if not reused:
        outdir.mkdir(parents=True, exist_ok=True)
        mem_map = "shared_ddr" if place == "shared" else "isolated_ch"
        mapping = [
            "--addressed-pim", "--dram", "ddr5_4ch", "--placement", mem_map,
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(p6.WIN_BYTES), "--mem-size", f"{p6.MEM_GIB}GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--num-cores", str(nc), "--private-l2",
            "--max-ticks", "2000000000000",
            *sim_extra,
        ]
        if place == "shared":
            mapping.extend(["--pim-window-base", str(p6.MEM_BYTES - p6.WIN_BYTES)])
        elif place in ("staggered", "selective"):
            mapping.extend(["--pim-window-base", str((p6.MEM_BYTES // 2) - (p6.WIN_BYTES // 2))])
        with TemporaryDirectory(dir="/tmp", prefix="ace-p7-o3-") as stage:
            guest = Path(stage) / "qwen7b-tp-gem5"
            shutil.copy(elf, guest)
            cmd = [*_taskset_prefix(), str(GEM5), "-d", str(outdir), str(SE),
                   *mapping, str(guest), *guest_args]
            with log.open("w") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            context = log.read_text(errors="replace").partition("--- BEGIN LIBC BACKTRACE ---")[0]
            raise RuntimeError(f"P7 7B run {tag} failed: {context[-600:]}")
    raw = read(summary_p)
    rc = raw.get("ring_counters", {})
    rm = raw.get("roi_metrics", {})
    dc = raw.get("detail_counters", {})
    extra = p6.parse_extra_stats(outdir / "stats.txt")
    tp_j = p6.parse_tp_json(outdir / "guest.bin")
    expected = dict(mode=mode, m=m, b=b_dec, s_kv=s_kv, pos_offset=pos_off,
                    p_threads=pt, d_thread=dt, dec_batches=dbat, phase_mode=phase_mode,
                    independent_decode_requests=0 if mode == "prefill" else b_dec * dbat)
    if any(tp_j.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"missing or inconsistent guest output for {tag}: {tp_j}")
    if extra.get("refresh_deadline_misses", 0) != 0:
        raise RuntimeError(f"refresh deadline miss in {tag}")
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
        "phase_mode": phase_mode,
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
        "gate_wait_us": tp_j.get("gate_wait_us", 0.0),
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

    def add(tag, bname, mode, m, b, s_kv, pos, nc=9, pt=8, dt=1, dbat=1,
            phase_mode=0, sim_extra=()):
        cfg = p6.BUNDLES[bname]
        elf = root / f"bundle_{bname}" / "qwen7b-tp-gem5"
        tasks.append((root, tag, bname, cfg["placement"], cfg["tensor_parallel"],
                      cfg["ffn_tensor_parallel"], elf, mode, m, b, s_kv, pos,
                      nc, pt, dt, dbat, phase_mode, tuple(sim_extra)))

    if suite == "p7_aw_pim":
        # Direct 5-arm comparison across all 3 p61_pairs representative shapes:
        # serial, cross_legacy, cross_aw_pim (0 HW cost!), cross_aw_pim_d2, cross_drb
        for b, pos, kv in ((1, 320, 1280), (2, 448, 1280), (1, 960, 4032)):
            pfx = f"p7_pos{pos}_b{b}_s{kv}"
            add(f"{pfx}_prefill",      "shared_t4_f8", "prefill", 64, b, kv, pos, 9, 8, 1, 1, 0, ())
            add(f"{pfx}_decode",       "shared_t4_f8", "decode",  64, b, kv, pos, 9, 8, 1, 1, 0, ())
            add(f"{pfx}_serial",       "shared_t4_f8", "serial",  64, b, kv, pos, 9, 8, 1, 1, 0, ())
            add(f"{pfx}_cross_legacy", "shared_t4_f8", "cross",   64, b, kv, pos, 9, 8, 1, 1, 0, ())
            add(f"{pfx}_cross_awpim",  "shared_t4_f8", "cross",   64, b, kv, pos, 9, 8, 1, 1, 1, ())
            add(f"{pfx}_cross_aw_d2",  "shared_t4_f8", "cross",   64, b, kv, pos, 9, 8, 1, 1, 1,
                ("--pim-quantum-divisor", "2", "--pim-host-turn-ns", "1200"))
            add(f"{pfx}_cross_drb",    "shared_t4_f8", "cross",   64, b, kv, pos, 9, 8, 1, 1, 0,
                ("--pim-dual-row-buffer",))
    elif suite == "p7_joint_cal":
        # Joint (M, pos, B, S) calibration matrix covering B=1..4, M=16/32/64,
        # multi-batch independent db=4, and full Dual-RB coverage
        # 1. pos=448, B=4, S=1280 (heavy single batch at realistic prompt position)
        for arm, mode, pm, ex in (
            ("decode",       "decode", 0, ()),
            ("serial",       "serial", 0, ()),
            ("cross_legacy", "cross",  0, ()),
            ("cross_awpim",  "cross",  1, ()),
            ("cross_drb",    "cross",  0, ("--pim-dual-row-buffer",)),
        ):
            add(f"cal_pos448_b4_s1280_{arm}", "shared_t4_f8", mode, 64, 4, 1280, 448, 9, 8, 1, 1, pm, ex)
        # 2. pos=960, B=2, S=4032 (long prompt + long KV B2)
        for arm, mode, pm, ex in (
            ("decode",       "decode", 0, ()),
            ("serial",       "serial", 0, ()),
            ("cross_legacy", "cross",  0, ()),
            ("cross_awpim",  "cross",  1, ()),
            ("cross_drb",    "cross",  0, ("--pim-dual-row-buffer",)),
        ):
            add(f"cal_pos960_b2_s4032_{arm}", "shared_t4_f8", mode, 64, 2, 4032, 960, 9, 8, 1, 1, pm, ex)
        # 3. Tail M=32 & M=16 at realistic nonzero pos=448
        for m, b in ((32, 2), (16, 1)):
            for arm, mode, pm, ex in (
                ("prefill",      "prefill", 0, ()),
                ("serial",       "serial",  0, ()),
                ("cross_legacy", "cross",   0, ()),
                ("cross_awpim",  "cross",   1, ()),
                ("cross_drb",    "cross",   0, ("--pim-dual-row-buffer",)),
            ):
                add(f"cal_m{m}_pos448_b{b}_s1280_{arm}", "shared_t4_f8", mode, m, b, 1280, 448, 9, 8, 1, 1, pm, ex)
        # 4. Multi-batch independent requests (db=4) at pos=960, B=1, S=4032 (4 independent long-KV reqs!)
        for arm, mode, pm, ex in (
            ("serial",       "serial", 0, ()),
            ("cross_legacy", "cross",  0, ()),
            ("cross_awpim",  "cross",  1, ()),
            ("cross_drb",    "cross",  0, ("--pim-dual-row-buffer",)),
        ):
            add(f"cal_pos960_b1_s4032_db4_{arm}", "shared_t4_f8", mode, 64, 1, 4032, 960, 9, 8, 1, 4, pm, ex)
    elif suite == "p7_replica_disjoint":
        # Airtight independent-request multi-batch (db=4, 8 reqs at S=1280 / 4 reqs at S=4032)
        # out-of-L2 (889 MiB = 1,778x L2) replication verdict: Shared AW-PIM/DRB vs G-half vs Sel-L1 vs Full 2+2
        for arm, mode, pm, ex in (
            ("serial",       "serial", 0, ()),
            ("cross_legacy", "cross",  0, ()),
            ("cross_awpim",  "cross",  1, ()),
            ("cross_drb",    "cross",  0, ("--pim-dual-row-buffer",)),
        ):
            add(f"rep_shared_pos448_b2_s1280_db4_{arm}", "shared_t4_f8", mode, 64, 2, 1280, 448, 9, 8, 1, 4, pm, ex)
        for bname in ("ghalf_t4_f8", "sel_l1_t4_f8", "full_t4_f8"):
            add(f"rep_{bname}_pos448_b2_s1280_db4_cross", bname, "cross", 64, 2, 1280, 448, 9, 8, 1, 4, 0, ())
            add(f"rep_{bname}_pos960_b1_s4032_db4_cross", bname, "cross", 64, 1, 4032, 960, 9, 8, 1, 4, 0, ())
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=("p7_aw_pim", "p7_joint_cal", "p7_replica_disjoint"), required=True)
    ap.add_argument("--only", help="regex matching full case tags")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--json", type=Path, help="optional archive copy path")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if args.jobs > 6:
        print(f"[safety] Clamping --jobs {args.jobs} -> 6 for 13950hx E-core stability", file=sys.stderr)
        args.jobs = 6
    root = cache.experiment(args.out, "current", __file__,
                            [Path(__file__).resolve().with_name("qwen7b_tp_driver.c")],
                            fresh=args.fresh)
    cfg_path = root / f"qwen2.5_7b_2l_{args.suite}.json"
    write(cfg_path, p6.QWEN7B_2L_CFG)
    tasks = cache.select(make_cases(root, args.suite), args.only)
    p6.build_drivers(root, cfg_path, {t[2] for t in tasks})
    print(f"Launching {len(tasks)} P7 7B O3 runs ({args.suite}, --jobs {args.jobs}, E-cores={ECORE_RANGE})", flush=True)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_case_p7, t): t[1] for t in tasks}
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
                f"[{len(results):2d}/{len(tasks)}] {r['tag']:38s} roi={r['roi_2l_us']/1e3:6.2f}ms "
                f"qkv={pp['qkv_us']/1e3:4.2f} attnO={pp['attn_o_us']/1e3:5.2f} ffn={pp['ffn_us']/1e3:5.2f} "
                f"dec={pp['decode_us']/1e3:5.2f} gwait={r['gate_wait_us']/1e3:4.2f} "
                f"blk={r['host_blk']:8d} rconf={r['row_conf']:6d} ovlp={r['pre_ovlp_pct']:5.1f}%",
                flush=True,
            )
    results.sort(key=lambda x: x["tag"])
    out_json = root / f"{args.suite}.json"
    if failures:
        write(out_json.with_suffix(".incomplete.json"), dict(failed=sorted(failures), completed=results))
        raise SystemExit(f"Missing {len(failures)} cases: {failures}")
    write(out_json, results)
    if args.json:
        write(args.json, results)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
