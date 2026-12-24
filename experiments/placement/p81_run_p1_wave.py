"""P8.1-P1 controlled O3 attribution and isolated ablation campaign.

Runs on pinned physical cores with staggered launches and full raw receipt
preservation (stats.txt, summary.json, config.ini, guest.bin, run.log):
  1. Codex's 9 core attribution runs (fixed optimized C3A+C3B ELF):
     {moderate (4P28D), long (4P28D), moderate_2p14d (2P14D)} x
     {basic (phase=0), legacy_static (phase=2), new_dynamic (phase=1)}
     with full per-layer Prefill/Decode timestamps, budgets, release reasons, C2 counts.
  2. C2 positive-trigger ablation on KV=1024 (can_stream_pv=1):
     moderate_kv1024_2p14d x {basic (0), dynamic_c2_on (1), dynamic_c2_off (3)}.
  3. spin_yield_limit ablation (4096 vs 65536):
     {moderate_2p14d, long} x {dynamic_spin4096 (4)}.
  4. 7B isolated C3A-only and C3B-only kernel/compiler ablations (from base 7dfbd64):
     {moderate_2p2d, long_2p2d, moderate, long} prefill on C3A-only and C3B-only ELFs.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))

import bench_p8
import p8_capture as cap
import p8_fixture as fx
from p8_fixture import b, require

BASE_REV = "7dfbd645ed0edc1891e781445607af4e27b4e58e"


def build_isolated_7b_fixture(work_root: Path, tag: str, overlay_files: list[str]) -> Path:
    """Create a temporary sibling worktree at BASE_REV, copy overlay_files, build 7b fixture, clean up."""
    out = work_root / f"fx-{tag}"
    if (out / "fixture.json").is_file():
        print(f"[reuse] fixture {out}", flush=True)
        return out
    tmp_wt = ROOT.parent / f".tmp-p81-{tag}-{os.getpid()}"
    if tmp_wt.exists():
        shutil.rmtree(tmp_wt)
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(tmp_wt), BASE_REV],
                   check=True)
    try:
        # Symlink prebuilt ace-framework so build_drivers reuses the exact frozen ace-opt.
        src_fw = ROOT / "build/ace-framework"
        dst_fw = tmp_wt / "build/ace-framework"
        dst_fw.parent.mkdir(parents=True, exist_ok=True)
        dst_fw.symlink_to(src_fw)
        for rel in overlay_files:
            shutil.copy2(ROOT / rel, tmp_wt / rel)
        env = os.environ.copy()
        env["ACE_COMPILER_BUILD_DIR"] = str(src_fw)
        subprocess.run([sys.executable, "-B", str(tmp_wt / "experiments/placement/p8_fixture.py"),
                        "7b", str(out)], env=env, check=True)
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(tmp_wt)],
                       check=False)
        if tmp_wt.exists():
            shutil.rmtree(tmp_wt, ignore_errors=True)
    return out


def parse_roi(folder: Path) -> dict:
    raw = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    payload = (folder / "guest.bin").read_bytes()
    marker = b"ACE_TP_JSON "
    require(payload.startswith(marker), f"missing ACE_TP_JSON in {folder}")
    g = json.loads(payload[len(marker):])
    text = (folder / "stats.txt").read_text(encoding="utf-8")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    require(len(blocks) > 1, f"missing stats block in {folder}")
    roi = blocks[1].split("---------- End Simulation Statistics", 1)[0]
    kv = {}
    for line in roi.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(("simTicks", "board.memory.mem_ctrl",
                                                    "board.cache_hierarchy.pim_doorbell",
                                                    "board.processor.cores")):
            kv[parts[0]] = parts[1]
    drams = [f"board.memory.mem_ctrl{i}.dram" for i in range(4)]
    misses = sum(int(kv[f"{d}.pimRefreshDeadlineMisses"]) for d in drams)
    require(misses == 0, f"refresh deadline misses={misses} in {folder}")
    ops = [int(kv[f"board.processor.cores{i}.core.commitStats0.committedInstType::MatrixOP"]) for i in range(9)]
    rm = raw["roi_metrics"]
    ring = raw["ring_counters"]
    ctr = raw["detail_counters"]
    return {
        "roi_us": raw["roi_us"],
        "prefill_us": g["prefill_us"],
        "decode_us": g["decode_us"],
        "gate_wait_us": g["gate_wait_us"],
        "norm_us": g["norm_us"],
        "qkv_us": g["qkv_us"],
        "attn_o_us": g["attn_o_us"],
        "reduce_o_us": g["reduce_o_us"],
        "ffn_us": g["ffn_us"],
        "reduce_down_us": g["reduce_down_us"],
        "barrier_us": g["barrier_us"],
        "phase_mode": g["phase_mode"],
        "gate_enabled": g.get("gate_enabled", 0),
        "commands": g["commands"],
        "matrix_ops": sum(ops),
        "per_core_matrix_ops": ops,
        "host_blk": rm["host_pkts_blocked_by_pim"],
        "row_conf": rm["pim_row_conflicts_caused"],
        "dram_read_mib": round(rm["dram_read_bytes_total"] / 1048576.0, 2),
        "dram_write_mib": round(rm["dram_write_bytes_total"] / 1048576.0, 2),
        "overlap_us": ring["pimPrefillOverlapTicks"] / 1e6,
        "active_us": ring["pimActiveWindowTicks"] / 1e6,
        "macs": sum(int(kv[f"{d}.pimMacOps"]) for d in drams),
        "pim_burst_bytes": ctr["pimBurstBytes"],
        "kv_visible_bytes": ctr["pimKvVisibleBytes"],
        "coherence_ticks": ring["pimCoherenceTicks"],
        "refresh_deadline_misses": misses,
        "c2": g.get("c2"),
        "p_layers_us": g.get("p_layers_us"),
        "p8_ctrl": g.get("p8_ctrl"),
        "guest_args": raw["guest_args"],
    }


def make_args(mode_tag: str, valid: int, lanes: list[int], pos: int,
              p_start: int, p_layers: int, d_layers: int, phase_mode: int, window: int) -> list[str]:
    return list(map(str, (
        mode_tag, valid, len(lanes), max(lanes), pos, 8, 1, "fused", 1,
        window, phase_mode, p_start, p_layers, d_layers, ",".join(map(str, lanes))
    )))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=18)
    opts = ap.parse_args()

    work = opts.work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    # 1. Build current P8.1-P0 full 7B fixture (optimized C3A+C3B + single-writer ctrl + telemetry)
    fx_full = work / "fx-full"
    if not (fx_full / "fixture.json").is_file():
        subprocess.run([sys.executable, "-B", str(HERE / "p8_fixture.py"), "7b", str(fx_full)],
                       check=True)
    # 2. Build isolated C3A-only and C3B-only 7B fixtures from BASE_REV
    fx_c3a = build_isolated_7b_fixture(work, "c3a-only", ["runtime/ace_nn_ops_avx10.c"])
    fx_c3b = build_isolated_7b_fixture(work, "c3b-only", ["python/ace_compiler/pipeline.py"])

    fixtures = {}
    for name, fdir in (("full", fx_full), ("c3a_only", fx_c3a), ("c3b_only", fx_c3b)):
        f, bundle = fx.load(fdir, False)
        elf = bundle / fx.ELF
        fixtures[name] = (f, elf, cap.mapping(f), b.digest(elf), b.digest(fdir / "fixture.json"))
        print(f"Fixture {name}: elf={b.digest(elf)[:12]} fixture={b.digest(fdir/'fixture.json')[:12]}", flush=True)

    win = fixtures["full"][0]["window"]
    tasks = []

    def add(group, label, fx_name, mode_tag, valid, lanes, pos, p_start, p_layers, d_layers, phase_mode):
        tasks.append(dict(
            group=group, label=label, fx_name=fx_name,
            args=make_args(mode_tag, valid, lanes, pos, p_start, p_layers, d_layers, phase_mode, win),
            folder=work / "runs" / group / label,
        ))

    # Group A: Codex's 9 core attribution runs (fixed optimized C3A+C3B ELF)
    for cname, pos, pl, dl, lanes in (
        ("moderate", 448, 4, 28, [1280, 1280]),
        ("long", 960, 4, 28, [4032, 4032]),
        ("moderate_2p14d", 448, 2, 14, [1280, 1280]),
    ):
        for arm, pm in (("basic", 0), ("legacy_static", 2), ("new_dynamic", 1)):
            add("core9", f"{cname}__{arm}", "full", "cross00", 64, lanes, pos, 0, pl, dl, pm)

    # Group B: C2 positive-trigger ablation on KV=1024 (can_stream_pv=1!)
    for arm, pm in (("basic", 0), ("dyn_c2_on", 1), ("dyn_c2_off", 3)):
        add("c2_kv1024", f"moderate_kv1024_2p14d__{arm}", "full", "cross00",
            64, [1024, 1024], 448, 0, 2, 14, pm)

    # Group C: spin_yield_limit ablation (4096 vs 65536)
    add("spin_ablation", "moderate_2p14d__dyn_spin4096", "full", "cross00",
        64, [1280, 1280], 448, 0, 2, 14, 4)
    add("spin_ablation", "long__dyn_spin4096", "full", "cross00",
        64, [4032, 4032], 960, 0, 4, 28, 4)

    # Group D: 7B isolated C3A-only and C3B-only Prefill ablations
    for fx_name in ("c3a_only", "c3b_only"):
        for cname, pos, pl, dl, lanes in (
            ("moderate", 448, 4, 28, [1280, 1280]),
            ("long", 960, 4, 28, [4032, 4032]),
            ("moderate_2p2d", 448, 2, 2, [1280, 1280]),
            ("long_2p2d", 960, 2, 2, [4032, 4032]),
        ):
            add("c3_iso", f"{fx_name}__{cname}__prefill", fx_name, "preonly",
                64, lanes, pos, 0, pl, dl, 0)

    cpus = bench_p8.physical_cores(os.sched_getaffinity(0))
    width = min(opts.jobs, len(cpus))
    avail = list(cpus[:width])
    print(f"Scheduling {len(tasks)} O3 runs on {width} physical cores: {avail}", flush=True)

    # Run longest 4P28D tasks first so 5.4 GHz P-cores take the critical path.
    def _prio(t):
        a = t["args"]
        # args: mode, valid, b, max_kv, pos, ..., p_layers=a[12], d_layers=a[13]
        is_cross = 1 if a[0] == "cross00" else 0
        return (-is_cross, -int(a[13]), -int(a[12]), -int(a[4]), t["label"])
    todo = sorted(tasks, key=_prio)
    active = {}
    results = []
    failures = []

    while todo or active:
        for cpu, (proc, t, t0, stage_dir) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[cpu]
            avail.append(cpu)
            wall_s = round(time.monotonic() - t0, 2)
            shutil.rmtree(stage_dir, ignore_errors=True)
            tag = f"{t['group']}/{t['label']}"
            if rc != 0 or not (t["folder"] / "stats.txt").is_file():
                print(f"[FAIL] {tag} cpu={cpu} rc={rc} wall={wall_s}s", flush=True)
                failures.append(dict(group=t["group"], label=t["label"], cpu=cpu, rc=rc, wall_s=wall_s))
            else:
                rec = parse_roi(t["folder"])
                rec.update(group=t["group"], label=t["label"], fx_name=t["fx_name"],
                           cpu=cpu, wall_s=wall_s)
                results.append(rec)
                print(f"[DONE] {tag} roi={rec['roi_us']/1e3:.3f}ms pre={rec['prefill_us']/1e3:.3f} "
                      f"dec={rec['decode_us']/1e3:.3f} gw={rec['gate_wait_us']/1e3:.3f} "
                      f"c2={rec['c2']} wall={wall_s}s", flush=True)

        while avail and todo and bench_p8.free_mib() >= 5120:
            t = todo.pop(0)
            tag = f"{t['group']}/{t['label']}"
            if (t["folder"] / "summary.json").is_file() and (t["folder"] / "guest.bin").is_file():
                rec = parse_roi(t["folder"])
                rec.update(group=t["group"], label=t["label"], fx_name=t["fx_name"],
                           cpu=-1, wall_s=0.0, reused=True)
                results.append(rec)
                print(f"[REUSE] {tag} roi={rec['roi_us']/1e3:.3f}ms", flush=True)
                continue
            cpu = min(avail, key=cpus.index)
            avail.remove(cpu)
            if t["folder"].exists():
                shutil.rmtree(t["folder"])
            t["folder"].mkdir(parents=True, exist_ok=True)
            _, elf, mapping, _, _ = fixtures[t["fx_name"]]
            stage = Path(tempfile.mkdtemp(dir="/tmp", prefix="ace-p81-o3-"))
            guest = stage / fx.ELF
            shutil.copy2(elf, guest)
            cmd = ["taskset", "-c", str(cpu), str(b.GEM5), "-d", str(t["folder"]),
                   str(b.SE), *mapping, str(guest), *t["args"]]
            log_f = (t["folder"] / "run.log").open("wb")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            log_f.close()
            active[cpu] = (proc, t, time.monotonic(), stage)
            print(f"[START] {tag} cpu={cpu}", flush=True)
            time.sleep(2.0)

        if active:
            time.sleep(3.0)

    payload = {
        "base_rev": BASE_REV,
        "fixtures": {k: {"elf_sha256": v[3], "fixture_sha256": v[4]} for k, v in fixtures.items()},
        "completed": len(results),
        "failed": len(failures),
        "failures": failures,
        "rows": sorted(results, key=lambda r: (r["group"], r["label"])),
    }
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {opts.out} ({len(results)} done, {len(failures)} failed)", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
