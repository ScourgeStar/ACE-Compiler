"""Zero-weight Qwen2.5-7B vocabulary timing with matched CPU/PIM batch sizes.

The original five cases are the default. --matched-batches adds two PIM
interior points and an eight-core CPU reference for each PIM batch size.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, digest, read, write
import p4_provenance as cache

WIN_BYTES = 1280 * 1024 * 1024  # 1.25 GiB (holds 1.04 GiB lm_head + ring buffers cleanly)
MEM_GIB = 4
MEM_BYTES = MEM_GIB << 30
DRIVER = Path(__file__).resolve().with_name("qwen7b_lmhead_driver.c")


def build_driver(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    avx_obj = out / "ace_nn_ops_avx10.o"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-ffp-contract=off",
        "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
        *(f"-ffixed-xmm{i}" for i in range(16, 32)),
        "-fno-tree-vectorize", "-I", ROOT / "include", "-c",
        ROOT / "runtime/ace_nn_ops_avx10.c", "-o", avx_obj,
    ], check=True)
    elf = out / "qwen7b-lmhead-gem5"
    subprocess.run([
        "gcc", "-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
        "-DACE_ADDRESSED_PIM", "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
        "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
        "-I", ROOT / "include",
        DRIVER,
        ROOT / "runtime/ace_addressed_pim.c",
        ROOT / "runtime/ace_nn_ops.c",
        ROOT / "runtime/ace_kv_pool.c",
        ROOT / "runtime/ace_doorbell.c",
        avx_obj, "-lm", "-o", elf,
    ], check=True)
    return elf


def run_one(root: Path, elf: Path, tag: str, mode: str, batch: int, threads: int, cores: int):
    outdir = root / "runs" / tag
    summary_p = outdir / "summary.json"
    inputs = dict(elf=digest(elf), provenance=digest(root / "provenance.json"),
                  mode=mode, batch=batch, threads=threads, cores=cores)
    files = ["summary.json", "stats.txt", "config.ini", "guest.bin"]
    reused = cache.reuse(outdir, inputs, files)
    if not reused:
        outdir.mkdir(parents=True)
        mapping = [
            "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(WIN_BYTES), "--mem-size", f"{MEM_GIB}GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--num-cores", str(cores), "--private-l2",
            "--max-ticks", "2000000000000",
        ]
        if mode == "pim_4ch":
            mapping.extend(["--pim-window-base", str(MEM_BYTES - WIN_BYTES)])
        else:
            mapping.append("--cpu-only")
        with TemporaryDirectory(dir="/tmp", prefix="ace-lmhead-") as stage:
            guest = Path(stage) / "qwen7b-lmhead-gem5"
            shutil.copy(elf, guest)
            if digest(guest) != inputs["elf"]:
                raise ValueError("staged lm_head executable changed")
            cmd = [str(GEM5), "-d", str(outdir), str(SE), *mapping, str(guest),
                   mode, str(batch), str(threads), str(WIN_BYTES)]
            with (outdir / "run.log").open("x") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"lmhead run {tag} failed; see {outdir / 'run.log'}")
    raw = read(summary_p)
    rm = raw["roi_metrics"]
    records = [json.loads(line.split("ACE_LMHEAD_JSON ", 1)[1])
               for line in (outdir / "guest.bin").read_text(errors="replace").splitlines()
               if "ACE_LMHEAD_JSON " in line]
    expected = dict(mode=mode, batch=batch, threads=threads, vocab=152064,
                    d=3584, tokens=[0] * batch)
    if len(records) != 1 or any(records[0].get(k) != v for k, v in expected.items()):
        raise ValueError(f"expected one matching zero-weight guest record for {tag}")
    lm_j = records[0]
    roi = (outdir / "stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    counters = cache.timing_counters(roi.split("---------- End Simulation Statistics")[0])
    if raw["roi_us"] <= 0 or lm_j["lm_head_us"] <= 0:
        raise ValueError(f"missing lm_head ROI for {tag}")
    if not reused:
        cache.finish(outdir, inputs, files)
    return {
        "tag": tag,
        "mode": mode,
        "batch": batch,
        "threads": threads,
        "cores": cores,
        "elf_sha256": inputs["elf"],
        "provenance_sha256": inputs["provenance"],
        "weights": "zero-timing",
        **counters,
        "roi_ms": raw["roi_us"] / 1e3,
        "embed_us": lm_j["embed_us"],
        "norm_us": lm_j["norm_us"],
        "lm_head_ms": lm_j["lm_head_us"] / 1e3,
        "argmax_ms": lm_j["argmax_us"] / 1e3,
        "dram_rd_mib": rm["dram_read_bytes_total"] / (1024.0 * 1024.0),
        "pim_burst_mib": raw.get("detail_counters", {}).get("pimBurstBytes", 0) / (1024.0 * 1024.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--matched-batches", action="store_true")
    ap.add_argument("--only", help="full regular expression for case tags")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    root = cache.experiment(args.out, "current", __file__, [DRIVER], fresh=args.fresh)
    elf = build_driver(root / "bundle")
    cases = [
        ("lmhead_cpu_1c_b1",  "cpu_1c",  1, 1, 1),
        ("lmhead_cpu_4c_b1",  "cpu_4c",  1, 4, 4),
        ("lmhead_cpu_8c_b1",  "cpu_8c",  1, 8, 8),
        ("lmhead_pim_4ch_b1", "pim_4ch", 1, 1, 1),
        ("lmhead_pim_4ch_b4", "pim_4ch", 4, 1, 1),
    ]
    if args.matched_batches:
        cases.extend((f"lmhead_pim_4ch_b{b}", "pim_4ch", b, 1, 1) for b in (2, 3))
        cases.extend((f"lmhead_cpu_8c_b{b}", "cpu_8c", b, 8, 8) for b in (2, 3, 4))
    if args.only:
        cases = [case for case in cases if re.fullmatch(args.only, case[0])]
        if not cases:
            ap.error("no lm_head case matched --only")
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_one, root, elf, *c): c[0] for c in cases}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"[{len(rows)}/{len(cases)}] {r['tag']:20s} roi={r['roi_ms']:6.2f}ms "
                  f"lm={r['lm_head_ms']:6.2f}ms argmax={r['argmax_ms']:5.2f}ms "
                  f"embed={r['embed_us']:5.1f}us norm={r['norm_us']:5.1f}us "
                  f"rd={r['dram_rd_mib']:6.0f}MiB pim={r['pim_burst_mib']:6.0f}MiB", flush=True)
    rows.sort(key=lambda x: x["tag"])
    suffix = "_matched" if args.matched_batches else ""
    if args.only:
        suffix += "-" + cache.fingerprint(cases)[:12]
    target = root / f"p6_7b_lmhead{suffix}.json"
    write(target, rows)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
