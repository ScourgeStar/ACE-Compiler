"""P2 #6: Direct Qwen2.5-7B Full-Vocabulary lm_head (V=152,064, H=3,584 = 1,039.5 MiB)
+ Final RMSNorm + Embedding + Argmax gem5 O3 Benchmark."""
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
from ace_compiler.framework import GEM5, SE, WIDE_DOORBELL, read, write

WIN_BYTES = 1280 * 1024 * 1024  # 1.25 GiB (holds 1.04 GiB lm_head + ring buffers cleanly)
MEM_GIB = 4
MEM_BYTES = MEM_GIB << 30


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
    driver = Path(__file__).resolve().with_name("qwen7b_lmhead_driver.c")
    subprocess.run([
        "gcc", "-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
        "-DACE_ADDRESSED_PIM", "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
        "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
        "-I", ROOT / "include",
        driver,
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
    if not summary_p.is_file():
        outdir.mkdir(parents=True, exist_ok=True)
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
            cmd = [str(GEM5), "-d", str(outdir), str(SE), *mapping, str(guest),
                   mode, str(batch), str(threads), str(WIN_BYTES)]
            with (outdir / "run.log").open("w") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"lmhead run {tag} failed; see {outdir / 'run.log'}")
    raw = read(summary_p)
    rm = raw["roi_metrics"]
    lm_j = {}
    for ln in (outdir / "guest.bin").read_text(errors="replace").splitlines():
        if "ACE_LMHEAD_JSON " in ln:
            lm_j = json.loads(ln.split("ACE_LMHEAD_JSON ", 1)[1])
    return {
        "tag": tag,
        "mode": mode,
        "batch": batch,
        "threads": threads,
        "cores": cores,
        "roi_ms": raw["roi_us"] / 1e3,
        "embed_us": lm_j.get("embed_us", 0.0),
        "norm_us": lm_j.get("norm_us", 0.0),
        "lm_head_ms": lm_j.get("lm_head_us", 0.0) / 1e3,
        "argmax_ms": lm_j.get("argmax_us", 0.0) / 1e3,
        "dram_rd_mib": rm["dram_read_bytes_total"] / (1024.0 * 1024.0),
        "pim_burst_mib": raw.get("detail_counters", {}).get("pimBurstBytes", 0) / (1024.0 * 1024.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    root = args.out.resolve()
    elf = build_driver(root)
    cases = [
        ("lmhead_cpu_1c_b1",  "cpu_1c",  1, 1, 1),
        ("lmhead_cpu_4c_b1",  "cpu_4c",  1, 4, 4),
        ("lmhead_cpu_8c_b1",  "cpu_8c",  1, 8, 8),
        ("lmhead_pim_4ch_b1", "pim_4ch", 1, 1, 1),
        ("lmhead_pim_4ch_b4", "pim_4ch", 4, 1, 1),
    ]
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
    write(root / "p6_7b_lmhead.json", rows)
    print(f"Saved {root / 'p6_7b_lmhead.json'}")


if __name__ == "__main__":
    main()
