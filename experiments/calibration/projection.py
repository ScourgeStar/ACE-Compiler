"""Compare equal-work ACE-Compiler and LIBXSMM K projections on X86 O3."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GEM5, OPT, digest, read, require, write
from ace_compiler.weights import normalize_config
from ace_compiler.pipeline import compile_kernels
from roi import measure

SE = ROOT / "experiments/exp1_calibration/se_ddr_o3.py"
M, N, K = 64, 512, 3584
BACKENDS = ("mlir", "pack", "prep", "xsmm")
# The native dense library path passes SDE. The current decoder reports #UD
# on that path, so it contributes no gem5 timing.
TIMED = ("mlir", "pack", "prep")
PROFILES = ("ddr4_2ch", "ddr5_2ch")


def inputs(out):
    # Small dyadic operands. Every product and any partial sum is exactly
    # representable in FP32. The oracle is independent of accumulation order.
    k = np.arange(K)
    a = (((np.arange(M)[:, None]*7+k*3) % 13-6)/16).astype("<f4")
    w = (((np.arange(N)[:, None]*5+k*11) % 17-8)/16).astype("<f4")
    ref = a @ w.T
    ref.tofile(out / "reference.bin")
    for name, panel in zip(BACKENDS, (32, 64, 64, 64), strict=True):
        with (out / (name+".bf16")).open("xb") as f:
            for x in (a, w.reshape(N//panel, panel, K//2, 2).transpose(0, 2, 1, 3)):
                require(not (x.view("<u4") & 65535).any(), "non-BF16 operand")
                (x.view("<u4") >> 16).astype("<u2").tofile(f)


def build(out):
    cfg = normalize_config(read(ROOT / "models/qwen2.5-7b.json"))
    # Match LIBXSMM beta=0 and oneDNN plain matmul, no bias or KV epilogue.
    compile_kernels(dict(cfg, qkv_bias=False), out, OPT)
    xs = Path(os.environ["ACE_LIBXSMM_ROOT"])
    inc = ["-I", xs / "include"]
    subprocess.run(["gcc", "-O2", *inc, xs / "src/libxsmm_binaryexport_generator.c",
                    xs / "lib/libxsmm.a", "-lm", "-ldl", "-lpthread", "-o", out / "export"], check=True)
    with (out / "tile.S").open("x") as asm:
        for name, ldb, pack in (("tile", 32, 1), ("dense", K, 0)):
            params = (f"gemm BF16 BF16 F32 F32 64 32 3584 64 {ldb} 512 1 0 0 0 "
                      f"0 {pack} 1 {pack} 0 nopf nobr 1 0 0 0 0")
            subprocess.run([out / "export", "ace1", name+".bin", *params.split()], cwd=out, check=True)
            fn = "xsmm_" + name
            asm.write(f'.text\n.p2align 6\n.global {fn}\n.type {fn},@function\n'
                      f'{fn}:\n.incbin "{name}.bin"\n.size {fn},.-{fn}\n')
        asm.write('.section .note.GNU-stack,"",@progbits\n')
    modules = [ROOT / f"runtime/ace_{n}.c" for n in ("scheduler", "doorbell")]
    for kind, options in (("sde", []), ("o3", ["-static", "-DACE_GEM5_DOORBELL"])):
        subprocess.run(["gcc", "-O2", "-std=c11", "-DACE_ADDRESSED_PIM", "-ffp-contract=off",
                        "-Wall", "-Wextra", "-Werror", *options, *inc, "-I", ROOT / "include",
                        "-I.", HERE / "projection.c", "model.o", "tile.S", *modules,
                        "-lm", "-o", kind], cwd=out, check=True)


def check(path, reference):
    if digest(path) != reference:
        y = np.fromfile(path, "<f4")
        raise ValueError(f"{path} differs from exact GEMM, {y.size} elements, first values {y[:8]}")


def simulate(out, name, dram):
    case = out / (dram+"-"+name)
    case.mkdir()
    with (case / "run.log").open("xb") as log:
        subprocess.run([GEM5, "-d", case, SE, "--scope", "roi", "--cpu", "o3",
                        "--dram", dram, "--max-ticks", "20000000000", "--guest-cwd", out, out / "o3",
                        name, name+".bf16", case.name+".bin"], stdout=log,
                       stderr=subprocess.STDOUT, cwd=out, check=True, timeout=300)


def collect(out):
    expected = digest(out / "reference.bin")
    results = {}
    for name in BACKENDS:
        check(out / (name+".sde.bin"), expected)
    for dram in PROFILES:
        rows = results[dram] = {}
        for name in TIMED:
            case = out / (dram+"-"+name)
            check(out / (case.name+".bin"), expected)
            summary = read(case / "summary.json")
            (_, start), (_, stop) = summary["events"]
            stat = measure(case, 2)
            require(summary["settings"]["dram"] == dram and summary["guest_args"][0] == name
                    and stat["ticks"] == stop-start and stat["matrix_ops"] == M*N*K//512,
                    "invalid ROI, dimensions or MatrixOPs")
            stat["useful_gflops"] = 2*M*N*K*1000/stat["ticks"]
            stat["cycles_per_top"] = stat["cycles"]/stat["matrix_ops"]
            rows[name] = stat
            print(dram, name, stat["cycles"], stat["useful_gflops"])
        require(rows["mlir"]["config"] == rows["prep"]["config"] == rows["pack"]["config"],
                "mismatched machines")
        rows["config"] = rows["mlir"].pop("config")
        del rows["prep"]["config"]
        del rows["pack"]["config"]
    return dict(shape=dict(M=M, N=N, K=K), bias=False, activation_packing_in_roi=["mlir", "pack"],
                sde_only=["xsmm"], prepacked_input=["prep"],
                weights_prepacked=True, verified_elements=M*N, output_sha256=expected,
                gem5_sha256=digest(GEM5), se_sha256=digest(SE),
                files={f: digest(out / f) for f in ("tile.bin", "dense.bin", "model.o", "mlir.bf16",
                                                    "xsmm.bf16", "pack.bf16", "prep.bf16",
                                                    "o3", "sde")}, profiles=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.audit:
        require(collect(out) == read(out / "result.json"), "changed projection result")
        return
    out.mkdir(parents=True)
    inputs(out)
    build(out)
    for name in BACKENDS:
        subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", out / "sde", name,
                        name+".bf16", name+".sde.bin"], cwd=out, check=True)
        check(out / (name+".sde.bin"), digest(out / "reference.bin"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(simulate, out, name, dram) for dram in PROFILES for name in TIMED]
        for task in tasks:
            task.result()
    write(out / "result.json", collect(out))


if __name__ == "__main__":
    main()
