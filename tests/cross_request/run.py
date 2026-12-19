#!/usr/bin/env python3
"""Build one plan and compare interleaved/serialized execution at fixed placement."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from audit import digest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "tests/cross_request"
RUNNER = ROOT / "experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"


def run(*argv, log=None):
    if log is None:
        subprocess.run(argv, check=True, cwd=ROOT)
    else:
        print(f"Starting {log.name}", flush=True)
        with log.open("x") as f:
            subprocess.run(argv, check=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)


def build(args, d):
    python = sys.executable
    model = ["--model", args.model.resolve()] if args.model else []
    run(python, HERE / "prepare_weights.py", "--output", d / "weights.bin", *model)
    run(python, "python/ace_compiler/emit_model_mlir.py", "--config",
        "models/llama-tiny-cross.json", "--chunk-m", "64", "--prefix", "cross",
        "--out-mlir", d / "cross.mlir", "--out-header", d / "cross_kernels.h")
    opt = args.ace_opt.resolve()
    run(python, "tests/schedule/emit_plan.py", "--mlir", d / "cross.mlir",
        "--batch", "1", "--seq-len", "70", "--layers", "2", "--ace-opt", opt,
        "--header", d / "plan.h", "--output", d / "plan.json", "--opt-mlir", d / "opt.mlir")
    run(opt, d / "opt.mlir", "--convert-ace-to-llvm", "-o", d / "llvm.mlir")
    run(os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", d / "llvm.mlir",
        "-o", d / "cross.ll")
    run(os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
        "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
        d / "cross.ll", "-o", d / "cross.o")
    sources = ["addressed_pim", "transformer_layer", "scheduler", "decode_progress",
               "nn_ops", "kv_pool", "doorbell"]
    base = ["gcc", "-O2", "-std=c11", "-ffp-contract=off", "-DACE_ADDRESSED_PIM",
            "-Iinclude", "-I", d, HERE / "driver.c",
            *(f"runtime/ace_{s}.c" for s in sources), d / "cross.o", "-lm"]
    run(*base, "-o", d / "run_sde")
    if args.gem5:
        run(*base, "-static", "-DACE_GEM5_DOORBELL", "-o", d / "run_gem5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="create a new directory here")
    parser.add_argument("--model", type=Path, help="compatible local Llama safetensors directory")
    schedule_opt = ROOT / "build/ace-schedule/tools/ace-opt/ace-opt"
    default_opt = schedule_opt if schedule_opt.is_file() else ROOT / "build/ace-compiler/tools/ace-opt/ace-opt"
    parser.add_argument("--ace-opt", type=Path, default=default_opt)
    parser.add_argument("--gem5", action="store_true", help="run two validation and two timing simulations")
    parser.add_argument("--simulator", type=Path, default=ROOT.parent / "gem5/build/X86/gem5.fast")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    for key in ("ACE_SDE", "ACE_LLC", "ACE_MLIR_TRANSLATE"):
        if not os.environ.get(key):
            parser.error("source scripts/env_13950hx.sh before running")
    if args.out:
        d = args.out.resolve()
        d.mkdir(parents=True)
    else:
        (ROOT / "build").mkdir(exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=ROOT / "build", prefix="cross-"))
    print(f"Output directory {d}", flush=True)
    manifest = {"ace_opt_sha256": digest(args.ace_opt),
                "weight_source": "checkpoint" if args.model else "synthetic"}
    if args.gem5:
        manifest.update(simulator_sha256=digest(args.simulator), runner_sha256=digest(RUNNER))
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    build(args, d)
    plan = json.loads((d / "plan.json").read_text())
    policies = ("plan", "serial")
    for p in policies:
        run(os.environ["ACE_SDE"], "-future-ag", "--", d / "run_sde", d / "weights.bin",
            d / f"sde_{p}.bin", p, log=d / f"sde_{p}.log")
    run(sys.executable, "-B", HERE / "audit.py", d)
    if not args.gem5:
        return
    mask = plan["pim_channel_mask"]
    if (plan["pipeline_mode"], mask) not in ((0, 15), (1, 12)):
        raise ValueError("addressed PIM needs a shared serial or staged 2+2 schedule")
    placement, pre = ("isolated_ch", "2") if mask == 12 else ("shared_ddr", "0")

    def simulate(case):
        name, p, *extra = case
        run(args.simulator.resolve(), "-d", d / name, RUNNER, "--addressed-pim",
            "--dram", "ddr5_4ch", "--placement", placement, "--prefill-channels", pre,
            "--max-ticks", "1500000000000", d / "run_gem5", d / "weights.bin",
            d / f"{name}.bin", p, *extra, log=d / f"{name}.log")

    cases = [(f"gem_{p}", p) for p in policies]
    cases.extend((f"timed_{p}", p, "--timing") for p in policies)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(simulate, cases))
    run(sys.executable, "-B", HERE / "audit.py", d, "--gem5")


if __name__ == "__main__":
    main()
