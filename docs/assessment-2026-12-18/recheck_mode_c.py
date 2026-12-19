"""Check Exp2 Mode C on Intel SDE without altering the compiler or the benchmark.

Run from the ACE-Compiler root after sourcing scripts/env_13950hx.sh.
The control builds and instrumentation are confined to a temporary directory.
"""

import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path.cwd()
EXP = ROOT / "experiments/exp2_pipeline_modes"
OPT = ROOT / "build/ace-compiler/tools/ace-opt/ace-opt"

ROW_INPUT = """
    for (int m = 0; m < 64; ++m)
        for (int k = 0; k < 3584; ++k)
            A64[m * 3584 + k] = fp32_to_bf16_rne((m + 1) / 1024.0f);
"""
# The m32 kernel has four 16-column tiles. Decode both interpretations
# to distinguish a value error from writing a different physical layout.
CHECK = r"""
    for (int width = 32; width <= 64; width += 32) {
        size_t failed = 0;
        for (int l = 0; l < num_layers; ++l)
            for (int m = 0; m < 64; ++m)
                for (int n = 0; n < 512; ++n) {
                    size_t idx = (l * 2 + m / 32) * 16384
                        + (n / width) * 32 * width
                        + (m % 32 / 2) * 2 * width + n % width * 2 + m % 2;
                    float a = ROW_TEST ? (m + 1) / 1024.0f : 0.046142578125f;
                    uint16_t exp = fp32_to_bf16_rne(a * 0.011474609375f * 3584.0f);
                    failed += (KV_pim[idx] != exp);
                }
        printf("width=%d mismatches=%zu/%zu\n", width, failed,
               (size_t)num_layers * 32768);
    }
"""


def replace_once(source, pattern, replacement):
    if source.count(pattern) != 1:
        raise ValueError(f"Benchmark changed, check instrumentation point {pattern!r}")
    return source.replace(pattern, replacement)


def check(tmp):
    def run(*args):
        return subprocess.run(args, cwd=tmp, check=True, text=True, stdout=subprocess.PIPE).stdout

    source = (EXP / "exp2_pipeline_driver.c").read_text()
    for fused in (True, False):
        flags = "num-channels=4 num-banks=16 use-tcvtrow=true fuse-linear-epilogue=true"
        if not fused:
            flags += " fuse-kv-epilogue=false"
        run(OPT, EXP / "exp2_qwen_kernels.mlir",
            "--ace-prefill-tile-blocking=k-block=512 on-demand-pack=true "
            "tile-transpose-pack=true anti-alias-pad=true snake-order=true",
            "--ace-kv-layout-fusion=" + flags,
            "--ace-schedule-prefetch=sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8",
            "-o", "opt.mlir")
        run(OPT, "opt.mlir", "--convert-ace-to-llvm", "-o", "llvm.mlir")
        run(os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", "llvm.mlir", "-o", "kernel.ll")
        run(os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
            "-mattr=+acev1,+avx10.2", "-verify-machineinstrs",
            "-filetype=obj", "kernel.ll", "-o", "kernel.o")
        # Exercise the original driver, then a separate non-fused build with
        # both the driver's default width and the width of the m32 emitter.
        cases = (("mode_c", 32), ("mode_c_unfused", 32)) if fused else (
            ("mode_c_unfused", 32), ("mode_c_unfused", 64))
        for guest, width in cases:
            for vary in (False, True):
                body = replace_once(source, "const int nTile = 32;", f"const int nTile = {width};")
                if vary:
                    start = "    gem5_m5_work_begin();"
                    body = replace_once(body, start, ROW_INPUT + start)
                end = "    gem5_m5_work_end();"
                body = replace_once(body, end, end + CHECK)
                (tmp / "probe.c").write_text(body)
                run("gcc", "-O2", "-std=c11", f"-DROW_TEST={int(vary)}",
                    "probe.c", "kernel.o", "-lm", "-o", "probe")
                result = run(os.environ["ACE_SDE"], "-future-ag", "--", "./probe",
                             guest, "1", "16384", "0xC", "0", "2")
                counts = [s for s in result.splitlines() if s.startswith("width=")]
                if len(counts) != 2:
                    raise RuntimeError(result)
                print(f"fusion={int(fused)} guest={guest} host_width={width} "
                      f"row_input={int(vary)}", *counts, flush=True)


if __name__ == "__main__":
    if not OPT.is_file() or not EXP.is_dir():
        raise SystemExit("Run from the ACE-Compiler root with ace-opt built.")
    with tempfile.TemporaryDirectory(prefix="ace-mode-c-") as folder:
        check(Path(folder))
