#!/usr/bin/env python3
"""Compile dense ACE kernels and export the shared cross-request schedule.

The PIM estimate covers the runtime's four aggregated BF16 commands. It does
not simulate per-head submissions, nonlinear operations, or queue contention.
Use --host-extra-ns for a measured per-layer Prefill non-GEMM time.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
SCHEDULE_OPT = ROOT / "build/ace-schedule/tools/ace-opt/ace-opt"
DEFAULT_OPT = SCHEDULE_OPT if SCHEDULE_OPT.is_file() else ROOT / "build/ace-compiler/tools/ace-opt/ace-opt"
SHARED = ("pipeline_mode", "prefill_channel_mask", "pim_channel_mask",
          "epoch_staged_kv", "est_ace_ns", "est_pim_ns", "est_makespan_ns")
WORK = ("chunk_m", "prefill_flops_per_layer", "decode_flops_per_layer",
        "decode_kv_bytes_per_layer", "est_serial_ns")


def extract_plan(text):
    def read(attrs, name):
        match = re.search(r"\b" + re.escape(name) + r"\s*=\s*(true|false|\d+)\b", attrs)
        if not match:
            raise ValueError(f"missing schedule field {name}")
        value = match.group(1)
        return int(value == "true") if value in ("true", "false") else int(value)

    # kv_epilogue_fused is intentionally per-projection. All other decisions
    # must agree across the seven calls the runtime will make in a layer.
    attrs = re.findall(r'"ace\.schedule_plan"\(\)\s*<\{([^}]+)\}>', text)
    if len(attrs) != 7:
        raise ValueError(f"expected seven projection plans, got {len(attrs)}")
    plans = [{name: read(a, name) for name in SHARED} for a in attrs]
    plan = plans[0]
    if not all(p == plan for p in plans):
        raise ValueError("inconsistent schedules across projections")
    plan.update({name: read(text, "ace." + name) for name in WORK})
    return plan


def compile_plan(args):
    options = (f"full-layer=true ddr-channels={args.channels} decode-batch={args.batch} "
               f"decode-seq-len={args.seq_len} num-layers={args.layers} "
               f"dram-kind={int(args.dram == 'ddr4')} host-extra-ns={args.host_extra_ns}")
    if args.force_cross:
        options += " pipeline-mode=1 adaptive-channel-split=false"
    command = [
        str(args.ace_opt), str(args.mlir), "--ace-ddr-pim-partition=" + options,
        "--ace-prefill-tile-blocking", "--ace-kv-layout-fusion", "--ace-schedule-prefetch",
        f"--ace-emit-access-profile=ddr-channels={args.channels} emit-schedule-plan=true",
    ]
    text = subprocess.check_output(command, text=True)
    plan = extract_plan(text)
    plan.update(batch=args.batch, seq_len=args.seq_len, layers=args.layers, channels=args.channels,
                dram_kind=int(args.dram == "ddr4"), host_extra_ns=args.host_extra_ns,
                force_cross=int(args.force_cross))
    return plan, text


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlir", required=True, type=Path, help="input from emit_model_mlir.py")
    parser.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--seq-len", required=True, type=int)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--channels", type=int, choices=(2, 4, 8, 16), default=4)
    parser.add_argument("--dram", choices=("ddr4", "ddr5"), default="ddr5")
    parser.add_argument("--host-extra-ns", type=int, default=0)
    parser.add_argument("--force-cross", action="store_true",
                        help="ablation only: force a symmetric isolated channel split")
    parser.add_argument("--output", type=Path, help="also save the stdout JSON to this file")
    parser.add_argument("--header", type=Path, help="write ACE_PLAN_* integer constants for C")
    parser.add_argument("--opt-mlir", type=Path, help="save the same optimized IR for LLVM lowering")
    args = parser.parse_args()
    if min(args.batch, args.seq_len, args.layers) <= 0 or args.host_extra_ns < 0:
        parser.error("batch, seq-len, and layers must be positive, host-extra-ns nonnegative")
    try:
        plan, mlir = compile_plan(args)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    data = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if args.output:
        write(args.output, data)
    if args.opt_mlir:
        write(args.opt_mlir, mlir)
    if args.header:
        defines = "".join(f"#define ACE_PLAN_{key.upper()} {value}\n"
                          for key, value in sorted(plan.items()))
        write(args.header, "#ifndef ACE_DENSE_PLAN_H\n#define ACE_DENSE_PLAN_H\n" +
              defines + "#endif\n")
    print(data, end="")


if __name__ == "__main__":
    main()
