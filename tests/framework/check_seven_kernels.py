#!/usr/bin/env python3
"""Check all seven compiled Qwen2.5-7B projections for one layer under SDE.

source scripts/env_13950hx.sh
python3 tests/framework/check_seven_kernels.py --bundle DIR [--layer 0]

Each projection gets a deterministic dense input. This probes the kernels
individually, without running attention, a full Transformer layer or Decode.
"""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from qwen7b_reference import EXPORTED, REVISION

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import digest, open_bundle, require
from ace_compiler.weights import _specs

ROWS = 64
LIMIT = 1e-4


def layer_spec(cfg, layer):
    """Locate the consecutive Q/K/V biases and [K,N] matrices in weights.bin."""
    offset = 0
    prefix = f"model.layers.{layer}."
    kernels = {}
    for name, shape, transpose in _specs(cfg):
        if name == prefix + "self_attn.q_proj.bias":
            bias_offset = offset
        if name.startswith(prefix) and transpose:
            kernels[name.split(".")[-2]] = shape
        offset += 2 * math.prod(shape)
    require(list(kernels) == [f"{op}_proj" for op in ("q", "k", "v", "o", "gate", "up", "down")],
            "Unexpected projection order")
    return bias_offset, kernels


def check_v(reference, actual):
    # Independent RNE and [N/32, M/2, 32, 2] indexing from the host's FP32
    # row-major values. The compiled kernel leaves partial sums in C.
    cols = len(reference) // ROWS
    bits = memoryview(reference).cast("B").cast("I")
    mismatches = 0
    for index, word in enumerate(bits):
        row, col = divmod(index, cols)
        expected = (word + 0x7fff + ((word >> 16) & 1)) >> 16
        physical = ((col // 32 * (ROWS // 2) + row // 2) * 32 + col % 32) * 2 + row % 2
        mismatches += actual[physical] != expected
    require(mismatches == 0, f"V panel32: {mismatches} BF16 words differ")
    return dict(layout="panel32", dtype="bf16", rne_word_mismatches=mismatches)


def compare(kernels, reference, actual):
    results = {}
    with reference.open("rb") as ref, actual.open("rb") as sde:
        for name, (n, k) in kernels.items():
            expected = array("f")
            expected.fromfile(ref, ROWS * n)
            values = array("H" if name == "v_proj" else "f")
            values.fromfile(sde, ROWS * n)
            require(all(map(math.isfinite, expected)), f"Non-finite reference for {name}")
            result = dict(k=k, n=n, elements=ROWS * n)
            if name == "v_proj":
                result.update(check_v(expected, values))
            else:
                require(all(map(math.isfinite, values)), f"Non-finite output for {name}")
                error = max(abs(a - b) for a, b in zip(expected, values, strict=True))
                require(error < LIMIT, f"{name}: max absolute error {error}")
                result.update(dtype="fp32", max_abs_error=error)
            results[name] = result
        require(not ref.read(1) and not sde.read(1), "Unexpected trailing outputs")
    return results


def run(bundle, layer):
    require("ACE_SDE" in os.environ, "source scripts/env_13950hx.sh to set ACE_SDE")
    cfg, plan, manifest = open_bundle(bundle)
    require(manifest["source"] == "checkpoint" and manifest["sha256"]["weights.bin"] == EXPORTED,
            "Expected the verified Qwen2.5-7B base checkpoint export")
    require(cfg["num_hidden_layers"] == 28 and cfg["qkv_bias"] and plan["chunk_m"] == ROWS
            and 0 <= layer < 28, "Expected a 64-row 7B bundle and a layer in [0, 27]")
    offset, kernels = layer_spec(cfg, layer)
    sde = os.environ["ACE_SDE"]
    compiler = ["gcc", "-std=c11", "-O2", "-ffp-contract=off", "-DACE_ADDRESSED_PIM",
                "-I", ROOT / "include", "-I", bundle, Path(__file__).with_suffix(".c")]
    runtime = [ROOT / f"runtime/ace_{unit}.c" for unit in ("nn_ops", "scheduler", "doorbell", "kv_pool")]
    args = [bundle / "weights.bin", str(offset)]
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        host, ace = target / "host", target / "ace"
        ref, actual = target / "host.bin", target / "ace.bin"
        subprocess.run([*compiler, "-DACE_HOST_REFERENCE", ROOT / "tools/ace-run/host.c",
                        "-lm", "-o", host], check=True)
        subprocess.run([*compiler, bundle / "model.o", *runtime, "-lm", "-o", ace], check=True)
        subprocess.run([host, *args, ref], check=True)
        subprocess.run([sde, "-future-ag", "--", ace, *args, actual], check=True,
                       stdout=sys.stderr)
        return dict(model="Qwen/Qwen2.5-7B", revision=REVISION, layer=layer,
                    scope="seven independent Prefill projections", rows=ROWS,
                    weights_sha256=EXPORTED, model_o_sha256=digest(bundle / "model.o"),
                    engine="sde64 -future-ag", packing="ace_pack_weight_rm_to_vnni2 (4x2)",
                    inputs="dense xorshift32 seed 1, BF16 activations, FP32 residuals, checkpoint QKV bias",
                    reference="tools/ace-run/host.c BF16 pairs, FP32 accumulation, -ffp-contract=off",
                    fp32_max_abs_error_exclusive=LIMIT, output_sha256=digest(actual),
                    kernels=compare(kernels, ref, actual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.bundle, args.layer), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
