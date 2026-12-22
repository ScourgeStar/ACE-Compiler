#!/usr/bin/env python3
"""Independent NumPy reference for decoupled Attn-TP + FFN-TP (e.g., 2x4 + 1x8).

Shares the exact little-endian reader and deterministic FP32 accumulation
semantics with tests/framework/oracle.py while keeping oracle.py untouched for
P5 provenance audits.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_request.oracle import bf16, linear
from framework.oracle import Reference, check, project


def output_projection_k(x, weight, prefill, residual, tp):
    """Logical row-major K splits (tp in {1, 2, 4, 8}) in exact shard order."""
    if not prefill or tp == 1:
        return linear(x, weight, prefill, residual)
    width = len(weight) // tp
    if tp not in (2, 4, 8) or width * tp != len(weight) or width % 2:
        raise ValueError("invalid BF16 pair split")
    result = np.zeros_like(residual)
    for start in range(0, len(weight), width):
        local = np.zeros_like(residual)
        for k in range(start, start + width, 2):
            local += x[:, k:k+1] * weight[k] + x[:, k+1:k+2] * weight[k+1]
        result += local
    return result + residual


class HybridReference(Reference):
    def __init__(self, cfg, weights, tensor_parallel=1, ffn_tensor_parallel=None):
        super().__init__(cfg, weights, tensor_parallel=tensor_parallel)
        self.ffn_tp = tensor_parallel if ffn_tensor_parallel is None else ffn_tensor_parallel

    def forward(self, prompt, generated):
        total = len(prompt) + generated - 1
        cache = np.empty((self.depth, 2, total, self.kv), dtype=np.float32)
        logits = np.empty((generated, self.vocab), dtype=np.float32)
        tokens = np.empty(generated, dtype=np.uint32)
        start = 0
        for step in range(generated):
            prefill = step == 0
            x = self.embedding[prompt if prefill else tokens[step-1:step]]
            end = start + len(x)
            for layer, w in enumerate(self.layers):
                z = self.rms(x, w["attn_norm"])
                q = self.rotary(project(z, w, "q", prefill), start)
                k = self.rotary(project(z, w, "k", prefill), start)
                cache[layer, 0, start:end] = bf16(k.reshape(len(x), self.kv))
                cache[layer, 1, start:end] = bf16(project(z, w, "v", prefill))
                attn = self.attention(q, cache[layer], start, prefill)
                x = output_projection_k(attn, w["o"], prefill, x, self.tp)
                z = self.rms(x, w["ffn_norm"])
                gate = linear(z, w["gate"], prefill)
                up = linear(z, w["up"], prefill)
                exp = np.exp(-gate.astype(np.float64)).astype(np.float32)
                x = output_projection_k(bf16((gate / (1.0 + exp)) * up), w["down"], prefill, x, self.ffn_tp)
            logits[step] = linear(self.rms(x[-1:], self.final_norm), self.head.T)[0]
            tokens[step] = logits[step].argmax()
            start = end
        return tokens, logits, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--tensor-parallel", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--ffn-tensor-parallel", type=int, choices=(1, 2, 4, 8), default=None)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.atol) or args.atol < 0:
            raise ValueError("--atol must be finite and nonnegative")
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        ffn_tp = args.tensor_parallel if args.ffn_tensor_parallel is None else args.ffn_tensor_parallel
        model = HybridReference(cfg, args.weights, args.tensor_parallel, ffn_tp)
        result = check(model, args.actual, args.atol)
        if args.tensor_parallel > 1 or ffn_tp > 1:
            result["tensor_parallel"] = args.tensor_parallel
            result["ffn_tensor_parallel"] = ffn_tp
            model.tp = 1
            model.ffn_tp = 1
            result["unsplit_reference"] = check(model, args.actual, args.atol)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result = dict(passed=False, error=str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
