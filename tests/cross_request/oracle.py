#!/usr/bin/env python3
"""Check tiny Llama requests independently with NumPy, using logical row-major KV.

Both files are little endian. Input is the BF16 stream from prepare_weights.py.
Each result is u32 [request_id, P, G, T], P prompt and G greedy u32 IDs,
G x vocab FP32 logits and [layer, K/V, T, kv_dim] BF16, with T=P+G-1.
The reference consumes only the prompt, feeding back its own greedy choices.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


D, FFN, VOCAB = 128, 384, 2048
LAYERS, HQ, HKV, DH = 2, 8, 4, 16
KV = HKV * DH
FREQ = np.array([10000.0 ** (-2 * i / DH) for i in range(DH // 2)], dtype=np.float32)


def bf16(x):
    """Round FP32 to nearest BF16 with ties to even, retaining FP32 storage."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded & 0xFFFF0000).view(np.float32)


class Reader:
    def __init__(self, path):
        self.data = path.read_bytes()
        self.pos = 0

    def read(self, dtype, *shape):
        end = self.pos + math.prod(shape) * np.dtype(dtype).itemsize
        if end > len(self.data):
            raise ValueError(f"truncated input at byte {self.pos}, expected {end} bytes")
        value = np.frombuffer(self.data, dtype, math.prod(shape), self.pos).reshape(shape)
        self.pos = end
        return value

    def bf(self, *shape):
        words = self.read("<u2", *shape)
        x = (words.astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite BF16 array ending at byte {self.pos}")
        return x


def load_weights(path):
    r = Reader(path)
    table, norm = r.bf(VOCAB, D), r.bf(D)
    layers = []
    for _ in range(LAYERS):
        layers.append(dict(attn_norm=r.bf(D), ffn_norm=r.bf(D), q=r.bf(D, D),
                           k=r.bf(D, KV), v=r.bf(D, KV), o=r.bf(D, D),
                           gate=r.bf(D, FFN), up=r.bf(D, FFN), down=r.bf(FFN, D)))
    if r.pos != len(r.data):
        raise ValueError("unexpected trailing weights")
    return table, norm, layers


def ordered_sum(x, axis):
    # Keep FP32 reduction order reproducible across NumPy/BLAS implementations.
    return np.add.accumulate(x, axis=axis, dtype=np.float32).take(-1, axis=axis)


def rms(x, weight):
    inv = 1.0 / np.sqrt(ordered_sum(x * x, 1)[:, None] / D + 1e-6)
    return bf16(x * inv * weight)


def linear(x, w, prefill=False, residual=None):
    # ACE accumulates pairs and pre-seeds O and Down with their residual.
    # The scalar Decode path adds the residual after the GEMV.
    out = np.zeros((len(x), w.shape[1]), dtype=np.float32)
    if prefill:
        if residual is not None:
            out[:] = residual
        for k in range(0, len(w), 2):
            out += x[:, k:k+1] * w[k] + x[:, k+1:k+2] * w[k+1]
    else:
        for k in range(len(w)):
            out += x[:, k:k+1] * w[k]
        if residual is not None:
            out += residual
    return out


def rotary(x, start):
    positions = np.arange(start, start + len(x), dtype=np.float32)
    angle = positions[:, None, None] * FREQ
    cs = np.cos(angle.astype(np.float64)).astype(np.float32)
    sn = np.sin(angle.astype(np.float64)).astype(np.float32)
    a, b = np.split(x.reshape(len(x), -1, DH), 2, axis=-1)
    return np.concatenate((a * cs - b * sn, b * cs + a * sn), axis=-1)


def attention(q, cache, start, prefill):
    if not prefill:
        q = bf16(q)
    result = np.empty_like(q)
    group = HQ // HKV
    for row, query in enumerate(q):
        length = start + row + 1
        k, v = cache[:, :length].reshape(2, length, HKV, DH)
        scores = ordered_sum(query * np.repeat(k, group, axis=1), -1) / math.sqrt(DH)
        exp = np.exp((scores - scores.max(axis=0)).astype(np.float64)).astype(np.float32)
        prob = exp * (1.0 / ordered_sum(exp, 0))
        if not prefill:
            prob = bf16(prob)
        result[row] = ordered_sum(prob[..., None] * np.repeat(v, group, axis=1), 0)
    return bf16(result.reshape(len(q), D))


def forward(weights, prompt, generated):
    table, norm, layers = weights
    total = len(prompt) + generated - 1
    cache = np.empty((LAYERS, 2, total, KV), dtype=np.float32)
    logits = np.empty((generated, VOCAB), dtype=np.float32)
    tokens = np.empty(generated, dtype=np.uint32)
    start = 0
    for step in range(generated):
        prefill = step == 0
        x = table[prompt if prefill else tokens[step-1:step]]
        end = start + len(x)
        for layer, w in enumerate(layers):
            z = rms(x, w["attn_norm"])
            q = rotary(linear(z, w["q"], prefill), start)
            k = rotary(linear(z, w["k"], prefill), start)
            cache[layer, 0, start:end] = bf16(k.reshape(len(x), KV))
            cache[layer, 1, start:end] = bf16(linear(z, w["v"], prefill))
            attn = attention(q, cache[layer], start, prefill)
            x = linear(attn, w["o"], prefill, x)
            z = rms(x, w["ffn_norm"])
            gate = linear(z, w["gate"], prefill)
            up = linear(z, w["up"], prefill)
            exp = np.exp(-gate.astype(np.float64)).astype(np.float32)
            x = linear(bf16((gate / (1.0 + exp)) * up), w["down"], prefill, x)
        logits[step] = linear(rms(x[-1:], norm), table.T)[0]
        tokens[step] = logits[step].argmax()
        start = end
    return tokens, logits, cache


def check(weights, path, atol):
    r = Reader(path)
    seen, records = set(), []
    while r.pos < len(r.data):
        rid, p, g, t = map(int, r.read("<u4", 4))
        if rid in seen or not p or not g or t != p + g - 1:
            raise ValueError(f"invalid request header {(rid, p, g, t)}")
        seen.add(rid)
        prompt, actual = r.read("<u4", p), r.read("<u4", g)
        logits = r.read("<f4", g, VOCAB)
        cache = r.bf(LAYERS, 2, t, KV)
        if np.any(prompt >= VOCAB) or np.any(actual >= VOCAB) or not np.isfinite(logits).all():
            raise ValueError(f"invalid token ID or non-finite logits in request {rid}")
        expected, ref_logits, ref_cache = forward(weights, prompt, g)
        if not np.isfinite(ref_logits).all() or not np.isfinite(ref_cache).all():
            raise ValueError(f"non-finite reference output in request {rid}")
        logit_err = np.abs(logits - ref_logits)
        kv_err = np.abs(cache - ref_cache)
        wrong = (actual != expected) | (actual != logits.argmax(axis=1))
        worst = max(float(logit_err.max()), float(kv_err.max()))
        records.append(dict(request_id=rid, prompt_length=p, generated=g, valid_kv=t,
                            token_ids=actual.tolist(),
                            logits_checked=logits.size, kv_checked=cache.size,
                            max_abs_logits=float(logit_err.max()), max_abs_kv=float(kv_err.max()),
                            max_abs_k=float(kv_err[:, 0].max()), max_abs_v=float(kv_err[:, 1].max()),
                            greedy_match=not wrong.any(), mismatched_steps=np.flatnonzero(wrong).tolist(),
                            passed=bool(not wrong.any() and worst <= atol)))
    if not records:
        raise ValueError("empty result file")
    return dict(passed=all(row["passed"] for row in records), atol=atol, requests=records,
                greedy_match=all(row["greedy_match"] for row in records),
                max_abs_logits=max(row["max_abs_logits"] for row in records),
                max_abs_kv=max(row["max_abs_kv"] for row in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1e-2)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.atol) or args.atol < 0:
            raise ValueError("--atol must be finite and nonnegative")
        result = check(load_weights(args.weights), args.actual, args.atol)
    except (OSError, ValueError) as exc:
        result = dict(passed=False, error=str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
