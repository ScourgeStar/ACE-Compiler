#!/usr/bin/env python3
"""Independent NumPy reference for dense Llama/Qwen2 request streams.

All weights are BF16. The logical cache is [layer, K/V, token, kv_dim].
The reference sees the prompt once, then feeds back its own greedy token IDs.
No chunk schedule, packed panels or code from the inference runtime are used.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

# Share only the little-endian reader and deterministic numerical primitives
# with the original fixed-shape reference. No fixed dimensions are imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_request.oracle import Reader, bf16, linear, ordered_sum
from framework.mapped_weights import MappedWeights

EAGER_LIMIT = 1 << 30


def project(x, w, name, prefill):
    # The ACE tile is seeded with the bias before accumulating BF16 pairs.
    # The addressed Decode GEMV adds the bias on the host after completion.
    return linear(x, w[name], prefill, w.get(name + "_bias"))


def output_projection(x, weight, prefill, residual, tp):
    """Logical row-major K splits. No packed layout or runtime code is shared."""
    if not prefill or tp == 1:
        return linear(x, weight, prefill, residual)
    width = len(weight) // tp
    if tp not in (2, 4) or width * tp != len(weight) or width % 2:
        raise ValueError("invalid BF16 pair split")
    result = np.zeros_like(residual)
    # Read rows individually to retain the bounded-memory checkpoint reader.
    for start in range(0, len(weight), width):
        local = np.zeros_like(residual)
        for k in range(start, start + width, 2):
            local += x[:, k:k+1] * weight[k] + x[:, k+1:k+2] * weight[k+1]
        result += local
    return result + residual


class Reference:
    def __init__(self, cfg, weights, tensor_parallel=1):
        self.tp = tensor_parallel
        family = cfg["model_type"]
        if family not in ("llama", "qwen2") or cfg.get("num_local_experts", 1) != 1:
            raise ValueError("expected a dense llama or qwen2 config")
        if cfg.get("rope_scaling") or cfg.get("mlp_bias") or cfg.get("hidden_act", "silu") != "silu":
            raise ValueError("expected unscaled RoPE and bias-free SwiGLU")
        d, f = cfg["hidden_size"], cfg["intermediate_size"]
        self.vocab, self.depth = cfg["vocab_size"], cfg["num_hidden_layers"]
        self.hq = cfg["num_attention_heads"]
        self.hkv = cfg.get("num_key_value_heads", self.hq)
        if not all(type(v) is int and v > 0 for v in (d, f, self.vocab, self.depth,
                                                       self.hq, self.hkv)):
            raise ValueError("model dimensions must be positive integers")
        self.dh = cfg.get("head_dim", d // self.hq)
        if (type(self.dh) is not int or self.dh <= 0 or self.dh % 2 or
                self.hq % self.hkv or d % 2 or f % 2):
            raise ValueError("invalid GQA groups or odd BF16 reduction dimension")
        self.kv = self.hkv * self.dh
        q = self.hq * self.dh
        self.max_positions = cfg.get("max_position_embeddings")
        self.eps = np.float32(cfg.get("rms_norm_eps", 1e-6))
        theta = np.float32(cfg.get("rope_theta", 1e6 if family == "qwen2" else 1e4))
        if not np.isfinite([theta, self.eps]).all() or min(theta, self.eps) <= 0:
            raise ValueError("invalid RMSNorm epsilon or RoPE base")
        self.freq = np.array([float(theta) ** (-2 * i / self.dh)
                              for i in range(self.dh // 2)], dtype=np.float32)
        self.scale = np.float32(1) / np.sqrt(np.float32(self.dh))
        bias = cfg.get("qkv_bias", cfg.get("attention_bias", family == "qwen2"))
        tied = cfg.get("tie_word_embeddings", False)
        if type(bias) is not bool or type(tied) is not bool:
            raise ValueError("qkv_bias and tie_word_embeddings must be boolean")

        # Bound the host memory used to expand large BF16 checkpoints.
        # Both readers expose identical FP32 rows to the ordered reductions.
        r = MappedWeights(weights) if weights.stat().st_size > EAGER_LIMIT else Reader(weights)
        self.embedding = r.bf(self.vocab, d)
        self.final_norm = r.bf(d)
        self.head = self.embedding if tied else r.bf(self.vocab, d)
        self.layers = []
        for _ in range(self.depth):
            w = dict(attn_norm=r.bf(d), ffn_norm=r.bf(d))
            if bias:
                w.update(q_bias=r.bf(q), k_bias=r.bf(self.kv), v_bias=r.bf(self.kv))
            w.update(q=r.bf(d, q), k=r.bf(d, self.kv), v=r.bf(d, self.kv),
                     o=r.bf(q, d), gate=r.bf(d, f), up=r.bf(d, f), down=r.bf(f, d))
            self.layers.append(w)
        if r.pos != len(r.data):
            raise ValueError("unexpected trailing weights")

    def rms(self, x, weight):
        mean_sq = ordered_sum(x * x, 1)[:, None] / np.float32(x.shape[1])
        inv = np.float32(1) / np.sqrt(mean_sq + self.eps)
        return bf16(x * inv * weight)

    def rotary(self, x, start):
        pos = np.arange(start, start + len(x), dtype=np.float32)
        angle = (pos[:, None, None] * self.freq).astype(np.float64)
        cs, sn = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
        a, b = np.split(x.reshape(len(x), -1, self.dh), 2, axis=-1)
        return np.concatenate((a * cs - b * sn, b * cs + a * sn), axis=-1)

    def attention(self, q, cache, start, prefill):
        if not prefill:
            q = bf16(q)
        result = np.empty_like(q)
        group = self.hq // self.hkv
        for row, query in enumerate(q):
            length = start + row + 1
            k, v = cache[:, :length].reshape(2, length, self.hkv, self.dh)
            scores = ordered_sum(query * np.repeat(k, group, axis=1), -1) * self.scale
            exp = np.exp((scores - scores.max(axis=0)).astype(np.float64)).astype(np.float32)
            prob = exp * (np.float32(1) / ordered_sum(exp, 0))
            if not prefill:
                prob = bf16(prob)
            result[row] = ordered_sum(prob[..., None] * np.repeat(v, group, axis=1), 0)
        return bf16(result.reshape(len(q), -1))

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
                x = output_projection(attn, w["o"], prefill, x, self.tp)
                z = self.rms(x, w["ffn_norm"])
                gate = linear(z, w["gate"], prefill)
                up = linear(z, w["up"], prefill)
                exp = np.exp(-gate.astype(np.float64)).astype(np.float32)
                x = output_projection(bf16((gate / (1.0 + exp)) * up), w["down"], prefill, x, self.tp)
            logits[step] = linear(self.rms(x[-1:], self.final_norm), self.head.T)[0]
            tokens[step] = logits[step].argmax()
            start = end
        return tokens, logits, cache


def check(model, path, atol):
    r = Reader(path)
    seen, records = set(), []
    while r.pos < len(r.data):
        rid, p, g, t = map(int, r.read("<u4", 4))
        if rid in seen or not p or not g or t != p + g - 1:
            raise ValueError(f"invalid request header {(rid, p, g, t)}")
        if model.max_positions is not None and t > model.max_positions:
            raise ValueError(f"request {rid} exceeds max_position_embeddings")
        seen.add(rid)
        prompt, actual = r.read("<u4", p), r.read("<u4", g)
        logits = r.read("<f4", g, model.vocab)
        cache = r.bf(model.depth, 2, t, model.kv)
        if (np.any(prompt >= model.vocab) or np.any(actual >= model.vocab)
                or not np.isfinite(logits).all()):
            raise ValueError(f"invalid token ID or non-finite logits in request {rid}")
        expected, ref_logits, ref_cache = model.forward(prompt, g)
        if not np.isfinite(ref_logits).all() or not np.isfinite(ref_cache).all():
            raise ValueError(f"non-finite reference output in request {rid}")
        logit_err = np.abs(logits.astype(np.float64) - ref_logits)
        kv_err = np.abs(cache.astype(np.float64) - ref_cache)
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
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--tensor-parallel", type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.atol) or args.atol < 0:
            raise ValueError("--atol must be finite and nonnegative")
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        model = Reference(cfg, args.weights, args.tensor_parallel)
        result = check(model, args.actual, args.atol)
        if args.tensor_parallel > 1:
            result["tensor_parallel"] = args.tensor_parallel
            model.tp = 1
            # The unsplit baseline seeds the residual and accumulates all K
            # pairs in one pass. Report its drift independently of correctness.
            result["unsplit_reference"] = check(model, args.actual, args.atol)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result = dict(passed=False, error=str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
