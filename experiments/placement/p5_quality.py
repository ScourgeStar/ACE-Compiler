"""Metrics on complete greedy FP32 logits and BF16 KV captures.

Only compare steps with an identical input history, including the first
divergent token's prediction. Keep raw tensors outside published summaries.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests"), str(ROOT / "tests/framework")]
from ace_compiler.framework import require


def validate(output):
    tokens, logits, cache = output
    n = len(tokens)
    require(tokens.ndim == 1 and n > 0 and logits.ndim == 2 and len(logits) == n
            and logits.shape[1] >= 2 and cache.ndim == 4 and cache.shape[1] == 2
            and cache.shape[2] >= n and min(cache.shape) > 0, "invalid output shape")
    require(np.isfinite(logits).all() and np.isfinite(cache).all(), "non-finite output")
    require(np.array_equal(tokens, logits.argmax(axis=1)), "token is not the greedy choice")


def margins(logits):
    last = np.partition(logits, -2, axis=1)[:, -2:].astype(np.float64)
    return last[:, 1] - last[:, 0]


def max_error(left, right):
    return float(np.max(np.abs(left.astype(np.float64) - right)))


def errors(left, right):
    x = left.astype(np.float64)
    delta = x - right
    base = float(np.linalg.norm(x.ravel()))
    return dict(max_abs_a=float(np.max(np.abs(x))),
                max_abs_b=float(np.max(np.abs(right))),
                mean_abs_error=float(np.mean(np.abs(delta))),
                relative_l2_vs_a=float(np.linalg.norm(delta.ravel())) / base if base else None)


def compare(a, b, prompt_len):
    """Compare reference A and capture B, or two reference reduction orders."""
    validate(a)
    validate(b)
    ta, la, ca = a
    tb, lb, cb = b
    require(la.shape == lb.shape and ca.shape == cb.shape and prompt_len > 0
            and ca.shape[2] == prompt_len + len(ta) - 1, "incompatible outputs")
    diff = np.flatnonzero(ta != tb)
    end = int(diff[0])+1 if len(diff) else len(ta)
    rows = prompt_len + end - 1
    logit_error = np.max(np.abs(la[:end].astype(np.float64) - lb[:end]), axis=1)
    ma, mb = margins(la[:end]), margins(lb[:end])
    # If the perturbation is less than half A's top-two margin, the
    # first choice provably cannot change on that common input.
    stable = ma > 2 * logit_error
    require(np.all(ta[:end][stable] == tb[:end][stable]), "violated margin bound")
    c1, c2 = ca[:, :, :rows], cb[:, :, :rows]
    kv_delta = np.abs(c1.astype(np.float64) - c2)
    kv_error = np.max(kv_delta, axis=(0, 1, 3))
    return dict(generated=len(ta), common_input_steps=end, kv_rows=rows,
                first_different_step_1based=end if len(diff) else None,
                token_match=not len(diff), max_abs_logits=float(logit_error.max()),
                max_abs_kv=float(kv_error.max()), max_abs_k=max_error(c1[:, 0], c2[:, 0]),
                max_abs_v=max_error(c1[:, 1], c2[:, 1]), checked_logits=end*la.shape[1],
                checked_kv=c1.size, margin_certified_steps=int(stable.sum()),
                min_margin_a=float(ma.min()), min_margin_b=float(mb.min()),
                logits=errors(la[:end], lb[:end]), key=errors(c1[:, 0], c2[:, 0]),
                value=errors(c1[:, 1], c2[:, 1]),
                layer_max_abs_kv=np.max(kv_delta, axis=(1, 2, 3)).tolist(),
                # Step 1 includes every Prompt row. Later steps append one row.
                step_max_abs_logits=logit_error.tolist(),
                step_max_abs_kv=[float(kv_error[:prompt_len].max()), *kv_error[prompt_len:].tolist()],
                step_margin_a=ma.tolist(), step_margin_b=mb.tolist())
