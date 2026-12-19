#!/usr/bin/env python3
"""Check the resident BF16 tensor lower bound for dense GQA decoders."""

import argparse
import json
from pathlib import Path


QWEN_MODEL = Path(__file__).resolve().parents[2] / "models/qwen2.5-7b.json"


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def check_capacity(model, *, batch, context_tokens, generated_tokens,
                   resident_layers, budget_bytes, channels, pim_channels,
                   execution):
    """Check only projection weights and KV. Never certify actual allocation.

    context_tokens is the currently retained length per sequence.
    generated_tokens reserves that many more KV entries per sequence.
    A shared pool permits a common projection copy. Isolated pools keep
    separate host and PIM weights. Each channel has equal capacity.
    """
    if execution not in ("shape_only", "executable"):
        raise ValueError("execution must be shape_only or executable")
    for key, value in (("batch", batch), ("context_tokens", context_tokens),
                       ("resident_layers", resident_layers),
                       ("budget_bytes", budget_bytes), ("channels", channels),
                       ("pim_channels", pim_channels)):
        _integer(key, value)
    _integer("generated_tokens", generated_tokens, 0)
    if pim_channels > channels:
        raise ValueError("PIM channels exceed available channels")
    if model.get("num_local_experts", 1) != 1:
        raise ValueError("only dense projection weights are modeled")
    depth = _integer("num_hidden_layers", model["num_hidden_layers"])
    if resident_layers > depth:
        raise ValueError("resident layer count exceeds model depth")
    d = _integer("hidden_size", model["hidden_size"])
    width = _integer("intermediate_size", model["intermediate_size"])
    head_dim = _integer("head_dim", model["head_dim"])
    hq = _integer("num_attention_heads", model["num_attention_heads"])
    hkv = _integer("num_key_value_heads", model["num_key_value_heads"])
    if hq % hkv:
        raise ValueError("query heads must be divisible by KV heads")

    # BF16 Q/O, K/V and gated FFN gate/up/down. Weights are common to
    # all sequences. K and V use the number of KV heads, not query heads.
    weights = 2 * resident_layers * d * (
        2 * hq * head_dim + 2 * hkv * head_dim + 3 * width)
    kv_step = 2 * 2 * resident_layers * batch * hkv * head_dim
    kv = kv_step * (context_tokens + generated_tokens)
    shared = channels == pim_channels
    pim_budget = budget_bytes * pim_channels // channels
    host_budget = budget_bytes - pim_budget
    host_copy = 0 if shared else weights
    pim_short = max(0, weights + kv - pim_budget)
    host_short = max(0, host_copy - host_budget)
    if execution == "executable" and (pim_short or host_short):
        raise MemoryError(f"resident BF16 shortfall in bytes: "
                          f"PIM {pim_short}, host {host_short}")
    return {
        "execution": execution,
        "actual_residency_verified": False,
        "batch": batch,
        "context_tokens": context_tokens,
        "generated_tokens": generated_tokens,
        "resident_layers": resident_layers,
        "model_layers": depth,
        "placement": "shared_ddr" if shared else "isolated_ch",
        "channels": channels,
        "pim_channels": pim_channels,
        "budget_bytes": budget_bytes,
        "pim_budget_bytes": pim_budget,
        "additional_host_pool_bytes": host_budget,
        "projection_bf16_bytes": weights,
        "additional_host_weight_bytes": host_copy,
        "kv_per_step_bytes": kv_step,
        "resident_kv_bytes": kv,
        "pim_minimum_bytes": weights + kv,
        "pim_shortfall_bytes": pim_short,
        "host_shortfall_bytes": host_short,
        "lower_bound_fits": pim_short == 0 and host_short == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=QWEN_MODEL)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--context-tokens", type=int, required=True)
    parser.add_argument("--generated-tokens", type=int, default=0,
                        help="additional KV entries per sequence")
    parser.add_argument("--resident-layers", type=int, required=True)
    parser.add_argument("--budget-bytes", type=int, required=True)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--pim-channels", type=int, required=True)
    parser.add_argument("--execution", choices=["shape_only", "executable"],
                        required=True)
    args = vars(parser.parse_args())
    model = json.loads(args.pop("model").read_text())
    try:
        print(json.dumps(check_capacity(model, **args), indent=2))
    except (ValueError, MemoryError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
