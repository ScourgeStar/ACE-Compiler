#!/usr/bin/env python3
"""Export headerless little-endian BF16 weights for the tiny cross-request test.

With --model DIR, read a Hugging Face Llama config and model.safetensors.
Without it, generate deterministic test inputs. All projection matrices are
transposed from [N, K] to row-major [K, N]. The LM head reuses the embedding.
"""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


CONFIG = Path(__file__).resolve().parents[2] / "models" / "llama-tiny-cross.json"
EMBED = "model.embed_tokens.weight"


def tensor_specs(cfg):
    """Yield (checkpoint name, source shape, transpose) in the guest ABI order."""
    d = cfg["hidden_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    inter = cfg["intermediate_size"]
    yield EMBED, (cfg["vocab_size"], d), False
    yield "model.norm.weight", (d,), False
    for layer in range(cfg["num_hidden_layers"]):
        base = f"model.layers.{layer}."
        yield base + "input_layernorm.weight", (d,), False
        yield base + "post_attention_layernorm.weight", (d,), False
        for proj, n in (("q", d), ("k", kv), ("v", kv), ("o", d)):
            yield base + f"self_attn.{proj}_proj.weight", (n, d), True
        for proj, n, k in (("gate", inter, d), ("up", inter, d), ("down", d, inter)):
            yield base + f"mlp.{proj}_proj.weight", (n, k), True


def checkpoint(model, cfg, specs):
    actual = json.loads((model / "config.json").read_text(encoding="utf-8"))
    # Hugging Face infers head_dim and omits some default attributes.
    for field, default in (("head_dim", actual["hidden_size"] // actual["num_attention_heads"]),
                           ("attention_bias", False), ("mlp_bias", False), ("qkv_bias", False),
                           ("num_local_experts", 1), ("num_experts_per_tok", 1)):
        actual.setdefault(field, default)
    for key, expected in cfg.items():
        if key != "model_name" and actual.get(key) != expected:
            raise ValueError(f"Expected {key}={expected!r}, got {actual.get(key)!r}")

    raw = (model / "model.safetensors").read_bytes()
    size = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:8 + size])
    header.pop("__metadata__", None)
    payload = raw[8 + size:]
    shapes = {name: list(shape) for name, shape, _ in specs}
    if "lm_head.weight" in header:
        shapes["lm_head.weight"] = shapes[EMBED]
    if set(header) != set(shapes):
        raise ValueError(f"Unexpected or missing tensors: {sorted(set(header) ^ set(shapes))}")
    tensors = {}
    cursor = 0
    for name in sorted(header, key=lambda key: header[key]["data_offsets"][0]):
        desc = header[name]
        if desc["dtype"] != "BF16" or desc["shape"] != shapes[name]:
            raise ValueError(f"{name}: expected BF16 {shapes[name]}, got {desc}")
        start, end = desc["data_offsets"]
        if start != cursor or end - start != 2 * math.prod(shapes[name]) or end > len(payload):
            raise ValueError(f"{name}: invalid data offsets")
        tensors[name] = payload[start:end]
        cursor = end
    if cursor != len(payload):
        raise ValueError("Unaccounted safetensors payload")
    if "lm_head.weight" in tensors and tensors["lm_head.weight"] != tensors[EMBED]:
        raise ValueError("Expected tied embedding and LM head")
    return tensors


def synthetic(name, shape):
    # Each tensor has its own deterministic byte stream. These small dyadic
    # values are exactly representable in BF16. Lower embedding and V/O scales
    # limit both residual copying and repetition from shared attention context.
    small = name == EMBED or name.endswith((".v_proj.weight", ".o_proj.weight"))

    def value(byte):
        if len(shape) == 1:
            return 1 + ((byte & 15) - 8) / 128
        return (2 * (byte & 63) - 63) * (1 if small else 3) / 2048

    lut = [struct.pack("<f", value(i))[2:] for i in range(256)]
    stream = hashlib.shake_256(("ace-tiny-v1/" + name).encode()).digest(math.prod(shape))
    return b"".join(lut[i] for i in stream)


def transpose_bf16(data, n, k):
    # Preserve both bytes of each BF16 word, including on a big-endian host.
    out = bytearray(len(data))
    for col in range(k):
        for lane in (0, 1):
            start = 2 * col * n + lane
            out[start:start + 2 * n:2] = data[2 * col + lane::2 * k]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    specs = list(tensor_specs(cfg))
    weights = checkpoint(args.model, cfg, specs) if args.model else None
    output = bytearray()
    for name, shape, transpose in specs:
        data = weights[name] if weights is not None else synthetic(name, shape)
        output.extend(transpose_bf16(data, *shape) if transpose else data)
    if len(output) != 1_312_000:
        raise ValueError(f"Unexpected tiny model ABI size: {len(output)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    print(f"source={args.model or 'synthetic'} output={args.output} bytes={len(output)} "
          f"sha256={hashlib.sha256(output).hexdigest()}")


if __name__ == "__main__":
    main()
