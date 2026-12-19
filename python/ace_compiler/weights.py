"""Dense Llama/Qwen2 model configuration and little-endian BF16 export.

The stream has no header. Embeddings and an optional untied output head stay
in [vocab, hidden] order. Each projection is converted from Hugging Face
[output, input] to row-major [input, output]. See _specs for the exact ABI.
"""

import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile


_EMBED = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"
_DIMS = ("hidden_size", "num_hidden_layers", "num_attention_heads",
         "intermediate_size", "vocab_size", "max_position_embeddings")
# At most 4 MiB of BF16 per block. This is also the fixed block size of
# the synthetic stream, so changing it would change large synthetic models.
_BLOCK_WORDS = 1 << 21


def normalize_config(cfg: dict) -> dict:
    """Validate model semantics, filling HF defaults without changing the input."""
    if not isinstance(cfg, dict) or cfg.get("model_type") not in ("llama", "qwen2"):
        raise ValueError("Expected a dense llama or qwen2 configuration")
    c = dict(cfg)
    for field in _DIMS:
        if type(c.get(field)) is not int or c[field] <= 0:
            raise ValueError(f"Expected a positive integer for {field}")
    heads, d = c["num_attention_heads"], c["hidden_size"]
    c.setdefault("num_key_value_heads", heads)
    c.setdefault("head_dim", d // heads)
    for field in ("num_key_value_heads", "head_dim"):
        if type(c[field]) is not int or c[field] <= 0:
            raise ValueError(f"Expected a positive integer for {field}")
    if d != heads * c["head_dim"] or c["head_dim"] % 2 or heads % c["num_key_value_heads"]:
        raise ValueError("Expected hidden_size=Q_heads*head_dim, even head_dim, and integral Q/KV grouping")
    for field in ("num_experts", "num_local_experts", "num_experts_per_tok"):
        if c.get(field, 1) != 1:
            raise ValueError(f"Dense models require {field}=1")
    for field in ("torch_dtype", "dtype"):
        if str(c.get(field, "bfloat16")).lower() not in ("bfloat16", "bf16", "torch.bfloat16"):
            raise ValueError(f"Expected BF16 for {field}")
    c["torch_dtype"] = "bfloat16"
    c.setdefault("hidden_act", "silu")
    if c["hidden_act"] != "silu" or c.get("mlp_bias") or c.get("quantization_config") is not None:
        raise ValueError("Expected unquantized SiLU/SwiGLU with bias-free MLP")
    if (c.get("rope_scaling") is not None or c.get("partial_rotary_factor", 1) != 1
            or c.get("use_sliding_window")):
        raise ValueError("Only unscaled, full-head RoPE and full causal attention are supported")
    theta = 1_000_000.0 if c["model_type"] == "qwen2" else 10_000.0
    for field, default in (("rms_norm_eps", 1e-6), ("rope_theta", theta)):
        v = c.setdefault(field, default)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Expected a finite positive value for {field}")
    # HF Llama attention_bias also adds an O bias, outside the guest ABI.
    if c["model_type"] == "llama" and c.get("attention_bias"):
        raise ValueError("Llama attention_bias includes unsupported O projection bias")
    c.setdefault("qkv_bias", c.get("attention_bias", c["model_type"] == "qwen2"))
    c.setdefault("tie_word_embeddings", False)
    for field in ("qkv_bias", "tie_word_embeddings", "attention_bias", "mlp_bias"):
        if field in c and type(c[field]) is not bool:
            raise ValueError(f"Expected a boolean for {field}")
    c.setdefault("model_name", c["model_type"])
    if not isinstance(c["model_name"], str) or any(ch in c["model_name"] for ch in '"\\\r\n\0'):
        raise ValueError("Invalid model_name for the generated header")
    return c


def _specs(c):
    """Yield checkpoint name, source shape and transpose flag in ABI order."""
    d, f = c["hidden_size"], c["intermediate_size"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    yield _EMBED, (c["vocab_size"], d), False
    yield "model.norm.weight", (d,), False
    if not c["tie_word_embeddings"]:
        yield _HEAD, (c["vocab_size"], d), False
    for i in range(c["num_hidden_layers"]):
        base = f"model.layers.{i}."
        yield base + "input_layernorm.weight", (d,), False
        yield base + "post_attention_layernorm.weight", (d,), False
        qkv = (("q", d), ("k", kv), ("v", kv))
        if c["qkv_bias"]:
            for op, n in qkv:
                yield base + f"self_attn.{op}_proj.bias", (n,), False
        for op, n in (*qkv, ("o", d)):
            yield base + f"self_attn.{op}_proj.weight", (n, d), True
        for op, n, k in (("gate", f, d), ("up", f, d), ("down", d, f)):
            yield base + f"mlp.{op}_proj.weight", (n, k), True


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in safetensors metadata")
    return obj


def _shards(model):
    index = model / "model.safetensors.index.json"
    if not index.exists():
        yield model / "model.safetensors", None
        return
    files = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    mapping = files.get("weight_map") if isinstance(files, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Missing safetensors weight_map")
    grouped = {}
    for name, filename in mapping.items():
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid local shard name: {filename}")
        grouped.setdefault(filename, set()).add(name)
    for filename, names in grouped.items():
        yield model / filename, names


def _checkpoint(model, cfg, specs):
    """Read headers only. Keep file locations so a large model need not fit in RAM."""
    actual = normalize_config(json.loads((model / "config.json").read_text(encoding="utf-8")))
    for field in ("model_type", *_DIMS, "num_key_value_heads", "head_dim", "qkv_bias",
                  "tie_word_embeddings", "rms_norm_eps", "rope_theta"):
        if cfg[field] != actual[field]:
            raise ValueError(f"Checkpoint {field}={actual[field]!r}, expected {cfg[field]!r}")
    shapes = {name: list(shape) for name, shape, _ in specs}
    tensors = {}
    for path, expected in _shards(model):
        with path.open("rb") as src:
            size = int.from_bytes(src.read(8), "little")
            if not 0 < size <= min(100_000_000, path.stat().st_size - 8):
                raise ValueError(f"Invalid safetensors header length in {path.name}")
            header = json.loads(src.read(size), object_pairs_hook=_unique_keys)
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors header in {path.name}")
        header.pop("__metadata__", None)
        if expected is not None and set(header) != expected:
            raise ValueError(f"Index disagrees with {path.name}")
        spans = []
        for name, desc in header.items():
            # Some tied checkpoints store a redundant copy of lm_head.
            shape = shapes.get(_EMBED if name == _HEAD else name)
            if (name in tensors or shape is None or not isinstance(desc, dict)
                    or desc.get("dtype") != "BF16" or desc.get("shape") != shape
                    or any(type(dim) is not int for dim in desc["shape"])):
                raise ValueError(f"Unexpected tensor, dtype or shape: {name}")
            offsets = desc.get("data_offsets")
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(v) is not int for v in offsets)
                    or offsets[1] - offsets[0] != 2 * math.prod(shape)):
                raise ValueError(f"Invalid data offsets: {name}")
            start, end = offsets
            spans.append((start, end))
            tensors[name] = path, 8 + size + start, end - start
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError(f"Overlapping or missing tensor bytes in {path.name}")
            cursor = end
        if 8 + size + cursor != path.stat().st_size:
            raise ValueError(f"Truncated or trailing data in {path.name}")
    missing = shapes.keys() - tensors.keys()
    if missing:
        raise ValueError(f"Missing tensors: {sorted(missing)}")
    if cfg["tie_word_embeddings"] and _HEAD in tensors:
        pairs = zip(_read(tensors[_HEAD]), _read(tensors[_EMBED]), strict=True)
        if any(head != embedding for head, embedding in pairs):
            raise ValueError("Tied LM head differs from embedding")
    return tensors


def _read(location):
    """Stream a contiguous BF16 tensor without loading its shard or mapping it."""
    path, start, size = location
    with path.open("rb") as src:
        src.seek(start)
        while size:
            count = min(size, 2 * _BLOCK_WORDS)
            data = src.read(count)
            if len(data) != count:
                raise ValueError(f"Truncated tensor in {path.name}")
            yield data
            size -= count


def _synthetic(name, shape):
    # Reproduce the original tiny Llama fixture exactly. Biases are small
    # signed values, distinct from RMSNorm scales near one.
    small = name in (_EMBED, _HEAD) or name.endswith((".v_proj.weight", ".o_proj.weight", ".bias"))

    def value(byte):
        if len(shape) == 1 and not name.endswith(".bias"):
            return 1 + ((byte & 15) - 8) / 128
        return (2 * (byte & 63) - 63) * (1 if small else 3) / 2048

    table = [struct.pack("<f", value(i))[2:] for i in range(256)]
    lanes = [bytes(word[i] for word in table) for i in (0, 1)]
    # hashlib's SHAKE digest always starts at offset zero. Preserve the
    # original first block and domain-separate subsequent blocks by offset.
    seed = ("ace-tiny-v1/" + name).encode()
    words = math.prod(shape)
    for first in range(0, words, _BLOCK_WORDS):
        key = seed if not first else seed + b"/" + str(first).encode()
        stream = hashlib.shake_256(key).digest(min(_BLOCK_WORDS, words - first))
        data = bytearray(2 * len(stream))
        for lane in (0, 1):
            data[lane::2] = stream.translate(lanes[lane])
        yield data


def _transpose(dst, blocks, n, k):
    """Scatter contiguous input blocks of [n,k] into the output file as [k,n]."""
    base, first = dst.tell(), 0
    for data in blocks:
        words = len(data) // 2
        # Each stride-k subsequence is part of one output row, even if the
        # input block starts or ends in the middle of a source row.
        for i in range(min(k, words)):
            row, col = divmod(first + i, k)
            if words < n * k:
                dst.seek(base + 2 * (col * n + row))
            part = bytearray(2 * (1 + (words - i - 1) // k))
            for lane in (0, 1):
                part[lane::2] = data[2 * i + lane::2 * k]
            dst.write(part)
        first += words
    if first != n * k:
        raise ValueError("Incomplete transpose input")
    dst.seek(base + 2 * first)


def prepare_weights(cfg: dict, model: Path | None, output: Path) -> None:
    """Export one local HF checkpoint, or deterministic weights when model is None."""
    cfg = normalize_config(cfg)
    specs = list(_specs(cfg))
    output = Path(output)
    tensors = None
    if model is not None:
        model = Path(model)
        tensors = _checkpoint(model, cfg, specs)
        sources = {p.resolve() for p, _, _ in tensors.values()}
        sources.update((model / name).resolve() for name in ("config.json", "model.safetensors.index.json"))
        if output.resolve() in sources:
            raise ValueError("Output would overwrite the source checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete stream, including all scattered transpose rows.
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with tmp:
            for name, shape, transpose in specs:
                blocks = _read(tensors[name]) if tensors is not None else _synthetic(name, shape)
                if transpose:
                    _transpose(tmp, blocks, *shape)
                else:
                    for block in blocks:
                        tmp.write(block)
        Path(tmp.name).replace(output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
