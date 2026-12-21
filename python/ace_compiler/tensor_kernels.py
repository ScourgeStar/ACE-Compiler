"""ACE Prefill kernels for a row group of tensor-parallel workers."""

from pathlib import Path
import tempfile

from .pipeline import _compile_prefill_variant, _emit_tail_func


_ROWS = (16, 32, 64)
_QKV = ("q", "k", "v")
_COLUMNS = (*_QKV, "gate", "up")
_PARTIALS = ("o", "down")


def validate_tensor_grid(cfg: dict, tp: int) -> None:
    """Reject shards that split a GQA group or a VNNI2 output panel."""
    if type(tp) is not int or tp not in (2, 4):
        raise ValueError("tensor parallelism requires 2 or 4 shards")
    q, kv, h = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    if (kv <= 0 or kv % tp or q < kv or q % kv or h <= 0 or h % 2
            or q * h != cfg["hidden_size"]):
        raise ValueError("tensor parallelism requires whole GQA groups on each shard")
    if any(w <= 0 or w % (32 * tp)
           for w in (cfg["hidden_size"], kv * h, cfg["intermediate_size"])):
        raise ValueError("D, KV and FFN widths per tensor shard must be divisible by 32")


def _tensor_funcs(cfg, m, plan, tp):
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    prefix = f"tensor_m{m}"
    # All workers use the same code. The runtime selects their bias/weight
    # windows, then reduces the full-width O/Down outputs before adding Res.
    funcs = []
    for name, n in zip(_COLUMNS, (d, kv, kv, f, f)):
        funcs.append(_emit_tail_func(
            f"{prefix}_{name}_proj", m, n // tp, d, plan,
            has_bias=cfg["qkv_bias"] and name in _QKV, is_kv_proj=name == "v"))
    for name, k in zip(_PARTIALS, (d, f)):
        funcs.append(_emit_tail_func(
            f"{prefix}_{name}_proj", m, d, k // tp, plan, panel_k=k))
    return funcs


def _tensor_header(qkv_bias):
    lines = ["#pragma once", '#include "ace/Runtime/ace_tensor.h"']
    for m in _ROWS:
        prefix = f"tensor_m{m}"
        for name in (*_COLUMNS, *_PARTIALS):
            args = "const uint16_t *, const uint16_t *, float *, const uint16_t *"
            if name in _QKV and qkv_bias:
                args += ", const float *"
            if name == "v":
                args += ", uint16_t *"
            lines.append(f"extern void {prefix}_{name}_proj({args});")
        lines.extend([f"static const ace_tensor_kernels_t ace_{prefix} = {{",
                      "    .projections = {"])
        for name in _COLUMNS:
            suffix = ""
            if name in _QKV:
                suffix = "_bias" if qkv_bias else "_nobias"
            lines.append(f"        .{name}_proj{suffix} = {prefix}_{name}_proj,")
        lines.append("    },")
        for name in _PARTIALS:
            lines.append(f"    .{name}_partial = {prefix}_{name}_proj,")
        lines.append("};")
    return "\n".join(lines) + "\n"


def compile_tensor_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict,
                           tp: int) -> list[Path]:
    """Build all padded row sizes for one compile-time tensor degree."""
    validate_tensor_grid(cfg, tp)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        objs = []
        for m in _ROWS:
            prefix = f"tensor_m{m}"
            funcs = _tensor_funcs(cfg, m, plan, tp)
            objs.append(_compile_prefill_variant(build, prefix, funcs, ace_opt, plan, prefix))
        header = build / "tensor_kernels.h"
        header.write_text(_tensor_header(cfg["qkv_bias"]), encoding="utf-8")
        for file in (*objs, header):
            file.replace(out / file.name)
        return [out / obj.name for obj in objs]
