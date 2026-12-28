#!/usr/bin/env python3
"""Frontend-agnostic HuggingFace config -> standard MLIR `linalg` primitive emitter.

Follows the LLVM/MLIR + LIBXSMM (TPP) compilation paradigm:
  - No monolithic language frontend is built from scratch.
  - Reads any standard Transformer `config.json` (Qwen2.5-7B, Llama-3-8B,
    Mixtral-8x7B, or scaled verification configs) and emits:
      1) Standard `linalg.matmul` MLIR covering all 7 per-layer Transformer
         projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
         `up_proj`, `down_proj`) with exact Qwen2/Mixtral bias, residual,
         and fused V-cache PIM layout (`TCVTROWPS2BF16L/H + VORPS`) annotations.
      2) A C ABI header (`<prefix>_kernels.h`) binding compiled AOT ACEv1
         primitives (`lib<prefix>_ace_kernels.a`) to `libace_hetero_rt.a`.
"""

import argparse
import json
from pathlib import Path


def tile_geometry(m: int, n: int, *, force_nb: int | None = None) -> tuple[int, int]:
    """Select ACE v1.15 Palette-2 8-tile (T0..T7) geometry (mb, nb)."""
    if force_nb == 2:
        if m % 16 == 0 and n % 32 == 0 and 1 <= (m // 16) <= 4:
            return m // 16, 2
        raise ValueError(f"Unsupported ACE nb=2 tile shape M={m}, N={n}")
    if m % 64 == 0 and n % 32 == 0:
        return 4, 2
    if m % 32 == 0 and n % 64 == 0:
        return 2, 4
    if m % 16 == 0 and n % 128 == 0:
        return 1, 8
    raise ValueError(f"Unsupported ACE tile shape M={m}, N={n}")


def emit_kernel_func(
    name: str,
    m: int,
    n: int,
    k: int,
    *,
    has_bias: bool = False,
    has_residual: bool = False,
    is_kv_proj: bool = False,
    force_nb: int | None = None,
    lowering_attrs: dict | None = None,
) -> str:
    mb, nb = tile_geometry(m, n, force_nb=force_nb)
    n_tile = nb * 16
    assert n % n_tile == 0 and k % 2 == 0
    n_panels = n // n_tile
    k_pairs = k // 2

    args = [
        f"%A: memref<{m}x{k}xbf16>",
        f"%B_unused: memref<{k}x{n}xbf16>",
        f"%C: memref<{m}x{n}xf32>",
        f"%W_vnni: memref<{n_panels}x{k_pairs}x{nb}x32xbf16> {{ace.weights_vnni2}}",
    ]
    if has_bias:
        args.append(f"%Bias: memref<{n}xf32> {{ace.bias}}")
    if has_residual:
        args.append(f"%Res: memref<{m}x{n}xf32> {{ace.residual}}")
    if is_kv_proj:
        args.append(f"%KV_pim: memref<{m * n}xbf16> {{ace.kv_out}}")

    attrs = [
        "ace.layer_id = 0 : i32",
        "ace.force_cpu_ace",
        f"ace.tile_m_blocks = {mb} : i32",
        f"ace.tile_n_blocks = {nb} : i32",
    ]
    if is_kv_proj:
        attrs.insert(0, "ace.kv_proj")
    if lowering_attrs:
        if lowering_attrs.get("k_block") is not None:
            attrs.append(f"ace.k_block = {int(lowering_attrs['k_block'])} : i64")
        if lowering_attrs.get("n_block") is not None:
            attrs.append(f"ace.n_block = {int(lowering_attrs['n_block'])} : i64")
        for key in ("anti_alias_pad", "snake_order", "tile_transpose_pack"):
            if key in lowering_attrs:
                attrs.append(f"ace.{key} = {'true' if lowering_attrs[key] else 'false'}")

    arg_str = ",\n      ".join(args)
    attr_str = ", ".join(attrs)
    return f"""  func.func @{name}(
      {arg_str}) {{
    linalg.matmul {{{attr_str}}}
      ins(%A, %B_unused : memref<{m}x{k}xbf16>, memref<{k}x{n}xbf16>)
      outs(%C : memref<{m}x{n}xf32>)
    return
  }}
"""


def emit_header(cfg: dict, prefix: str, m: int) -> str:
    d = int(cfg["hidden_size"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    dh = int(cfg.get("head_dim", d // hq))
    kv_d = hkv * dh
    inter = int(cfg["intermediate_size"])
    layers = int(cfg["num_hidden_layers"])
    qkv_bias = 1 if cfg.get("qkv_bias", True) else 0
    experts = int(cfg.get("num_local_experts", 1))
    top_k = int(cfg.get("num_experts_per_tok", 1))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 1000000.0))

    bias_arg = ", const float *bias" if qkv_bias else ""
    guard = f"ACE_MODEL_{prefix.upper()}_KERNELS_H"
    return f"""#ifndef {guard}
#define {guard}

#include <stdint.h>
#include "ace/Runtime/ace_hetero_runtime.h"

#ifdef __cplusplus
extern "C" {{
#endif

#define ACE_MODEL_NAME          "{cfg.get('model_name', prefix)}"
#define ACE_MODEL_CHUNK_M       {m}
#define ACE_MODEL_HIDDEN_SIZE   {d}
#define ACE_MODEL_NUM_Q_HEADS   {hq}
#define ACE_MODEL_NUM_KV_HEADS  {hkv}
#define ACE_MODEL_HEAD_DIM      {dh}
#define ACE_MODEL_KV_DIM        {kv_d}
#define ACE_MODEL_INTER_SIZE    {inter}
#define ACE_MODEL_NUM_LAYERS    {layers}
#define ACE_MODEL_HAS_QKV_BIAS  {qkv_bias}
#define ACE_MODEL_NUM_EXPERTS   {experts}
#define ACE_MODEL_TOP_K         {top_k}
#define ACE_MODEL_RMS_EPS       {eps:.9e}f
#define ACE_MODEL_ROPE_THETA    {theta:.9e}f

/* MLIR-compiled AOT x86 ACEv1 Transformer Primitives (LIBXSMM/TPP paradigm) */
extern void {prefix}_q_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg});
extern void {prefix}_k_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg});
extern void {prefix}_v_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg}, uint16_t *V_pim);
extern void {prefix}_o_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni, const float *Res);
extern void {prefix}_gate_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni);
extern void {prefix}_up_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni);
extern void {prefix}_down_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni, const float *Res);

static inline ace_model_config_t {prefix}_get_model_config(void) {{
    ace_model_config_t c;
    c.hidden_size = ACE_MODEL_HIDDEN_SIZE;
    c.num_q_heads = ACE_MODEL_NUM_Q_HEADS;
    c.num_kv_heads = ACE_MODEL_NUM_KV_HEADS;
    c.head_dim = ACE_MODEL_HEAD_DIM;
    c.intermediate_size = ACE_MODEL_INTER_SIZE;
    c.num_layers = ACE_MODEL_NUM_LAYERS;
    c.chunk_m = ACE_MODEL_CHUNK_M;
    c.has_qkv_bias = ACE_MODEL_HAS_QKV_BIAS;
    c.rms_norm_eps = ACE_MODEL_RMS_EPS;
    c.rope_theta = ACE_MODEL_ROPE_THETA;
    return c;
}}

static inline ace_layer_kernel_table_t {prefix}_get_kernel_table(void) {{
    ace_layer_kernel_table_t t;
    t.q_proj_bias = {"&" + prefix + "_q_proj" if qkv_bias else "NULL"};
    t.k_proj_bias = {"&" + prefix + "_k_proj" if qkv_bias else "NULL"};
    t.v_proj_bias = {"&" + prefix + "_v_proj" if qkv_bias else "NULL"};
    t.q_proj_nobias = {"NULL" if qkv_bias else "&" + prefix + "_q_proj"};
    t.k_proj_nobias = {"NULL" if qkv_bias else "&" + prefix + "_k_proj"};
    t.v_proj_nobias = {"NULL" if qkv_bias else "&" + prefix + "_v_proj"};
    t.o_proj_res = &{prefix}_o_proj;
    t.gate_proj = &{prefix}_gate_proj;
    t.up_proj = &{prefix}_up_proj;
    t.down_proj_res = &{prefix}_down_proj;
    return t;
}}

#ifdef __cplusplus
}}
#endif

#endif /* {guard} */
"""


def main():
    ap = argparse.ArgumentParser(description="Emit standard linalg MLIR Transformer primitives from model config JSON.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--prefix", default="qwen25")
    ap.add_argument("--chunk-m", type=int, default=64)
    ap.add_argument("--out-mlir", type=Path, required=True)
    ap.add_argument("--out-header", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    d = int(cfg["hidden_size"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    dh = int(cfg.get("head_dim", d // hq))
    q_dim = hq * dh
    kv_dim = hkv * dh
    inter = int(cfg["intermediate_size"])
    qkv_bias = bool(cfg.get("qkv_bias", True))
    m = args.chunk_m
    pfx = args.prefix

    funcs = [
        emit_kernel_func(f"{pfx}_q_proj", m, q_dim, d, has_bias=qkv_bias),
        emit_kernel_func(f"{pfx}_k_proj", m, kv_dim, d, has_bias=qkv_bias),
        # V has NO RoPE -> fuses directly to PIM-native VNNI-2 BF16 via TCVTROWPS2BF16L/H+VORPS!
        emit_kernel_func(f"{pfx}_v_proj", m, kv_dim, d, has_bias=qkv_bias, is_kv_proj=True),
        # O_proj & Down_proj fuse Residual Add in-tile via TILEMOVROW pre-seeding!
        emit_kernel_func(f"{pfx}_o_proj", m, d, q_dim, has_residual=True),
        emit_kernel_func(f"{pfx}_gate_proj", m, inter, d),
        emit_kernel_func(f"{pfx}_up_proj", m, inter, d),
        emit_kernel_func(f"{pfx}_down_proj", m, d, inter, has_residual=True),
    ]

    mlir_text = (
        f"// Auto-generated by emit_model_mlir.py for {cfg.get('model_name', pfx)} "
        f"(M={m}, D={d}, Hq={hq}, Hkv={hkv}, dh={dh}, FFN={inter}, L={cfg['num_hidden_layers']})\n"
        f"module {{\n" + "\n".join(funcs) + "}\n"
    )
    args.out_mlir.parent.mkdir(parents=True, exist_ok=True)
    args.out_header.parent.mkdir(parents=True, exist_ok=True)
    args.out_mlir.write_text(mlir_text, encoding="utf-8")
    args.out_header.write_text(emit_header(cfg, pfx, m), encoding="utf-8")

    total_layer_params = (q_dim + 2 * kv_dim + q_dim) * d + 3 * inter * d
    total_layer_gflops = 2.0 * m * total_layer_params / 1e9
    print(
        f"Emitted {args.out_mlir.name} & {args.out_header.name}: "
        f"7 ACEv1 projections, {total_layer_params/1e6:.2f}M params/layer "
        f"({total_layer_params*2/1e6:.1f} MB BF16), {total_layer_gflops:.2f} GFLOP/layer @ M={m}"
    )


if __name__ == "__main__":
    main()
