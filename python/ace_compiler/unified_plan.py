"""Unified ACE Prefill/DDR-PIM Decode compiler plan.

This module is deliberately deterministic.  It is the single policy object shared
by the legacy addressed kernel and tensor-prefill variants.  The plan records the
choices that affect code generation, while the MLIR receipt records what ace-opt
actually lowered.
"""
from __future__ import annotations

import hashlib
import json

from .auto_plan import (L2_BUDGET_DIVISOR, normalize_auto_mode,
                        plan_tensor_projections, select_projection_plan)
from .compile_target import CompileTarget


def projection_specs(cfg: dict):
    d = int(cfg["hidden_size"])
    f = int(cfg["intermediate_size"])
    kv = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    if any(n <= 0 or n % 32 for n in (d, kv, f)):
        raise ValueError("addressed ACE kernels require D, KV width and FFN width divisible by 32")
    return (("q", d, d, False), ("k", kv, d, False),
            ("v", kv, d, True), ("o", d, d, False),
            ("gate", f, d, False), ("up", f, d, False),
            ("down", d, f, False))


def _full_layer_projection_plan(cfg: dict, *, l2_bytes: int) -> dict:
    """Use the same per-projection selector as tensor auto planning.

    The addressed M=64 path has one worker.  Keeping the selector here gives
    the full-layer compiler the same L2 budget, anti-alias decision and N-strip
    rule as tensor variants, instead of maintaining a second K-block formula.
    """
    return {
        name: select_projection_plan(name, 64, n, k, active_workers=1,
                                     is_kv_proj=is_kv, l2_bytes=l2_bytes,
                                     mode="auto")
        for name, n, k, is_kv in projection_specs(cfg)
    }


def build_unified_compiler_plan(
    cfg: dict,
    target: CompileTarget,
    placement=None,
    *,
    tensor_parallel: int = 1,
    ffn_tensor_parallel: int | None = None,
    tensor_auto_mode: bool | str | None = None,
) -> dict:
    target.validate_for_cfg(cfg)
    l2_bytes = int(target.l2_bytes)
    projections = _full_layer_projection_plan(cfg, l2_bytes=l2_bytes)
    tensor_variants = None
    if tensor_parallel > 1 and tensor_auto_mode:
        mode = normalize_auto_mode(tensor_auto_mode)
        tensor_variants = plan_tensor_projections(
            cfg, tensor_parallel, ffn_tensor_parallel,
            mode=mode, l2_bytes=l2_bytes)
    snake_enabled = any(spec["k_block"] < spec["local_k"] and spec["local_n"] > 32
                        for spec in projections.values())
    # Keep the common pass option conservative.  Per-projection attrs carry the
    # authoritative K/N choices and are checked against this receipt downstream.
    n_blocks = {int(spec["n_block"]) for spec in projections.values()}
    common_n_block = n_blocks.pop() if len(n_blocks) == 1 else 0
    plan = {
        "version": 2,
        "target": {"addressed_decode": target.addressed_decode,
                   "pipeline_mode": target.pipeline_mode,
                   "prefill_channel_mask": target.prefill_channel_mask,
                   "pim_channel_mask": target.pim_channel_mask,
                   "epoch_staged_kv": target.epoch_staged_kv,
                   "ddr_channels": target.ddr_channels,
                   "l2_bytes": l2_bytes},
        "prefill": {
            "engine": "ace_systolic",
            "fusion": {"kv_epilogue": True, "linear_epilogue": False,
                       "bias_residual_tile": True, "bf16_tcvtrow": True,
                       "relu_in_register": False},
            "blocking": {"k_block_source": "auto_plan.select_projection_plan",
                         "k_block_by_projection": {k: v["k_block"] for k, v in projections.items()},
                         "n_block": common_n_block,
                         "n_block_by_projection": {k: v["n_block"] for k, v in projections.items()},
                         "anti_alias_pad_by_projection": {k: v["anti_alias_pad"] for k, v in projections.items()},
                         "tile_m_blocks": 4, "tile_n_blocks": 2,
                         "anti_alias_pad": any(v["anti_alias_pad"] for v in projections.values()),
                         "tile_transpose_pack": True, "snake_order": snake_enabled,
                         "l2_budget_bytes": l2_bytes,
                         "l2_budget_divisor": L2_BUDGET_DIVISOR,
                         # The MLIR attribute on every matmul is authoritative.
                         # This pass option is only a safe fallback for hand-written ops.
                         "k_block_option_fallback": 512,
                         "per_projection_attrs": True},
            "software_pipeline": {"enabled": True, "k_unroll": 2,
                                  "prefetch_distance": 16,
                                  "double_buffer": True,
                                  "load_compute_interleave": True},
            "projections": projections,
        },
        "decode": {"engine": "ddr_dimm_pim", "linear": "gemv",
                   "attention": ["qk_gemv", "softmax_host", "pv_gemv"],
                   "kv_policy": "epoch_staged",
                   "command_stream": "addressed_one_vector",
                   "critical_path": "max(prefill,pim)+publish_barrier"},
        "scheduler": {"policy": "critical_path_profile",
                      "fallback": "serial_on_profile_mismatch",
                      "placement": placement.get("policy") if isinstance(placement, dict) else None},
    }
    if tensor_variants is not None:
        plan["prefill"]["tensor_variants"] = tensor_variants
    plan["sha256"] = plan_digest(plan)
    return plan


def plan_digest(plan: dict) -> str:
    payload = {key: value for key, value in plan.items() if key != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def pass_options(plan: dict, *, n_block: int | None = None, align_apack: bool = False) -> tuple[str, str, str]:
    """Return ace-opt option strings for tile blocking, fusion and SWP passes."""
    pre = plan.get("prefill", {})
    blk = pre.get("blocking", {})
    swp = pre.get("software_pipeline", {})
    nb = blk.get("n_block", 256) if n_block is None else n_block
    tile = [f"k-block={int(blk.get('k_block_option_fallback', 512))}", f"n-block={int(nb)}",
            f"tile-m-blocks={int(blk.get('tile_m_blocks', 4))}",
            f"tile-n-blocks={int(blk.get('tile_n_blocks', 2))}",
            f"on-demand-pack={'true' if blk.get('tile_transpose_pack', True) else 'false'}",
            f"tile-transpose-pack={'true' if blk.get('tile_transpose_pack', True) else 'false'}",
            f"anti-alias-pad={'true' if blk.get('anti_alias_pad', True) else 'false'}",
            f"snake-order={'true' if blk.get('snake_order', True) else 'false'}"]
    if align_apack:
        tile.append("align-apack=true")
    fusion_cfg = pre.get("fusion", {})
    fusion = ["num-channels=4", "num-banks=16", "pim-granularity=1",
              f"use-tcvtrow={'true' if fusion_cfg.get('bf16_tcvtrow', True) else 'false'}",
              f"fuse-kv-epilogue={'true' if fusion_cfg.get('kv_epilogue', True) else 'false'}",
              f"fuse-linear-epilogue={'true' if fusion_cfg.get('linear_epilogue', False) else 'false'}"]
    sched = [f"sw-pipeline={'true' if swp.get('enabled', True) else 'false'}",
             f"interleave={'true' if swp.get('load_compute_interleave', True) else 'false'}",
             f"k-unroll={int(swp.get('k_unroll', 2))}",
             f"prefetch-dist={int(swp.get('prefetch_distance', 16))}"]
    return (
        "--ace-prefill-tile-blocking=" + " ".join(tile),
        "--ace-kv-layout-fusion=" + " ".join(fusion),
        "--ace-schedule-prefetch=" + " ".join(sched),
    )
