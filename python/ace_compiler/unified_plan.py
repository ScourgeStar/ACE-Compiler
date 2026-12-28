"""Unified ACE Prefill/DDR-PIM Decode compiler plan.

This module is deliberately deterministic.  It is the single policy object shared
by the legacy addressed kernel and tensor-prefill variants.  The plan records the
choices that affect code generation, while the MLIR receipt records what ace-opt
actually lowered.
"""
from __future__ import annotations

import hashlib
import json

from .stage_profile import compute_candidate3b_k_block
from .compile_target import CompileTarget


def build_unified_compiler_plan(cfg: dict, target: CompileTarget, placement=None) -> dict:
    target.validate_for_cfg(cfg)
    d = int(cfg["hidden_size"])
    f = int(cfg["intermediate_size"])
    kv = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    # The addressed ACEv1 backend has one calibrated tile contract.  Keep the
    # values explicit so tensor and full-layer paths cannot silently diverge.
    projections = {}
    for name, m, n, k, is_kv in (
        ("q", 64, d, d, False), ("k", 64, kv, d, False),
        ("v", 64, kv, d, True), ("o", 64, d, d, False),
        ("gate", 64, f, d, False), ("up", 64, f, d, False),
        ("down", 64, d, f, False),
    ):
        projections[name] = {
            "m": m, "n": n, "k": k,
            "k_block": compute_candidate3b_k_block(m, k, is_kv_proj=is_kv),
            "n_block": 256 if (not is_kv and n > 256) else 0,
            "is_kv": is_kv,
        }
    snake_enabled = any(spec["k_block"] < spec["k"] and spec["n"] > 256
                        for spec in projections.values())
    plan = {
        "version": 1,
        "target": {"addressed_decode": target.addressed_decode,
                   "pipeline_mode": target.pipeline_mode,
                   "prefill_channel_mask": target.prefill_channel_mask,
                   "pim_channel_mask": target.pim_channel_mask,
                   "epoch_staged_kv": target.epoch_staged_kv,
                   "ddr_channels": target.ddr_channels,
                   "l2_bytes": target.l2_bytes},
        "prefill": {
            "engine": "ace_systolic",
            "fusion": {"kv_epilogue": True, "linear_epilogue": False,
                       "bias_residual_tile": True, "bf16_tcvtrow": True,
                       "relu_in_register": False},
            "blocking": {"k_block_source": "projection_shape_l2",
                         "n_block": 256, "tile_m_blocks": 4,
                         "tile_n_blocks": 2, "anti_alias_pad": True,
                         "tile_transpose_pack": True, "snake_order": snake_enabled},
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
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan["sha256"] = hashlib.sha256(canonical).hexdigest()
    return plan


def pass_options(plan: dict, *, n_block: int | None = None, align_apack: bool = False) -> tuple[str, str, str]:
    """Return ace-opt option strings for tile blocking, fusion and SWP passes."""
    pre = plan.get("prefill", {})
    blk = pre.get("blocking", {})
    swp = pre.get("software_pipeline", {})
    nb = blk.get("n_block", 256) if n_block is None else n_block
    tile = [f"k-block=512", f"n-block={int(nb)}",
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
