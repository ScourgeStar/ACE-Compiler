"""Unified ACE Prefill/DDR-PIM Decode compiler plan & post-optimization schedule derivation."""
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
    kv_fusion: bool = True,
    bias_residual_tile: bool = True,
    sibling_apack_fusion: bool = False,
    sw_pipeline: bool = True,
    prefetch_distance: int = 16,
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
    eff_pf = int(prefetch_distance) if sw_pipeline else 0
    eff_unroll = 2 if sw_pipeline else 1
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
            "fusion": {"kv_epilogue": bool(kv_fusion), "linear_epilogue": False,
                       "bias_residual_tile": bool(bias_residual_tile), "bf16_tcvtrow": True,
                       "relu_in_register": False,
                       "sibling_shared_apack": bool(sibling_apack_fusion)},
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
            "software_pipeline": {"enabled": bool(sw_pipeline), "k_unroll": eff_unroll,
                                  "prefetch_distance": eff_pf,
                                  "double_buffer": bool(sw_pipeline),
                                  "load_compute_interleave": bool(sw_pipeline)},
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
    fusion_cfg = pre.get("fusion", {})
    nb = blk.get("n_block", 256) if n_block is None else n_block
    tile = [f"k-block={int(blk.get('k_block_option_fallback', 512))}", f"n-block={int(nb)}",
            f"tile-m-blocks={int(blk.get('tile_m_blocks', 4))}",
            f"tile-n-blocks={int(blk.get('tile_n_blocks', 2))}",
            f"on-demand-pack={'true' if blk.get('tile_transpose_pack', True) else 'false'}",
            f"tile-transpose-pack={'true' if blk.get('tile_transpose_pack', True) else 'false'}",
            f"anti-alias-pad={'true' if blk.get('anti_alias_pad', True) else 'false'}",
            f"snake-order={'true' if blk.get('snake_order', True) else 'false'}"]
    if not fusion_cfg.get("bias_residual_tile", True):
        tile.append("preseed-bias-residual=false")
    if align_apack:
        tile.append("align-apack=true")
    fusion = ["num-channels=4", "num-banks=16", "pim-granularity=1",
              f"use-tcvtrow={'true' if fusion_cfg.get('bf16_tcvtrow', True) else 'false'}",
              f"fuse-kv-epilogue={'true' if fusion_cfg.get('kv_epilogue', True) else 'false'}",
              f"fuse-linear-epilogue={'true' if fusion_cfg.get('linear_epilogue', False) else 'false'}"]
    swp_on = bool(swp.get("enabled", True))
    inter_on = bool(swp.get("load_compute_interleave", swp_on))
    pf_dist = int(swp.get("prefetch_distance", 16 if swp_on else 0))
    k_unr = int(swp.get("k_unroll", 2 if swp_on else 1))
    sched = [f"sw-pipeline={'true' if swp_on else 'false'}",
             f"interleave={'true' if inter_on else 'false'}",
             f"k-unroll={k_unr}",
             f"prefetch-dist={pf_dist}"]
    return (
        "--ace-prefill-tile-blocking=" + " ".join(tile),
        "--ace-kv-layout-fusion=" + " ".join(fusion),
        "--ace-schedule-prefetch=" + " ".join(sched),
    )


def derive_post_optimization_schedule_plan(stage_profile: dict) -> dict:
    """Stage-4 synthesis: derive 3-mode (Serial / Cross-Immediate / Cross-Gated) regime table
    directly from the post-optimization MLIR `stage_profile`."""
    buckets_summary = {}
    dec = stage_profile["decode"]
    w_dec = dec["weight_bytes_per_layer"]
    kv_per_tok = dec["kv_bytes_per_token_per_layer"]
    hq = stage_profile["num_q_heads"]
    hkv = stage_profile["num_kv_heads"]
    for b in stage_profile["buckets"]:
        pm = b["padded_m"]
        st = b["stages"]
        dram_1l = sum(st[k]["dram_read_bytes"] + st[k]["dram_write_bytes"] for k in ("qkv", "attn_kv", "o_proj", "ffn"))
        repacks_1l = sum(st[k]["apack_repacks"] for k in ("qkv", "o_proj", "ffn"))
        p_1l_us = (
            109.35
            + (st["qkv"]["dram_read_bytes"] + st["qkv"]["dram_write_bytes"]) / 41318.79
            + (st["o_proj"]["dram_read_bytes"] + st["o_proj"]["dram_write_bytes"]) / 41318.79
            + (st["ffn"]["dram_read_bytes"] + st["ffn"]["dram_write_bytes"]) / 36608.13
        )
        regimes = {}
        for batch_b in (1, 2, 4):
            d_base_1l = w_dec / 371937.02 + (7 + 2 * hkv * batch_b) * 1.05 + 119.95
            d_slope_per_tok = (kv_per_tok * batch_b) / 371937.02 + hq * batch_b * 0.003626
            max_kv_for_gated = max(0, int(((4.0 * p_1l_us / 1.18) / 28.0 - d_base_1l) / max(d_slope_per_tok, 1e-6)))
            regimes[str(batch_b)] = {
                "decode_base_1l_us": round(d_base_1l, 2),
                "max_mean_kv_for_gated_4p28d": max_kv_for_gated,
                "default_large_kv_mode": "cross_immediate",
                "high_slack_mode": "cross_gated" if max_kv_for_gated > 128 else "cross_immediate",
            }
        buckets_summary[str(pm)] = {
            "dram_total_bytes_1l": dram_1l,
            "apack_repacks_1l": repacks_1l,
            "est_prefill_base_1l_us": round(p_1l_us, 2),
            "regimes_by_batch": regimes,
        }
    return {
        "version": 1,
        "source_profile_sha256": stage_profile["profile_sha256"],
        "modes": ["serial", "cross_immediate", "cross_gated"],
        "cross_coordination_deadband_us": 250.0,
        "gate_slack_deadband_us": 600.0,
        "by_padded_m": buckets_summary,
    }
