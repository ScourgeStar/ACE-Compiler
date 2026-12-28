"""Unified ACE Prefill/DDR-PIM Decode compiler plan & post-optimization schedule derivation."""
from __future__ import annotations

import hashlib
import json

from .stage_profile import compute_candidate3b_k_block
from .compile_target import CompileTarget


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
) -> dict:
    target.validate_for_cfg(cfg)
    d = int(cfg["hidden_size"])
    f = int(cfg["intermediate_size"])
    kv = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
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
    eff_pf = int(prefetch_distance) if sw_pipeline else 0
    eff_unroll = 2 if sw_pipeline else 1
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
            "fusion": {"kv_epilogue": bool(kv_fusion), "linear_epilogue": False,
                       "bias_residual_tile": bool(bias_residual_tile), "bf16_tcvtrow": True,
                       "relu_in_register": False,
                       "sibling_shared_apack": bool(sibling_apack_fusion)},
            "blocking": {"k_block_source": "projection_shape_l2",
                         "n_block": 256, "tile_m_blocks": 4,
                         "tile_n_blocks": 2, "anti_alias_pad": True,
                         "tile_transpose_pack": True, "snake_order": snake_enabled},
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
    if not sibling_apack_fusion:
        if kv_fusion and bias_residual_tile and sw_pipeline and eff_pf == 16:
            plan["prefill"]["fusion"].pop("sibling_shared_apack", None)
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan["sha256"] = hashlib.sha256(canonical).hexdigest()
    return plan


def pass_options(plan: dict, *, n_block: int | None = None, align_apack: bool = False) -> tuple[str, str, str]:
    """Return ace-opt option strings for tile blocking, fusion and SWP passes."""
    pre = plan.get("prefill", {})
    blk = pre.get("blocking", {})
    swp = pre.get("software_pipeline", {})
    fusion_cfg = pre.get("fusion", {})
    nb = blk.get("n_block", 256) if n_block is None else n_block
    tile = ["k-block=512", f"n-block={int(nb)}",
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
