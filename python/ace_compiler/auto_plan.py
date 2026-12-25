"""Interpretable per-projection ACE Prefill schedule selector (P8.7).

Decouples three orthogonal compiler decisions on shared-DDR5 `panel32` weights:
  1. Cache-set parity of packed activation scratchpad (`aPackCols`):
     Ensures `gcd(aPackCols, 2^s) == 1` (odd cache-line stride) across all
     row-tile counts `mb in {1, 2, 4}` -> `aPackCols in {1, 3, 5}`.
     Fixes `mb == 1` (`m == 16`), where `isPowerOfTwo(1)` previously padded
     `1 -> 2` (128 B even stride, skipping all odd L1D/L2 sets and doubling
     `aPack` span from 112 KiB to 224 KiB on `K = 3584`).
  2. Outer output-stationary `N` striping (`n_block in {0, 256}`):
     Compares extra activation repack movement
       Delta_repack = (R - 1) * (2*m*k + 32*a_cols*k),  R = ceil(n / 256)
     against maximum FP32 partial-sum `C` store+reload movement saved
       Delta_partial_c = (S_k - 1) * 8*m*n,             S_k = ceil(k / k_block).
     Enables `n_block = 256` iff `S_k > 1`, `n > 256`, `not is_kv_proj`, and
     `Delta_partial_c > Delta_repack`.
  3. Per-projection `K` reduction span (`k_block`):
     Evaluates L2 working-set residency of compact `aPack` alongside chip-wide
     concurrent weight streaming pressure across `active_workers` cores.
"""
from __future__ import annotations

import math

AUTO_PLAN_MODES = ("auto", "n0_odd", "qkv_single_odd", "all_single_odd")
DEFAULT_L2_BYTES = 512 * 1024
DEFAULT_N_STRIP = 256
# Chip-wide concurrent weight sweep budget for full-K single-pass reduction on m=16:
# 48 MiB allows 4-worker Q (4 * 6.125 MiB = 24.5 MiB) and K/V (4 * 0.875 MiB)
# while keeping 8-worker high-fanout FFN Gate/Up (8 * 16.19 MiB = 129.5 MiB)
# segmented when mode == "qkv_single_odd".
CHIP_SINGLE_K_WEIGHT_SWEEP_CAP = 48 * 1024 * 1024


def normalize_auto_mode(mode: bool | str) -> str | None:
    if mode is False or mode is None:
        return None
    if mode is True:
        return "auto"
    if type(mode) is str and mode in AUTO_PLAN_MODES:
        return mode
    raise ValueError(f"auto_plan must be bool or one of {AUTO_PLAN_MODES}")


def odd_apack_cols(mb: int) -> tuple[int, bool]:
    """Return `(a_pack_cols, anti_alias_pad_attr)` guaranteeing an odd 64B-line stride."""
    if mb not in (1, 2, 4):
        raise ValueError(f"expected mb in (1, 2, 4), got {mb}")
    if mb == 1:
        # mb=1 is already odd (1 * 64B stride visits every cache set).
        # Setting ace.anti_alias_pad=false prevents +1 -> 2 (even stride).
        return 1, False
    # mb in (2, 4) are even powers of two; +1 shifts to odd (3 or 5).
    return mb + 1, True


def base_segmented_k_block(m: int, k: int, *, is_kv_proj: bool = False) -> int:
    """Candidate-3B L2-segmented K-block baseline (preserves split-K reference points)."""
    mb = m // 16
    legacy_cols = (mb + 1) if (mb & (mb - 1)) == 0 else mb
    apack_per_k = 32 * legacy_cols
    if (apack_per_k + 64) * k <= 320 * 1024:
        k_blk = k
    else:
        max_k = ((188 * 1024) // apack_per_k) & ~31
        max_k = max(512, min(k, max_k))
        if is_kv_proj:
            cands = [d for d in range(max_k, 31, -32) if k % d == 0]
            k_blk = cands[0] if cands else k
        else:
            cands = [d for d in range(max_k, max(512, max_k * 3 // 4) - 1, -32) if k % d == 0]
            k_blk = cands[0] if cands else max_k
    if k_blk % 2 or (is_kv_proj and k % k_blk != 0):
        k_blk = k
    return k_blk


def choose_n_block(m: int, n: int, k: int, k_blk: int, a_cols: int, *,
                   is_kv_proj: bool = False, strip_width: int = DEFAULT_N_STRIP) -> tuple[int, dict]:
    """Analytical Repack-vs-Partial-C trade-off for outer output-stationary N striping."""
    k_splits = math.ceil(k / k_blk)
    if is_kv_proj or k_splits <= 1 or n <= strip_width:
        return 0, {
            "k_splits": k_splits,
            "candidate_strips": 1,
            "repack_extra_bytes": 0,
            "partial_c_saved_bytes": 0,
            "rule": "single_k_or_narrow_n_or_fused_epilogue",
        }
    strips = math.ceil(n / strip_width)
    # Extra source A scan + packed scratchpad write across (strips - 1) additional N strips:
    repack_extra = (strips - 1) * (2 * m * k + 32 * a_cols * k)
    # Maximum FP32 partial-sum C store + reload eliminated across (k_splits - 1) boundaries:
    partial_c_saved = (k_splits - 1) * 8 * m * n
    use_strip = partial_c_saved > repack_extra
    return (strip_width if use_strip else 0), {
        "k_splits": k_splits,
        "candidate_strips": strips,
        "repack_extra_bytes": repack_extra,
        "partial_c_saved_bytes": partial_c_saved,
        "rule": "partial_c_gt_repack" if use_strip else "repack_ge_partial_c_disable_n_strip",
    }


def select_projection_plan(
    proj_name: str,
    m: int,
    n: int,
    k: int,
    *,
    active_workers: int,
    is_kv_proj: bool = False,
    l2_bytes: int = DEFAULT_L2_BYTES,
    mode: str = "auto",
) -> dict:
    """Select `(k_block, n_block, anti_alias_pad)` for one local projection `(m, n, k)`."""
    norm_mode = normalize_auto_mode(mode)
    if norm_mode is None:
        raise ValueError("select_projection_plan requires an active auto_plan mode")
    mb = m // 16
    a_cols, anti_alias_pad = odd_apack_cols(mb)
    compact_apack_full = 32 * a_cols * k
    weight_bytes_per_worker = 2 * k * n
    chip_weight_sweep = active_workers * weight_bytes_per_worker

    k_blk = base_segmented_k_block(m, k, is_kv_proj=is_kv_proj)
    k_rule = "candidate_3b_segmented"

    if m == 16 and compact_apack_full <= l2_bytes // 2:
        # Under odd-stride aPack (a_cols=1), m=16 k=3584 occupies only 112 KiB
        # (21.9% of 512 KiB L2) across ALL 1024 cache sets (1.75 ways of 8-way L2).
        eff_policy = "n0_odd" if norm_mode == "auto" else norm_mode
        if eff_policy == "all_single_odd":
            k_blk = k
            k_rule = "m16_odd_apack_fits_half_l2_full_k"
        elif eff_policy == "qkv_single_odd":
            if chip_weight_sweep <= CHIP_SINGLE_K_WEIGHT_SWEEP_CAP:
                k_blk = k
                k_rule = "m16_low_fanout_full_k"
            else:
                k_rule = "m16_high_fanout_keep_k_split"
        elif eff_policy == "n0_odd":
            k_rule = "m16_n0_odd_keep_k_split"

    n_blk, n_meta = choose_n_block(m, n, k, k_blk, a_cols, is_kv_proj=is_kv_proj)
    return {
        "projection": proj_name,
        "local_m": m,
        "local_n": n,
        "local_k": k,
        "active_workers": active_workers,
        "a_pack_cols": a_cols,
        "anti_alias_pad": anti_alias_pad,
        "compact_apack_full_bytes": compact_apack_full,
        "chip_weight_sweep_bytes": chip_weight_sweep,
        "k_block": k_blk,
        "n_block": n_blk,
        "k_rule": k_rule,
        **n_meta,
    }


def plan_tensor_projections(
    cfg: dict,
    tp: int,
    ffn_tp: int | None = None,
    *,
    mode: bool | str = "auto",
    l2_bytes: int = DEFAULT_L2_BYTES,
) -> dict:
    """Compute per-(local_m, projection) compile schedule for a tensor-parallel model."""
    norm_mode = normalize_auto_mode(mode)
    if norm_mode is None:
        raise ValueError("plan_tensor_projections requires an active mode")
    ftp = tp if ffn_tp is None else ffn_tp
    total_threads = max(2 * tp, ftp)
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]

    by_m: dict[str, dict[str, dict]] = {}
    for local_m in (16, 32, 64):
        # Active workers when a projection runs at `local_m`:
        # For Attention (degree `tp`): padded M=16 runs 1 group (`tp` workers);
        # padded M>=32 with 8 threads and tp=4 runs 2 groups (`2*tp` workers) at local_m=16 or 32.
        # Concretely, if local_m == 16, Attn may run with `tp` (M=16) or `2*tp` (M=32) workers;
        # use `tp` for M=16 isolated / conservative max `min(total_threads, tp)`?
        # Even simpler and exact: Attention projections have shard width divided by `tp`
        # (active workers per row-group = `tp`), FFN projections have `ftp` workers!
        specs = (
            ("q", d // tp, d, tp, False),
            ("k", kv // tp, d, tp, False),
            ("v", kv // tp, d, tp, True),
            ("o", d, d // tp, tp, False),
            ("gate", f // ftp, d, ftp, False),
            ("up", f // ftp, d, ftp, False),
            ("down", d, f // ftp, ftp, False),
        )
        proj_map: dict[str, dict] = {}
        for pname, n, k, workers, is_kv in specs:
            proj_map[pname] = select_projection_plan(
                pname, local_m, n, k,
                active_workers=workers, is_kv_proj=is_kv,
                l2_bytes=l2_bytes, mode=norm_mode,
            )
        by_m[str(local_m)] = proj_map
    return {
        "version": 1,
        "mode": norm_mode,
        "l2_bytes": l2_bytes,
        "tp_attn": tp,
        "tp_ffn": ftp,
        "by_local_m": by_m,
    }
