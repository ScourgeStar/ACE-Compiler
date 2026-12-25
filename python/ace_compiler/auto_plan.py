"""Hardware-parameterized per-projection ACE Prefill synthesis (paper-v1.0-freeze).

Synthesizes per-projection `(a_pack_cols, k_block, n_block)` over single-copy shared
`panel32` weights from explicit cache/ISA parameters `(l2_bytes, l2_ways, line_bytes,
panel_cols)` and tensor shard shapes `(m, n, k, active_workers)`:

  1. Parity-Preserving Compact Scratchpad Stride (`odd_apack_cols`):
     Selects minimal odd 64B-line stride `c_A*(mb) = 2*(mb // 2) + 1` in `{1, 3, 5}`
     so `gcd(c_A*, 2^s) == 1` (100% power-of-two cache-set coverage) without inflating
     `mb == 1` (`m == 16`) to an even 2-line stride.
  2. L2-Headroom Reduction Span (`base_segmented_k_block`):
     Bounds active per-K operand sweep (`dom_rate = max(32 * c_A*, 2 * panel_cols)` plus
     one streamed `panel32` of `2 * panel_cols` B/K) within `5 / l2_ways` of private L2
     for single-pass `K`, or caps the dominant operand stream within `3 / l2_ways` of L2
     minus a 64-line hardware-prefetch guardband (with divisor alignment for fused KV
     epilogues) to prevent 8-core barrier skew amplification.
  3. Closed-Form Repack-vs-Partial-Sum Phase Selection (`choose_n_block`):
     Compares extra activation repack bytes `Delta_repack = (R - 1) * K * (2*m + 32*c_A*)`
     against maximum saved FP32 partial-sum round-trip bytes `Delta_partial_c = (S_k - 1) * 8*m*n`,
     enabling outer `N_b` striping iff `S_k > 1`, `n > N_b`, `not is_kv_proj`, and
     `eta = Delta_repack / Delta_partial_c < 1`.
"""
from __future__ import annotations

import math

AUTO_PLAN_MODES = ("auto", "n0_odd", "qkv_single_odd", "all_single_odd")
DEFAULT_L2_BYTES = 512 * 1024
DEFAULT_L2_WAYS = 8
DEFAULT_LINE_BYTES = 64
DEFAULT_PANEL_COLS = 32
DEFAULT_PREFETCH_GUARD_LINES = 64
DEFAULT_MIN_K_BLOCK = 512
DEFAULT_N_STRIP = 256
# Optional ablation cap for `qkv_single_odd`: 96 * C_L2 (48 MiB at 512 KiB L2)
# separates 4-worker Q/K/V sweeps (<= 24.5 MiB) from 8-worker FFN sweeps (129.5 MiB).
CHIP_SINGLE_K_L2_MULTIPLIER = 96


def normalize_auto_mode(mode: bool | str) -> str | None:
    if mode is False or mode is None:
        return None
    if mode is True:
        return "auto"
    if type(mode) is str and mode in AUTO_PLAN_MODES:
        return mode
    raise ValueError(f"auto_plan must be bool or one of {AUTO_PLAN_MODES}")


def odd_apack_cols(mb: int) -> tuple[int, bool]:
    """Return `(a_pack_cols, anti_alias_pad_attr)` guaranteeing `gcd(c_A*, 2^s) == 1`."""
    if mb not in (1, 2, 4):
        raise ValueError(f"expected mb in (1, 2, 4), got {mb}")
    if mb == 1:
        # mb=1 is already odd (1 * 64B stride visits 100% of power-of-two cache sets).
        return 1, False
    # mb in (2, 4) are even powers of two; +1 shifts to minimal odd (3 or 5).
    return mb + 1, True


def base_segmented_k_block(
    m: int,
    k: int,
    *,
    is_kv_proj: bool = False,
    l2_bytes: int = DEFAULT_L2_BYTES,
    l2_ways: int = DEFAULT_L2_WAYS,
    line_bytes: int = DEFAULT_LINE_BYTES,
    panel_cols: int = DEFAULT_PANEL_COLS,
) -> int:
    """Hardware-parameterized L2-headroom K-block selector."""
    mb = m // 16
    a_cols, _ = odd_apack_cols(mb)
    apack_rate = (line_bytes // 2) * a_cols   # 32 * c_A* bytes per K-step
    panel_rate = 2 * panel_cols               # 64 bytes per K-step for one BF16 panel32
    dom_rate = max(apack_rate, panel_rate)

    way_bytes = l2_bytes // l2_ways
    single_pass_budget = 5 * way_bytes        # 5 of 8 L2 ways for active dominant + panel sweep
    guard_bytes = min(way_bytes // 2, DEFAULT_PREFETCH_GUARD_LINES * line_bytes)
    segmented_dom_budget = max(way_bytes, 3 * way_bytes - guard_bytes)

    if (dom_rate + panel_rate) * k <= single_pass_budget:
        k_blk = k
    else:
        min_k = min(k, DEFAULT_MIN_K_BLOCK)
        max_k = (segmented_dom_budget // dom_rate) & ~31
        max_k = max(min_k, min(k, max_k))
        if is_kv_proj:
            cands = [d for d in range(max_k, 31, -32) if k % d == 0]
            k_blk = cands[0] if cands else k
        else:
            lower_k = max(min_k, max_k * 3 // 4)
            cands = [d for d in range(max_k, lower_k - 1, -32) if k % d == 0]
            k_blk = cands[0] if cands else max_k
    if k_blk % 2 or (is_kv_proj and k % k_blk != 0):
        k_blk = k
    return k_blk


def choose_n_block(
    m: int,
    n: int,
    k: int,
    k_blk: int,
    a_cols: int,
    *,
    is_kv_proj: bool = False,
    strip_width: int = DEFAULT_N_STRIP,
) -> tuple[int, dict]:
    """Closed-form Repack-vs-Partial-C phase selection for outer output-stationary N striping."""
    k_splits = math.ceil(k / k_blk)
    if is_kv_proj or k_splits <= 1 or n <= strip_width:
        return 0, {
            "k_splits": k_splits,
            "candidate_strips": 1,
            "repack_extra_bytes": 0,
            "partial_c_saved_bytes": 0,
            "eta_repack_over_partial_c": 0.0,
            "rule": "single_k_or_narrow_n_or_fused_epilogue",
        }
    strips = math.ceil(n / strip_width)
    repack_extra = (strips - 1) * (2 * m * k + 32 * a_cols * k)
    partial_c_saved = (k_splits - 1) * 8 * m * n
    eta = repack_extra / partial_c_saved if partial_c_saved > 0 else float("inf")
    use_strip = partial_c_saved > repack_extra
    return (strip_width if use_strip else 0), {
        "k_splits": k_splits,
        "candidate_strips": strips,
        "repack_extra_bytes": repack_extra,
        "partial_c_saved_bytes": partial_c_saved,
        "eta_repack_over_partial_c": round(eta, 6),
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

    k_blk = base_segmented_k_block(m, k, is_kv_proj=is_kv_proj, l2_bytes=l2_bytes)
    k_rule = "l2_headroom_segmented"

    if m == 16 and compact_apack_full <= l2_bytes // 2:
        eff_policy = "n0_odd" if norm_mode == "auto" else norm_mode
        if eff_policy == "all_single_odd":
            k_blk = k
            k_rule = "m16_odd_apack_fits_half_l2_full_k"
        elif eff_policy == "qkv_single_odd":
            if chip_weight_sweep <= CHIP_SINGLE_K_L2_MULTIPLIER * l2_bytes:
                k_blk = k
                k_rule = "m16_low_fanout_full_k"
            else:
                k_rule = "m16_high_fanout_keep_k_split"
        elif eff_policy == "n0_odd":
            k_rule = "m16_l2_headroom_keep_k_split"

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
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]

    by_m: dict[str, dict[str, dict]] = {}
    for local_m in (16, 32, 64):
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
                pname,
                local_m,
                n,
                k,
                active_workers=workers,
                is_kv_proj=is_kv,
                l2_bytes=l2_bytes,
                mode=norm_mode,
            )
        by_m[str(local_m)] = proj_map
    return {
        "version": 2,
        "mode": norm_mode,
        "l2_bytes": l2_bytes,
        "tp_attn": tp,
        "tp_ffn": ftp,
        "by_local_m": by_m,
    }
