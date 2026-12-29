"""Synthesize a schedule for each local ACE panel32 projection.

With BF16 inputs and FP32 partials, reserve fractions of a nominal L2
capacity for K blocking. Odd 64-byte slot strides have long periods under
simple modulo indexing. Neither the occupied cache sets nor hits follow
from this stride alone. The strip decision compares a padded address-span
estimate with a partial-C upper bound. Report useful traffic separately.
"""
from __future__ import annotations

AUTO_PLAN_MODES = ("auto", "n0_odd", "qkv_single_odd", "all_single_odd", "balanced")
DEFAULT_L2_BYTES = 512 * 1024
L2_BUDGET_DIVISOR = 8  # Empirical budget fractions, independent of hardware associativity.
DEFAULT_L2_WAYS = L2_BUDGET_DIVISOR  # v2 Python API alias only
DEFAULT_LINE_BYTES = 64
DEFAULT_PANEL_COLS = 32
DEFAULT_PREFETCH_GUARD_LINES = 64
DEFAULT_MIN_K_BLOCK = 512
DEFAULT_N_STRIP = 256
# Optional ablation cap for `qkv_single_odd`: 96 * C_L2 (48 MiB at 512 KiB L2)
# separates 4-worker Q/K/V sweeps (<= 24.5 MiB) from 8-worker FFN sweeps (129.5 MiB).
CHIP_SINGLE_K_L2_MULTIPLIER = 96


def validate_l2_bytes(value: int) -> int:
    """One or more 16-way sets of 64-byte lines, representable by the MLIR option."""
    if type(value) is not int or not 1024 <= value < 2**32 or value & (value - 1):
        raise ValueError("tensor L2 capacity must be a power of two in [1024, 2**32) bytes")
    return value


def tensor_target(mode: str | None, l2_bytes: int | None, movement_timing: bool) -> int:
    if l2_bytes is None:
        return DEFAULT_L2_BYTES
    if not mode:
        raise ValueError("tensor_l2_bytes requires tensor_auto_plan")
    if movement_timing and l2_bytes != DEFAULT_L2_BYTES:
        raise ValueError("movement timing is calibrated for 512 KiB private L2 only")
    return validate_l2_bytes(l2_bytes)


def validate_tensor_grid(cfg: dict, tp: int, ffn_tp: int | None = None) -> None:
    """Reject shards that split a GQA group or a VNNI2 output panel."""
    if type(tp) is not int or tp not in (2, 4):
        raise ValueError("tensor parallelism requires 2 or 4 shards")
    ftp = tp if ffn_tp is None else ffn_tp
    if type(ftp) is not int or ftp not in (2, 4, 8) or ftp < tp or ftp % tp:
        raise ValueError("FFN tensor parallelism must be 2, 4 or 8 and a multiple of tensor_parallel")
    q, kv, h = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    if (kv <= 0 or kv % tp or q < kv or q % kv or h <= 0 or h % 2
            or q * h != cfg["hidden_size"]):
        raise ValueError("tensor parallelism requires whole GQA groups on each shard")
    if (any(w <= 0 or w % (32 * tp) for w in (cfg["hidden_size"], kv * h))
            or cfg["intermediate_size"] <= 0 or cfg["intermediate_size"] % (32 * ftp)):
        raise ValueError("D, KV and FFN widths per tensor shard must be divisible by 32")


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
    if type(mb) is not int or mb not in (1, 2, 4):
        raise ValueError(f"expected mb in (1, 2, 4), got {mb}")
    if mb == 1:
        # One live slot already gives an odd stride.
        return 1, False
    # mb in (2, 4) are even powers of two; +1 shifts to minimal odd (3 or 5).
    return mb + 1, True


def base_segmented_k_block(
    m: int,
    k: int,
    *,
    is_kv_proj: bool = False,
    l2_bytes: int = DEFAULT_L2_BYTES,
    budget_divisor: int = L2_BUDGET_DIVISOR,
    line_bytes: int = DEFAULT_LINE_BYTES,
    panel_cols: int = DEFAULT_PANEL_COLS,
    l2_ways: int | None = None,
    balanced: bool = False,
) -> int:
    """Select a reduction block from an L2 budget and the panel32 ABI."""
    validate_l2_bytes(l2_bytes)
    if l2_ways is not None:  # Preserve the old keyword's budget semantics.
        if budget_divisor != L2_BUDGET_DIVISOR and budget_divisor != l2_ways:
            raise ValueError("conflicting budget_divisor and legacy l2_ways")
        budget_divisor = l2_ways
    if type(m) is not int or m not in (16, 32, 64) or type(k) is not int or k <= 0 or k % 32:
        raise ValueError("expected M in (16, 32, 64) and positive 32-aligned K")
    if (type(budget_divisor) is not int or budget_divisor <= 0 or
            type(line_bytes) is not int or type(panel_cols) is not int or
            (line_bytes, panel_cols) != (DEFAULT_LINE_BYTES, DEFAULT_PANEL_COLS)):
        raise ValueError("expected a positive L2 budget divisor and 64-byte panel32 slots")
    mb = m // 16
    a_cols, _ = odd_apack_cols(mb)
    apack_rate = (line_bytes // 2) * a_cols   # 32 * c_A* bytes per K-step
    panel_rate = 2 * panel_cols               # 64 bytes per K-step for one BF16 panel32
    dom_rate = max(apack_rate, panel_rate)

    unit = l2_bytes // budget_divisor
    single_pass_budget = 5 * unit
    guard_bytes = min(unit // 2, DEFAULT_PREFETCH_GUARD_LINES * line_bytes)
    segmented_dom_budget = max(unit, 3 * unit - guard_bytes)

    if (dom_rate + panel_rate) * k <= single_pass_budget:
        k_blk = k
    else:
        min_k = min(k, DEFAULT_MIN_K_BLOCK)
        max_k = (segmented_dom_budget // dom_rate) & ~31
        max_k = max(min_k, min(k, max_k))
        if balanced:
            splits = max(1, (k + max_k - 1) // max_k)
            target_k = ((k + splits - 1) // splits + 31) & ~31
            target_k = max(min_k, min(max_k, target_k))
            if is_kv_proj:
                up = [d for d in range(target_k, max_k + 1, 32) if k % d == 0]
                down = [d for d in range(max_k, 31, -32) if k % d == 0]
                k_blk = up[0] if up else (down[0] if down else k)
            else:
                k_blk = target_k
        elif is_kv_proj:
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
    """Compare extra scan + padded pack span with the largest possible partial-C saving.

    Keep the v2 field repack_extra_bytes as an alias for the span score.
    Counts are per worker and refer to a *candidate* outer strip.
    """
    if (any(type(x) is not int or x <= 0 for x in (m, n, k, k_blk, a_cols, strip_width))
            or m % 16 or n % 32 or k % 32 or k_blk % 32 or k_blk > k
            or a_cols < m // 16 or strip_width % 32):
        raise ValueError("expected a complete BF16 panel32 grid for the N-strip decision")
    k_splits = (k + k_blk - 1) // k_blk
    if is_kv_proj or k_splits <= 1 or n <= strip_width:
        return 0, {
            "k_splits": k_splits,
            "candidate_strips": 1,
            "repack_extra_bytes": 0,
            "repack_span_bytes": 0,
            "repack_payload_bytes": 0,
            "partial_c_saved_bytes": 0,
            "eta_repack_over_partial_c": 0.0,
            "rule": "single_k_or_narrow_n_or_fused_epilogue",
        }
    strips = (n + strip_width - 1) // strip_width
    repack_extra = (strips - 1) * (2 * m * k + 32 * a_cols * k)
    partial_c_saved = (k_splits - 1) * 8 * m * n
    eta = repack_extra / partial_c_saved
    use_strip = partial_c_saved > repack_extra
    return (strip_width if use_strip else 0), {
        "k_splits": k_splits,
        "candidate_strips": strips,
        "repack_extra_bytes": repack_extra,
        "repack_span_bytes": repack_extra,
        "repack_payload_bytes": (strips - 1) * 4 * m * k,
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
    if type(active_workers) is not int or active_workers <= 0:
        raise ValueError("expected a positive tensor degree")
    mb = m // 16
    a_cols, anti_alias_pad = odd_apack_cols(mb)
    compact_apack_full = 32 * a_cols * k
    weight_bytes_per_worker = 2 * k * n
    chip_weight_sweep = active_workers * weight_bytes_per_worker

    is_bal = norm_mode == "balanced"
    k_blk = base_segmented_k_block(m, k, is_kv_proj=is_kv_proj, l2_bytes=l2_bytes, balanced=is_bal)
    k_rule = ("l2_balanced_equal_split" if is_bal else "l2_headroom_segmented") if k_blk < k else "l2_headroom_full_k"

    if m == 16 and compact_apack_full <= l2_bytes // 2 and not is_bal:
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
        elif eff_policy == "n0_odd" and k_blk < k:
            k_rule = "m16_l2_headroom_keep_k_split"

    n_blk, n_meta = choose_n_block(m, n, k, k_blk, a_cols, is_kv_proj=is_kv_proj)
    if norm_mode not in ("auto", "balanced") and n_blk:
        # Keep K-only ablations free of N striping, even on atypical shapes.
        n_blk = 0
        n_meta["rule"] = "ablation_force_n0"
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
    validate_tensor_grid(cfg, tp, ffn_tp)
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
        "version": 3,
        "l2_budget_divisor": L2_BUDGET_DIVISOR,
        "mode": norm_mode,
        "l2_bytes": l2_bytes,
        "tp_attn": tp,
        "tp_ffn": ftp,
        "by_local_m": by_m,
    }
