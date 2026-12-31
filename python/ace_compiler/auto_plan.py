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


def validate_tensor_grid(
    cfg: dict,
    tp: int,
    ffn_tp: int | None = None,
    *,
    paired_gqa_tp8: bool = False,
) -> None:
    """Reject shards that split a GQA group (unless paired_gqa_tp8) or a VNNI2 output panel."""
    q, kv, h = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    if paired_gqa_tp8 and tp == 8:
        ftp = tp if ffn_tp is None else ffn_tp
        if type(ftp) is not int or ftp != 8:
            raise ValueError("paired_gqa_tp8 requires tp == 8 and ffn_tp == 8")
        if (kv <= 0 or tp != 2 * kv or q < kv or q % kv or h <= 0 or h % 2
                or q * h != cfg["hidden_size"]):
            raise ValueError("paired_gqa_tp8 requires 2 adjacent workers per GQA KV head (tp == 2 * H_kv)")
        if (any(w <= 0 or w % (32 * tp) for w in (cfg["hidden_size"], kv * h))
                or cfg["intermediate_size"] <= 0 or cfg["intermediate_size"] % (32 * ftp)):
            raise ValueError("paired_gqa_tp8 requires D, KV and FFN local widths divisible by 32")
        return
    if type(tp) is not int or tp not in (2, 4):
        raise ValueError("tensor parallelism requires 2 or 4 shards")
    ftp = tp if ffn_tp is None else ffn_tp
    if type(ftp) is not int or ftp not in (2, 4, 8) or ftp < tp or ftp % tp:
        raise ValueError("FFN tensor parallelism must be 2, 4 or 8 and a multiple of tensor_parallel")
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


def evaluate_fused_ffn_candidate(
    m: int,
    out_n: int,
    k: int,
    *,
    k_block: int,
    n_block: int,
    active_workers: int = 8,
    ddr_channels: int = 4,
    l2_bytes: int = DEFAULT_L2_BYTES,
    l2_ways: int = 16,
    l2_streaming_policy: str = "lru",
) -> dict:
    """First-principles cache-role & MatrixMov cost model for fused Gate+Up+SwiGLU.

    Separates simultaneously resident reusable data (`aPack` + active `Gate/Up` FP32
    microtile scratch) from single-pass streaming weights (`Gate` + `Up` VNNI-2 panels)
    and evaluates L2 self-eviction under `lru` vs `streaming_bypass_brrip` without
    referencing any target-run measurements.
    """
    validate_l2_bytes(l2_bytes)
    if l2_streaming_policy not in ("lru", "streaming_bypass_brrip"):
        raise ValueError(f"unsupported l2_streaming_policy {l2_streaming_policy!r}")
    if m not in (16, 32, 64) or out_n <= 0 or out_n % 32 or k <= 0 or k % 32:
        raise ValueError("expected M in (16, 32, 64) and 32-aligned out_n, k")
    if k_block <= 0 or k_block > k or k % k_block or n_block <= 0 or n_block % 32:
        raise ValueError("invalid k_block / n_block candidate for fused Gate+Up+SwiGLU")

    k_splits = k // k_block
    is_full_k = k_splits == 1 and n_block == 32
    n_stripes = 1 if is_full_k else ((out_n // n_block) + (1 if (out_n % n_block) else 0))
    apack_calls = 1 if is_full_k else (n_stripes * k_splits)
    mb_blocks = m // 16
    apack_bytes = (k_block // 2) * mb_blocks * 32 * 2
    active_scratch_bytes = 2 * m * n_block * 4
    resident_reuse_bytes = apack_bytes + active_scratch_bytes
    stream_panel_bytes = 32 * k_block * 2
    streaming_weight_bytes = 2 * out_n * k * 2
    partial_sum_bytes = (k_splits - 1) * 2 * m * out_n * 4

    pack_mov_per_worker = apack_calls * mb_blocks * (k_block // 32) * 33
    tile_mov_per_worker = 2 * mb_blocks * (out_n // 16) * (17 + (k_splits - 1) * 33)
    matrix_mov_per_worker = pack_mov_per_worker + tile_mov_per_worker
    matrix_op_per_worker = 2 * mb_blocks * (out_n // 16) * (k // 2)

    bypass = l2_streaming_policy == "streaming_bypass_brrip"
    protected_l2 = (l2_bytes - l2_bytes // l2_ways) if bypass else l2_bytes

    logical_read_bytes = streaming_weight_bytes + m * k * 2
    logical_write_bytes = m * out_n * 2
    dram_read_bytes = logical_read_bytes
    cyclic_apack_spill_bytes = 0
    outer_a_reread_bytes = 0

    if not bypass and (resident_reuse_bytes + stream_panel_bytes > l2_bytes):
        num_panel_sweeps = 2 * (out_n // 32)
        cyclic_spill = min(apack_bytes, (resident_reuse_bytes + stream_panel_bytes) - (l2_bytes * 3) // 4)
        if cyclic_spill > 0 and num_panel_sweeps > 1:
            cyclic_apack_spill_bytes = (num_panel_sweeps - 1) * cyclic_spill
            dram_read_bytes += cyclic_apack_spill_bytes

    if n_stripes > 1 and (m * k * 2 + resident_reuse_bytes > protected_l2):
        a_spill = min(m * k * 2, (m * k * 2 + resident_reuse_bytes) - protected_l2)
        outer_a_reread_bytes = (n_stripes - 1) * a_spill
        dram_read_bytes += outer_a_reread_bytes

    mem_bw_per_worker = 2.0 * max(1, ddr_channels)  # ~8 B/ns per worker = 64 GB/s sustained 4ch DDR5
    est_mem_ns = (dram_read_bytes + logical_write_bytes) / mem_bw_per_worker
    est_mov_epilogue_ns = matrix_mov_per_worker * 14.0 + (m * out_n) * 2.0
    est_ffn_ns = est_mem_ns + est_mov_epilogue_ns

    return {
        "candidate": "full_k" if is_full_k else "half_k",
        "local_m": m,
        "out_cols": out_n,
        "concat_shape_n": 2 * out_n,
        "shape_k": k,
        "k_block": k_block,
        "n_block": n_block,
        "k_splits": k_splits,
        "n_stripes": n_stripes,
        "apack_calls": apack_calls,
        "apack_bytes": apack_bytes,
        "active_scratch_bytes": active_scratch_bytes,
        "resident_reuse_bytes": resident_reuse_bytes,
        "stream_panel_bytes": stream_panel_bytes,
        "streaming_weight_bytes": streaming_weight_bytes,
        "partial_sum_bytes": partial_sum_bytes,
        "protected_l2_bytes": protected_l2,
        "fits_protected_l2": (resident_reuse_bytes <= protected_l2)
        if bypass
        else (resident_reuse_bytes + stream_panel_bytes <= l2_bytes),
        "cyclic_apack_spill_bytes_per_worker": cyclic_apack_spill_bytes,
        "outer_a_reread_bytes_per_worker": outer_a_reread_bytes,
        "dram_read_bytes_per_worker": dram_read_bytes,
        "dram_write_bytes_per_worker": logical_write_bytes,
        "chip_dram_read_bytes": active_workers * dram_read_bytes,
        "chip_dram_write_bytes": active_workers * logical_write_bytes,
        "matrix_op_per_worker": matrix_op_per_worker,
        "matrix_mov_per_worker": matrix_mov_per_worker,
        "chip_matrix_op": active_workers * matrix_op_per_worker,
        "chip_matrix_mov": active_workers * matrix_mov_per_worker,
        "est_ffn_ns": round(est_ffn_ns, 1),
        "est_ffn_ms": round(est_ffn_ns / 1e6, 4),
    }


def select_fused_ffn_plan(
    m: int,
    out_n: int,
    k: int,
    *,
    active_workers: int = 8,
    ddr_channels: int = 4,
    l2_bytes: int = DEFAULT_L2_BYTES,
    l2_ways: int = 16,
    l2_streaming_policy: str = "lru",
) -> dict:
    """Autonomously select Full-K vs Half-K fused Gate+Up+SwiGLU based on target L2 policy."""
    cand_specs = [(k, 32)]
    half_k = 1792 if (k % 1792 == 0) else (k // 2)
    if half_k >= 32 and (k % half_k == 0) and half_k < k:
        cand_specs.append((half_k, min(out_n, 192)))
    evaluated = [
        evaluate_fused_ffn_candidate(
            m,
            out_n,
            k,
            k_block=kb,
            n_block=nb,
            active_workers=active_workers,
            ddr_channels=ddr_channels,
            l2_bytes=l2_bytes,
            l2_ways=l2_ways,
            l2_streaming_policy=l2_streaming_policy,
        )
        for kb, nb in cand_specs
    ]
    winner = min(evaluated, key=lambda c: (c["est_ffn_ns"], c["chip_dram_read_bytes"], c["chip_matrix_mov"]))
    if winner["candidate"] == "full_k":
        reason = (
            f"resident_reuse={winner['resident_reuse_bytes']//1024}KiB fits "
            f"{l2_streaming_policy} budget ({winner['protected_l2_bytes']//1024}KiB) "
            f"with 1 aPack call and lowest est_ffn_ms={winner['est_ffn_ms']}"
        )
    else:
        full_c = next((c for c in evaluated if c["candidate"] == "full_k"), winner)
        reason = (
            f"full_k resident+stream={(full_c['resident_reuse_bytes']+full_c['stream_panel_bytes'])//1024}KiB "
            f"exceeds {l2_streaming_policy} L2 ({l2_bytes//1024}KiB) causing "
            f"{full_c['cyclic_apack_spill_bytes_per_worker']//1024}KiB/worker cyclic aPack thrash; "
            f"half_k ({winner['resident_reuse_bytes']//1024}+{winner['stream_panel_bytes']//1024}KiB) fits L2 "
            f"(est_ffn_ms {winner['est_ffn_ms']} < {full_c['est_ffn_ms']})"
        )
    return {
        "selected": winner["candidate"],
        "l2_streaming_policy": l2_streaming_policy,
        "k_block": winner["k_block"],
        "n_block": winner["n_block"],
        "l2_streaming_bypass_attr": l2_streaming_policy == "streaming_bypass_brrip",
        "selection_reason": reason,
        "winner_metrics": winner,
        "candidates": {c["candidate"]: c for c in evaluated},
    }


def plan_tensor_projections(
    cfg: dict,
    tp: int,
    ffn_tp: int | None = None,
    *,
    mode: bool | str = "auto",
    l2_bytes: int = DEFAULT_L2_BYTES,
    paired_gqa_tp8: bool = False,
    l2_ways: int = 16,
    l2_streaming_policy: str = "lru",
    fused_gate_up_swiglu: bool = False,
    ddr_channels: int = 4,
) -> dict:
    """Compute per-(local_m, projection) compile schedule for a tensor-parallel model."""
    norm_mode = normalize_auto_mode(mode)
    if norm_mode is None:
        raise ValueError("plan_tensor_projections requires an active mode")
    validate_tensor_grid(cfg, tp, ffn_tp, paired_gqa_tp8=paired_gqa_tp8)
    ftp = tp if ffn_tp is None else ffn_tp
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]

    by_m: dict[str, dict[str, dict]] = {}
    fused_ffn_by_m: dict[str, dict] = {}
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
            if paired_gqa_tp8 and tp == 8:
                # TP8 single-read schedule: V uses full-K for 1-pass KV pack; M16 avoids odd-pad overhead.
                pad_flag = local_m != 16
                if pname in ("q", "k"):
                    kb, nb = (d if local_m <= 32 else d // 2), 0
                elif pname == "v":
                    kb, nb = d, 0
                elif pname == "o":
                    kb, nb = d // tp, 0
                elif pname in ("gate", "up"):
                    kb, nb = (d if local_m <= 32 else d // 2), 0
                else:  # down
                    kb = (f // ftp) if local_m <= 16 else ((f // ftp) // 2 if local_m == 32 else min(512, k))
                    nb = 256 if local_m == 64 else 0
                a_cols = (local_m // 16 + 1) if pad_flag else (local_m // 16)
                n_blk_chk, n_meta = choose_n_block(local_m, n, k, kb, a_cols, is_kv_proj=is_kv)
                proj_map[pname] = {
                    "projection": pname,
                    "local_m": local_m,
                    "local_n": n,
                    "local_k": k,
                    "active_workers": workers,
                    "a_pack_cols": a_cols,
                    "anti_alias_pad": pad_flag,
                    "compact_apack_full_bytes": 32 * a_cols * k,
                    "chip_weight_sweep_bytes": workers * 2 * k * n,
                    "k_block": kb,
                    "n_block": nb,
                    "k_rule": "tp8_paired_gqa_l2_safe",
                    **n_meta,
                }
            else:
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
        if fused_gate_up_swiglu:
            fused_ffn_by_m[str(local_m)] = select_fused_ffn_plan(
                local_m,
                f // ftp,
                d,
                active_workers=ftp,
                ddr_channels=ddr_channels,
                l2_bytes=l2_bytes,
                l2_ways=l2_ways,
                l2_streaming_policy=l2_streaming_policy,
            )
        by_m[str(local_m)] = proj_map
    out = {
        "version": 3,
        "l2_budget_divisor": L2_BUDGET_DIVISOR,
        "mode": norm_mode,
        "l2_bytes": l2_bytes,
        "tp_attn": tp,
        "tp_ffn": ftp,
        "by_local_m": by_m,
    }
    if paired_gqa_tp8:
        out["paired_gqa_tp8"] = True
    if fused_gate_up_swiglu:
        out["l2_streaming_policy"] = l2_streaming_policy
        out["fused_ffn_by_local_m"] = fused_ffn_by_m
    return out
