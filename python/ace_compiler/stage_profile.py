"""Extract and emit stage-level compiler plans from ace-opt MLIR (`opt.mlir`).

P8.3 Truth & Provenance Architecture:
  1. Single Source of Truth: When `mlir_variants` (`opt.mlir` per local M in {16, 32, 64})
     is supplied, `ace.access_profile` (`dram_read_bytes`, `dram_write_bytes`, `flops`,
     `kv_publish_bytes`) and `ace.hetero_stage` tile attributes (`ace.logical_read_bytes`,
     `ace.logical_write_bytes`, `ace.l2_working_set_bytes`, `ace.apack_bytes`,
     `ace.apack_repacks`, `ace.n_block`, `ace.n_blocks`, `ace.k_block`, `ace.k_splits`)
     directly determine the aggregated stage descriptors and emitted C header (`stage_profile.h`).
     No analytic formula silently overwrites MLIR-emitted bytes.
  2. Strict Per-Bucket Verification: `verified_local_ms` records the exact subset of
     `{16, 32, 64}` parsed from `opt.mlir`; `mlir_verified` is `True` IF AND ONLY IF all
     required local M kernels (`[16, 32, 64]` for tensor-parallel bundles, `[64]` for `tp=1`)
     were verified from MLIR.
  3. Three-Layer Memory Semantics: Explicitly separates
       (a) `logical_read_bytes` / `logical_write_bytes` (algorithmic tensor operands),
       (b) `l2_working_set_bytes` / `apack_bytes` / `apack_repacks` (tile working set & on-chip packing),
       (c) `dram_read_bytes` / `dram_write_bytes` (estimated off-chip DDR traffic).
  4. Information-Redundancy Classification (`FIELD_PROVENANCE_TABLE`): Separates public
     runtime state `x`, static grid contract `z_grid`, and compiler pass lowering plan `z_pass`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Optional

STAGE_ORDER = ("qkv", "attn_kv", "o_proj", "ffn")
BUCKET_ROWS = (16, 32, 64)

FIELD_PROVENANCE_TABLE = [
    {
        "field": "padded_m, valid_rows, pos_offset, batch_size, input_kv, kv_sum, kv_max",
        "unit": "rows / tokens / requests",
        "source": "public_state_x (runtime queue snapshot)",
        "derivable_from_public_shape": True,
        "notes": "Directly visible to any runtime policy R(x) before selecting slice depth K.",
    },
    {
        "field": "weight_bytes_unique, decode.weight_bytes_per_layer, decode.kv_bytes_per_token_per_layer",
        "unit": "bytes",
        "source": "public_state_x (model config D, I, H_q, H_kv, d_h)",
        "derivable_from_public_shape": True,
        "notes": "Pure model dimension algebra; identical across all compiler lowering plans.",
    },
    {
        "field": "tp_attn, tp_ffn, attn_groups, ffn_groups, local_m_attn, local_m_ffn, m16_fused_qkv_attn_o",
        "unit": "shards / row-groups / rows / bool",
        "source": "static_grid_contract_z_grid (compile-time TP/FFN_TP & execution_grid)",
        "derivable_from_public_shape": "within_fixed_deployment_yes_across_deployments_no",
        "notes": (
            "Determines 1x vs 2x QKV/O weight reads across row groups and whether Attention+FFN "
            "use different local_m kernels (e.g. padded_m=64 -> local_m_attn=32, local_m_ffn=64). "
            "Fixed once binary is compiled; learnable by a 3-entry M-bucket runtime table after warmup."
        ),
    },
    {
        "field": "k_block, k_splits, n_block, n_blocks, use_n_block, apack_bytes, apack_repacks",
        "unit": "elements / loop-blocks / bytes / count",
        "source": "compiler_plan_z_pass (ace-opt ACEPrefillTileBlockingPass)",
        "derivable_from_public_shape": False,
        "notes": (
            "Determined by compiler L2 tile-blocking & anti-aliasing pass options (--k-block, --n-block, "
            "--anti-alias-pad). Cannot be derived from tensor shapes alone across compiler plans, "
            "though constant per M-bucket inside a single frozen binary."
        ),
    },
    {
        "field": "l2_working_set_bytes, dram_read_bytes, dram_write_bytes, kv_publish_bytes",
        "unit": "bytes (per 1 Transformer layer across active workers)",
        "source": "compiler_plan_z_pass (ace-opt ACEAccessProfileEmissionPass `ace.access_profile`)",
        "derivable_from_public_shape": False,
        "notes": (
            "Static compiler-modeled L2 active footprint (aPack + C_sub + W_panel) and estimated "
            "off-chip DDR traffic (including L2 partial-C or A spill when workingSet > l2_bytes). "
            "Distinct from gem5 hardware DRAM counters (which are runtime outcome y)."
        ),
    },
]


def compute_candidate3b_k_block(m: int, k: int, *, is_kv_proj: bool = False,
                               prefer_single_k: bool = False) -> int:
    """Legacy 512 KiB K-blocking shared by the emitter and analytical fallback."""
    mb = m // 16
    a_cols = (mb + 1) if (mb & (mb - 1)) == 0 else mb
    apack_per_k = 32 * a_cols
    # M16 can stream the weight once and retain C in tiles when all of
    # padded A fits in half of the legacy L2 budget.
    if prefer_single_k and m == 16 and apack_per_k * k <= 256 * 1024:
        return k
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
    if k_blk % 2:
        k_blk = k
    return k_blk


def _int_attr(text: str, key: str, default: Optional[int] = None) -> int:
    m = re.search(r"\b" + re.escape(key) + r"\s*=\s*(true|false|-?\d+)\b", text)
    if not m:
        if default is not None:
            return default
        raise ValueError(f"missing MLIR attribute {key}")
    tok = m.group(1)
    if tok in ("true", "false"):
        return int(tok == "true")
    return int(tok)


def projection_movement(p: dict) -> dict:
    """Count one worker's BF16 packing and FP32 partial-sum accesses before caching.

    The packed writes exclude unused padding. Weight streams count concurrent
    panel32 views, so their number does not imply extra off-chip weight reads.
    """
    for key in ("shape_m", "shape_n", "shape_k", "apack_repacks", "k_splits", "tile_n_blocks"):
        if type(p.get(key)) is not int or p[key] <= 0:
            raise ValueError(f"movement requires a positive integer {key}")
    m, n, k = p["shape_m"], p["shape_n"], p["shape_k"]
    repacks, splits, nb = p["apack_repacks"], p["k_splits"], p["tile_n_blocks"]
    if nb not in (2, 4, 8) or n % (16 * nb) or k % 2:
        raise ValueError("movement requires complete panel32 groups and BF16 pairs")
    a_bytes = 2 * m * k
    return {
        "a_scan_bytes": a_bytes * repacks,
        "a_extra_bytes": a_bytes * (repacks - 1),
        "partial_c_bytes": 8 * m * n * (splits - 1),
        "weight_streams": nb // 2,
        "packed_store_bytes": a_bytes * repacks,
    }


def _stage_movement(stage: dict) -> dict:
    """Sum projection costs across workers. The non-GEMM attention stage has none."""
    totals = {"a_extra_bytes": 0, "partial_c_bytes": 0, "extra_stream_weight_bytes": 0}
    for p in stage.get("projections", {}).values():
        cost = projection_movement(p)
        totals["a_extra_bytes"] += cost["a_extra_bytes"]
        totals["partial_c_bytes"] += cost["partial_c_bytes"]
        totals["extra_stream_weight_bytes"] += (cost["weight_streams"] - 1) * 2 * p["shape_k"] * p["shape_n"]
    return {key: value * stage["workers"] for key, value in totals.items()}


def mlir_projection_functions(opt_mlir_text: str):
    """Read the canonical ace-opt function format, preserving duplicate symbols."""
    funcs = re.findall(r"func\.func\s+@(\w+)\s*\((.*?)\n  \}", opt_mlir_text, re.S)
    if not funcs:
        raise ValueError("no func.func definitions found in opt.mlir")
    return funcs


def parse_mlir_access_profiles(opt_mlir_text: str, *, require_movement: bool = False, include_fused: bool = False) -> dict[str, dict]:
    """Parse per-projection `ace.access_profile` and tile-blocking attributes from `opt.mlir`."""
    parsed: dict[str, dict] = {}
    for fname, func in mlir_projection_functions(opt_mlir_text):
        profiles = re.findall(r'"ace\.access_profile"\(\)\s*<\{([^}]+)\}>', func)
        is_sib_fn = fname.endswith("_gate_up_proj") or fname.endswith("_qkv_proj")
        exp_p_cnt = (2 if fname.endswith("_gate_up_proj") else 3) if is_sib_fn else 1
        if len(profiles) != exp_p_cnt:
            raise ValueError(f"expected {exp_p_cnt} ace.access_profile ops in @{fname}, got {len(profiles)}")
        p_attrs = profiles[0]
        # Nested snake loops may also carry ace.k_block. Read the stage
        # attributes so a missing or stale stage value is observable.
        stages = re.findall(r"\}\)\s*\{([^{}]*\bace\.shape_m\b[^{}]*)\}\s*:\s*\(\)\s*->\s*\(\)", func)
        if require_movement and len(stages) != 1:
            raise ValueError(f"expected one hetero stage in @{fname}")
        body = stages[0] if len(stages) == 1 else func
        m = _int_attr(body, "ace.shape_m")
        n = _int_attr(body, "ace.shape_n")
        k = _int_attr(body, "ace.shape_k")
        k_blk = _int_attr(body, "ace.k_block", None if require_movement else k)
        has_n_blk = re.search(r"\bace\.n_block\b", body) is not None
        n_blk = _int_attr(body, "ace.n_block") if has_n_blk else n
        if not 0 < k_blk <= k or k_blk % 2 or not 0 < n_blk <= n:
            raise ValueError(f"invalid block size in @{fname}")
        k_splits = _int_attr(body, "ace.k_splits", None if require_movement else max(1, (k + k_blk - 1) // k_blk))
        n_blocks = _int_attr(body, "ace.n_blocks", None if require_movement else max(1, (n + n_blk - 1) // n_blk))
        mb = _int_attr(body, "ace.tile_m_blocks", None if require_movement else max(1, m // 16))
        nb = _int_attr(body, "ace.tile_n_blocks", None if require_movement else 2)
        anti_pad = bool(_int_attr(body, "ace.anti_alias_pad", None if require_movement else 1))
        a_cols = (mb + 1) if (anti_pad and (mb & (mb - 1)) == 0) else mb
        default_apack = (k_blk // 2) * a_cols * 32 * 2
        apack_bytes = _int_attr(body, "ace.apack_bytes", None if require_movement else default_apack)
        apack_repacks = _int_attr(body, "ace.apack_repacks", None if require_movement else (n_blocks if has_n_blk else 1))
        default_ws = apack_bytes + (mb * 16) * min(n, n_blk) * 4 + (nb * 16) * k_blk * 2
        l2_ws = _int_attr(body, "ace.l2_working_set_bytes", None if require_movement else default_ws)

        rd_bytes = sum(_int_attr(pa, "dram_read_bytes") for pa in profiles)
        wr_bytes = sum(_int_attr(pa, "dram_write_bytes") for pa in profiles)
        fl_total = sum(_int_attr(pa, "flops") for pa in profiles)
        kv_pub_total = sum(_int_attr(pa, "kv_publish_bytes") for pa in profiles)
        log_rd = _int_attr(body, "ace.logical_read_bytes", None if require_movement else 2 * m * k + 2 * k * n)
        log_wr = _int_attr(body, "ace.logical_write_bytes", None if require_movement else wr_bytes)

        if fname.endswith("_gate_up_swiglu_c512_proj"):
            short = "gate_up_swiglu_c512"
        elif fname.endswith("_gate_up_swiglu_c64_proj"):
            short = "gate_up_swiglu_c64"
        elif fname.endswith("_gate_up_swiglu_proj"):
            short = "gate_up_swiglu"
        elif fname.endswith("_down_c64_proj"):
            short = "down_c64"
        elif fname.endswith("_gate_up_proj"):
            short = "gate_up"
        elif fname.endswith("_qkv_proj"):
            short = "qkv"
        else:
            short = fname.rsplit("_", 2)[-2] if fname.endswith("_proj") else fname
        if short in parsed:
            raise ValueError(f"duplicate projection {short} in opt.mlir")
        is_swiglu_fn = short.startswith("gate_up_swiglu")
        if require_movement and not is_swiglu_fn:
            if (min(m, n, k, mb, log_rd, log_wr) <= 0 or m != 16 * mb or nb not in (2, 4, 8) or mb * nb > 8
                    or n % (16 * nb) or n_blk % (16 * nb) or k % 2
                    or apack_bytes != default_apack or l2_ws != default_ws
                    or k_splits != (k + k_blk - 1) // k_blk
                    or n_blocks != (n + n_blk - 1) // n_blk or apack_repacks != n_blocks):
                raise ValueError(f"inconsistent MLIR movement counts or grid in @{fname}")
        s_plans = re.findall(r'"ace\.schedule_plan"\(\)\s*<\{([^}]+)\}>', func)
        est_ace_ns = _int_attr(s_plans[0], "est_ace_ns", 0) if s_plans else 0
        rec = {
            "func": fname,
            "shape_m": m,
            "shape_n": n,
            "shape_k": k,
            "tile_m_blocks": mb,
            "tile_n_blocks": nb,
            "k_block": k_blk,
            "k_splits": k_splits,
            "use_n_block": has_n_blk,
            "n_block": min(n, n_blk),
            "n_blocks": n_blocks,
            "apack_bytes": apack_bytes,
            "apack_repacks": apack_repacks,
            "l2_working_set_bytes": l2_ws,
            "logical_read_bytes": log_rd,
            "logical_write_bytes": log_wr,
            "chunk_id": _int_attr(p_attrs, "chunk_id"),
            "ddr_channel_mask": _int_attr(p_attrs, "ddr_channel_mask"),
            "dram_read_bytes": rd_bytes,
            "dram_write_bytes": wr_bytes,
            "flops": fl_total,
            "kv_publish_bytes": kv_pub_total,
            "est_ace_ns": est_ace_ns,
            "overlap_beneficial": bool(_int_attr(p_attrs, "overlap_beneficial")),
            "preemptible_boundary": bool(_int_attr(p_attrs, "preemptible_boundary")),
            "source": "opt_mlir",
        }
        if re.search(r"\bace\.k_accum_split\s*=\s*true\b", body):
            rec["k_accum_split"] = True
        if is_swiglu_fn and "ace.out_cols" in body:
            rec.update({
                "out_cols": _int_attr(body, "ace.out_cols"),
                "n_stripes": _int_attr(body, "ace.n_stripes", n_blocks),
                "apack_calls": _int_attr(body, "ace.apack_calls", apack_repacks),
                "active_scratch_bytes": _int_attr(body, "ace.active_scratch_bytes", 0),
                "resident_reuse_bytes": _int_attr(body, "ace.resident_reuse_bytes", l2_ws),
                "stream_panel_bytes": _int_attr(body, "ace.stream_panel_bytes", 0),
                "streaming_weight_bytes": _int_attr(body, "ace.streaming_weight_bytes", 0),
                "partial_sum_bytes": _int_attr(body, "ace.partial_sum_bytes", 0),
                "est_matrix_mov": _int_attr(body, "ace.est_matrix_mov", 0),
                "l2_streaming_bypass": bool(re.search(r"\bace\.l2_streaming_bypass\b", body)),
            })
        parsed[short] = rec
        if "ace.panel32_group" in body:
            group = _int_attr(body, "ace.panel32_group")
            if (group not in (1, 2, 4) or nb != group * 2 or mb * nb > 8
                    or m != mb * 16 or n % (32 * group) or n_blk % (32 * group)):
                raise ValueError(f"inconsistent panel32 register grid in @{fname}")
            parsed[short]["panel32_group"] = group
    expected = {"q", "k", "v", "o", "gate", "up", "down"}
    extra_fused = {"qkv", "gate_up", "gate_up_swiglu", "gate_up_swiglu_c512", "gate_up_swiglu_c64", "down_c64"}
    keys = set(parsed.keys())
    if not expected.issubset(keys) or not (keys - expected).issubset(extra_fused):
        raise ValueError(f"expected projections {sorted(expected)} (+optional {sorted(extra_fused)}), got {sorted(keys)}")
    if not include_fused and (keys - expected):
        return {k: v for k, v in parsed.items() if k in expected}
    return parsed


def _analytic_worker_proj(local_m: int, n: int, k: int, *,
                          has_bias: bool = False,
                          has_residual: bool = False,
                          is_kv_proj: bool = False,
                          n_block_opt: int = 256,
                          l2_bytes: int = 512 * 1024) -> dict:
    """Fallback analytic model matching ACEAccessProfileEmissionPass ONLY when opt.mlir is absent."""
    k_blk = compute_candidate3b_k_block(local_m, k, is_kv_proj=is_kv_proj)
    k_splits = max(1, (k + k_blk - 1) // k_blk)
    mb = max(1, local_m // 16)
    nb = 2
    a_cols = (mb + 1) if (mb & (mb - 1)) == 0 else mb
    apack_bytes = (k_blk // 2) * a_cols * 32 * 2

    use_n_blk = (not is_kv_proj) and (k_blk < k) and (n_block_opt > 0) and (n > n_block_opt)
    eff_n = min(n, max(32, (n_block_opt // 32) * 32)) if use_n_blk else n
    n_blocks = max(1, (n + eff_n - 1) // eff_n)
    apack_repacks = n_blocks if use_n_blk else 1

    log_rd = 2 * local_m * k + 2 * k * n + (4 * n if has_bias else 0) + (4 * local_m * n if has_residual else 0)
    kv_pub = 2 * local_m * n if is_kv_proj else 0
    log_wr = kv_pub if is_kv_proj else 4 * local_m * n

    c_sub_bytes = (mb * 16) * eff_n * 4
    w_panel_bytes = (nb * 16) * k_blk * 2
    l2_ws = apack_bytes + c_sub_bytes + w_panel_bytes

    rd_bytes = log_rd
    wr_bytes = log_wr
    if k_splits > 1 and l2_ws > l2_bytes:
        rd_bytes += (k_splits - 1) * 4 * local_m * n
        wr_bytes += (k_splits - 1) * 4 * local_m * n
    if apack_repacks > 1 and (2 * local_m * k + c_sub_bytes + apack_bytes) > l2_bytes:
        a_spill = min(2 * local_m * k, (2 * local_m * k + c_sub_bytes + apack_bytes) - l2_bytes)
        rd_bytes += (apack_repacks - 1) * a_spill

    return {
        "shape_m": local_m,
        "shape_n": n,
        "shape_k": k,
        "tile_m_blocks": mb,
        "tile_n_blocks": nb,
        "k_block": k_blk,
        "k_splits": k_splits,
        "use_n_block": use_n_blk,
        "n_block": eff_n,
        "n_blocks": n_blocks,
        "apack_bytes": apack_bytes,
        "apack_repacks": apack_repacks,
        "l2_working_set_bytes": l2_ws,
        "logical_read_bytes": log_rd,
        "logical_write_bytes": log_wr,
        "dram_read_bytes": rd_bytes,
        "dram_write_bytes": wr_bytes,
        "flops": 2 * local_m * n * k,
        "kv_publish_bytes": kv_pub,
        "source": "config_analytic_fallback",
    }


def build_compiled_stage_profile(
    cfg: dict,
    *,
    tp: int = 4,
    ffn_tp: Optional[int] = 8,
    prefill_threads: int = 8,
    prefill_ch_mask: int = 15,
    pim_ch_mask: int = 15,
    decode_micro_batch: int = 0,
    mlir_variants: Optional[dict[int, str]] = None,
    n_block_opt: int = 256,
    l2_bytes: int = 512 * 1024,
    include_movement: bool = False,
    compiler_plan: Optional[dict] = None,
) -> dict:
    """Build a three-bucket stage profile.

    Opt-in movement features require all three local M variants, including for
    tp=1. They describe loop accesses independently of the DDR traffic model.
    """
    eff_ftp = tp if ffn_tp is None else ffn_tp
    if tp == 1:
        eff_ftp = 1
        prefill_threads = 1

    d = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    dh = int(cfg["head_dim"])
    kv = hkv * dh
    layers = int(cfg["num_hidden_layers"])
    qkv_bias = bool(cfg.get("qkv_bias", False))

    # Schema 1 stays readable as recorded. Schema 2 describes the functions
    # selected by the TP dispatch table, including out-of-kernel fixups.
    executed = bool(compiler_plan and compiler_plan.get("version") == 2 and tp > 1)
    fusion = compiler_plan["prefill"]["fusion"] if executed else {}
    v_fused = fusion.get("kv_epilogue", True)
    parsed_by_local_m: dict[int, dict[str, dict]] = {}
    mlir_sha256_by_local_m: dict[str, str] = {}
    if mlir_variants:
        for loc_m, text in sorted(mlir_variants.items()):
            im = int(loc_m)
            if im not in BUCKET_ROWS:
                raise ValueError(f"unexpected local_m {im}; expected subset of {BUCKET_ROWS}")
            parsed = parse_mlir_access_profiles(text, require_movement=include_movement, include_fused=True)
            if include_movement and any(p["shape_m"] != im for p in parsed.values()):
                raise ValueError(f"MLIR shape_m mismatch for movement variant M={im}")
            if executed:
                bodies = dict(mlir_projection_functions(text))
                for desc in parsed.values():
                    func = bodies[desc["func"]]
                    desc["pipeline"] = {
                        "enabled": bool(_int_attr(func, "ace.scheduled_swp", 0)),
                        "unroll": _int_attr(func, "ace.k_unroll", 1),
                        "distance": _int_attr(func, "ace.prefetch_dist", 0),
                        "prefetch_sites": func.count('"ace.prefetch"('),
                    }
            parsed_by_local_m[im] = parsed
            mlir_sha256_by_local_m[str(im)] = hashlib.sha256(text.encode("utf-8")).hexdigest()

    required_local_ms = list(BUCKET_ROWS) if tp > 1 or include_movement else [64]
    verified_local_ms = sorted(parsed_by_local_m.keys())
    full_mlir_verified = all(m in parsed_by_local_m for m in required_local_ms)
    if include_movement and not full_mlir_verified:
        raise ValueError(f"include_movement requires complete opt.mlir variants for M={BUCKET_ROWS}")

    buckets = []
    for padded_m in BUCKET_ROWS:
        if tp > 1:
            attn_groups = min(prefill_threads // tp, padded_m // 16)
            ffn_groups = min(prefill_threads // eff_ftp, padded_m // 16)
        else:
            attn_groups = 1
            ffn_groups = 1
        loc_m_attn = padded_m // attn_groups
        loc_m_ffn = padded_m // ffn_groups
        attn_workers = attn_groups * tp
        ffn_workers = ffn_groups * eff_ftp
        bucket_mlir_verified = (loc_m_attn in parsed_by_local_m) and (loc_m_ffn in parsed_by_local_m)
        if include_movement and not bucket_mlir_verified:
            raise ValueError(f"missing local opt.mlir for movement in M={padded_m} bucket")

        def worker_desc(proj: str, loc_m: int, n_loc: int, k_loc: int,
                        bias: bool = False, res: bool = False, kv_p: bool = False) -> dict:
            expected_flops = 2 * loc_m * n_loc * k_loc
            if loc_m in parsed_by_local_m:
                mp = copy.deepcopy(parsed_by_local_m[loc_m][proj])
                if (mp["shape_m"], mp["shape_n"], mp["shape_k"]) != (loc_m, n_loc, k_loc):
                    raise ValueError(
                        f"MLIR shape mismatch for {proj}@m{loc_m}: "
                        f"got {(mp['shape_m'], mp['shape_n'], mp['shape_k'])}, "
                        f"expected {(loc_m, n_loc, k_loc)}"
                    )
                if mp["flops"] != expected_flops:
                    raise ValueError(
                        f"MLIR FLOP mismatch for {proj}@m{loc_m}: {mp['flops']} != {expected_flops}"
                    )
                if mp["dram_read_bytes"] <= 0 or mp["dram_write_bytes"] <= 0:
                    raise ValueError(f"non-positive MLIR byte count in {proj}@m{loc_m}")
                # CRITICAL: Return MLIR-emitted values directly as the single source of truth!
                return mp
            return _analytic_worker_proj(
                loc_m, n_loc, k_loc, has_bias=bias, has_residual=res,
                is_kv_proj=kv_p, n_block_opt=n_block_opt, l2_bytes=l2_bytes,
            )

        q_w = worker_desc("q", loc_m_attn, d // tp, d, bias=qkv_bias)
        k_w = worker_desc("k", loc_m_attn, kv // tp, d, bias=qkv_bias)
        v_w = worker_desc("v", loc_m_attn, kv // tp, d, bias=qkv_bias, kv_p=True)
        o_w = worker_desc("o", loc_m_attn, d, d // tp, res=(tp == 1))
        g_w = worker_desc("gate", loc_m_ffn, inter // eff_ftp, d)
        u_w = worker_desc("up", loc_m_ffn, inter // eff_ftp, d)
        dn_w = worker_desc("down", loc_m_ffn, d, inter // eff_ftp, res=(eff_ftp == 1))

        qkv_f = parsed_by_local_m.get(loc_m_attn, {}).get("qkv")
        qkv_stage = {
            "source": qkv_f["source"] if qkv_f else q_w["source"],
            "local_m": loc_m_attn,
            "logical_read_bytes": attn_workers * (qkv_f["logical_read_bytes"] if qkv_f else (q_w["logical_read_bytes"] + k_w["logical_read_bytes"] + v_w["logical_read_bytes"])),
            "logical_write_bytes": attn_workers * (qkv_f["logical_write_bytes"] if qkv_f else (q_w["logical_write_bytes"] + k_w["logical_write_bytes"] + v_w["logical_write_bytes"])),
            "dram_read_bytes": attn_workers * (qkv_f["dram_read_bytes"] if qkv_f else (q_w["dram_read_bytes"] + k_w["dram_read_bytes"] + v_w["dram_read_bytes"])),
            "dram_write_bytes": attn_workers * (qkv_f["dram_write_bytes"] if qkv_f else (q_w["dram_write_bytes"] + k_w["dram_write_bytes"] + v_w["dram_write_bytes"])),
            "l2_working_set_bytes": qkv_f["l2_working_set_bytes"] if qkv_f else max(q_w["l2_working_set_bytes"], k_w["l2_working_set_bytes"], v_w["l2_working_set_bytes"]),
            "apack_repacks": qkv_f["apack_repacks"] if qkv_f else (q_w["apack_repacks"] + k_w["apack_repacks"] + v_w["apack_repacks"]),
            "flops": attn_workers * (q_w["flops"] + k_w["flops"] + v_w["flops"]),
            "kv_publish_bytes": attn_workers * v_w["kv_publish_bytes"],
            "k_block": min(q_w["k_block"], k_w["k_block"], v_w["k_block"]),
            "k_splits": max(q_w["k_splits"], k_w["k_splits"], v_w["k_splits"]),
            "n_block": min(q_w["n_block"], k_w["n_block"], v_w["n_block"]),
            "n_blocks": q_w["n_blocks"] + k_w["n_blocks"] + v_w["n_blocks"],
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 2 * d * (d + 2 * kv),
            "weight_bytes_sharded_reads": attn_groups * 2 * d * (d + 2 * kv),
            "projections": {"qkv": qkv_f} if qkv_f else {"q": q_w, "k": k_w, "v": v_w},
        }
        # Runtime non-GEMM Attention + RoPE + K-pack + prefix staging (not an ace-opt GEMM kernel)
        attn_kv_stage = {
            "source": "runtime_non_gemm_contract",
            "local_m": loc_m_attn,
            "logical_read_bytes": padded_m * (2 * d + 4 * kv),
            "logical_write_bytes": padded_m * (6 * d + 2 * kv),
            "dram_read_bytes": padded_m * (2 * d + 4 * kv),
            "dram_write_bytes": padded_m * (6 * d + 2 * kv),
            "l2_working_set_bytes": loc_m_attn * (kv // tp) * 4,
            "apack_repacks": 0,
            "flops": 4 * padded_m * padded_m * hq * dh,
            "kv_publish_bytes": 2 * padded_m * kv,
            "k_block": padded_m,
            "k_splits": 1,
            "n_block": dh,
            "n_blocks": 1,
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 0,
            "weight_bytes_sharded_reads": 0,
        }
        o_reduce_rd = (tp * padded_m * d * 4 + padded_m * d * 4) if tp > 1 else 0
        o_reduce_wr = (padded_m * d * (4 + 2)) if tp > 1 else 0
        o_stage = {
            "source": o_w["source"],
            "local_m": loc_m_attn,
            "logical_read_bytes": attn_workers * o_w["logical_read_bytes"] + o_reduce_rd,
            "logical_write_bytes": attn_workers * o_w["logical_write_bytes"] + o_reduce_wr,
            "dram_read_bytes": attn_workers * o_w["dram_read_bytes"] + o_reduce_rd,
            "dram_write_bytes": attn_workers * o_w["dram_write_bytes"] + o_reduce_wr,
            "l2_working_set_bytes": o_w["l2_working_set_bytes"],
            "apack_repacks": o_w["apack_repacks"],
            "flops": attn_workers * o_w["flops"],
            "kv_publish_bytes": 0,
            "k_block": o_w["k_block"],
            "k_splits": o_w["k_splits"],
            "n_block": o_w["n_block"],
            "n_blocks": o_w["n_blocks"],
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 2 * d * d,
            "weight_bytes_sharded_reads": attn_groups * 2 * d * d,
            "projections": {"o": o_w},
        }
        dn_reduce_rd = (eff_ftp * padded_m * d * 4 + padded_m * d * 4) if eff_ftp > 1 else 0
        dn_reduce_wr = (padded_m * d * 4) if eff_ftp > 1 else 0
        gu_f = parsed_by_local_m.get(loc_m_ffn, {}).get("gate_up")
        ffn_stage = {
            "source": gu_f["source"] if gu_f else g_w["source"],
            "local_m": loc_m_ffn,
            "logical_read_bytes": ffn_workers * ((gu_f["logical_read_bytes"] if gu_f else (g_w["logical_read_bytes"] + u_w["logical_read_bytes"])) + dn_w["logical_read_bytes"]) + dn_reduce_rd,
            "logical_write_bytes": ffn_workers * ((gu_f["logical_write_bytes"] if gu_f else (g_w["logical_write_bytes"] + u_w["logical_write_bytes"])) + dn_w["logical_write_bytes"]) + dn_reduce_wr,
            "dram_read_bytes": ffn_workers * ((gu_f["dram_read_bytes"] if gu_f else (g_w["dram_read_bytes"] + u_w["dram_read_bytes"])) + dn_w["dram_read_bytes"]) + dn_reduce_rd,
            "dram_write_bytes": ffn_workers * ((gu_f["dram_write_bytes"] if gu_f else (g_w["dram_write_bytes"] + u_w["dram_write_bytes"])) + dn_w["dram_write_bytes"]) + dn_reduce_wr,
            "l2_working_set_bytes": max(gu_f["l2_working_set_bytes"] if gu_f else max(g_w["l2_working_set_bytes"], u_w["l2_working_set_bytes"]), dn_w["l2_working_set_bytes"]),
            "apack_repacks": (gu_f["apack_repacks"] if gu_f else (g_w["apack_repacks"] + u_w["apack_repacks"])) + dn_w["apack_repacks"],
            "flops": ffn_workers * (g_w["flops"] + u_w["flops"] + dn_w["flops"]),
            "kv_publish_bytes": 0,
            "k_block": min(g_w["k_block"], u_w["k_block"], dn_w["k_block"]),
            "k_splits": max(g_w["k_splits"], u_w["k_splits"], dn_w["k_splits"]),
            "n_block": min(g_w["n_block"], u_w["n_block"], dn_w["n_block"]),
            "n_blocks": g_w["n_blocks"] + u_w["n_blocks"] + dn_w["n_blocks"],
            "workers": ffn_workers,
            "row_groups": ffn_groups,
            "weight_bytes_unique": 6 * d * inter,
            "weight_bytes_sharded_reads": ffn_groups * 6 * d * inter,
            "projections": {"gate_up": gu_f, "down": dn_w} if gu_f else {"gate": g_w, "up": u_w, "down": dn_w},
        }
        if executed:
            for stage in (qkv_stage, o_stage, ffn_stage):
                selected = list(stage["projections"].values())
                for key in ("k_block", "n_block"):
                    stage[key] = min(x[key] for x in selected)
                stage["k_splits"] = max(x["k_splits"] for x in selected)
                for key in ("n_blocks", "apack_repacks"):
                    stage[key] = sum(x[key] for x in selected)
                stage["flops"] = stage["workers"] * sum(x["flops"] for x in selected)
            # Post-ops executed in ace_slice_qkv_tensor. Count one bias vector
            # per worker and a read+write pass over the FP32 outputs. These are
            # logical L1/L2 demands, not guaranteed external DDR transfers.
            do_bias = qkv_bias and not fusion.get("bias_residual_tile", True)
            elements = padded_m * (d + 2 * kv)
            bias_bytes = 4 * attn_groups * (d + 2 * kv) if do_bias else 0
            bias_rmw = 4 * elements if do_bias else 0
            read_v = 0 if v_fused else 4 * padded_m * kv
            write_v = 0 if v_fused else 2 * padded_m * kv
            qkv_stage["host_fixup"] = dict(bias_bytes=bias_bytes, bias_rmw_bytes=2*bias_rmw,
                                            pack_read_bytes=read_v, pack_write_bytes=write_v)
            qkv_stage["logical_read_bytes"] += bias_bytes + bias_rmw + read_v
            qkv_stage["logical_write_bytes"] += bias_rmw + write_v
        if include_movement:
            for stage in (qkv_stage, attn_kv_stage, o_stage, ffn_stage):
                stage["movement"] = _stage_movement(stage)
        buckets.append({
            "padded_m": padded_m,
            "bucket_mlir_verified": bucket_mlir_verified,
            "tp_attn": tp,
            "tp_ffn": eff_ftp,
            "attn_groups": attn_groups,
            "ffn_groups": ffn_groups,
            "local_m_attn": loc_m_attn,
            "local_m_ffn": loc_m_ffn,
            "m16_fused_qkv_attn_o": bool(tp > 1 and attn_groups == 1),
            "stages": {
                "qkv": qkv_stage,
                "attn_kv": attn_kv_stage,
                "o_proj": o_stage,
                "ffn": ffn_stage,
            },
        })

    decode_desc = {
        "weight_bytes_per_layer": 2 * d * (2 * d + 2 * kv + 3 * inter),
        "kv_bytes_per_token_per_layer": 4 * kv,
        "linear_cmds_per_microbatch": 7,
        "kv_cmds_per_req": 2 * hkv,
        "decode_micro_batch": max(0, int(decode_micro_batch)),
    }
    kv_semantics = {
        "shared_single_copy_weights": bool(prefill_ch_mask == 15 and pim_ch_mask == 15),
        "v_proj_bf16_epilogue_fused": bool(v_fused),
        "k_proj_requires_fp32_rope_then_avx_pack": True,
        "staged_prefix_to_pim_cache_memcpy_on_publish": True,
        "true_zero_copy_kv": False,
    }
    prof = {
        "version": 2,
        "mlir_verified": full_mlir_verified,
        "required_local_ms": required_local_ms,
        "verified_local_ms": verified_local_ms,
        "mlir_sha256_by_local_m": mlir_sha256_by_local_m,
        "stage_order": list(STAGE_ORDER),
        "permuted_shift": 0,
        "hidden_size": d,
        "intermediate_size": inter,
        "num_q_heads": hq,
        "num_kv_heads": hkv,
        "head_dim": dh,
        "num_layers": layers,
        "prefill_ch_mask": int(prefill_ch_mask),
        "pim_ch_mask": int(pim_ch_mask),
        "l2_capacity_bytes": int(l2_bytes),
        "kv_publication_semantics": kv_semantics,
        "field_provenance": FIELD_PROVENANCE_TABLE,
        "buckets": buckets,
        "decode": decode_desc,
    }
    if compiler_plan is not None:
        digest = compiler_plan.get("sha256") if isinstance(compiler_plan, dict) else None
        if not digest:
            raise ValueError("compiler_plan must contain a lowering-plan sha256")
        prof["compiler_plan_sha256"] = str(digest)
    canonical = json.dumps(prof, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prof["profile_sha256"] = hashlib.sha256(canonical).hexdigest()
    return prof


def permute_stage_profile(profile: dict, shift: int = 1) -> dict:
    """Rotate stage descriptors by `shift % 4` while preserving exact 1-layer byte & FLOP totals."""
    s_mod = shift % len(STAGE_ORDER)
    if s_mod == 0:
        return copy.deepcopy(profile)
    out = copy.deepcopy(profile)
    out.pop("profile_sha256", None)
    out["permuted_shift"] = (int(profile.get("permuted_shift", 0)) + s_mod) % len(STAGE_ORDER)
    for b_src, b_dst in zip(profile["buckets"], out["buckets"]):
        orig_rd = sum(b_src["stages"][k]["dram_read_bytes"] for k in STAGE_ORDER)
        orig_wr = sum(b_src["stages"][k]["dram_write_bytes"] for k in STAGE_ORDER)
        orig_fl = sum(b_src["stages"][k]["flops"] for k in STAGE_ORDER)
        rotated = {}
        for idx, name in enumerate(STAGE_ORDER):
            src_name = STAGE_ORDER[(idx + s_mod) % len(STAGE_ORDER)]
            rotated[name] = copy.deepcopy(b_src["stages"][src_name])
        b_dst["stages"] = rotated
        if (sum(rotated[k]["dram_read_bytes"] for k in STAGE_ORDER) != orig_rd or
                sum(rotated[k]["dram_write_bytes"] for k in STAGE_ORDER) != orig_wr or
                sum(rotated[k]["flops"] for k in STAGE_ORDER) != orig_fl):
            raise AssertionError("stage permutation violated layer byte/FLOP conservation")
    canonical = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out["profile_sha256"] = hashlib.sha256(canonical).hexdigest()
    return out


def emit_stage_profile_header(profile: dict, symbol: str = "ace_compiled_stage_profile") -> str:
    """Emit a C11/C++20 static const `ace_compiled_model_profile_t` header (`stage_profile.h`)."""
    vmask = 0
    for loc_m in profile.get("verified_local_ms", []):
        if loc_m == 16:
            vmask |= 1
        elif loc_m == 32:
            vmask |= 2
        elif loc_m == 64:
            vmask |= 4
    lines = [
        "#ifndef ACE_GENERATED_STAGE_PROFILE_H",
        "#define ACE_GENERATED_STAGE_PROFILE_H",
        '#include "ace/Runtime/ace_stage_profile.h"',
        f'#define ACE_STAGE_PROFILE_SHA256 "{profile.get("profile_sha256", "")}"',
        f"#define ACE_STAGE_PROFILE_MLIR_VERIFIED {1 if profile.get('mlir_verified') else 0}u",
        f"#define ACE_STAGE_PROFILE_VERIFIED_MASK {vmask}u",
        f"static const ace_compiled_model_profile_t {symbol} = {{",
        f"    {int(profile['version'])}u,",
        f"    {int(profile['hidden_size'])}u,",
        f"    {int(profile['intermediate_size'])}u,",
        f"    {int(profile['num_q_heads'])}u,",
        f"    {int(profile['num_kv_heads'])}u,",
        f"    {int(profile['head_dim'])}u,",
        f"    {int(profile['num_layers'])}u,",
        f"    {int(profile['prefill_ch_mask'])}u,",
        f"    {int(profile['pim_ch_mask'])}u,",
        "    {",
    ]
    for b in profile["buckets"]:
        lines.extend([
            "        {",
            f"            {int(b['padded_m'])}u, {int(b['tp_attn'])}u, {int(b['tp_ffn'])}u, "
            f"{int(b['attn_groups'])}u, {int(b['ffn_groups'])}u, {1 if b['m16_fused_qkv_attn_o'] else 0}u,",
            "            {",
        ])
        for sname in STAGE_ORDER:
            st = b["stages"][sname]
            work = float(st["time_work"]) if profile["version"] == 3 else 0.0
            lines.append(
                f"                {{{int(st['dram_read_bytes'])}ULL, {int(st['dram_write_bytes'])}ULL, "
                f"{int(st['flops'])}ULL, {int(st['kv_publish_bytes'])}ULL, "
                f"{int(st['k_block'])}u, {int(st['k_splits'])}u, "
                f"{int(st['workers'])}u, {int(st['row_groups'])}u, "
                f"{int(st['logical_read_bytes'])}ULL, {int(st['logical_write_bytes'])}ULL, "
                f"{int(st['l2_working_set_bytes'])}ULL, {int(st['n_block'])}u, "
                f"{int(st['n_blocks'])}u, {int(st['apack_repacks'])}u, {work!r}}}, /* {sname} */"
            )
        lines.extend(["            }", "        },"])
    dec = profile["decode"]
    lines.extend([
        "    },",
        f"    {{{int(dec['weight_bytes_per_layer'])}ULL, {int(dec['kv_bytes_per_token_per_layer'])}ULL, "
        f"{int(dec['linear_cmds_per_microbatch'])}u, {int(dec['kv_cmds_per_req'])}u, "
        f"{int(dec['decode_micro_batch'])}u}}",
        "};",
        "#endif /* ACE_GENERATED_STAGE_PROFILE_H */",
        "",
    ])
    return "\n".join(lines)
