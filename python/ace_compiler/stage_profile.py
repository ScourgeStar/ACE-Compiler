"""Extract and emit stage-level byte, FLOP, and L2-blocking descriptors from ace-opt MLIR.

Bridges MLIR `"ace.access_profile"` / `"ace.hetero_stage"` attributes emitted during
`tensor_m{16,32,64}` compilation to:
  1. `plan.json["stage_profile"]` (structured compiler descriptor dictionary),
  2. `stage_profile.h` (`ace_compiled_model_profile_t` C11/C++20 initializer),
  3. `permute_stage_profile()` (total-byte-preserving stage rotation for B3 causal ablation).
"""
from __future__ import annotations

import copy
import re
from typing import Optional

STAGE_ORDER = ("qkv", "attn_kv", "o_proj", "ffn")
BUCKET_ROWS = (16, 32, 64)


def compute_candidate3b_k_block(m: int, k: int, *, is_kv_proj: bool = False) -> int:
    """Exact mirror of Candidate-3B L2-capacity-aware K-blocking in pipeline._emit_tail_func."""
    mb = m // 16
    a_cols = (mb + 1) if (mb & (mb - 1)) == 0 else mb
    apack_per_k = 32 * a_cols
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


def _int_attr(text: str, key: str) -> int:
    m = re.search(r"\b" + re.escape(key) + r"\s*=\s*(true|false|-?\d+)\b", text)
    if not m:
        raise ValueError(f"missing MLIR attribute {key}")
    tok = m.group(1)
    if tok in ("true", "false"):
        return int(tok == "true")
    return int(tok)


def parse_mlir_access_profiles(opt_mlir_text: str) -> dict[str, dict]:
    """Parse per-projection `ace.access_profile` and tile-blocking attributes from `opt.mlir`."""
    funcs = re.findall(r"func\.func\s+@(\w+)\s*\((.*?)\n  \}", opt_mlir_text, re.S)
    if not funcs:
        raise ValueError("no func.func definitions found in opt.mlir")
    parsed: dict[str, dict] = {}
    for fname, body in funcs:
        prof_m = re.search(r'"ace\.access_profile"\(\)\s*<\{([^}]+)\}>', body)
        if not prof_m:
            raise ValueError(f"missing ace.access_profile op in @{fname}")
        p_attrs = prof_m.group(1)
        m = _int_attr(body, "ace.shape_m")
        n = _int_attr(body, "ace.shape_n")
        k = _int_attr(body, "ace.shape_k")
        k_blk_m = re.search(r"\bace\.k_block\s*=\s*(\d+)\b", body)
        k_blk = int(k_blk_m.group(1)) if k_blk_m else k
        short = fname.rsplit("_", 2)[-2] if fname.endswith("_proj") else fname
        parsed[short] = {
            "func": fname,
            "shape_m": m,
            "shape_n": n,
            "shape_k": k,
            "k_block": k_blk,
            "k_splits": max(1, (k + k_blk - 1) // k_blk),
            "chunk_id": _int_attr(p_attrs, "chunk_id"),
            "ddr_channel_mask": _int_attr(p_attrs, "ddr_channel_mask"),
            "dram_read_bytes": _int_attr(p_attrs, "dram_read_bytes"),
            "dram_write_bytes": _int_attr(p_attrs, "dram_write_bytes"),
            "flops": _int_attr(p_attrs, "flops"),
            "kv_publish_bytes": _int_attr(p_attrs, "kv_publish_bytes"),
            "overlap_beneficial": bool(_int_attr(p_attrs, "overlap_beneficial")),
            "preemptible_boundary": bool(_int_attr(p_attrs, "preemptible_boundary")),
        }
    expected = {"q", "k", "v", "o", "gate", "up", "down"}
    if set(parsed.keys()) != expected:
        raise ValueError(f"expected projections {sorted(expected)}, got {sorted(parsed.keys())}")
    return parsed


def _analytic_worker_proj(local_m: int, n: int, k: int, *,
                          has_bias: bool = False,
                          has_residual: bool = False,
                          is_kv_proj: bool = False) -> dict:
    """Exact single-worker projection bytes & FLOPs under Candidate-3B K-blocking."""
    k_blk = compute_candidate3b_k_block(local_m, k, is_kv_proj=is_kv_proj)
    k_splits = max(1, (k + k_blk - 1) // k_blk)
    # BF16 activation A [local_m, k] + VNNI2 BF16 weights [k, n]
    rd_bytes = 2 * local_m * k + 2 * k * n
    if has_bias:
        rd_bytes += 4 * n
    if has_residual:
        rd_bytes += 4 * local_m * n
    # When k_splits > 1, partial FP32 C [local_m, n] is reloaded (k_splits - 1) times
    if k_splits > 1:
        rd_bytes += (k_splits - 1) * 4 * local_m * n
    wr_bytes = k_splits * 4 * local_m * n
    kv_pub = 2 * local_m * n if is_kv_proj else 0
    wr_bytes += kv_pub
    return {
        "shape_m": local_m,
        "shape_n": n,
        "shape_k": k,
        "k_block": k_blk,
        "k_splits": k_splits,
        "dram_read_bytes": rd_bytes,
        "dram_write_bytes": wr_bytes,
        "flops": 2 * local_m * n * k,
        "kv_publish_bytes": kv_pub,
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
) -> dict:
    """Build exact 3-bucket (`M in {16, 32, 64}`) stage profile from config + optional MLIR."""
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

    parsed_by_local_m: dict[int, dict[str, dict]] = {}
    if mlir_variants:
        for loc_m, text in mlir_variants.items():
            parsed_by_local_m[int(loc_m)] = parse_mlir_access_profiles(text)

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

        def worker_desc(proj: str, loc_m: int, n_loc: int, k_loc: int,
                        bias: bool = False, res: bool = False, kv_p: bool = False) -> dict:
            analytic = _analytic_worker_proj(
                loc_m, n_loc, k_loc, has_bias=bias, has_residual=res, is_kv_proj=kv_p
            )
            if loc_m in parsed_by_local_m:
                mp = parsed_by_local_m[loc_m][proj]
                if (mp["shape_m"], mp["shape_n"], mp["shape_k"]) != (loc_m, n_loc, k_loc):
                    raise ValueError(
                        f"MLIR shape mismatch for {proj}@m{loc_m}: "
                        f"got {(mp['shape_m'], mp['shape_n'], mp['shape_k'])}, "
                        f"expected {(loc_m, n_loc, k_loc)}"
                    )
                if mp["flops"] != analytic["flops"]:
                    raise ValueError(
                        f"MLIR FLOP mismatch for {proj}@m{loc_m}: {mp['flops']} != {analytic['flops']}"
                    )
                analytic["k_block"] = mp["k_block"]
                analytic["k_splits"] = mp["k_splits"]
                analytic["mlir_dram_read_bytes"] = mp["dram_read_bytes"]
                analytic["mlir_dram_write_bytes"] = mp["dram_write_bytes"]
            return analytic

        q_w = worker_desc("q", loc_m_attn, d // tp, d, bias=qkv_bias)
        k_w = worker_desc("k", loc_m_attn, kv // tp, d, bias=qkv_bias)
        v_w = worker_desc("v", loc_m_attn, kv // tp, d, bias=qkv_bias, kv_p=True)
        o_w = worker_desc("o", loc_m_attn, d, d // tp, res=(tp == 1))
        g_w = worker_desc("gate", loc_m_ffn, inter // eff_ftp, d)
        u_w = worker_desc("up", loc_m_ffn, inter // eff_ftp, d)
        dn_w = worker_desc("down", loc_m_ffn, d, inter // eff_ftp, res=(eff_ftp == 1))

        qkv_stage = {
            "dram_read_bytes": attn_workers * (q_w["dram_read_bytes"] + k_w["dram_read_bytes"] + v_w["dram_read_bytes"]),
            "dram_write_bytes": attn_workers * (q_w["dram_write_bytes"] + k_w["dram_write_bytes"] + v_w["dram_write_bytes"]),
            "flops": attn_workers * (q_w["flops"] + k_w["flops"] + v_w["flops"]),
            "kv_publish_bytes": attn_workers * v_w["kv_publish_bytes"],
            "k_block": min(q_w["k_block"], k_w["k_block"], v_w["k_block"]),
            "k_splits": max(q_w["k_splits"], k_w["k_splits"], v_w["k_splits"]),
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 2 * d * (d + 2 * kv),
            "weight_bytes_sharded_reads": attn_groups * 2 * d * (d + 2 * kv),
        }
        # Baseline static local-chunk KV read/write across workers (pos_offset=0 baseline;
        # dynamic prefix pos_offset KV working set is added via kv_workset_bytes_per_core).
        attn_kv_stage = {
            "dram_read_bytes": padded_m * (2 * d + 4 * kv),
            "dram_write_bytes": padded_m * (6 * d + 2 * kv),
            "flops": 4 * padded_m * padded_m * hq * dh,
            "kv_publish_bytes": 2 * padded_m * kv,
            "k_block": padded_m,
            "k_splits": 1,
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 0,
            "weight_bytes_sharded_reads": 0,
        }
        # Include cross-shard TP partial FP32 reduction traffic when tp > 1
        o_reduce_rd = (tp * padded_m * d * 4 + padded_m * d * 4) if tp > 1 else 0
        o_reduce_wr = (padded_m * d * (4 + 2)) if tp > 1 else 0
        o_stage = {
            "dram_read_bytes": attn_workers * o_w["dram_read_bytes"] + o_reduce_rd,
            "dram_write_bytes": attn_workers * o_w["dram_write_bytes"] + o_reduce_wr,
            "flops": attn_workers * o_w["flops"],
            "kv_publish_bytes": 0,
            "k_block": o_w["k_block"],
            "k_splits": o_w["k_splits"],
            "workers": attn_workers,
            "row_groups": attn_groups,
            "weight_bytes_unique": 2 * d * d,
            "weight_bytes_sharded_reads": attn_groups * 2 * d * d,
        }
        dn_reduce_rd = (eff_ftp * padded_m * d * 4 + padded_m * d * 4) if eff_ftp > 1 else 0
        dn_reduce_wr = (padded_m * d * 4) if eff_ftp > 1 else 0
        ffn_stage = {
            "dram_read_bytes": ffn_workers * (g_w["dram_read_bytes"] + u_w["dram_read_bytes"] + dn_w["dram_read_bytes"]) + dn_reduce_rd,
            "dram_write_bytes": ffn_workers * (g_w["dram_write_bytes"] + u_w["dram_write_bytes"] + dn_w["dram_write_bytes"]) + dn_reduce_wr,
            "flops": ffn_workers * (g_w["flops"] + u_w["flops"] + dn_w["flops"]),
            "kv_publish_bytes": 0,
            "k_block": min(g_w["k_block"], u_w["k_block"], dn_w["k_block"]),
            "k_splits": max(g_w["k_splits"], u_w["k_splits"], dn_w["k_splits"]),
            "workers": ffn_workers,
            "row_groups": ffn_groups,
            "weight_bytes_unique": 6 * d * inter,
            "weight_bytes_sharded_reads": ffn_groups * 6 * d * inter,
        }
        buckets.append({
            "padded_m": padded_m,
            "tp_attn": tp,
            "tp_ffn": eff_ftp,
            "attn_groups": attn_groups,
            "ffn_groups": ffn_groups,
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
    return {
        "version": 1,
        "mlir_verified": bool(parsed_by_local_m),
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
        "buckets": buckets,
        "decode": decode_desc,
    }


def permute_stage_profile(profile: dict, shift: int = 1) -> dict:
    """Rotate stage descriptors by `shift % 4` while preserving exact 1-layer byte & FLOP totals."""
    s_mod = shift % len(STAGE_ORDER)
    if s_mod == 0:
        return copy.deepcopy(profile)
    out = copy.deepcopy(profile)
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
    return out


def emit_stage_profile_header(profile: dict, symbol: str = "ace_compiled_stage_profile") -> str:
    """Emit a C11/C++20 static const `ace_compiled_model_profile_t` header (`stage_profile.h`)."""
    lines = [
        "#ifndef ACE_GENERATED_STAGE_PROFILE_H",
        "#define ACE_GENERATED_STAGE_PROFILE_H",
        '#include "ace/Runtime/ace_stage_profile.h"',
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
            lines.append(
                f"                {{{int(st['dram_read_bytes'])}ULL, {int(st['dram_write_bytes'])}ULL, "
                f"{int(st['flops'])}ULL, {int(st['kv_publish_bytes'])}ULL, "
                f"{int(st['k_block'])}u, {int(st['k_splits'])}u, "
                f"{int(st['workers'])}u, {int(st['row_groups'])}u}}, /* {sname} */"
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
