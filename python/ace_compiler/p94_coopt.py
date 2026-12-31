"""P94 4-Pillar Compiler-Microarchitecture Co-Optimization Kernel & Driver Builder.

Compiles Qwen2.5-7B ACE Prefill + Addressed PIM Decode bundles in parallel across
CPU cores (`ProcessPoolExecutor`) with orthogonal ablation switches for:
  - Pillar 1 (`d1_datapath`): Zero-spill 8-TMM `ace.fused_gate_up_swiglu` + `ace.swiglu_microtile`
  - Pillar 2 (`d2_frontend`): `--k-accum-split` (dual-parity accumulators) + `--split-prefetch-loop`
  - Pillar 3 (`d3_loadbal`):  Full 8-core `TP8` single-read Attention + 40-chunk tail `Panel32` dynamic FFN work-stealing
  - Pillar 4 (`d4_cache`):    `M=128` weight-panel stationary multi-tile L2 reuse (`ace.weight_stationary_m`)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .auto_plan import plan_tensor_projections, select_fused_ffn_plan
from .compile_target import target_for_build
from .pipeline import _emit_sibling_pack_func, _emit_tail_func
from .stage_profile import compute_candidate3b_k_block, parse_mlir_access_profiles
from .unified_plan import build_unified_compiler_plan


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPT = ROOT / "build/ace-framework/tools/ace-opt/ace-opt"
WIDE_DOORBELL = 0x2000000000

QWEN7B_CFG: dict[str, Any] = {
    "model_name": "Qwen2.5-7B-P94",
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "vocab_size": 152064,
    "max_position_embeddings": 32768,
    "qkv_bias": True,
    "tie_word_embeddings": False,
}

BASE_PLAN: dict[str, Any] = {
    "pipeline_mode": 1,
    "prefill_channel_mask": 15,
    "pim_channel_mask": 15,
    "epoch_staged_kv": 1,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit_fused_gate_up_swiglu_func(
    name: str,
    m: int,
    n: int,
    k: int,
    plan: dict[str, Any],
    *,
    out_n_stride: int | None = None,
    l2_streaming_bypass: bool = False,
    k_block: int | None = None,
) -> str:
    """Emit an `ace.hetero_stage {ace.fused_gate_up_swiglu}` zero-spill FFN stage."""
    n_panels = n // 32
    k_pairs = k // 2
    pre_m = int(plan["prefill_channel_mask"])
    pim_m = int(plan["pim_channel_mask"])
    stride_attr = f", ace.out_n_stride = {int(out_n_stride)} : i32" if out_n_stride is not None else ""
    bypass_attr = ", ace.l2_streaming_bypass" if l2_streaming_bypass else ""
    kblk_attr = f", ace.k_block = {int(k_block)} : i64" if k_block is not None else ""
    return (
        f"  func.func @{name}(\n"
        f"      %A: memref<{m}x{k}xbf16>,\n"
        f"      %Out_bf16: memref<{m}x{n}xbf16> {{ace.swiglu_bf16_out}},\n"
        f"      %W_0: memref<{n_panels}x{k_pairs}x2x32xbf16> {{ace.weights_vnni2_0}},\n"
        f"      %W_1: memref<{n_panels}x{k_pairs}x2x32xbf16> {{ace.weights_vnni2_1}}) {{\n"
        f"    \"ace.hetero_stage\"() <{{pipeline_mode = {int(plan['pipeline_mode'])} : i32, stage_kind = 0 : i32}}> ({{\n"
        f"      \"ace.yield\"() : () -> ()\n"
        f"    }}) {{ace.fused_gate_up_swiglu{stride_attr}{bypass_attr}{kblk_attr}, "
        f"ace.ddr_channel_mask = {pre_m} : i32, ace.epoch_staged_kv = true, "
        f"ace.pim_ch_mask = {pim_m} : i32, ace.prefill_ch_mask = {pre_m} : i32, "
        f"ace.selected_pipeline_mode = {int(plan['pipeline_mode'])} : i32, "
        f"ace.shape_k = {k} : i64, ace.shape_m = {m} : i64, ace.shape_n = {2 * n} : i64}} : () -> ()\n"
        f"    return\n"
        f"  }}\n"
    )


def emit_strided_partial_func(
    name: str,
    m: int,
    n_chunk: int,
    n_full_stride: int,
    k_local: int,
    k_panel_full: int,
    plan: dict[str, Any],
    *,
    k_block: int,
    anti_alias_pad: bool,
    weight_stationary_m: bool = False,
) -> str:
    """Emit a 64-col strided FP32 output-chunk GEMM (e.g. dynamic `down_c64`)."""
    mb = min(4, m // 16)
    nb = 2
    n_panels = n_chunk // 32
    k_pairs = k_local // 2
    pre_m = int(plan["prefill_channel_mask"])
    pim_m = int(plan["pim_channel_mask"])
    w_layout = f", strided<[{k_panel_full * 32}, 64, 32, 1]>"
    c_layout = f", strided<[{n_full_stride}, 1]>"
    ws_attr = ", ace.weight_stationary_m" if weight_stationary_m else ""
    pad_str = "true" if anti_alias_pad else "false"
    return (
        f"  func.func @{name}(\n"
        f"      %A: memref<{m}x{k_local}xbf16>,\n"
        f"      %B_unused: memref<{k_local}x{n_chunk}xbf16>,\n"
        f"      %C: memref<{m}x{n_chunk}xf32{c_layout}>,\n"
        f"      %W_vnni: memref<{n_panels}x{k_pairs}x2x32xbf16{w_layout}> {{ace.weights_vnni2}}) {{\n"
        f"    \"ace.hetero_stage\"() <{{pipeline_mode = {int(plan['pipeline_mode'])} : i32, stage_kind = 0 : i32}}> ({{\n"
        f"      linalg.matmul {{ace.layer_id = 0 : i32, ace.force_cpu_ace, "
        f"ace.tile_m_blocks = {mb} : i32, ace.tile_n_blocks = {nb} : i32, "
        f"ace.k_block = {int(k_block)} : i64, ace.n_block = 0 : i64, "
        f"ace.anti_alias_pad = {pad_str}, ace.ddr_channel_mask = {pre_m} : i32{ws_attr}}}\n"
        f"        ins(%A, %B_unused : memref<{m}x{k_local}xbf16>, memref<{k_local}x{n_chunk}xbf16>)\n"
        f"        outs(%C : memref<{m}x{n_chunk}xf32{c_layout}>)\n"
        f"      \"ace.yield\"() : () -> ()\n"
        f"    }}) {{ace.ddr_channel_mask = {pre_m} : i32, ace.epoch_staged_kv = true, "
        f"ace.k_block = {int(k_block)} : i64, ace.pim_ch_mask = {pim_m} : i32, "
        f"ace.prefill_ch_mask = {pre_m} : i32, ace.selected_pipeline_mode = {int(plan['pipeline_mode'])} : i32, "
        f"ace.shape_k = {k_local} : i64, ace.shape_m = {m} : i64, ace.shape_n = {n_chunk} : i64, "
        f"ace.tile_m_blocks = {mb} : i32, ace.tile_n_blocks = {nb} : i32}} : () -> ()\n"
        f"    return\n"
        f"  }}\n"
    )


def _emit_ws128_tail_func(
    name: str,
    m: int,
    n: int,
    k: int,
    plan: dict[str, Any],
    *,
    has_bias: bool = False,
    is_kv_proj: bool = False,
    panel_k: int | None = None,
    weight_stationary: bool = True,
) -> str:
    """Emit an M=128 projection function with optional L2 weight-panel stationary reuse."""
    mb = 4
    nb = 2
    n_panels = n // 32
    k_pairs = k // 2
    pre_m = int(plan["prefill_channel_mask"])
    pim_m = int(plan["pim_channel_mask"])
    w_layout = f", strided<[{panel_k * 32}, 64, 32, 1]>" if panel_k is not None else ""
    if is_kv_proj or not weight_stationary:
        k_blk = k if is_kv_proj else 512
        n_blk = 0 if (is_kv_proj or n <= 512) else 512
        ws_attr = ""
    else:
        k_blk = k if k <= 512 else 512
        n_blk = 0 if (k_blk == k or n <= 512) else 512
        ws_attr = ", ace.weight_stationary_m"
    kv_attr = "ace.kv_proj, " if is_kv_proj else ""
    args = [
        f"%A: memref<{m}x{k}xbf16>",
        f"%B_unused: memref<{k}x{n}xbf16>",
        f"%C: memref<{m}x{n}xf32>",
        f"%W_vnni: memref<{n_panels}x{k_pairs}x2x32xbf16{w_layout}> {{ace.weights_vnni2}}",
    ]
    if has_bias:
        args.append(f"%Bias: memref<{n}xf32> {{ace.bias}}")
    if is_kv_proj:
        args.append(f"%KV_pim: memref<{m * n}xbf16> {{ace.kv_out}}")
    arg_str = ",\n      ".join(args)
    return (
        f"  func.func @{name}(\n"
        f"      {arg_str}) {{\n"
        f"    \"ace.hetero_stage\"() <{{pipeline_mode = {int(plan['pipeline_mode'])} : i32, stage_kind = 0 : i32}}> ({{\n"
        f"      linalg.matmul {{{kv_attr}ace.layer_id = 0 : i32, ace.force_cpu_ace, "
        f"ace.tile_m_blocks = {mb} : i32, ace.tile_n_blocks = {nb} : i32, "
        f"ace.k_block = {k_blk} : i64, ace.n_block = {n_blk} : i64, "
        f"ace.anti_alias_pad = true, ace.ddr_channel_mask = {pre_m} : i32{ws_attr}}}\n"
        f"        ins(%A, %B_unused : memref<{m}x{k}xbf16>, memref<{k}x{n}xbf16>)\n"
        f"        outs(%C : memref<{m}x{n}xf32>)\n"
        f"      \"ace.yield\"() : () -> ()\n"
        f"    }}) {{{kv_attr}ace.ddr_channel_mask = {pre_m} : i32, ace.epoch_staged_kv = true, "
        f"ace.k_block = {k_blk} : i64, ace.pim_ch_mask = {pim_m} : i32, "
        f"ace.prefill_ch_mask = {pre_m} : i32, ace.selected_pipeline_mode = {int(plan['pipeline_mode'])} : i32, "
        f"ace.shape_k = {k} : i64, ace.shape_m = {m} : i64, ace.shape_n = {n} : i64, "
        f"ace.tile_m_blocks = {mb} : i32, ace.tile_n_blocks = {nb} : i32}} : () -> ()\n"
        f"    return\n"
        f"  }}\n"
    )


def _compile_one_bucket(task: dict[str, Any]) -> dict[str, Any]:
    """Worker task: compile one M-bucket MLIR file to ELF `.o`."""
    build_dir = Path(task["build_dir"])
    stem = task["stem"]
    mlir_text = task["mlir_text"]
    ace_opt = Path(task["ace_opt"])
    mlir_translate = task["mlir_translate"]
    llc = task["llc"]
    d2_frontend = bool(task["d2_frontend"])
    align_apack = bool(task["align_apack"])

    mlir_path = build_dir / f"{stem}.mlir"
    opt_path = build_dir / f"{stem}.opt.mlir"
    llvm_mlir_path = build_dir / f"{stem}.llvm.mlir"
    ll_path = build_dir / f"{stem}.ll"
    obj_path = build_dir / f"{stem}.o"

    mlir_path.write_text(mlir_text, encoding="utf-8")

    tile_flag = (
        f"--ace-prefill-tile-blocking=tile-m-blocks=4 tile-n-blocks=2 max-tiles=8 "
        f"k-block=512 n-block=0 on-demand-pack=true tile-transpose-pack=true "
        f"align-apack={'true' if align_apack else 'false'} anti-alias-pad=true snake-order=true "
        f"preseed-bias-residual=true"
    )
    fusion_flag = (
        "--ace-kv-layout-fusion=fuse-kv-epilogue=true fuse-linear-epilogue=true use-tcvtrow=true"
    )
    sched_flag = (
        f"--ace-schedule-prefetch=sw-pipeline=true interleave=true "
        f"k-unroll=2 prefetch-dist=16 "
        f"k-accum-split={'true' if d2_frontend else 'false'} "
        f"split-prefetch-loop={'true' if d2_frontend else 'false'} "
        f"prefetch-locality=3"
    )
    prof_flag = "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true"

    subprocess.run([str(ace_opt), str(mlir_path), tile_flag, fusion_flag, sched_flag, prof_flag,
                    "-o", str(opt_path)], check=True)
    subprocess.run([str(ace_opt), str(opt_path), "--convert-ace-to-llvm",
                    "-o", str(llvm_mlir_path)], check=True)
    subprocess.run([mlir_translate, "--mlir-to-llvmir", str(llvm_mlir_path),
                    "-o", str(ll_path)], check=True)
    subprocess.run([llc, "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
                    "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
                    str(ll_path), "-o", str(obj_path)], check=True)
    return {
        "stem": stem,
        "obj": str(obj_path),
        "opt_mlir": str(opt_path),
        "sha256": _sha256(obj_path),
    }


def _build_bucket_mlir(
    cfg: dict[str, Any],
    m: int,
    *,
    tp: int,
    ftp: int,
    d1_datapath: bool,
    d3_loadbal: bool,
    d4_cache: bool,
    unified_plan: dict[str, Any] | None = None,
    ffn_k_block_override: int | None = None,
) -> str:
    d = int(cfg["hidden_size"])
    f = int(cfg["intermediate_size"])
    kv = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    hb = bool(cfg["qkv_bias"])
    prefix = f"tensor_m{m}"
    funcs: list[str] = []

    t_vars = (unified_plan or {}).get("prefill", {}).get("tensor_variants")
    l2_policy = (unified_plan or {}).get("target", {}).get(
        "l2_streaming_policy", "streaming_bypass_brrip" if d4_cache else "lru"
    )
    bypass_attr = l2_policy == "streaming_bypass_brrip"

    if m == 128:
        ws_on = bool(d4_cache)
        for name, n, deg in (("q", d, tp), ("k", kv, tp), ("v", kv, tp), ("gate", f, ftp), ("up", f, ftp)):
            funcs.append(_emit_ws128_tail_func(
                f"{prefix}_{name}_proj", m, n // deg, d, BASE_PLAN,
                has_bias=hb and name in ("q", "k", "v"),
                is_kv_proj=(name == "v"),
                weight_stationary=ws_on,
            ))
        for name, k_tot, deg in (("o", d, tp), ("down", f, ftp)):
            funcs.append(_emit_ws128_tail_func(
                f"{prefix}_{name}_proj", m, d, k_tot // deg, BASE_PLAN,
                panel_k=k_tot,
                weight_stationary=ws_on,
            ))
        if not ws_on:
            funcs.append(_emit_sibling_pack_func(
                f"{prefix}_qkv_proj", m, d,
                [dict(n=d // tp, has_bias=hb, is_kv_proj=False),
                 dict(n=kv // tp, has_bias=hb, is_kv_proj=False),
                 dict(n=kv // tp, has_bias=hb, is_kv_proj=True)],
                BASE_PLAN, k_block=3584, anti_alias_pad=True,
            ))
        ffn_k_blk = None
    else:
        if t_vars and str(m) in t_vars.get("by_local_m", {}):
            ov_map = t_vars["by_local_m"][str(m)]
        else:
            auto = plan_tensor_projections(
                cfg, tp, ftp, mode="balanced", l2_bytes=524288,
                paired_gqa_tp8=(tp == 8), l2_streaming_policy=l2_policy,
                fused_gate_up_swiglu=d1_datapath,
            )
            ov_map = auto["by_local_m"][str(m)]
        ffn_plan_m = (t_vars or {}).get("fused_ffn_by_local_m", {}).get(str(m))
        ffn_k_blk = ffn_k_block_override if ffn_k_block_override is not None else (
            int(ffn_plan_m["k_block"]) if ffn_plan_m else None
        )
        for name, n, deg in (("q", d, tp), ("k", kv, tp), ("v", kv, tp), ("gate", f, ftp), ("up", f, ftp)):
            ov = ov_map[name]
            funcs.append(_emit_tail_func(
                f"{prefix}_{name}_proj", m, n // deg, d, BASE_PLAN,
                has_bias=hb and name in ("q", "k", "v"),
                is_kv_proj=(name == "v"),
                k_block_override=ov["k_block"],
                n_block_override=ov["n_block"],
                anti_alias_pad_override=ov["anti_alias_pad"],
            ))
        for name, k_tot, deg in (("o", d, tp), ("down", f, ftp)):
            ov = ov_map[name]
            funcs.append(_emit_tail_func(
                f"{prefix}_{name}_proj", m, d, k_tot // deg, BASE_PLAN,
                panel_k=k_tot,
                k_block_override=ov["k_block"],
                n_block_override=ov["n_block"],
                anti_alias_pad_override=ov["anti_alias_pad"],
            ))
        pad_q = ov_map["q"]["anti_alias_pad"]
        funcs.append(_emit_sibling_pack_func(
            f"{prefix}_qkv_proj", m, d,
            [dict(n=d // tp, has_bias=hb, is_kv_proj=False),
             dict(n=kv // tp, has_bias=hb, is_kv_proj=False),
             dict(n=kv // tp, has_bias=hb, is_kv_proj=True)],
            BASE_PLAN, k_block=ov_map["v"]["k_block"], anti_alias_pad=pad_q,
        ))
        funcs.append(_emit_sibling_pack_func(
            f"{prefix}_gate_up_proj", m, d,
            [dict(n=f // ftp, has_bias=False, is_kv_proj=False),
             dict(n=f // ftp, has_bias=False, is_kv_proj=False)],
            BASE_PLAN, k_block=ov_map["gate"]["k_block"], anti_alias_pad=pad_q,
        ))

    if d1_datapath:
        funcs.append(emit_fused_gate_up_swiglu_func(
            f"{prefix}_gate_up_swiglu_proj", m, f // ftp, d, BASE_PLAN,
            l2_streaming_bypass=bypass_attr,
            k_block=ffn_k_blk,
        ))
    if d3_loadbal and d1_datapath:
        if f // ftp >= 2048:
            funcs.append(emit_fused_gate_up_swiglu_func(
                f"{prefix}_gate_up_swiglu_c512_proj", m, 2048, d, BASE_PLAN,
                out_n_stride=f // ftp,
                l2_streaming_bypass=bypass_attr,
                k_block=ffn_k_blk,
            ))
        funcs.append(emit_fused_gate_up_swiglu_func(
            f"{prefix}_gate_up_swiglu_c64_proj", m, 64, d, BASE_PLAN,
            out_n_stride=f // ftp,
            l2_streaming_bypass=bypass_attr,
            k_block=ffn_k_blk,
        ))
        dn_k_local = f // ftp
        dn_k_blk = dn_k_local if m <= 16 else (dn_k_local // 2 if m == 32 else min(512, dn_k_local))
        funcs.append(emit_strided_partial_func(
            f"{prefix}_down_c64_proj", m, 64, d, dn_k_local, f, BASE_PLAN,
            k_block=dn_k_blk,
            anti_alias_pad=(m != 16),
            weight_stationary_m=(m == 128 and d4_cache),
        ))

    return "module {\n" + "\n".join(funcs) + "}\n"


def _stage_matrix_mov_per_worker(p: dict[str, Any], *, has_bias: bool = False) -> int:
    """Reconstruct committed ACE MatrixMov instructions from MLIR loop attributes."""
    if p.get("est_matrix_mov", 0) > 0:
        return int(p["est_matrix_mov"])
    m = int(p["shape_m"])
    n = int(p["shape_n"])
    k = int(p["shape_k"])
    k_splits = max(1, int(p["k_splits"]))
    repacks = max(1, int(p["apack_repacks"]))
    mb = max(1, m // 16)
    pack_mov = repacks * mb * (k // 32) * 33
    bias_ins = 16 if has_bias else 0
    tile_mov = mb * (n // 16) * (17 + bias_ins + (k_splits - 1) * 33)
    return pack_mov + tile_mov


def committed_matrix_mov(p: dict, *, has_bias=False) -> int:
    """Count a single function call including parity lowering and TILERELEASE."""
    count = _stage_matrix_mov_per_worker(p, has_bias=has_bias)
    if p.get("k_accum_split"):
        if p["k_splits"] != 1:
            raise ValueError("P95 parity accounting requires an unsplit K stage")
        count += (p["shape_m"] // 16) * (p["shape_n"] // 16) * (1 + 3 * 16)
    return count + 1  # TILERELEASE

def _p95_tp8_mov_paths(profiles: dict[str, dict], *, qkv_bias: bool) -> dict[str, int]:
    """Committed MatrixMov for a P95 TP8 layer under the two FFN paths.

    Use the fused QKV stage's own grid. The parity pass runs after the
    original move estimate and adds one zero plus two extracts and one
    insert for each of 16 rows. gem5 also counts TILERELEASE per call.
    """
    def moves(name: str) -> int:
        return committed_matrix_mov(profiles[name], has_bias=(name == "qkv" and qkv_bias))

    whole = profiles["gate_up_swiglu"]["out_cols"]
    bulk = profiles.get("gate_up_swiglu_c512", {}).get("out_cols", 0)
    tail = profiles["gate_up_swiglu_c64"]["out_cols"]
    if bulk != (2048 if whole >= 2048 else 0) or tail != 64 or (whole - bulk) % tail:
        raise ValueError("inconsistent P95 TP8 bulk/tail FFN geometry")
    common = moves("qkv") + moves("o") + moves("down")
    static = common + moves("gate_up_swiglu")
    split = common + ((whole - bulk) // tail) * moves("gate_up_swiglu_c64")
    if bulk:
        split += moves("gate_up_swiglu_c512")
    return {
        "committed_matrix_mov_whole_1l": 8 * static,
        "committed_matrix_mov_split_1l": 8 * split,
        "extra_matrix_mov_per_split_layer": 8 * (split - static),
    }


def _derive_makespan_buckets(
    cfg: dict[str, Any],
    rows_list: tuple[int, ...],
    mlir_by_m: dict[int, dict[str, dict]],
    *,
    tp: int,
    ftp: int,
    d1_datapath: bool,
    d3_loadbal: bool,
) -> list[dict[str, Any]]:
    """Derive 1-layer Prefill service descriptors purely from ace-opt opt.mlir access profiles."""
    hb = bool(cfg.get("qkv_bias", True))
    buckets = []
    for m in rows_list:
        attn_groups = 1 if (d3_loadbal and tp == 8) else min(8 // tp, max(1, m // 16))
        attn_workers = attn_groups * tp
        local_m_attn = m // attn_groups
        ffn_workers = ftp
        local_m_ffn = m

        pa = mlir_by_m[local_m_attn]
        pf = mlir_by_m[local_m_ffn]
        if "qkv" in pa:
            qkv_rd, qkv_wr = pa["qkv"]["dram_read_bytes"], pa["qkv"]["dram_write_bytes"]
            # Shared 1-shot aPack across Q, K, V siblings:
            qkv_n = sum(pa[x]["shape_n"] for x in ("q", "k", "v"))
            qkv_ks = max(1, int(pa["q"]["k_splits"]))
            mb_a = max(1, local_m_attn // 16)
            qkv_mov = (
                mb_a * (int(pa["q"]["shape_k"]) // 32) * 33
                + mb_a * (qkv_n // 16) * (17 + (16 if hb else 0) + (qkv_ks - 1) * 33)
            )
        else:
            qkv_rd = sum(pa[x]["dram_read_bytes"] for x in ("q", "k", "v"))
            qkv_wr = sum(pa[x]["dram_write_bytes"] for x in ("q", "k", "v"))
            qkv_mov = sum(_stage_matrix_mov_per_worker(pa[x], has_bias=hb) for x in ("q", "k", "v"))

        o_rd, o_wr = pa["o"]["dram_read_bytes"], pa["o"]["dram_write_bytes"]
        o_mov = _stage_matrix_mov_per_worker(pa["o"], has_bias=False)

        dn_rd, dn_wr = pf["down"]["dram_read_bytes"], pf["down"]["dram_write_bytes"]
        dn_mov = _stage_matrix_mov_per_worker(pf["down"], has_bias=False)

        if d1_datapath and "gate_up_swiglu" in pf:
            gu = pf["gate_up_swiglu"]
            gu_rd, gu_wr = gu["dram_read_bytes"], gu["dram_write_bytes"]
            gu_mov = _stage_matrix_mov_per_worker(gu, has_bias=False)
            sel_ffn = "ws128" if m >= 128 else ("full_k" if int(gu["k_splits"]) == 1 else "half_k")
        elif "gate_up" in pf:
            gu_rd, gu_wr = pf["gate_up"]["dram_read_bytes"], pf["gate_up"]["dram_write_bytes"]
            gu_mov = sum(_stage_matrix_mov_per_worker(pf[x]) for x in ("gate", "up"))
            sel_ffn = "unfused_sibling"
        else:
            gu_rd = pf["gate"]["dram_read_bytes"] + pf["up"]["dram_read_bytes"]
            gu_wr = pf["gate"]["dram_write_bytes"] + pf["up"]["dram_write_bytes"]
            gu_mov = sum(_stage_matrix_mov_per_worker(pf[x]) for x in ("gate", "up"))
            sel_ffn = "unfused"

        chip_rd = attn_workers * (qkv_rd + o_rd) + ffn_workers * (gu_rd + dn_rd)
        chip_wr = attn_workers * (qkv_wr + o_wr) + ffn_workers * (gu_wr + dn_wr)
        chip_mov = attn_workers * (qkv_mov + o_mov) + ffn_workers * (gu_mov + dn_mov)
        mov_paths = {}
        if d1_datapath and d3_loadbal and tp == ftp == 8 and m in (16, 32, 64):
            mov_paths = _p95_tp8_mov_paths(pf, qkv_bias=hb)
            # The clean estimate uses whole FFN. The split path depends on
            # a future FFN-start snapshot, not on how many steals succeed.
            chip_mov = mov_paths["committed_matrix_mov_whole_1l"]
        # First-principles GEMM estimate from MLIR-emitted DRAM traffic (64 GB/s sustained 4-ch DDR5)
        # + full-layer MatrixMov pipeline cost + RMSNorm/AllReduce fixed overhead (0 target-run fitting).
        est_gemm_us = (chip_rd + chip_wr) / 64000.0 + chip_mov * 0.0009 + 200.0
        buckets.append({
            "padded_m": m,
            "selected_ffn_kernel": sel_ffn,
            "dram_read_bytes_1l": int(chip_rd),
            "dram_write_bytes_1l": int(chip_wr),
            **mov_paths,
            # Legacy receipt key consumed by the C header emitter. It covers the whole layer.
            "committed_matrix_mov_ffn_1l": int(chip_mov),
            "est_gemm_1l_us": round(est_gemm_us, 2),
            "attn_us_per_worker_elem": 0.0162611834,
            "attn_workers": int(attn_workers),
        })
    return buckets


def coopt_kernel_header(cfg, rows_list, *, ftp, d1_datapath, d3_loadbal, d4_cache):
    """C ABI shared by the model runtime and the isolated window driver."""
    qkv_bias = bool(cfg["qkv_bias"])
    suffix = "bias" if qkv_bias else "nobias"
    bulk = cfg["intermediate_size"] // ftp >= 2048
    lines = ["#pragma once", '#include "ace/Runtime/ace_tensor.h"']
    for m in rows_list:
        pfx = f"tensor_m{m}"
        for name in ("q", "k", "v", "gate", "up", "o", "down"):
            args = "const uint16_t *, const uint16_t *, float *, const uint16_t *"
            if name in ("q", "k", "v") and qkv_bias:
                args += ", const float *"
            if name == "v":
                args += ", uint16_t *"
            lines.append(f"extern void {pfx}_{name}_proj({args});")
        has_qkv_sib = not (m == 128 and d4_cache)
        has_gu_sib = (m != 128)
        if has_qkv_sib:
            output = "float *, const uint16_t *, " + ("const float *, " if qkv_bias else "")
            lines.append(f"extern void {pfx}_qkv_proj(const uint16_t *, {output * 3}uint16_t *);")
        if has_gu_sib:
            lines.append(
                f"extern void {pfx}_gate_up_proj(const uint16_t *, "
                "float *, const uint16_t *, float *, const uint16_t *);"
            )
        if d1_datapath:
            lines.append(
                f"extern void {pfx}_gate_up_swiglu_proj(const uint16_t *, uint16_t *, "
                "const uint16_t *, const uint16_t *);"
            )
        if d3_loadbal and d1_datapath:
            if bulk:
                lines.append(
                    f"extern void {pfx}_gate_up_swiglu_c512_proj(const uint16_t *, uint16_t *, "
                    "const uint16_t *, const uint16_t *);"
                )
            lines.append(
                f"extern void {pfx}_gate_up_swiglu_c64_proj(const uint16_t *, uint16_t *, "
                "const uint16_t *, const uint16_t *);"
            )
            lines.append(
                f"extern void {pfx}_down_c64_proj(const uint16_t *, const uint16_t *, "
                "float *, const uint16_t *);"
            )

        lines.extend([
            f"static const ace_tensor_kernels_t ace_{pfx} = {{",
            "    .projections = {",
            f"        .q_proj_{suffix} = {pfx}_q_proj,",
            f"        .k_proj_{suffix} = {pfx}_k_proj,",
            f"        .v_proj_{suffix} = {pfx}_v_proj,",
            f"        .gate_proj = {pfx}_gate_proj,",
            f"        .up_proj = {pfx}_up_proj,",
            "    },",
            f"    .o_partial = {pfx}_o_proj,",
            f"    .down_partial = {pfx}_down_proj,",
        ])
        if has_qkv_sib:
            lines.append(f"    .qkv_fused_{suffix} = {pfx}_qkv_proj,")
        if has_gu_sib:
            lines.append(f"    .gate_up_fused = {pfx}_gate_up_proj,")
        if d1_datapath:
            lines.append(f"    .gate_up_swiglu_fused = {pfx}_gate_up_swiglu_proj,")
        if d3_loadbal and d1_datapath:
            if bulk:
                lines.append(f"    .gate_up_swiglu_c512 = {pfx}_gate_up_swiglu_c512_proj,")
            lines.append(f"    .gate_up_swiglu_c64 = {pfx}_gate_up_swiglu_c64_proj,")
            lines.append(f"    .down_c64 = {pfx}_down_c64_proj,")
        lines.append("};")
    if 128 not in rows_list:
        lines.append("#define ace_tensor_m128 ace_tensor_m64")
    return "\n".join(lines) + "\n"


def _emit_p94_headers(
    out: Path,
    cfg: dict[str, Any],
    rows_list: tuple[int, ...],
    *,
    tp: int,
    ftp: int,
    d1_datapath: bool,
    d2_frontend: bool,
    d3_loadbal: bool,
    d4_cache: bool,
    unified_plan: dict[str, Any],
    mlir_by_m: dict[int, dict[str, dict]],
    qos_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    d, f, h = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * h

    (out / "p94_kernels.h").write_text(coopt_kernel_header(
        cfg, rows_list, ftp=ftp, d1_datapath=d1_datapath, d3_loadbal=d3_loadbal,
        d4_cache=d4_cache), encoding="utf-8")

    # 2. plan.h + placement.h + metadata.h
    commands: list[list[int]] = [[4, d, d, 0], [4, d, kv, 0], [4, d, kv, 0]]
    for column in range(0, kv, h):
        for _ in range(cfg["num_attention_heads"] // cfg["num_key_value_heads"]):
            commands.extend(([2, h, 0, column], [3, 0, h, column]))
    commands.extend(([4, d, d, 0], [4, d, f, 0], [4, d, f, 0], [4, f, d, 0]))

    rates = dict(
        rp_qos0=0.420,
        rd_qos0=0.806,
        rp_qos1=0.690,
        rd_qos1=0.494,
        qos1_host_turn_ns=200,
        decode_1l_base_us=1584.0,
        decode_1l_kv_us_per_tok=0.0172,
    )
    if qos_rates:
        rates.update(qos_rates)

    ms_buckets = _derive_makespan_buckets(
        cfg, rows_list, mlir_by_m, tp=tp, ftp=ftp,
        d1_datapath=d1_datapath, d3_loadbal=d3_loadbal,
    )
    tgt_info = unified_plan.get("target", {})
    cache_pol = tgt_info.get("l2_streaming_policy", "lru")
    bypass_reg = tgt_info.get("streaming_bypass_region", "none")
    ddr_arb = tgt_info.get("ddr_pim_arbitration", "default")
    ffn64_plan = (
        unified_plan.get("prefill", {})
        .get("tensor_variants", {})
        .get("fused_ffn_by_local_m", {})
        .get("64", {})
    )
    sel_m64 = next((b["selected_ffn_kernel"] for b in ms_buckets if b["padded_m"] == 64), "unfused")
    sel_reason = ffn64_plan.get("selection_reason", f"unfused_or_override_{sel_m64}")
    c_reason = sel_reason.replace('"', "'")

    bucket_c_inits = []
    for b in ms_buckets[:4]:
        bucket_c_inits.append(
            f'        {{{b["padded_m"]}u, "{b["selected_ffn_kernel"]}", '
            f'{b["dram_read_bytes_1l"]}ULL, {b["dram_write_bytes_1l"]}ULL, '
            f'{b["committed_matrix_mov_ffn_1l"]}ULL, {b["est_gemm_1l_us"]:.2f}, '
            f'{b["attn_us_per_worker_elem"]:.10f}, {b["attn_workers"]}u}},'
        )

    plan_h = [
        "#ifndef ACE_ADDRESSED_PLAN_H",
        "#define ACE_ADDRESSED_PLAN_H",
        '#include "ace/Runtime/ace_addressed_pim.h"',
        '#include "ace/Runtime/ace_makespan_sched.h"',
        "#define ACE_PLAN_PREFILL_CHANNEL_MASK 15",
        "#define ACE_PLAN_PIM_CHANNEL_MASK 15",
        "#define ACE_PLAN_PIPELINE_MODE 1",
        "#define ACE_PLAN_EPOCH_STAGED_KV 1",
        f"#define ACE_PLAN_DECODE_COMMANDS_PER_LAYER {len(commands)}",
        "#define ACE_PLAN_CHUNK_M 64",
        "#define ACE_PLAN_DEFAULT_QOS ACE_MS_POLICY_FIXED_QOS0",
        f"#define ACE_PLAN_LAYERS {cfg['num_hidden_layers']}",
        f'#define ACE_PLAN_TARGET_CACHE_POLICY "{cache_pol}"',
        f'#define ACE_PLAN_STREAMING_BYPASS_REGION "{bypass_reg}"',
        f'#define ACE_PLAN_DDR_ARBITRATION "{ddr_arb}"',
        f'#define ACE_PLAN_SELECTED_M64_FFN "{sel_m64}"',
        f'#define ACE_PLAN_SELECTION_REASON "{c_reason}"',
        "static const ace_decode_command_t ace_program_commands[] = {",
        *[f"    {{{op}, {ck}, {cn}, {col}}}," for op, ck, cn, col in commands],
        "};",
        "static const ace_makespan_compiler_catalog_t ace_compiled_makespan_catalog = {",
        f"    .rp_qos0 = {rates['rp_qos0']:.6f},",
        f"    .rd_qos0 = {rates['rd_qos0']:.6f},",
        f"    .rp_qos1 = {rates['rp_qos1']:.6f},",
        f"    .rd_qos1 = {rates['rd_qos1']:.6f},",
        f"    .qos1_host_turn_ns = {int(rates['qos1_host_turn_ns'])}u,",
        f"    .decode_1l_base_us = {rates['decode_1l_base_us']:.3f},",
        f"    .decode_1l_kv_us_per_tok = {rates['decode_1l_kv_us_per_tok']:.6f},",
        f"    .decode_cmds_per_layer = {7 + 4 * int(cfg['num_key_value_heads'])}u,",
        f"    .num_buckets = {min(4, len(ms_buckets))}u,",
        "    .buckets = {",
        *bucket_c_inits,
        "    },",
        "};",
        "#endif",
        "",
    ]
    (out / "plan.h").write_text("\n".join(plan_h), encoding="utf-8")

    layers = int(cfg["num_hidden_layers"])
    placement_h = (
        "#pragma once\n"
        "#define ACE_COMPACT_PREFIX 1\n"
        "#define ACE_CPU_ONLY 0\n"
        "#define ACE_CPU_ACE_DECODE 0\n"
        "#define ACE_PANEL_WEIGHTS 1\n"
        "#define ACE_COLORED_LAYERS 0\n"
        "#define ACE_GROUP_SIZE 1\n"
        f"#define ACE_GROUP0_LAYERS {layers}\n"
        "#define ACE_LAYER_SKEW 0\n"
        "#define ACE_REPLICA_BYTES 0ULL\n"
        f"#define ACE_PLACEMENT_LAYERS {layers}\n"
        "static const unsigned char ace_replica_masks[] = {" + ",".join(["0"] * layers) + "};\n"
        "static const unsigned char ace_layer_channels[] = {" + ",".join(["15"] * layers) + "};\n"
    )
    (out / "placement.h").write_text(placement_h, encoding="utf-8")
    (out / "metadata.h").write_text(
        f"#define ACE_VOCAB_SIZE {cfg['vocab_size']}\n"
        f"#define ACE_MAX_POSITIONS {cfg['max_position_embeddings']}\n"
        f"#define ACE_TIED {int(cfg['tie_word_embeddings'])}\n"
        f"#define ACE_P94_TP {tp}\n"
        f"#define ACE_P94_FFN_TP {ftp}\n"
        f"#define ACE_P94_D2_FRONTEND {1 if d2_frontend else 0}\n"
        f"#define ACE_P94_TP8_SINGLE_READ {1 if d3_loadbal else 0}\n"
        f"#define ACE_P94_DYNAMIC_FFN_STEAL {1 if (d3_loadbal and d1_datapath) else 0}\n"
        f"#define ACE_P94_MAX_M {max(rows_list)}\n",
        encoding="utf-8",
    )
    receipt = {
        "compiler_plan_sha256": unified_plan["sha256"],
        "target_cache_policy": cache_pol,
        "streaming_bypass_region": bypass_reg,
        "ddr_pim_arbitration": ddr_arb,
        "default_unconstrained_qos_policy": "Fixed_QoS0",
        "selected_m64_ffn_kernel": sel_m64,
        "selection_reason": sel_reason,
        "logical_decode_commands_per_layer": len(commands),
        "physical_decode_ring_tickets_formula": "7 + 2 * B_dec * num_kv_heads",
        "physical_decode_ring_tickets_per_layer_b2": 7 + 2 * 2 * int(cfg["num_key_value_heads"]),
        "makespan_catalog_rates": rates,
        "makespan_buckets": ms_buckets,
        "mlir_access_profiles": {str(k): v for k, v in mlir_by_m.items()},
    }
    (out / "unified_compiler_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def compile_coopt_buckets(cfg, out_dir, ace_opt, rows_list, unified_plan, *,
                          tp, ftp, d1_datapath, d2_frontend, d3_loadbal, d4_cache,
                          align_apack, compile_workers=3, m64_ffn_k_block_override=None):
    """Lower each physical M bucket once, including the dynamically dispatched tails."""
    mlir_translate = os.environ.get("ACE_MLIR_TRANSLATE")
    llc = os.environ.get("ACE_LLC")
    if not mlir_translate or not llc:
        raise RuntimeError("ACE_MLIR_TRANSLATE and ACE_LLC must be set in environment")

    tasks = []
    for m in rows_list:
        mlir_text = _build_bucket_mlir(
            cfg, m, tp=tp, ftp=ftp,
            d1_datapath=d1_datapath, d3_loadbal=d3_loadbal, d4_cache=d4_cache,
            unified_plan=unified_plan,
            ffn_k_block_override=(m64_ffn_k_block_override if m == 64 else None),
        )
        tasks.append(dict(
            build_dir=str(out_dir),
            stem=f"tensor_m{m}",
            mlir_text=mlir_text,
            ace_opt=str(ace_opt.resolve()),
            mlir_translate=mlir_translate,
            llc=llc,
            d2_frontend=d2_frontend,
            align_apack=align_apack,
        ))

    with ProcessPoolExecutor(max_workers=min(compile_workers, len(tasks))) as pool:
        results = list(pool.map(_compile_one_bucket, tasks))

    mlir_by_m = {
        m: parse_mlir_access_profiles(
            Path(res["opt_mlir"]).read_text(encoding="utf-8"), include_fused=True
        )
        for m, res in zip(rows_list, results)
    }

    return results, mlir_by_m


def build_p94_variant(
    out_dir: Path,
    *,
    ace_opt: Path = DEFAULT_OPT,
    d1_datapath: bool = False,
    d2_frontend: bool = False,
    d3_loadbal: bool = False,
    d4_cache: bool = False,
    l2_streaming_policy: str | None = None,
    ddr_pim_arbitration: str | None = None,
    m64_ffn_k_block_override: int | None = None,
    qos_rates: dict[str, float] | None = None,
    include_m128: bool | None = None,
    compile_workers: int = 4,
) -> dict[str, Any]:
    """Compile a complete unified P94/P95 variant bundle (`ace-p94-sde` + `ace-p94-gem5`)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tp = 8 if d3_loadbal else 4
    ftp = 8
    eff_l2_pol = l2_streaming_policy or ("streaming_bypass_brrip" if d4_cache else "lru")
    eff_arb = ddr_pim_arbitration or ("doorbell_dynamic_qos" if d3_loadbal else "default")
    use_m128 = d4_cache if include_m128 is None else bool(include_m128)
    rows_list = (16, 32, 64, 128) if use_m128 else (16, 32, 64)
    align_apack = bool(d1_datapath or d4_cache or eff_l2_pol == "streaming_bypass_brrip")

    target = target_for_build(
        QWEN7B_CFG,
        {"policy": "shared"},
        l2_bytes=524288,
        l2_ways=16,
        l2_streaming_policy=eff_l2_pol,
        ddr_pim_arbitration=eff_arb,
    )
    unified_plan = build_unified_compiler_plan(
        QWEN7B_CFG,
        target,
        {"policy": "shared"},
        sibling_apack_fusion=True,
        sw_pipeline=True,
        tensor_parallel=tp,
        ffn_tensor_parallel=ftp,
        tensor_auto_mode="balanced",
        paired_gqa_tp8=(tp == 8),
        fused_gate_up_swiglu=d1_datapath,
        frontend_coopt=d2_frontend,
    )
    (out_dir / "compiler_plan.json").write_text(
        json.dumps(unified_plan, indent=2) + "\n", encoding="utf-8"
    )

    results, mlir_by_m = compile_coopt_buckets(
        QWEN7B_CFG, out_dir, ace_opt, rows_list, unified_plan, tp=tp, ftp=ftp,
        d1_datapath=d1_datapath, d2_frontend=d2_frontend,
        d3_loadbal=d3_loadbal, d4_cache=use_m128, align_apack=align_apack,
        compile_workers=compile_workers, m64_ffn_k_block_override=m64_ffn_k_block_override)

    receipt = _emit_p94_headers(
        out_dir, QWEN7B_CFG, rows_list,
        tp=tp, ftp=ftp,
        d1_datapath=d1_datapath, d2_frontend=d2_frontend,
        d3_loadbal=d3_loadbal, d4_cache=use_m128,
        unified_plan=unified_plan,
        mlir_by_m=mlir_by_m,
        qos_rates=qos_rates,
    )

    cc = os.environ.get("ACE_X86_CC", "gcc")
    avx_obj = out_dir / "ace_nn_ops_avx10.o"
    subprocess.run([
        cc, "-O3", "-std=c11", "-ffp-contract=off",
        "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
        *(f"-ffixed-xmm{i}" for i in range(16, 32)),
        "-fno-tree-vectorize", "-Wa,-mx86-used-note=no",
        "-I", str(ROOT / "include"), "-c",
        str(ROOT / "runtime/ace_nn_ops_avx10.c"), "-o", str(avx_obj),
    ], check=True)

    runtime_srcs = [
        ROOT / "experiments/p94/qwen7b_p94_driver.c",
        *(ROOT / f"runtime/ace_{name}.c" for name in (
            "addressed_pim", "transformer_layer", "scheduler", "decode_progress",
            "nn_ops", "kv_pool", "doorbell", "tensor")),
    ]
    tensor_objs = [Path(r["obj"]) for r in results]
    common_cc = [
        cc, "-O2", "-std=c11", "-pthread", "-ffp-contract=off",
        "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
        "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
        "-include", str(out_dir / "placement.h"),
        "-I", str(ROOT / "include"), "-I", str(out_dir),
        *map(str, runtime_srcs), *map(str, tensor_objs), str(avx_obj), "-lm",
    ]
    sde_bin = out_dir / "ace-p94-sde"
    host_bin = out_dir / "ace-p94-host"
    gem5_bin = out_dir / "ace-p94-gem5"
    subprocess.run([*common_cc, "-O3", "-fopenmp", "-o", str(sde_bin)], check=True)
    host_cc_cmd = [
        cc, "-O3", "-fopenmp", "-std=c11", "-pthread", "-ffp-contract=off",
        "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE", "-DACE_ASYNC_RING=1",
        "-include", str(out_dir / "placement.h"),
        "-I", str(ROOT / "include"), "-I", str(out_dir),
        *map(str, runtime_srcs), *map(str, tensor_objs), "-lm",
        "-o", str(host_bin),
    ]
    subprocess.run(host_cc_cmd, check=True)
    subprocess.run([
        *common_cc, "-static", "-DACE_GEM5_DOORBELL",
        f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL", "-o", str(gem5_bin),
    ], check=True)

    manifest = {
        "flags": {
            "d1_datapath": d1_datapath,
            "d2_frontend": d2_frontend,
            "d3_loadbal": d3_loadbal,
            "d4_cache": d4_cache,
        },
        "tp": tp,
        "ffn_tp": ftp,
        "rows_buckets": list(rows_list),
        "objects": results,
        "sde_bin": str(sde_bin),
        "sde_sha256": _sha256(sde_bin),
        "host_bin": str(host_bin),
        "host_sha256": _sha256(host_bin),
        "gem5_bin": str(gem5_bin),
        "gem5_sha256": _sha256(gem5_bin),
        "compiler_plan_sha256": unified_plan["sha256"],
        "selected_m64_ffn_kernel": receipt["selected_m64_ffn_kernel"],
        "target_cache_policy": receipt["target_cache_policy"],
        "selection_reason": receipt["selection_reason"],
    }
    (out_dir / "p94_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
