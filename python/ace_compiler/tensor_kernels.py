"""ACE Prefill kernels for a row group of tensor-parallel workers."""

from pathlib import Path
import tempfile

from .auto_plan import normalize_auto_mode, plan_tensor_projections
from .pipeline import _compile_prefill_variant, _emit_tail_func
from .movement import movement_profile
from .stage_profile import (build_compiled_stage_profile, emit_stage_profile_header,
                            parse_mlir_access_profiles)


_ROWS = (16, 32, 64)
_QKV = ("q", "k", "v")
_COLUMNS = (*_QKV, "gate", "up")
_PARTIALS = ("o", "down")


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


def _tensor_funcs(cfg, m, plan, tp, ffn_tp=None, *, group_panels=False, prefer_single_k=False,
                  proj_overrides=None):
    ftp = tp if ffn_tp is None else ffn_tp
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    prefix = f"tensor_m{m}"
    # All workers use the same code. The runtime selects their bias/weight
    # windows, then reduces the full-width O/Down outputs before adding Res.
    def _ov(pname):
        if not proj_overrides:
            return {}
        entry = proj_overrides[pname]
        return dict(
            k_block_override=entry["k_block"],
            n_block_override=entry["n_block"],
            anti_alias_pad_override=entry["anti_alias_pad"],
        )
    funcs = []
    for name, n, deg in zip(_COLUMNS, (d, kv, kv, f, f), (tp, tp, tp, ftp, ftp)):
        funcs.append(_emit_tail_func(
            f"{prefix}_{name}_proj", m, n // deg, d, plan,
            has_bias=cfg["qkv_bias"] and name in _QKV, is_kv_proj=name == "v",
            group_panels=group_panels, prefer_single_k=prefer_single_k, **_ov(name)))
    for name, k, deg in zip(_PARTIALS, (d, f), (tp, ftp)):
        funcs.append(_emit_tail_func(
            f"{prefix}_{name}_proj", m, d, k // deg, plan, panel_k=k,
            group_panels=group_panels, prefer_single_k=prefer_single_k, **_ov(name)))
    return funcs


def _tensor_header(qkv_bias):
    lines = ["#pragma once", '#include "ace/Runtime/ace_tensor.h"']
    for m in _ROWS:
        prefix = f"tensor_m{m}"
        for name in (*_COLUMNS, *_PARTIALS):
            args = "const uint16_t *, const uint16_t *, float *, const uint16_t *"
            if name in _QKV and qkv_bias:
                args += ", const float *"
            if name == "v":
                args += ", uint16_t *"
            lines.append(f"extern void {prefix}_{name}_proj({args});")
        lines.extend([f"static const ace_tensor_kernels_t ace_{prefix} = {{",
                      "    .projections = {"])
        for name in _COLUMNS:
            suffix = ""
            if name in _QKV:
                suffix = "_bias" if qkv_bias else "_nobias"
            lines.append(f"        .{name}_proj{suffix} = {prefix}_{name}_proj,")
        lines.append("    },")
        for name in _PARTIALS:
            lines.append(f"    .{name}_partial = {prefix}_{name}_proj,")
        lines.append("};")
    return "\n".join(lines) + "\n"


def compile_tensor_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict,
                           tp: int, ffn_tp: int | None = None, *, n_block=None,
                           group_panels=False, prefer_single_k=False, movement_timing=False,
                           auto_plan: bool | str = False) -> list[Path]:
    """Build all padded row sizes for one compile-time tensor degree and emit stage_profile.h."""
    validate_tensor_grid(cfg, tp, ffn_tp)
    if not all(type(x) is bool for x in (group_panels, prefer_single_k, movement_timing)):
        raise ValueError("expected boolean tensor schedule flags")
    norm_auto = normalize_auto_mode(auto_plan)
    if norm_auto is not None and (n_block is not None or prefer_single_k or group_panels):
        raise ValueError("tensor_auto_plan cannot be combined with manual n_block, prefer_single_k or group_panels")
    if prefer_single_k:
        plan["tensor_prefer_single_k"] = True
    if n_block is not None:
        if type(n_block) is not int or n_block not in (0, 256):
            raise ValueError("expected tensor N-block 0 or 256")
        plan["tensor_n_block"] = n_block
    eff_ftp = tp if ffn_tp is None else ffn_tp
    auto_spec = plan_tensor_projections(cfg, tp, eff_ftp, mode=norm_auto) if norm_auto else None
    if auto_spec is not None:
        plan["tensor_auto_plan"] = auto_spec
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        objs = []
        mlir_variants: dict[int, str] = {}
        for m in _ROWS:
            prefix = f"tensor_m{m}"
            ov = auto_spec["by_local_m"][str(m)] if auto_spec is not None else None
            funcs = _tensor_funcs(cfg, m, plan, tp, ffn_tp, group_panels=group_panels,
                                  prefer_single_k=prefer_single_k, proj_overrides=ov)
            objs.append(_compile_prefill_variant(build, prefix, funcs, ace_opt, plan, prefix,
                                                 n_block=n_block))
            mlir_variants[m] = (build / f"{prefix}.opt.mlir").read_text(encoding="utf-8")
        stage_prof = build_compiled_stage_profile(
            cfg,
            tp=tp,
            ffn_tp=eff_ftp,
            prefill_threads=max(2 * tp, eff_ftp),
            prefill_ch_mask=int(plan.get("prefill_channel_mask", 15)),
            pim_ch_mask=int(plan.get("pim_channel_mask", 15)),
            decode_micro_batch=int(plan.get("decode_micro_batch", 0) or 0),
            mlir_variants=mlir_variants,
            include_movement=movement_timing,
        )
        if movement_timing:
            stage_prof = movement_profile(stage_prof)
        plan["stage_profile"] = stage_prof
        if group_panels:
            groups = {}
            for m, text in mlir_variants.items():
                kernels = parse_mlir_access_profiles(text)
                if any("panel32_group" not in p for p in kernels.values()):
                    raise ValueError("ace-opt did not lower ace.group_panel32")
                groups[str(m)] = {k: p["panel32_group"] for k, p in kernels.items()}
            plan["tensor_panel32_groups"] = groups
        if n_block is not None or group_panels or prefer_single_k or movement_timing or norm_auto is not None:
            # Retain the same IR that produced each linked object for paired builds.
            for m in _ROWS:
                artifact = build / f"tensor_m{m}.opt.mlir"
                artifact.replace(out / artifact.name)
        header = build / "tensor_kernels.h"
        header.write_text(_tensor_header(cfg["qkv_bias"]), encoding="utf-8")
        prof_header = build / "stage_profile.h"
        prof_header.write_text(emit_stage_profile_header(stage_prof), encoding="utf-8")
        for file in (*objs, header, prof_header):
            file.replace(out / file.name)
        return [out / obj.name for obj in objs]
