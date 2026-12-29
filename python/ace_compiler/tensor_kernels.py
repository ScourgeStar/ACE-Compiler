"""ACE Prefill kernels for a row group of tensor-parallel workers."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

from .auto_plan import (normalize_auto_mode, plan_tensor_projections, tensor_target,
                        validate_tensor_grid)
from .tensor_schedule import verify_tensor_lowering
from .pipeline import _compile_prefill_variant, _emit_sibling_pack_func, _emit_tail_func
from .compile_target import target_for_build
from .unified_plan import build_unified_compiler_plan, plan_digest
from .movement import movement_profile
from .stage_profile import (BUCKET_ROWS, build_compiled_stage_profile, compute_candidate3b_k_block,
                            emit_stage_profile_header, parse_mlir_access_profiles)


_ROWS = BUCKET_ROWS
_ARTIFACTS = ("tensor_kernels.h", "stage_profile.h",
              *(f"tensor_m{m}{suffix}" for m in _ROWS for suffix in (".opt.mlir", ".o")))
_QKV = ("q", "k", "v")
_COLUMNS = (*_QKV, "gate", "up")
_PARTIALS = ("o", "down")
_SCHEDULE_KEYS = ("tensor_prefer_single_k", "tensor_n_block", "tensor_auto_plan",
                  "tensor_panel32_groups", "tensor_lowering")


def _tensor_funcs(cfg, m, plan, tp, ffn_tp=None, *, group_panels=False, prefer_single_k=False,
                  proj_overrides=None, fuse_siblings=False):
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
    if fuse_siblings:
        pad_ov = proj_overrides["q"]["anti_alias_pad"] if proj_overrides else (False if m == 16 else True)
        k_qkv = proj_overrides["v"]["k_block"] if proj_overrides else compute_candidate3b_k_block(m, d, is_kv_proj=True)
        k_gu = proj_overrides["gate"]["k_block"] if proj_overrides else compute_candidate3b_k_block(m, d, is_kv_proj=False)
        hb = bool(cfg["qkv_bias"])
        funcs.append(_emit_sibling_pack_func(
            f"{prefix}_qkv_proj", m, d,
            [dict(n=d // tp, has_bias=hb, is_kv_proj=False),
             dict(n=kv // tp, has_bias=hb, is_kv_proj=False),
             dict(n=kv // tp, has_bias=hb, is_kv_proj=True)],
            plan, k_block=k_qkv, anti_alias_pad=pad_ov,
        ))
        funcs.append(_emit_sibling_pack_func(
            f"{prefix}_gate_up_proj", m, d,
            [dict(n=f // ftp, has_bias=False, is_kv_proj=False),
             dict(n=f // ftp, has_bias=False, is_kv_proj=False)],
            plan, k_block=k_gu, anti_alias_pad=pad_ov,
        ))
    return funcs


def _tensor_header(qkv_bias, *, fuse_siblings=False, unfused_qkv_bias=False,
                   unfused_v_epilogue=False, symbol_suffix=""):
    lines = ["#pragma once", '#include "ace/Runtime/ace_tensor.h"']
    for m in _ROWS:
        prefix = f"tensor_m{m}{symbol_suffix}"
        for name in (*_COLUMNS, *_PARTIALS):
            args = "const uint16_t *, const uint16_t *, float *, const uint16_t *"
            if name in _QKV and qkv_bias:
                args += ", const float *"
            if name == "v":
                args += ", uint16_t *"
            lines.append(f"extern void {prefix}_{name}_proj({args});")
        if fuse_siblings:
            if qkv_bias:
                lines.append(
                    f"extern void {prefix}_qkv_proj(const uint16_t *, "
                    "float *, const uint16_t *, const float *, "
                    "float *, const uint16_t *, const float *, "
                    "float *, const uint16_t *, const float *, uint16_t *);"
                )
            else:
                lines.append(
                    f"extern void {prefix}_qkv_proj(const uint16_t *, "
                    "float *, const uint16_t *, "
                    "float *, const uint16_t *, "
                    "float *, const uint16_t *, uint16_t *);"
                )
            lines.append(
                f"extern void {prefix}_gate_up_proj(const uint16_t *, "
                "float *, const uint16_t *, float *, const uint16_t *);"
            )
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
        if fuse_siblings:
            qkv_field = "qkv_fused_bias" if qkv_bias else "qkv_fused_nobias"
            lines.append(f"    .{qkv_field} = {prefix}_qkv_proj,")
            lines.append(f"    .gate_up_fused = {prefix}_gate_up_proj,")
        if unfused_qkv_bias:
            lines.append("    .unfused_qkv_bias = 1,")
        if unfused_v_epilogue:
            lines.append("    .unfused_v_epilogue = 1,")
        lines.append("};")
    return "\n".join(lines) + "\n"


def _profile(cfg, plan, tp, ftp, variants, *, movement_timing, auto_spec, align_apack,
             profile_threads=None, allow_corun_movement=False):
    target = tensor_target(auto_spec and auto_spec["mode"], auto_spec and auto_spec["l2_bytes"],
                           movement_timing)
    if auto_spec is not None or align_apack:
        verify_tensor_lowering(cfg, plan, tp, ftp, variants, auto_spec=auto_spec,
                               align_apack=align_apack)
    eff_threads = max(2 * tp, ftp) if profile_threads is None else profile_threads
    profile = build_compiled_stage_profile(
        cfg, tp=tp, ffn_tp=ftp, prefill_threads=eff_threads,
        prefill_ch_mask=plan["prefill_channel_mask"], pim_ch_mask=plan["pim_channel_mask"],
        decode_micro_batch=int(plan.get("decode_micro_batch", 0) or 0),
        mlir_variants=variants, include_movement=movement_timing, l2_bytes=target,
        compiler_plan=plan.get("compiler_plan"))
    return movement_profile(profile, allow_corun=allow_corun_movement) if movement_timing else profile


def _receipt(folder, tp, ftp, align_apack, plan, *, profile_threads=None):
    contract = plan.get("compiler_plan", {})
    siblings = (contract.get("version") == 2 and
                contract["prefill"]["fusion"].get("sibling_shared_apack", False))
    eff_threads = max(2 * tp, ftp) if profile_threads is None else profile_threads
    return dict(version=1, verified_projections=(9 if siblings else 7) * len(_ROWS), profile_threads=eff_threads,
                apack_alignment_bytes=64 if align_apack else None,
                sha256={name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                        for name in _ARTIFACTS})


def _profile_header(profile, symbol_suffix):
    text = emit_stage_profile_header(profile, "ace_compiled_stage_profile" + symbol_suffix)
    if symbol_suffix:
        tag = symbol_suffix.lstrip("_").upper() or "ALT"
        text = text.replace("ACE_GENERATED_STAGE_PROFILE_H", f"ACE_GENERATED_{tag}_PROFILE_H")
        text = text.replace("#define ACE_STAGE_PROFILE_", f"#define ACE_{tag}_PROFILE_")
    return text


def verify_tensor_artifacts(bundle, cfg, plan, tp, ftp, *, symbol_suffix="",
                            profile_threads=None, allow_corun_movement=False):
    """Recheck the retained compiler files in a new tensor bundle without an SDK."""
    receipt = plan.get("tensor_lowering")
    auto = plan.get("tensor_auto_plan")
    if not isinstance(receipt, dict) or (auto is not None and not isinstance(auto, dict)):
        raise ValueError("missing or malformed tensor lowering receipt")
    align = receipt.get("apack_alignment_bytes") == 64
    if not (auto or align):
        raise ValueError("tensor lowering requires an explicit auto or alignment request")
    if auto is not None:
        if any(k in plan for k in ("tensor_n_block", "tensor_prefer_single_k", "tensor_panel32_groups")):
            raise ValueError("ambiguous manual and automatic tensor plan")
        expected = plan_tensor_projections(cfg, tp, ftp, mode=auto.get("mode"),
                                           l2_bytes=auto.get("l2_bytes"))
        if json.dumps(auto, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("cannot reproduce tensor_auto_plan from the model and target")
    for name in _ARTIFACTS:
        if not (bundle / name).is_file():
            raise ValueError(f"missing tensor artifact {name}")
    actual = _receipt(bundle, tp, ftp, align, plan, profile_threads=profile_threads)
    if receipt != actual:
        raise ValueError("tensor lowering receipt or artifact digest mismatch")
    variants = {m: (bundle / f"tensor_m{m}.opt.mlir").read_text(encoding="utf-8") for m in _ROWS}
    recorded = plan.get("stage_profile")
    if not isinstance(recorded, dict):
        raise ValueError("missing tensor stage profile")
    profile = _profile(cfg, plan, tp, ftp, variants, movement_timing=recorded.get("version") == 3,
                       auto_spec=auto, align_apack=align, profile_threads=profile_threads,
                       allow_corun_movement=allow_corun_movement)
    f_cfg = plan.get("compiler_plan", {}).get("prefill", {}).get("fusion", {})
    exp_hdr = _tensor_header(
        cfg["qkv_bias"],
        fuse_siblings=bool(f_cfg.get("sibling_shared_apack", False)),
        symbol_suffix=symbol_suffix,
        unfused_qkv_bias=not bool(f_cfg.get("bias_residual_tile", True)),
        unfused_v_epilogue=not bool(f_cfg.get("kv_epilogue", True)),
    )
    if (profile != recorded or
            (bundle / "stage_profile.h").read_text(encoding="utf-8") != _profile_header(profile, symbol_suffix)
            or (bundle / "tensor_kernels.h").read_text(encoding="utf-8") != exp_hdr):
        raise ValueError("tensor stage profile or generated headers disagree with lowering")
    return actual


def compile_tensor_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict,
                           tp: int, ffn_tp: int | None = None, *, n_block=None,
                           group_panels=False, prefer_single_k=False, movement_timing=False,
                           auto_plan: bool | str = False, l2_bytes=None, align_apack=False,
                           fuse_siblings: bool = False, symbol_suffix="",
                           profile_threads: int | None = None,
                           allow_corun_movement: bool = False) -> list[Path]:
    """Publish the kernels and associated plan only after all variants pass verification."""
    validate_tensor_grid(cfg, tp, ffn_tp)
    if not all(type(x) is bool for x in (group_panels, prefer_single_k, movement_timing, align_apack)):
        raise ValueError("expected boolean tensor schedule flags")
    norm_auto = normalize_auto_mode(auto_plan)
    target = tensor_target(norm_auto, l2_bytes, movement_timing)
    if norm_auto is not None and (n_block is not None or prefer_single_k or group_panels):
        raise ValueError("tensor_auto_plan cannot be combined with manual n_block, prefer_single_k or group_panels")
    if align_apack and movement_timing:
        raise ValueError("movement timing does not model aligned activation packs")
    updates = {}
    if prefer_single_k:
        updates["tensor_prefer_single_k"] = True
    if n_block is not None:
        if type(n_block) is not int or n_block not in (0, 256):
            raise ValueError("expected tensor N-block 0 or 256")
        updates["tensor_n_block"] = n_block
    ftp = tp if ffn_tp is None else ffn_tp
    auto_spec = None
    if norm_auto:
        compiler_plan = plan.get("compiler_plan")
        if compiler_plan is None:
            # Legacy standalone callers supply the channel masks directly.
            # Publish the reconstructed contract only if every variant passes.
            placement = plan.get("placement")
            machine = replace(target_for_build(cfg, placement, l2_bytes=target),
                              prefill_channel_mask=plan["prefill_channel_mask"],
                              pim_channel_mask=plan["pim_channel_mask"],
                              pipeline_mode=plan["pipeline_mode"])
            compiler_plan = build_unified_compiler_plan(
                cfg, machine, placement, tensor_parallel=tp,
                ffn_tensor_parallel=ftp, tensor_auto_mode=norm_auto)
            updates["compiler_plan"] = compiler_plan
        if (compiler_plan.get("sha256") != plan_digest(compiler_plan)
                or any(compiler_plan["target"][key] != plan[key] for key in
                       ("prefill_channel_mask", "pim_channel_mask", "pipeline_mode"))
                or compiler_plan["target"]["l2_bytes"] != target):
            raise ValueError("unified compiler plan disagrees with the tensor target or digest")
        auto_spec = compiler_plan["prefill"].get("tensor_variants")
        expected = plan_tensor_projections(cfg, tp, ftp, mode=norm_auto, l2_bytes=target)
        if auto_spec is None:
            # A direct caller can add tensor kernels to an existing full-width
            # plan. Keep the original contract intact until verification succeeds.
            auto_spec = expected
            compiler_plan = dict(compiler_plan, prefill=dict(
                compiler_plan["prefill"], tensor_variants=auto_spec))
            compiler_plan["sha256"] = plan_digest(compiler_plan)
            updates["compiler_plan"] = compiler_plan
        elif json.dumps(auto_spec, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("unified tensor variants disagree with auto_plan")
        updates["tensor_auto_plan"] = auto_spec
    elif (plan.get("compiler_plan") or {}).get("prefill", {}).get("tensor_variants") is not None:
        # Manual recompilation discards a previously published auto schedule.
        old = plan["compiler_plan"]
        if old.get("sha256") != plan_digest(old) or old["target"]["l2_bytes"] != target:
            raise ValueError("unified compiler plan disagrees with the tensor target or digest")
        manual = dict(old, prefill=dict(old["prefill"]))
        manual["prefill"].pop("tensor_variants")
        manual["sha256"] = plan_digest(manual)
        updates["compiler_plan"] = manual
    pending = {key: value for key, value in plan.items() if key not in _SCHEDULE_KEYS}
    pending.update(updates)
    if fuse_siblings != pending.get("compiler_plan", {}).get("prefill", {}).get(
            "fusion", {}).get("sibling_shared_apack", False):
        raise ValueError("sibling dispatch does not match the compiler plan")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        objs = []
        variants = {}
        for m in _ROWS:
            prefix = f"tensor_m{m}"
            ov = auto_spec["by_local_m"][str(m)] if auto_spec is not None else None
            funcs = _tensor_funcs(cfg, m, pending, tp, ftp, group_panels=group_panels,
                                  prefer_single_k=prefer_single_k, proj_overrides=ov,
                                  fuse_siblings=fuse_siblings)
            objs.append(_compile_prefill_variant(build, prefix, funcs, ace_opt, pending, prefix,
                                                 n_block=n_block, l2_bytes=target, align_apack=align_apack,
                                                 symbol_suffix=symbol_suffix))
            variants[m] = (build / f"{prefix}.opt.mlir").read_text(encoding="utf-8")
        if group_panels:
            groups = {}
            for m, text in variants.items():
                kernels = parse_mlir_access_profiles(text)
                if any("panel32_group" not in p for p in kernels.values()):
                    raise ValueError("ace-opt did not lower ace.group_panel32")
                groups[str(m)] = {k: p["panel32_group"] for k, p in kernels.items()}
            updates["tensor_panel32_groups"] = groups
            pending["tensor_panel32_groups"] = groups
        stage_prof = _profile(cfg, pending, tp, ftp, variants, movement_timing=movement_timing,
                              auto_spec=auto_spec, align_apack=align_apack,
                              profile_threads=profile_threads,
                              allow_corun_movement=allow_corun_movement)
        updates["stage_profile"] = stage_prof
        header = build / "tensor_kernels.h"
        f_cfg = pending.get("compiler_plan", {}).get("prefill", {}).get("fusion", {})
        header.write_text(
            _tensor_header(
                cfg["qkv_bias"],
                fuse_siblings=fuse_siblings, symbol_suffix=symbol_suffix,
                unfused_qkv_bias=not bool(f_cfg.get("bias_residual_tile", True)),
                unfused_v_epilogue=not bool(f_cfg.get("kv_epilogue", True)),
            ),
            encoding="utf-8",
        )
        prof_header = build / "stage_profile.h"
        prof_header.write_text(_profile_header(stage_prof, symbol_suffix), encoding="utf-8")
        if auto_spec is not None or align_apack:
            updates["tensor_lowering"] = _receipt(build, tp, ftp, align_apack, pending,
                                                  profile_threads=profile_threads)
        files = [*objs, header, prof_header]
        if n_block is not None or group_panels or prefer_single_k or movement_timing or norm_auto or align_apack:
            files.extend(build / f"tensor_m{m}.opt.mlir" for m in _ROWS)
        for file in files:
            file.replace(out / file.name)
        for key in _SCHEDULE_KEYS:
            plan.pop(key, None)
        plan.update(updates)
        return [out / obj.name for obj in objs]
