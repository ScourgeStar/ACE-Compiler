"""ACE Prefill kernels for a row group of tensor-parallel workers."""

import hashlib
import json
from pathlib import Path
import tempfile

from .auto_plan import (normalize_auto_mode, plan_tensor_projections, tensor_target,
                        validate_tensor_grid)
from .tensor_schedule import verify_tensor_lowering
from .pipeline import _compile_prefill_variant, _emit_tail_func
from .compile_target import target_for_build
from .unified_plan import build_unified_compiler_plan
from .movement import movement_profile
from .stage_profile import (BUCKET_ROWS, build_compiled_stage_profile, emit_stage_profile_header,
                            parse_mlir_access_profiles)


_ROWS = BUCKET_ROWS
_ARTIFACTS = ("tensor_kernels.h", "stage_profile.h",
              *(f"tensor_m{m}{suffix}" for m in _ROWS for suffix in (".opt.mlir", ".o")))
_QKV = ("q", "k", "v")
_COLUMNS = (*_QKV, "gate", "up")
_PARTIALS = ("o", "down")
_SCHEDULE_KEYS = ("tensor_prefer_single_k", "tensor_n_block", "tensor_auto_plan",
                  "tensor_panel32_groups", "tensor_lowering")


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


def _profile(cfg, plan, tp, ftp, variants, *, movement_timing, auto_spec, align_apack):
    target = tensor_target(auto_spec and auto_spec["mode"], auto_spec and auto_spec["l2_bytes"],
                           movement_timing)
    if auto_spec is not None or align_apack:
        verify_tensor_lowering(cfg, plan, tp, ftp, variants, auto_spec=auto_spec,
                               align_apack=align_apack)
    profile = build_compiled_stage_profile(
        cfg, tp=tp, ffn_tp=ftp, prefill_threads=max(2 * tp, ftp),
        prefill_ch_mask=plan["prefill_channel_mask"], pim_ch_mask=plan["pim_channel_mask"],
        decode_micro_batch=int(plan.get("decode_micro_batch", 0) or 0),
        mlir_variants=variants, include_movement=movement_timing, l2_bytes=target,
        compiler_plan=plan.get("compiler_plan"))
    return movement_profile(profile) if movement_timing else profile


def _receipt(folder, tp, ftp, align_apack):
    return dict(version=1, verified_projections=7 * len(_ROWS), profile_threads=max(2 * tp, ftp),
                apack_alignment_bytes=64 if align_apack else None,
                sha256={name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                        for name in _ARTIFACTS})


def verify_tensor_artifacts(bundle, cfg, plan, tp, ftp):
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
    actual = _receipt(bundle, tp, ftp, align)
    if receipt != actual:
        raise ValueError("tensor lowering receipt or artifact digest mismatch")
    variants = {m: (bundle / f"tensor_m{m}.opt.mlir").read_text(encoding="utf-8") for m in _ROWS}
    recorded = plan.get("stage_profile")
    if not isinstance(recorded, dict):
        raise ValueError("missing tensor stage profile")
    profile = _profile(cfg, plan, tp, ftp, variants, movement_timing=recorded.get("version") == 3,
                       auto_spec=auto, align_apack=align)
    if (profile != recorded or
            (bundle / "stage_profile.h").read_text(encoding="utf-8") != emit_stage_profile_header(profile)
            or (bundle / "tensor_kernels.h").read_text(encoding="utf-8") != _tensor_header(cfg["qkv_bias"])):
        raise ValueError("tensor stage profile or generated headers disagree with lowering")
    return actual


def compile_tensor_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict,
                           tp: int, ffn_tp: int | None = None, *, n_block=None,
                           group_panels=False, prefer_single_k=False, movement_timing=False,
                           auto_plan: bool | str = False, l2_bytes=None, align_apack=False) -> list[Path]:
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
    shared_variants = (((plan.get("compiler_plan") or {}).get("prefill") or {})
                       .get("tensor_variants"))
    auto_spec = None
    if norm_auto:
        # Keep the public compile_tensor_kernels API compatible with callers
        # that build a plan dict directly. New framework builds already carry
        # these variants from unified_plan.py. Legacy callers are upgraded in
        # place using the same canonical selector.
        expected = plan_tensor_projections(cfg, tp, ftp, mode=norm_auto, l2_bytes=target)
        if shared_variants is None:
            # Reconstruct the complete deterministic receipt, including its
            # digest, for legacy callers that pass only the old schedule plan.
            # Use the requested L2 so the profile hash remains tied to codegen.
            compiler_plan = build_unified_compiler_plan(
                cfg, target_for_build(cfg, l2_bytes=target),
                tensor_parallel=tp, ffn_tensor_parallel=ftp,
                tensor_auto_mode=norm_auto)
            shared_variants = compiler_plan["prefill"]["tensor_variants"]
            plan["compiler_plan"] = compiler_plan
            if json.dumps(shared_variants, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("unified tensor variants disagree with auto_plan")
        elif json.dumps(shared_variants, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("unified tensor variants disagree with auto_plan")
        auto_spec = shared_variants
        updates["tensor_auto_plan"] = auto_spec
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        objs = []
        variants = {}
        for m in _ROWS:
            prefix = f"tensor_m{m}"
            ov = auto_spec["by_local_m"][str(m)] if auto_spec is not None else None
            funcs = _tensor_funcs(cfg, m, plan, tp, ftp, group_panels=group_panels,
                                  prefer_single_k=prefer_single_k, proj_overrides=ov)
            objs.append(_compile_prefill_variant(build, prefix, funcs, ace_opt, plan, prefix,
                                                 n_block=n_block, l2_bytes=target, align_apack=align_apack))
            variants[m] = (build / f"{prefix}.opt.mlir").read_text(encoding="utf-8")
        if group_panels:
            groups = {}
            for m, text in variants.items():
                kernels = parse_mlir_access_profiles(text)
                if any("panel32_group" not in p for p in kernels.values()):
                    raise ValueError("ace-opt did not lower ace.group_panel32")
                groups[str(m)] = {k: p["panel32_group"] for k, p in kernels.items()}
            updates["tensor_panel32_groups"] = groups
        # Do not carry a previous invocation's manual overrides into this build.
        pending = {key: value for key, value in plan.items() if key not in _SCHEDULE_KEYS}
        pending.update(updates)
        stage_prof = _profile(cfg, pending, tp, ftp, variants, movement_timing=movement_timing,
                              auto_spec=auto_spec, align_apack=align_apack)
        updates["stage_profile"] = stage_prof
        header = build / "tensor_kernels.h"
        header.write_text(_tensor_header(cfg["qkv_bias"]), encoding="utf-8")
        prof_header = build / "stage_profile.h"
        prof_header.write_text(emit_stage_profile_header(stage_prof), encoding="utf-8")
        if auto_spec is not None or align_apack:
            updates["tensor_lowering"] = _receipt(build, tp, ftp, align_apack)
        files = [*objs, header, prof_header]
        if n_block is not None or group_panels or prefer_single_k or movement_timing or norm_auto or align_apack:
            files.extend(build / f"tensor_m{m}.opt.mlir" for m in _ROWS)
        for file in files:
            file.replace(out / file.name)
        for key in _SCHEDULE_KEYS:
            plan.pop(key, None)
        plan.update(updates)
        return [out / obj.name for obj in objs]
