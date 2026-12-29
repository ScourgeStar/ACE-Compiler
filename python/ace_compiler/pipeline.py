"""Compile a dense BF16 model for ACE Prefill and addressed PIM Decode."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .auto_plan import DEFAULT_L2_BYTES, DEFAULT_N_STRIP, normalize_auto_mode
from .emit_model_mlir import emit_header, emit_kernel_func
from .graph import graph_header, read_graph
from .placement import compile_adaptive_policy
from .stage_profile import (compute_candidate3b_k_block, mlir_projection_functions,
                            parse_mlir_access_profiles)
from .tensor_schedule import _check_outer_loops, projection_layout
from .compile_target import CompileTarget, target_for_build
from .unified_plan import build_unified_compiler_plan, pass_options, projection_specs


_CHUNK = 64
_SCHEDULE = dict(prefill_channel_mask=3, pim_channel_mask=12, pipeline_mode=1,
                 epoch_staged_kv=1)
# CPU uses the shared panel ABI, lowered to synchronous host operations.
_MODES = {"full": 1, "shared": 2, "staggered": 3, "selective": 4, "cpu": 2, "cpu_ace": 2, "grouped": 5}


def _emit(cfg, out, placement=None, compiler_plan=None):
    kernels = []
    projection_plan = (((compiler_plan or {}).get("prefill") or {}).get("projections") or {})
    for name, n, k, is_kv in projection_specs(cfg):
        spec = projection_plan.get(name)
        lowering_attrs = None
        if spec:
            lowering_attrs = {
                "k_block": spec.get("k_block"),
                "n_block": spec.get("n_block"),
                "anti_alias_pad": spec.get("anti_alias_pad"),
            }
        kernels.append(emit_kernel_func(
            f"model_{name}_proj", _CHUNK, n, k,
            has_bias=cfg["qkv_bias"] and name in ("q", "k", "v"),
            has_residual=name in ("o", "down"), is_kv_proj=is_kv,
            lowering_attrs=lowering_attrs))
    attrs = ""
    if placement:
        masks = ", ".join(map(str, placement["masks"]))
        parts = [f"ace.weight_mode = {_MODES[placement['policy']]} : i64",
                 f"ace.replica_masks = array<i64: {masks}>"]
        if "group_size" in placement:
            parts.append(f"ace.group_size = {placement['group_size']} : i64")
        if "layer_skew" in placement:
            parts.append(f"ace.requested_skew = {placement['layer_skew']} : i64")
        attrs = " attributes {" + ", ".join(parts) + "}"
    (out / "model.mlir").write_text("module" + attrs + " {\n" + "\n".join(kernels) + "}\n", encoding="utf-8")
    (out / "model_kernels.h").write_text(emit_header(cfg, "model", _CHUNK), encoding="utf-8")


def _expected_program(cfg):
    """Independent check of shapes, GQA sharing and dynamic KV extents."""
    d, f, h = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * h
    commands = [[1, d, d, 0], [1, d, kv, 0], [1, d, kv, 0]]
    for column in range(0, kv, h):
        for _ in range(cfg["num_attention_heads"] // cfg["num_key_value_heads"]):
            commands.extend(([2, h, 0, column], [3, 0, h, column]))
    commands.extend(([1, d, d, 0], [1, d, f, 0], [1, d, f, 0], [1, f, d, 0]))
    return commands


def _field(text, name):
    values = re.findall(r"\b" + re.escape(name) + r"\s*=\s*(true|false|\d+)\b", text)
    if len(values) != 1:
        raise ValueError(f"expected one MLIR attribute {name}")
    value = values[0]
    return int(value == "true") if value in ("true", "false") else int(value)


def _parse_plan(cfg, text, placement=None, target=None):
    # Preserve the legacy parser API while deriving a model-compatible target.
    # A bare CompileTarget defaults to one layer and would reject normal models.
    target = target or target_for_build(cfg, placement)
    target.validate_for_cfg(cfg)
    mode = _MODES[placement["policy"]] if placement else 0
    schedule = dict(pipeline_mode=target.pipeline_mode,
                    prefill_channel_mask=target.prefill_channel_mask,
                    pim_channel_mask=target.pim_channel_mask,
                    epoch_staged_kv=int(target.epoch_staged_kv))
    expected = _expected_program(cfg)
    extra = {}
    if mode > 1:
        schedule.update(prefill_channel_mask=15, pim_channel_mask=15)
        for cmd in expected:
            if cmd[0] == 1:
                cmd[0] = 4
    if placement:
        def vector(key):
            arrays = re.findall(r"\bace\." + key + r"\s*=\s*array<i64:\s*([^>]+)>", text)
            if len(arrays) != 1:
                raise ValueError(f"expected one {key} array")
            return [int(value) for value in arrays[0].split(",")]
        layers = cfg["num_hidden_layers"]
        gs = placement.get("group_size", 1)
        channels = [12 if mode == 1 else 15 if mode == 2 else (12 if ((i // gs) & 1) else 3)
                    for i in range(layers)]
        if "layer_skew" in placement:
            skew = placement["layer_skew"]
        else:
            skew = gs if (mode in (3, 4) and layers > gs) else 0
        if (_field(text, "ace.weight_mode") != mode or vector("replica_masks") != placement["masks"]
                or vector("layer_channels") != channels or _field(text, "ace.layer_skew") != skew):
            raise ValueError("placement metadata disagrees with compiler")
        extra.update(placement=placement, layer_channels=channels, layer_skew=skew)
        if gs != 1:
            extra["group_size"] = gs
    arrays = re.findall(r"\bace\.decode_program\s*=\s*array<i64:\s*([^>]+)>", text)
    if len(arrays) != 1:
        raise ValueError("expected one ace.decode_program in optimized MLIR")
    values = [int(x) for x in arrays[0].split(",")]
    program = [values[i:i + 4] for i in range(0, len(values), 4)]
    count = _field(text, "ace.decode_commands_per_layer")
    if count != len(program) or program != expected:
        raise ValueError("addressed Decode program disagrees with the model")
    chunk = _field(text, "ace.chunk_m")
    schedules = re.findall(r'"ace\.schedule_plan"\(\)\s*<\{([^}]+)\}>', text)
    if chunk != _CHUNK or len(schedules) != 7:
        raise ValueError("expected seven M=64 projection schedules")
    plans = [{key: _field(attrs, key) for key in _SCHEDULE} for attrs in schedules]
    if any(plan != schedule for plan in plans):
        raise ValueError("expected staged 2+2 or matching shared cross-request execution in every projection")
    return dict(plans[0], **extra, decode_commands_per_layer=count, decode_program=program,
                chunk_m=chunk, layers=cfg["num_hidden_layers"], graph=read_graph(cfg, text, chunk))


def _verify_callbacks(text, schedule=_SCHEDULE, prefix="model"):
    functions = re.findall(r"^define void @" + re.escape(prefix) + r"_(\w+)_proj\((.*?)^\}",
                           text, re.M | re.S)
    names = sorted(name for name, _ in functions)
    base_names = ["down", "gate", "k", "o", "q", "up", "v"]
    fused_names = ["down", "gate", "gate_up", "k", "o", "q", "qkv", "up", "v"]
    if names not in (base_names, fused_names):
        raise ValueError(f"LLVM IR is missing a projection or has an unexpected set: {names}")
    exp_cb = 12 if names == fused_names else 7
    if (text.count("call void @ace_runtime_apply_schedule_plan(") != exp_cb or
            text.count("call void @ace_runtime_record_access_profile(") != exp_cb):
        raise ValueError(f"expected {exp_cb} LLVM schedule and profile callbacks")
    kv_ep_on = True
    if isinstance(schedule, dict) and "compiler_plan" in schedule:
        kv_ep_on = bool(schedule["compiler_plan"].get("prefill", {}).get("fusion", {}).get("kv_epilogue", True))
    for name, body in functions:
        def fmt_arg(kv_flag: bool) -> str:
            return (f"i32 1, i32 {schedule['prefill_channel_mask']}, i32 {schedule['pim_channel_mask']}, "
                    f"i32 1, i32 {int(kv_flag)}, i64 0, i64 0, i64 0")
        if name == "qkv":
            exp_plans = [fmt_arg(False), fmt_arg(False), fmt_arg(kv_ep_on)]
            exp_prof = 3
        elif name == "gate_up":
            exp_plans = [fmt_arg(False), fmt_arg(False)]
            exp_prof = 2
        else:
            exp_plans = [fmt_arg(name == "v" and kv_ep_on)]
            exp_prof = 1
        plans = re.findall(r"call void @ace_runtime_apply_schedule_plan\(([^)]*)\)", body)
        if plans != exp_plans or body.count("call void @ace_runtime_record_access_profile(") != exp_prof:
            raise ValueError(f"invalid LLVM schedule or profile callback in {prefix}_{name}_proj")


def _header(plan):
    keys = (*_SCHEDULE, "decode_commands_per_layer", "chunk_m", "layers")
    lines = ["#ifndef ACE_ADDRESSED_PLAN_H", "#define ACE_ADDRESSED_PLAN_H",
             '#include "ace/Runtime/ace_addressed_pim.h"']
    lines.extend(f"#define ACE_PLAN_{k.upper()} {plan[k]}" for k in keys)
    lines.append("static const ace_decode_command_t ace_program_commands[] = {")
    for op, k, n, col in plan["decode_program"]:
        lines.append(f"    {{{op}, {k}, {n}, {col}}},")
    lines.append("};")
    ap = plan.get("adaptive_policy")
    if ap:
        rows = ", ".join("{" + ", ".join(str(v) for v in r) + "}" for r in ap["min_kv_for_cross"])
        ded = ap.get("min_kv_for_cross_dedicated", ap["min_kv_for_cross"])
        drows = ", ".join("{" + ", ".join(str(v) for v in r) + "}" for r in ded)
        lines.append(f"static const uint32_t ace_adaptive_min_kv[3][3] = {{{rows}}};")
        lines.append(f"static const uint32_t ace_adaptive_min_kv_dedicated[3][3] = {{{drows}}};")
    else:
        lines.append("static const uint32_t ace_adaptive_min_kv[3][3] = {{0,0,0},{0,0,0},{0,0,0}};")
        lines.append("static const uint32_t ace_adaptive_min_kv_dedicated[3][3] = {{0,0,0},{0,0,0},{0,0,0}};")
    lines.extend(graph_header(plan["graph"]))
    lines.extend(["#endif", ""])
    return "\n".join(lines)


def _access_profile_flag(l2_bytes, ddr_channels=4):
    flag = (f"--ace-emit-access-profile=ddr-channels={int(ddr_channels)} "
            "emit-schedule-plan=true")
    if l2_bytes != DEFAULT_L2_BYTES:
        flag += f" l2-bytes={l2_bytes}"
    return flag


def _verify_projection_blocks(text: str, compiler_plan: dict) -> dict:
    """Check the seven full-width stages and actual loop bounds after partition."""
    kernels = parse_mlir_access_profiles(text, require_movement=True)
    bodies = dict(mlir_projection_functions(text))
    received = {}
    for name, requested in compiler_plan["prefill"]["projections"].items():
        actual = kernels[name]
        func = f"model_{name}_proj"
        if actual["func"] != func:
            raise ValueError(f"expected full-layer kernel @{func}")
        for key, value in projection_layout(requested).items():
            if actual[key] != value:
                raise ValueError(f"@{func} {key}={actual[key]}, expected {value}")
        _check_outer_loops(func, bodies[func], actual)
        received[name] = {
            "k_block": actual["k_block"],
            "n_block": actual["n_block"] if actual["use_n_block"] else 0,
            "apack_bytes": actual["apack_bytes"],
        }
    return received


def _compiler_lowering_receipt(text: str) -> dict:
    """Extract the actual fusion/SWP decisions emitted by ace-opt."""
    def ints(name):
        return [int(v) for v in re.findall(r"\b" + re.escape(name) + r"\s*=\s*(\d+)", text)]
    def bools(name):
        # MLIR prints BoolAttr as `name = true` and UnitAttr as a bare `name`.
        # Treat the latter as enabled so the receipt reflects both forms.
        matches = re.findall(r"\b" + re.escape(name) + r"(?:\s*=\s*(true|false))?\b", text)
        return [value in ("", "true") for value in matches]
    prefetch = ints("ace.prefetch_dist")
    unroll = ints("ace.k_unroll")
    return {
        "scheduled_swp": sum(bools("ace.scheduled_swp")),
        "kv_fused": sum(bools("ace.kv_fused")),
        "linear_fused": sum(bools("ace.bf16_linear_fused")),
        "bias_residual_preseeded": sum(bools("ace.bias_residual_preseeded")),
        "prefetch_dist": sorted(set(prefetch)),
        "k_unroll": sorted(set(unroll)),
        "tile_transpose_pack": sum(bools("ace.tile_transpose_pack")),
        "anti_alias_pad": sum(bools("ace.anti_alias_pad")),
        "snake_order": sum(bools("ace.snake_order")),
    }


def _verify_compiler_lowering(compiler_plan: dict, receipt: dict) -> None:
    """Reject a bundle when ace-opt ignored a requested unified lowering choice."""
    pre = compiler_plan.get("prefill", {})
    swp = pre.get("software_pipeline", {})
    swp_enabled = bool(swp.get("enabled", True))
    expected_dist = int(swp.get("prefetch_distance", 16 if swp_enabled else 0))
    if swp_enabled:
        if receipt.get("scheduled_swp", 0) <= 0 or receipt.get("k_unroll") != [int(swp.get("k_unroll", 2))]:
            raise ValueError("ace-opt did not emit the requested software pipeline")
        if receipt.get("prefetch_dist") != [expected_dist]:
            raise ValueError("ace-opt prefetch distance disagrees with unified compiler plan")
    else:
        if receipt.get("scheduled_swp", 0) != 0:
            raise ValueError("ace-opt emitted software pipelining despite enabled=False")
    kv_ep = bool(pre.get("fusion", {}).get("kv_epilogue", True))
    if kv_ep and receipt.get("kv_fused", 0) <= 0:
        raise ValueError("ace-opt did not emit the requested KV epilogue fusion")
    if not kv_ep and receipt.get("kv_fused", 0) != 0:
        raise ValueError("ace-opt fused KV epilogue despite kv_epilogue=False")
    if pre.get("blocking", {}).get("tile_transpose_pack", True) and receipt.get("tile_transpose_pack", 0) <= 0:
        raise ValueError("ace-opt did not emit tile transpose packing")


def compile_kernels(cfg: dict, out: Path, ace_opt: Path, placement=None, *, deployment=None,
                    l2_bytes=DEFAULT_L2_BYTES, target=None, tensor_parallel=1,
                    ffn_tensor_parallel=None, tensor_auto_mode=None,
                    compiler_plan_overrides=None) -> dict:
    """Compile normalized cfg into an existing directory and return its verified plan.

    Source scripts/env_13950hx.sh or set ACE_MLIR_TRANSLATE and ACE_LLC first.
    The command table is extracted from the same optimized IR used to build model.o.
    """
    if not os.getenv("ACE_MLIR_TRANSLATE") or not os.getenv("ACE_LLC"):
        raise RuntimeError("set ACE_MLIR_TRANSLATE and ACE_LLC or source scripts/env_13950hx.sh")
    explicit_target = target is not None
    target = target or target_for_build(cfg, placement, deployment, l2_bytes=l2_bytes)
    if not isinstance(target, CompileTarget):
        raise TypeError("target must be a CompileTarget")
    target.validate_for_cfg(cfg)
    if not target.addressed_decode:
        raise ValueError("non-addressed Decode lowering is not implemented")
    if (target.full_layer and target.l2_bytes != DEFAULT_L2_BYTES
            and (tensor_parallel <= 1 or normalize_auto_mode(tensor_auto_mode) is None)):
        raise ValueError(
            "addressed full-layer lowering currently requires the calibrated 512 KiB L2; "
            "use tensor_auto_plan with tensor parallelism for alternate L2 targets")
    if int(l2_bytes) != target.l2_bytes:
        raise ValueError("l2_bytes must come from CompileTarget")
    options = (f"addressed-head-dim={cfg['head_dim']} {target.partition_options()} ")
    # Keep prior outputs intact if validation, translation or the backend fails.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        compiler_plan = build_unified_compiler_plan(
            cfg, target, placement, tensor_parallel=tensor_parallel,
            ffn_tensor_parallel=ffn_tensor_parallel, tensor_auto_mode=tensor_auto_mode,
            **(compiler_plan_overrides or {}))
        _emit(cfg, build, placement, compiler_plan)
        tile_opt, fusion_opt, schedule_opt = pass_options(compiler_plan)
        subprocess.run([
            ace_opt, build / "model.mlir", "--ace-ddr-pim-partition=" + options,
            tile_opt, fusion_opt, schedule_opt,
            _access_profile_flag(target.l2_bytes, target.ddr_channels),
            "-o", build / "opt.mlir"], check=True)
        optimized_text = (build / "opt.mlir").read_text(encoding="utf-8")
        plan = _parse_plan(cfg, optimized_text, placement, target)
        blocks = _verify_projection_blocks(optimized_text, compiler_plan)
        if explicit_target:
            plan["compile_target"] = target.as_dict()
            plan["compiler_plan"] = compiler_plan
            receipt = _compiler_lowering_receipt(optimized_text)
            receipt["projection_blocks"] = blocks
            _verify_compiler_lowering(compiler_plan, receipt)
            plan["compiler_lowering"] = receipt
        if deployment is None:
            plan["adaptive_policy"] = compile_adaptive_policy(cfg, placement)
        else:
            # The fitted M/B/KV policy is compiled into the same executable as the layout.
            plan["adaptive_policy"] = deployment["adaptive_policy"]
            plan["deployment"] = {key: value for key, value in deployment.items() if key != "candidates"}
        subprocess.run([ace_opt, build / "opt.mlir", "--convert-ace-to-llvm",
                        "-o", build / "llvm.mlir"], check=True)
        subprocess.run([os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", build / "llvm.mlir",
                        "-o", build / "model.ll"], check=True)
        _verify_callbacks((build / "model.ll").read_text(encoding="utf-8"), dict(plan, compiler_plan=compiler_plan))
        subprocess.run([os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
                        "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
                        build / "model.ll", "-o", build / "model.o"], check=True)
        with (build / "model.o").open("rb") as obj:
            if obj.read(4) != b"\x7fELF":
                raise ValueError("llc did not emit an ELF object")
        (build / "plan.h").write_text(_header(plan), encoding="utf-8")
        if placement:
            gs = placement.get("group_size", 1)
            g0_layers = sum(1 for i in range(plan["layers"]) if ((i // gs) & 1) == 0)
            (build / "placement.h").write_text(
                "#pragma once\n#define ACE_COMPACT_PREFIX 1\n"
                f"#define ACE_CPU_ONLY {int(placement['policy'] in ('cpu', 'cpu_ace'))}\n"
                f"#define ACE_CPU_ACE_DECODE {int(placement['policy'] == 'cpu_ace')}\n"
                f"#define ACE_PANEL_WEIGHTS {int(plan['pim_channel_mask'] == 15)}\n"
                f"#define ACE_COLORED_LAYERS {int(placement['policy'] in ('grouped', 'staggered', 'selective'))}\n"
                f"#define ACE_GROUP_SIZE {gs}\n"
                f"#define ACE_GROUP0_LAYERS {g0_layers}\n"
                f"#define ACE_LAYER_SKEW {plan['layer_skew']}\n"
                f"#define ACE_REPLICA_BYTES {placement['replica_bytes']}ULL\n"
                f"#define ACE_PLACEMENT_LAYERS {plan['layers']}\n"
                "static const unsigned char ace_replica_masks[] = {"
                + ",".join(map(str, placement["masks"])) + "};\n"
                "static const unsigned char ace_layer_channels[] = {"
                + ",".join(map(str, plan["layer_channels"])) + "};\n", encoding="utf-8")
        (build / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        for file in build.iterdir():
            file.replace(out / file.name)
    return plan


def _emit_tail_func(name, m, n, k, plan, *, has_bias=False, has_residual=False,
                    is_kv_proj=False, panel_k=None, group_panels=False, prefer_single_k=False,
                    k_block_override=None, n_block_override=None, anti_alias_pad_override=None):
    mb = m // 16
    nb = 2
    n_panels = n // 32
    k_pairs = k // 2
    # Use the same legacy selector as the analytical fallback. Auto plans
    # provide an explicit K block for each projection.
    k_blk = compute_candidate3b_k_block(m, k, is_kv_proj=is_kv_proj, prefer_single_k=prefer_single_k)
    if k_block_override is not None:
        k_blk = int(k_block_override)
    layout = ""
    if panel_k is not None:
        # K-split weights are a view into the same VNNI2 buffer as Decode.
        # The pointer selects the first K pair, the full panel pitch selects N.
        if panel_k < k or panel_k % 32 or k % 32:
            raise ValueError("K-split requires 32-aligned local and physical K")
        layout = f", strided<[{panel_k * 32}, 64, 32, 1]>"
        # ACEPrefillTileBlockingPass handles static K-tails (e.g. 4736 = 9*512+128,
        # 896 = 512+384) with L2-resident outer N-blocking, avoiding 37x k_blk=128 sweeps.
    pre_m = plan["prefill_channel_mask"]
    pim_m = plan["pim_channel_mask"]
    args = [
        f"%A: memref<{m}x{k}xbf16>",
        f"%B_unused: memref<{k}x{n}xbf16>",
        f"%C: memref<{m}x{n}xf32>",
        f"%W_vnni: memref<{n_panels}x{k_pairs}x{nb}x32xbf16{layout}> {{ace.weights_vnni2}}",
    ]
    if has_bias:
        args.append(f"%Bias: memref<{n}xf32> {{ace.bias}}")
    if has_residual:
        args.append(f"%Res: memref<{m}x{n}xf32> {{ace.residual}}")
    if is_kv_proj:
        args.append(f"%KV_pim: memref<{m * n}xbf16> {{ace.kv_out}}")
    mat_attrs = [
        "ace.layer_id = 0 : i32",
        "ace.force_cpu_ace",
        f"ace.tile_m_blocks = {mb} : i32",
        f"ace.tile_n_blocks = {nb} : i32",
        f"ace.k_block = {k_blk} : i64",
        f"ace.ddr_channel_mask = {pre_m} : i32",
    ]
    stg_attrs = [
        f"ace.ddr_channel_mask = {pre_m} : i32",
        "ace.epoch_staged_kv = true",
        "ace.est_makespan_ns = 0 : i64",
        "ace.est_plan_ace_ns = 0 : i64",
        "ace.est_plan_pim_ns = 0 : i64",
        f"ace.k_block = {k_blk} : i64",
        f"ace.pim_ch_mask = {pim_m} : i32",
        f"ace.prefill_ch_mask = {pre_m} : i32",
        f"ace.selected_pipeline_mode = {plan['pipeline_mode']} : i32",
        f"ace.shape_k = {k} : i64",
        f"ace.shape_m = {m} : i64",
        f"ace.shape_n = {n} : i64",
        f"ace.tile_m_blocks = {mb} : i32",
        f"ace.tile_n_blocks = {nb} : i32",
    ]
    if is_kv_proj:
        mat_attrs.insert(0, "ace.kv_proj")
        stg_attrs.insert(0, "ace.kv_proj")
    if group_panels:
        # Only the register grid changes. W_vnni keeps the shared physical ABI.
        mat_attrs.append("ace.group_panel32")
    if n_block_override is not None:
        mat_attrs.append(f"ace.n_block = {int(n_block_override)} : i64")
    if anti_alias_pad_override is not None:
        mat_attrs.append(f"ace.anti_alias_pad = {'true' if anti_alias_pad_override else 'false'}")
    arg_str = ",\n      ".join(args)
    return (
        f"  func.func @{name}(\n"
        f"      {arg_str}) {{\n"
        f"    \"ace.hetero_stage\"() <{{pipeline_mode = {plan['pipeline_mode']} : i32, stage_kind = 0 : i32}}> ({{\n"
        f"      linalg.matmul {{{', '.join(mat_attrs)}}}\n"
        f"        ins(%A, %B_unused : memref<{m}x{k}xbf16>, memref<{k}x{n}xbf16>)\n"
        f"        outs(%C : memref<{m}x{n}xf32>)\n"
        f"      \"ace.yield\"() : () -> ()\n"
        f"    }}) {{{', '.join(stg_attrs)}}} : () -> ()\n"
        f"    return\n"
        f"  }}\n"
    )


def _tail_header(cfg, tail_ms):
    qkv_bias = 1 if cfg.get("qkv_bias", True) else 0
    bias_arg = ", const float *bias" if qkv_bias else ""
    lines = ["#ifndef ACE_MODEL_TAIL_KERNELS_H", "#define ACE_MODEL_TAIL_KERNELS_H",
             "#include <stdint.h>", '#include "ace/Runtime/ace_hetero_runtime.h"']
    for tm in tail_ms:
        pfx = f"model_m{tm}"
        lines.extend([
            f"extern void {pfx}_q_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg});",
            f"extern void {pfx}_k_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg});",
            f"extern void {pfx}_v_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni{bias_arg}, uint16_t *V_pim);",
            f"extern void {pfx}_o_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni, const float *Res);",
            f"extern void {pfx}_gate_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni);",
            f"extern void {pfx}_up_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni);",
            f"extern void {pfx}_down_proj(const uint16_t *A, const uint16_t *B_unused, float *C, const uint16_t *W_vnni, const float *Res);",
            f"static inline ace_layer_kernel_table_t {pfx}_get_kernel_table(void) {{",
            "    ace_layer_kernel_table_t t;",
            f"    t.q_proj_bias = {'&' + pfx + '_q_proj' if qkv_bias else 'NULL'};",
            f"    t.k_proj_bias = {'&' + pfx + '_k_proj' if qkv_bias else 'NULL'};",
            f"    t.v_proj_bias = {'&' + pfx + '_v_proj' if qkv_bias else 'NULL'};",
            f"    t.q_proj_nobias = {'NULL' if qkv_bias else '&' + pfx + '_q_proj'};",
            f"    t.k_proj_nobias = {'NULL' if qkv_bias else '&' + pfx + '_k_proj'};",
            f"    t.v_proj_nobias = {'NULL' if qkv_bias else '&' + pfx + '_v_proj'};",
            f"    t.o_proj_res = &{pfx}_o_proj;",
            f"    t.gate_proj = &{pfx}_gate_proj;",
            f"    t.up_proj = &{pfx}_up_proj;",
            f"    t.down_proj_res = &{pfx}_down_proj;",
            "    return t;",
            "}",
        ])
    lines.extend(["#endif", ""])
    return "\n".join(lines)


def _compile_prefill_variant(build, stem, funcs, ace_opt, plan, prefix, *, n_block=None,
                             l2_bytes=DEFAULT_L2_BYTES, align_apack=False, symbol_suffix=""):
    """Lower one seven-projection Prefill variant using the bundle's schedule."""
    mlir = build / f"{stem}.mlir"
    opt = build / f"{stem}.opt.mlir"
    llvm = build / f"{stem}.llvm.mlir"
    ll = build / f"{stem}.ll"
    obj = build / f"{stem}.o"
    mlir.write_text("module {\n" + "\n".join(funcs) + "}\n", encoding="utf-8")
    # Reuse the bundle's unified lowering policy.  Tensor variants may override
    # only N-block/alignment, while fusion and SWP stay identical to model.o.
    tile_opt, fusion_opt, schedule_opt = pass_options(plan.get("compiler_plan", {}),
                                                      # Manual tensor and tail kernels lack N attributes.
                                                      n_block=DEFAULT_N_STRIP if n_block is None else n_block,
                                                      align_apack=align_apack)
    subprocess.run([
        ace_opt, mlir, tile_opt, fusion_opt, schedule_opt,
        _access_profile_flag(l2_bytes),
        "-o", opt], check=True)
    subprocess.run([ace_opt, opt, "--convert-ace-to-llvm", "-o", llvm], check=True)
    subprocess.run([os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", llvm, "-o", ll], check=True)
    llvm_ir = ll.read_text(encoding="utf-8")
    _verify_callbacks(llvm_ir, plan, prefix)
    # Keep the canonical MLIR comparable across builds and namespace only
    # exported LLVM symbols. No callback or external runtime names are changed.
    if symbol_suffix:
        if symbol_suffix not in ("_tf", "_corun") or not re.fullmatch(r"tensor_m(16|32|64)", prefix):
            raise ValueError("unexpected secondary kernel symbol namespace")
        namespaced, changed = re.subn("@" + prefix + "_", "@" + prefix + symbol_suffix + "_", llvm_ir)
        if changed != 9:
            raise ValueError("expected seven projections and two fused tensor exports")
        ll.write_text(namespaced, encoding="utf-8")
    if align_apack:
        functions = re.findall(r"^define void @(" + re.escape(prefix) + r"_\w+_proj)\((.*?)^\}",
                               llvm_ir, re.M | re.S)
        for name, body in functions:
            if not re.search(r"\balloca bfloat, .*\balign 64\b", body):
                raise ValueError(f"lost 64-byte activation pack alignment in LLVM @{name}")
    subprocess.run([
        os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
        "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
        ll, "-o", obj], check=True)
    with obj.open("rb") as f:
        if f.read(4) != b"\x7fELF":
            raise ValueError(f"expected ELF object for {stem}")
    return obj


def compile_tail_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict,
                         tail_ms=(16, 32)) -> list[Path]:
    """Compile shared-W_vnni (nb=2) tail Prefill kernels for M in {16, 32}."""
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    objs = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        for tm in tail_ms:
            pfx = f"model_m{tm}"
            funcs = [
                _emit_tail_func(
                    f"{pfx}_{name}_proj", tm, n, k, plan,
                    has_bias=cfg["qkv_bias"] and name in ("q", "k", "v"),
                    has_residual=name in ("o", "down"), is_kv_proj=name == "v",
                )
                for name, k, n in (("q", d, d), ("k", d, kv), ("v", d, kv), ("o", d, d),
                                   ("gate", d, f), ("up", d, f), ("down", f, d))
            ]
            obj = _compile_prefill_variant(build, f"tail_m{tm}", funcs, ace_opt, plan, pfx)
            dst = out / obj.name
            obj.replace(dst)
            objs.append(dst)
        (out / "tail_kernels.h").write_text(_tail_header(cfg, tail_ms), encoding="utf-8")
    return objs


def compile_decode_ace_kernels(cfg: dict, out: Path, ace_opt: Path, plan: dict) -> Path:
    """Compile pure no-bias/no-residual M=16 ACE systolic kernels sharing W_vnni for CPU-ACE Decode."""
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    specs = (("q", d, d), ("k", d, kv), ("v", d, kv), ("o", d, d),
             ("gate", d, f), ("up", d, f), ("down", f, d))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        funcs = [
            _emit_tail_func(f"model_dec16_{name}_proj", 16, n, k, plan,
                            has_bias=False, has_residual=False, is_kv_proj=False)
            for name, k, n in specs
        ]
        mlir = build / "decode_ace_m16.mlir"
        opt = build / "decode_ace_m16.opt.mlir"
        llvm = build / "decode_ace_m16.llvm.mlir"
        ll = build / "decode_ace_m16.ll"
        obj = build / "decode_ace_m16.o"
        mlir.write_text("module {\n" + "\n".join(funcs) + "}\n", encoding="utf-8")
        subprocess.run([
            ace_opt, mlir,
            "--ace-prefill-tile-blocking", "--ace-kv-layout-fusion",
            "--ace-schedule-prefetch",
            "-o", opt], check=True)
        subprocess.run([ace_opt, opt, "--convert-ace-to-llvm", "-o", llvm], check=True)
        subprocess.run([os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", llvm, "-o", ll], check=True)
        subprocess.run([
            os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
            "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
            ll, "-o", obj], check=True)
        dst = out / obj.name
        obj.replace(dst)
        header = ["#ifndef ACE_DECODE_ACE_M16_H", "#define ACE_DECODE_ACE_M16_H", "#include <stdint.h>"]
        for name, _, _ in specs:
            header.append(
                f"extern void model_dec16_{name}_proj(const uint16_t *A, const uint16_t *B_unused, "
                f"float *C, const uint16_t *W_vnni);"
            )
        header.extend(["#endif", ""])
        (out / "decode_ace_m16.h").write_text("\n".join(header), encoding="utf-8")
    return dst


def _emit_sibling_pack_func(name, m, k, siblings, plan, *, k_block, anti_alias_pad=None):
    """Emit a multi-matmul `ace.hetero_stage {ace.sibling_pack_group}` sharing `%A` and `aPack`."""
    mb = m // 16
    nb = 2
    k_pairs = k // 2
    pre_m = plan["prefill_channel_mask"]
    pim_m = plan["pim_channel_mask"]
    args = [f"%A: memref<{m}x{k}xbf16>"]
    body_ops = []
    has_kv = False
    for idx, sib in enumerate(siblings):
        n = sib["n"]
        n_panels = n // 32
        args.append(f"%C_{idx}: memref<{m}x{n}xf32>")
        args.append(f"%W_{idx}: memref<{n_panels}x{k_pairs}x{nb}x32xbf16> {{ace.weights_vnni2_{idx}}}")
        if sib.get("has_bias"):
            args.append(f"%B_{idx}: memref<{n}xf32> {{ace.bias_{idx}}}")
        if sib.get("is_kv_proj"):
            args.append(f"%KV_pim: memref<{m * n}xbf16> {{ace.kv_out}}")
            has_kv = True
        mat_attrs = [
            "ace.layer_id = 0 : i32",
            "ace.force_cpu_ace",
            f"ace.tile_m_blocks = {mb} : i32",
            f"ace.tile_n_blocks = {nb} : i32",
            f"ace.k_block = {int(k_block)} : i64",
            "ace.n_block = 0 : i64",
            f"ace.ddr_channel_mask = {pre_m} : i32",
        ]
        if sib.get("is_kv_proj"):
            mat_attrs.insert(0, "ace.kv_proj")
        if anti_alias_pad is not None:
            mat_attrs.append(f"ace.anti_alias_pad = {'true' if anti_alias_pad else 'false'}")
        body_ops.append(
            f"      %B_unused_{idx} = memref.reinterpret_cast %W_{idx} to offset: [0], sizes: [{k}, {n}], strides: [{n}, 1] "
            f": memref<{n_panels}x{k_pairs}x{nb}x32xbf16> to memref<{k}x{n}xbf16>\n"
            f"      linalg.matmul {{{', '.join(mat_attrs)}}}\n"
            f"        ins(%A, %B_unused_{idx} : memref<{m}x{k}xbf16>, memref<{k}x{n}xbf16>)\n"
            f"        outs(%C_{idx} : memref<{m}x{n}xf32>)"
        )
    total_n = sum(s["n"] for s in siblings)
    stg_attrs = [
        "ace.sibling_pack_group",
        f"ace.ddr_channel_mask = {pre_m} : i32",
        "ace.epoch_staged_kv = true",
        "ace.est_makespan_ns = 0 : i64",
        "ace.est_plan_ace_ns = 0 : i64",
        "ace.est_plan_pim_ns = 0 : i64",
        f"ace.k_block = {int(k_block)} : i64",
        f"ace.pim_ch_mask = {pim_m} : i32",
        f"ace.prefill_ch_mask = {pre_m} : i32",
        f"ace.selected_pipeline_mode = {plan['pipeline_mode']} : i32",
        f"ace.shape_k = {k} : i64",
        f"ace.shape_m = {m} : i64",
        f"ace.shape_n = {total_n} : i64",
        f"ace.tile_m_blocks = {mb} : i32",
        f"ace.tile_n_blocks = {nb} : i32",
    ]
    if has_kv:
        stg_attrs.insert(0, "ace.kv_proj")
    arg_str = ",\n      ".join(args)
    ops_str = "\n".join(body_ops)
    return (
        f"  func.func @{name}(\n"
        f"      {arg_str}) {{\n"
        f"    \"ace.hetero_stage\"() <{{pipeline_mode = {plan['pipeline_mode']} : i32, stage_kind = 0 : i32}}> ({{\n"
        f"{ops_str}\n"
        f"      \"ace.yield\"() : () -> ()\n"
        f"    }}) {{{', '.join(stg_attrs)}}} : () -> ()\n"
        f"    return\n"
        f"  }}\n"
    )
