"""Compile a dense BF16 model for ACE Prefill and addressed PIM Decode."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .emit_model_mlir import emit_header, emit_kernel_func
from .graph import graph_header, read_graph


_CHUNK = 64
_SCHEDULE = dict(prefill_channel_mask=3, pim_channel_mask=12, pipeline_mode=1,
                 epoch_staged_kv=1)
# CPU uses the shared panel ABI, lowered to synchronous host operations.
_MODES = {"full": 1, "shared": 2, "staggered": 3, "selective": 4, "cpu": 2, "grouped": 5}


def _emit(cfg, out, placement=None):
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    if any(n <= 0 or n % 32 for n in (d, kv, f)):
        raise ValueError("addressed ACE kernels require D, KV width and FFN width divisible by 32")
    kernels = []
    for name, k, n in (("q", d, d), ("k", d, kv), ("v", d, kv), ("o", d, d),
                       ("gate", d, f), ("up", d, f), ("down", f, d)):
        kernels.append(emit_kernel_func(
            f"model_{name}_proj", _CHUNK, n, k,
            has_bias=cfg["qkv_bias"] and name in ("q", "k", "v"),
            has_residual=name in ("o", "down"), is_kv_proj=name == "v"))
    attrs = ""
    if placement:
        masks = ", ".join(map(str, placement["masks"]))
        attrs = (f" attributes {{ace.weight_mode = {_MODES[placement['policy']]} : i64, "
                 f"ace.replica_masks = array<i64: {masks}>}}")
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


def _parse_plan(cfg, text, placement=None):
    mode = _MODES[placement["policy"]] if placement else 0
    schedule = _SCHEDULE.copy()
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
        channels = [12 if mode == 1 else 15 if mode == 2 else (12 if i%2 else 3)
                    for i in range(layers)]
        skew = int(mode in (3, 4) and layers > 1)
        if (_field(text, "ace.weight_mode") != mode or vector("replica_masks") != placement["masks"]
                or vector("layer_channels") != channels or _field(text, "ace.layer_skew") != skew):
            raise ValueError("placement metadata disagrees with compiler")
        extra.update(placement=placement, layer_channels=channels, layer_skew=skew)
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


def _verify_callbacks(text, schedule=_SCHEDULE):
    functions = re.findall(r"^define void @model_(\w+)_proj\((.*?)^\}", text, re.M | re.S)
    if sorted(name for name, _ in functions) != ["down", "gate", "k", "o", "q", "up", "v"]:
        raise ValueError("LLVM IR is missing a projection or has a duplicate")
    if (text.count("call void @ace_runtime_apply_schedule_plan(") != 7 or
            text.count("call void @ace_runtime_record_access_profile(") != 7):
        raise ValueError("expected seven LLVM schedule and profile callbacks")
    for name, body in functions:
        # V alone fuses the BF16 KV epilogue. The old aggregated timing
        # estimates must not leak into the addressed runtime ABI.
        args = (f"i32 1, i32 {schedule['prefill_channel_mask']}, i32 {schedule['pim_channel_mask']}, "
                f"i32 1, i32 {int(name == 'v')}, i64 0, i64 0, i64 0")
        plans = re.findall(r"call void @ace_runtime_apply_schedule_plan\(([^)]*)\)", body)
        if plans != [args] or body.count("call void @ace_runtime_record_access_profile(") != 1:
            raise ValueError(f"invalid LLVM schedule or profile callback in model_{name}_proj")


def _header(plan):
    keys = (*_SCHEDULE, "decode_commands_per_layer", "chunk_m", "layers")
    lines = ["#ifndef ACE_ADDRESSED_PLAN_H", "#define ACE_ADDRESSED_PLAN_H",
             '#include "ace/Runtime/ace_addressed_pim.h"']
    lines.extend(f"#define ACE_PLAN_{k.upper()} {plan[k]}" for k in keys)
    lines.append("static const ace_decode_command_t ace_program_commands[] = {")
    for op, k, n, col in plan["decode_program"]:
        lines.append(f"    {{{op}, {k}, {n}, {col}}},")
    lines.append("};")
    lines.extend(graph_header(plan["graph"]))
    lines.extend(["#endif", ""])
    return "\n".join(lines)


def compile_kernels(cfg: dict, out: Path, ace_opt: Path, placement=None) -> dict:
    """Compile normalized cfg into an existing directory and return its verified plan.

    Source scripts/env_13950hx.sh or set ACE_MLIR_TRANSLATE and ACE_LLC first.
    The command table is extracted from the same optimized IR used to build model.o.
    """
    if not os.getenv("ACE_MLIR_TRANSLATE") or not os.getenv("ACE_LLC"):
        raise RuntimeError("set ACE_MLIR_TRANSLATE and ACE_LLC or source scripts/env_13950hx.sh")
    options = (f"addressed-head-dim={cfg['head_dim']} full-layer=true pipeline-mode=1 "
               "adaptive-channel-split=false epoch-staged-kv=true decode-batch=1 "
               f"decode-seq-len={cfg['max_position_embeddings']} "
               f"num-layers={cfg['num_hidden_layers']} ddr-channels=4")
    # Keep prior outputs intact if validation, translation or the backend fails.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        build = Path(tmp)
        _emit(cfg, build, placement)
        subprocess.run([
            ace_opt, build / "model.mlir", "--ace-ddr-pim-partition=" + options,
            "--ace-prefill-tile-blocking", "--ace-kv-layout-fusion", "--ace-schedule-prefetch",
            "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true",
            "-o", build / "opt.mlir"], check=True)
        plan = _parse_plan(cfg, (build / "opt.mlir").read_text(encoding="utf-8"), placement)
        subprocess.run([ace_opt, build / "opt.mlir", "--convert-ace-to-llvm",
                        "-o", build / "llvm.mlir"], check=True)
        subprocess.run([os.environ["ACE_MLIR_TRANSLATE"], "--mlir-to-llvmir", build / "llvm.mlir",
                        "-o", build / "model.ll"], check=True)
        _verify_callbacks((build / "model.ll").read_text(encoding="utf-8"), plan)
        subprocess.run([os.environ["ACE_LLC"], "-O=3", "-mtriple=x86_64-unknown-linux-gnu",
                        "-mattr=+acev1,+avx10.2", "-verify-machineinstrs", "-filetype=obj",
                        build / "model.ll", "-o", build / "model.o"], check=True)
        with (build / "model.o").open("rb") as obj:
            if obj.read(4) != b"\x7fELF":
                raise ValueError("llc did not emit an ELF object")
        (build / "plan.h").write_text(_header(plan), encoding="utf-8")
        if placement:
            (build / "placement.h").write_text(
                "#pragma once\n#define ACE_COMPACT_PREFIX 1\n"
                f"#define ACE_CPU_ONLY {int(placement['policy'] == 'cpu')}\n"
                f"#define ACE_PANEL_WEIGHTS {int(plan['pim_channel_mask'] == 15)}\n"
                f"#define ACE_COLORED_LAYERS {int(placement['policy'] in ('grouped', 'staggered', 'selective'))}\n"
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
