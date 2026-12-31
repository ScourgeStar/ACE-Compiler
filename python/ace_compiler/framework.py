"""Build a reusable BF16 model bundle and execute arrival-ordered requests."""
import configparser
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from .auto_plan import AUTO_PLAN_MODES, DEFAULT_L2_BYTES, normalize_auto_mode, tensor_target
from .dispatch import DispatchAudit, has_pool_partner, phase_args, set_phase_policy, uses_pool_windows
from .pipeline import compile_decode_ace_kernels, compile_kernels, compile_tail_kernels
from .placement import plan_placement
from .compile_target import target_for_build
from .unified_plan import derive_post_optimization_schedule_plan, plan_digest
from .prefill import (apply_ffn_grid_layout, check_backend, execution_grid, grid_layout,
                      hybrid_tensor_plan, set_attention_order, tensor_plan)
from .tensor_kernels import compile_tensor_kernels, verify_tensor_artifacts
from .requests import read_requests, decode_tokens
from .weights import normalize_config, prepare_weights

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / "build/ace-framework/tools/ace-opt/ace-opt"
GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"
SE = ROOT / "sim/se_ace_pim.py"
BUNDLE = ("config.json", "weights.bin", "plan.json", "ace-sde", "ace-gem5")
CURRENT = (*BUNDLE, "ace-host")
WINDOW = 32 << 30
GUEST_GIB = (2, 4, 8, 16, 32, 64)
WIDE_DOORBELL = 0x2000000000
MAX_TICKS = 1_500_000_000_000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def memory_layout(cfg, slots, capacity, placement=None, *, fast_runtime=False, decode_batch=1):
    """Exact allocations for the addressed arena, before exporting any matrix."""
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    l, h = cfg["num_hidden_layers"], cfg["num_key_value_heads"]*cfg["head_dim"]
    require(0 < slots <= 65536 and 0 < capacity < 2**31 and capacity % 2 == 0
            and capacity - 1 <= cfg["max_position_embeddings"],
            "invalid slot count or KV capacity")
    require(not (d % 32 or h % 32 or f % 32), "ACE requires D, KV and FFN widths divisible by 32")
    require(max(cfg["vocab_size"], cfg["max_position_embeddings"]) < 2**31,
            "model extents do not fit the guest ABI")
    vector = max(d, f, capacity)
    vec_bytes = sum((vector*n + 63)//64*64 for n in (2, 4))
    if fast_runtime:
        hq, hkv, dh = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        g = hq // hkv
        lanes = max(1, min(decode_batch, slots))
        require(lanes <= 64 and g <= 64,
                "fast runtime requires Decode batch and GQA group width at most 64")
        rx = max(lanes, g) * vector
        qkv = ((lanes * d + 15) // 16) * 16 + 2 * (((lanes * h + 15) // 16) * 16)
        gu = 2 * (((lanes * f + 15) // 16) * 16)
        qk = lanes * hkv * (((g * capacity + 15) // 16) * 16)
        pv = lanes * hkv * (((g * dh + 15) // 16) * 16)
        ry = max(qkv, gu, qk + pv, 64)
        vec_bytes += ((rx * 2 + 63) // 64) * 64 + ((ry * 4 + 63) // 64) * 64
    projections = 2*l*d*(2*d + 2*h + 3*f)
    history = 4*l*slots*h*capacity
    used = vec_bytes + projections + history
    extra = {"fast_runtime": True} if fast_runtime else {}
    limit = WINDOW
    if placement:
        mode = placement["policy"]
        if mode != "full":
            limit = 64 << 30
        split = 0
        if mode in ("grouped", "staggered", "selective"):
            # Match the two cursors in ace_inference.c. Group-1 layers begin
            # at half DRAM and must be page aligned.
            gs = placement.get("group_size", 1)
            g0 = sum(1 for i in range(l) if ((i // gs) & 1) == 0)
            even = vec_bytes + g0 * ((projections + history) // l)
            split = (even+4095)//4096*4096
            used += split-even
            if gs != 1:
                extra["group_size"] = gs
        extra.update(placement=mode, split_bytes=split, replica_bytes=placement["replica_bytes"],
                     replica_masks=placement["masks"], prefix_bytes=history//slots,
                     pim_channels=0 if mode in ("cpu", "cpu_ace") else 2 if mode == "full" else 4)
    require(used <= limit, f"addressed PIM needs {used} B, window is {limit} B "
            f"(projections {projections}, KV {history}, vectors {vec_bytes})")
    return dict(slots=slots, capacity=capacity, vector_bytes=vec_bytes,
                projection_bytes=projections, kv_bytes=history, arena_bytes=used,
                window_bytes=(used+4095)//4096*4096, **extra)


def build(config, model, out, ace_opt=OPT, *, placement=None, replica_budget_bytes=None,
          benefits=None, fast_runtime=False, tail_tiles=False, group_size=1, layer_skew=None,
          skip_weights=False, tensor_parallel=1, ffn_tensor_parallel=None, deployment=None,
          pim_lm_head=False, decode_micro_batch=0, tensor_n_block=None, tensor_group_panels=False,
          tensor_prefer_single_k=False, tensor_movement_timing=False, tensor_auto_plan=False,
          tensor_l2_bytes=None, tensor_align_apack=False,
          tensor_kv_fusion=True, tensor_fuse_siblings=False,
          tensor_sw_pipeline=True, tensor_prefetch_dist=16, joint_prefill=False,
          joint_corun=False, paired_gqa_tp8=None, l2_streaming_policy=None):
    """Write the manifest last. A failed build never becomes a runnable bundle."""
    cfg = normalize_config(read(config if config else model / "config.json"))
    require(type(joint_prefill) is bool and type(joint_corun) is bool
            and not (joint_prefill and joint_corun), "invalid or conflicting joint Prefill flags")
    if paired_gqa_tp8 is None:
        paired_gqa_tp8 = tensor_parallel == 8
    require(type(paired_gqa_tp8) is bool and paired_gqa_tp8 == (tensor_parallel == 8),
            "paired_gqa_tp8 requires tensor_parallel=8")
    require(paired_gqa_tp8 or l2_streaming_policy is None, "L2 insertion policy requires paired TP8")
    if paired_gqa_tp8:
        require(deployment is None and placement == "shared" and fast_runtime is True
                and not (joint_prefill or joint_corun or pim_lm_head or decode_micro_batch)
                and group_size == 1 and layer_skew in (None, 0) and tensor_kv_fusion
                and tensor_sw_pipeline and tensor_prefetch_dist == 16 and not tensor_movement_timing
                and normalize_auto_mode(tensor_auto_plan) in (None, "balanced"),
                "paired_gqa_tp8 requires shared fast runtime, balanced blocking, "
                "one Decode group, KV fusion and default pipelining")
        tensor_fuse_siblings = True
        tensor_auto_plan = "balanced"
    if joint_prefill:
        require(deployment is None and placement == "shared" and fast_runtime and
                (tensor_parallel, ffn_tensor_parallel) == (4, 8) and cfg["qkv_bias"] and
                group_size == 1 and layer_skew in (None, 0) and not decode_micro_batch
                and not pim_lm_head and not tensor_align_apack and tensor_kv_fusion
                and tensor_sw_pipeline and tensor_prefetch_dist == 16
                and normalize_auto_mode(tensor_auto_plan) in (None, "auto"),
                "joint Prefill requires explicit shared fast TP4/FFN8, QKV bias, auto blocking, "
                "one Decode group, KV fusion and default pipelining")
        tensor_fuse_siblings = tensor_auto_plan = tensor_movement_timing = True
    if joint_corun:
        require(deployment is None and placement == "shared" and fast_runtime and
                (tensor_parallel, ffn_tensor_parallel) == (4, 8) and cfg["qkv_bias"] and
                group_size == 1 and layer_skew in (None, 0) and not decode_micro_batch
                and not pim_lm_head and not tensor_align_apack and tensor_kv_fusion
                and tensor_sw_pipeline and tensor_prefetch_dist == 16
                and normalize_auto_mode(tensor_auto_plan) in (None, "balanced"),
                "joint corun requires explicit shared fast TP4/FFN8, QKV bias, balanced blocking, "
                "one Decode group, KV fusion and default pipelining")
        tensor_fuse_siblings = tensor_movement_timing = True
        tensor_auto_plan = "balanced"
    if deployment is not None:
        from .deployment import validate_deployment
        require(not pim_lm_head, "deployment owns PIM lm_head placement")
        require(not decode_micro_batch, "deployment owns Decode batching")
        require(placement is None and replica_budget_bytes is None and benefits is None
                and group_size == 1 and layer_skew is None and tensor_parallel == 1
                and ffn_tensor_parallel is None,
                "deployment owns weight placement and tensor parallelism")
        deployment = validate_deployment(cfg, deployment)
        if "training" in deployment["inputs"]:
            require(not skip_weights and not model, "matched cadence requires the synthetic training weights")
        pl = deployment["placement"]
        placement, tensor_parallel = pl["policy"], deployment["tensor_parallel"]
        ffn_tensor_parallel = deployment.get("ffn_tensor_parallel")
        pim_lm_head = deployment.get("pim_lm_head", False)
        group_size, layer_skew = pl.get("group_size", 1), pl.get("layer_skew")
        replica_budget_bytes, benefits = pl["replica_budget_bytes"], pl["benefits"]
        fast_runtime = tail_tiles = True
    eff_ffn_tp = tensor_parallel if ffn_tensor_parallel is None else ffn_tensor_parallel
    tensor = hybrid_tensor_plan(cfg, tensor_parallel, eff_ffn_tp if tensor_parallel > 1 else ffn_tensor_parallel,
                                paired_gqa_tp8=paired_gqa_tp8)
    # The fallback bias addition and FP32 -> BF16 V packing live in the
    # tensor worker. A dense model has neither fallback on this ABI.
    require(type(tensor_kv_fusion) is bool and (tensor or tensor_kv_fusion),
            "disabling tensor_kv_fusion requires tensor parallelism for bias and V packing")
    require(type(tensor_fuse_siblings) is bool and (tensor or not tensor_fuse_siblings),
            "tensor_fuse_siblings requires tensor parallelism")
    require(type(tensor_sw_pipeline) is bool and type(tensor_prefetch_dist) is int and
            0 <= tensor_prefetch_dist <= 2147483647, "invalid tensor pipeline settings")
    require(type(tensor_movement_timing) is bool and (not tensor_movement_timing or
            (tensor and deployment is None and placement == "shared" and not tensor_group_panels
             and (tensor_parallel, eff_ffn_tp) == (4, 8)
             and (cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"],
                  cfg["num_key_value_heads"], cfg["head_dim"]) == (3584, 18944, 28, 4, 128))),
            "movement timing requires an explicit shared 7B TP4/FFN8 build without panel grouping")
    norm_auto_plan = normalize_auto_mode(tensor_auto_plan)
    target_l2 = tensor_target(norm_auto_plan, tensor_l2_bytes, tensor_movement_timing)
    require(type(tensor_align_apack) is bool and (not tensor_align_apack or
            (tensor and deployment is None and not tensor_movement_timing)),
            "aligned tensor packs require a tensor build without deployment or movement timing")
    require(type(tensor_group_panels) is bool and type(tensor_prefer_single_k) is bool
            and (not (tensor_group_panels or tensor_prefer_single_k or norm_auto_plan) or
                 (tensor and deployment is None)),
            "tensor schedule options require a tensor build without deployment")
    require(not (norm_auto_plan and (tensor_n_block is not None or tensor_prefer_single_k or tensor_group_panels)),
            "tensor_auto_plan cannot be combined with manual tensor_n_block, tensor_prefer_single_k or tensor_group_panels")
    if tensor_n_block is not None:
        require(tensor and deployment is None and type(tensor_n_block) is int
                and tensor_n_block in (0, 256), "explicit tensor N-block requires 0 or 256 and a tensor build")
    require(not (skip_weights and model), "timing-only builds require a config without a checkpoint")
    require(type(decode_micro_batch) is int and 0 <= decode_micro_batch <= 64
            and (not decode_micro_batch or (fast_runtime and placement == "shared")),
            "Decode micro-batches require shared fast runtime and width in [1,64]")
    require(type(pim_lm_head) is bool, "invalid PIM lm_head flag")
    if pim_lm_head:
        require(placement == "shared" and fast_runtime and cfg["vocab_size"] % 32 == 0,
                "PIM lm_head requires shared fast runtime and a vocabulary divisible by 32")
    require(placement or (replica_budget_bytes is None and benefits is None), "select a placement first")
    require(placement != "cpu_ace" or fast_runtime, "cpu_ace placement requires --fast-runtime")
    weights = (plan_placement(cfg, placement, replica_budget_bytes, benefits,
                              group_size=group_size, layer_skew=layer_skew)
               if placement else None)
    if paired_gqa_tp8:
        from .paired_gqa import paired_target
        compile_target = paired_target(cfg, weights, target_l2, l2_streaming_policy)
    memory_layout(cfg, 1, 2, weights, fast_runtime=fast_runtime)
    require(ace_opt.is_file(), f"build ace-opt first, missing {ace_opt}")
    out = out.resolve()
    out.mkdir(parents=True)
    write(out / "config.json", cfg)
    plan_overrides = {}
    if not tensor_kv_fusion or tensor_fuse_siblings or not tensor_sw_pipeline or tensor_prefetch_dist != 16:
        plan_overrides = dict(
            kv_fusion=bool(tensor_kv_fusion),
            bias_residual_tile=bool(tensor_kv_fusion),
            sibling_apack_fusion=bool(tensor_fuse_siblings),
            sw_pipeline=bool(tensor_sw_pipeline),
            prefetch_distance=int(tensor_prefetch_dist),
        )
    if paired_gqa_tp8:
        from .paired_gqa import ARTIFACTS, OPTIONS, compile_paired, verify_paired
        plan_overrides.update(OPTIONS)
    else:
        compile_target = target_for_build(cfg, weights, deployment, l2_bytes=target_l2)
    plan = compile_kernels(
        cfg, out, ace_opt.resolve(), weights, deployment=deployment,
        l2_bytes=target_l2, target=compile_target,
        tensor_parallel=tensor_parallel if tensor else 1,
        ffn_tensor_parallel=eff_ffn_tp if tensor else None,
        tensor_auto_mode=norm_auto_plan if tensor else None,
        compiler_plan_overrides=plan_overrides or None)
    if deployment is not None:
        # Keep runtime queue width distinct from the one-vector addressed
        # compiler command stream. This prevents deployment search metadata
        # from being silently confused with the MLIR solver workload.
        plan["runtime_decode_batch"] = int(deployment["decode_batch"])
    if decode_micro_batch:
        plan["decode_micro_batch"] = decode_micro_batch
    if pim_lm_head:
        plan["lm_head"] = dict(engine="PIM", layout="panel32", batch_decode=True)
    if tensor:
        plan["tensor"] = tensor
    plan["dispatch_version"] = 1
    # Version the compiler contract independently from runtime dispatch.  This
    # lets loaders reject bundles whose lowering receipt is newer while keeping
    # the existing queue ABI stable.
    plan["compiler_plan_schema"] = plan["compiler_plan"]["version"]
    if tensor and fast_runtime and placement == "shared" and deployment is None:
        plan["pim_phase_version"] = 1
    write(out / "plan.json", plan)
    if skip_weights:
        (out / "weights.bin").write_bytes(b"ACEZWT00")
    else:
        prepare_weights(cfg, model, out / "weights.bin")
    (out / "metadata.h").write_text(
        f"#define ACE_VOCAB_SIZE {cfg['vocab_size']}\n"
        f"#define ACE_MAX_POSITIONS {cfg['max_position_embeddings']}\n"
        f"#define ACE_TIED {int(cfg['tie_word_embeddings'])}\n", encoding="ascii")
    modules = ("queue", "graph", "inference", "addressed_pim", "transformer_layer",
               "scheduler", "decode_progress", "nn_ops", "kv_pool", "doorbell")
    host_cc = os.environ.get("ACE_HOST_CC", "gcc")
    x86_cc = os.environ.get("ACE_X86_CC", "gcc")
    common_flags = ["-O2", "-std=c11", "-pthread", "-ffp-contract=off", "-DACE_ADDRESSED_PIM",
                    "-DACE_INFERENCE_ROPE_RNE", "-DACE_EXECUTION_GRAPH",
                    "-I", ROOT / "include", "-I", out, ROOT / "tools/ace-run/main.c",
                    ROOT / "tools/ace-run/live.c", ROOT / "tools/ace-run/replay.c",
                    *(ROOT / f"runtime/ace_{name}.c" for name in modules)]
    if weights:
        common_flags.extend(["-include", out / "placement.h"])
    if fast_runtime:
        common_flags.append("-DACE_ASYNC_RING=1")
    if pim_lm_head:
        common_flags.append("-DACE_PIM_LM_HEAD=1")
    if decode_micro_batch:
        common_flags.append(f"-DACE_DECODE_MICRO_BATCH={decode_micro_batch}")
    subprocess.run([host_cc, *common_flags, "-DACE_HOST_REFERENCE", ROOT / "tools/ace-run/host.c",
                    "-lm", "-o", out / "ace-host"], check=True)
    base = [x86_cc, *common_flags]
    accel_flags = []
    accel_objs = []
    if fast_runtime:
        avx_obj = out / "ace_nn_ops_avx10.o"
        subprocess.run([
            x86_cc, "-O3", "-std=c11", "-ffp-contract=off",
            "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
            *(f"-ffixed-xmm{i}" for i in range(16, 32)),
            "-fno-tree-vectorize", "-Wa,-mx86-used-note=no", "-I", ROOT / "include", "-c",
            ROOT / "runtime/ace_nn_ops_avx10.c", "-o", avx_obj], check=True)
        accel_flags.append("-DACE_ENABLE_AVX10_OPS=1")
        accel_objs.append(avx_obj)
    if tensor:
        accel_flags.append(f"-DACE_TENSOR_PARALLEL={tensor_parallel}")
        if eff_ffn_tp != tensor_parallel:
            accel_flags.append(f"-DACE_FFN_TENSOR_PARALLEL={eff_ffn_tp}")
        accel_objs.append(ROOT / "runtime/ace_tensor.c")
        if paired_gqa_tp8:
            accel_flags.append("-DACE_PAIRED_GQA_TP8=1")
            accel_objs.extend(compile_paired(cfg, out, ace_opt.resolve(), plan))
        else:
            accel_objs.extend(compile_tensor_kernels(cfg, out, ace_opt.resolve(), plan, tensor_parallel,
                                                     eff_ffn_tp, n_block=tensor_n_block,
                                                     group_panels=tensor_group_panels,
                                                     prefer_single_k=tensor_prefer_single_k,
                                                     movement_timing=tensor_movement_timing,
                                                     auto_plan=tensor_auto_plan, l2_bytes=tensor_l2_bytes,
                                                     align_apack=tensor_align_apack,
                                                     fuse_siblings=bool(tensor_fuse_siblings)))
        if joint_prefill:
            from .joint import compile_joint
            accel_objs.extend(compile_joint(cfg, out, ace_opt.resolve(), plan, host_cc))
            accel_flags.append("-DACE_JOINT_PREFILL=1")
        if joint_corun:
            from .corun_joint import compile_corun
            accel_objs.extend(compile_corun(cfg, out, ace_opt.resolve(), plan, host_cc))
            accel_flags.append("-DACE_CORUN_PREFILL=1")
        if "stage_profile" in plan and (norm_auto_plan or plan_overrides):
            plan["unified_schedule_plan"] = derive_post_optimization_schedule_plan(plan["stage_profile"])
        write(out / "plan.json", plan)
    elif tail_tiles:
        tail_objs = compile_tail_kernels(cfg, out, ace_opt.resolve(), plan)
        accel_flags.append("-DACE_TAIL_KERNELS=1")
        accel_objs.extend(tail_objs)
    if placement == "cpu_ace":
        accel_objs.append(compile_decode_ace_kernels(cfg, out, ace_opt.resolve(), plan))
    base.extend([*accel_flags, out / "model.o", *accel_objs, "-lm"])
    subprocess.run([*base, "-o", out / "ace-sde"], check=True)
    subprocess.run([*base, "-static", "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
                    "-o", out / "ace-gem5"], check=True)
    manifest = dict(abi=2, source="checkpoint" if model else "synthetic",
                   compiler_plan_schema=plan.get("compiler_plan_schema", 0),
                   compiler_target_version=1 if "compile_target" in plan else 0,
                    doorbell_va=WIDE_DOORBELL,
                    rope="fp64-pow-sin-cos-rounded-to-fp32",
                    graph_version=plan["graph"]["version"], stream_version=1, prefill_slice_version=1,
                    ace_opt_sha256=digest(ace_opt), sha256={p: digest(out / p) for p in CURRENT})
    if fast_runtime:
        manifest["fast_runtime"] = True
    if joint_prefill:
        from .joint import AUXILIARY, verify_joint
        manifest["joint_prefill_version"] = 1
        manifest["sha256"].update({k: digest(out/k) for k in AUXILIARY})
    if joint_corun:
        from .corun_joint import AUXILIARY as CORUN_AUXILIARY, verify_corun
        manifest["corun_prefill_version"] = 1
        manifest["sha256"].update({k: digest(out/k) for k in CORUN_AUXILIARY})
    if pim_lm_head:
        manifest["pim_lm_head"] = True
    if decode_micro_batch:
        manifest["decode_micro_batch"] = decode_micro_batch
    if deployment is not None:
        if "training" in deployment["inputs"]:
            training = deployment["inputs"]["training"]
            require(training["weights_sha256"] == manifest["sha256"]["weights.bin"]
                    and training["elf_sha256"] == manifest["sha256"]["ace-gem5"],
                    "cadence training weights or guest executable changed")
        manifest["deployment_version"] = deployment["version"]
    if tensor:
        manifest["tensor_parallel"] = tensor_parallel
        if "tensor_lowering" in plan:
            manifest["tensor_lowering_version"] = plan["tensor_lowering"]["version"]
        if eff_ffn_tp != tensor_parallel:
            manifest["ffn_tensor_parallel"] = eff_ffn_tp
    if skip_weights:
        manifest.update(source="zero-timing", timing_only=True)
    if tail_tiles or tensor:
        manifest["tail_tiles"] = True
    if tail_tiles and not tensor:
        manifest["attention_order_version"] = 1
    if paired_gqa_tp8:
        manifest["paired_gqa_version"] = 1
        manifest["sha256"].update({k: digest(out/k) for k in ARTIFACTS})
        verify_paired(out, cfg, plan, manifest)
    if joint_prefill:
        verify_joint(cfg, out, plan, manifest)
    if joint_corun:
        verify_corun(cfg, out, plan, manifest)
    write(out / "manifest.json", manifest)
    return dict(bundle=str(out), source=manifest["source"], model=cfg["model_name"],
                commands_per_layer=plan["decode_commands_per_layer"])


def open_bundle(bundle):
    manifest = read(bundle / "manifest.json")
    require(manifest["abi"] in (1, 2), "incompatible model ABI")
    for name in (CURRENT if "graph_version" in manifest else BUNDLE):
        require(manifest["sha256"].get(name) == digest(bundle / name),
                f"model bundle mismatch: {name}")
    cfg, plan = read(bundle / "config.json"), read(bundle / "plan.json")
    schema = manifest.get("compiler_plan_schema", 0)
    require(schema in (0, 1, 2) and schema == plan.get("compiler_plan_schema", 0),
            "inconsistent compiler plan schema")
    if schema == 2:
        contract = plan.get("compiler_plan", {})
        require(contract.get("version") == schema and contract.get("sha256") == plan_digest(contract),
                "inconsistent unified compiler plan digest")
        require(contract["prefill"].get("tensor_variants") == plan.get("tensor_auto_plan"),
                "cannot reproduce tensor_auto_plan from unified compiler plan")
    if schema == 2 and "unified_schedule_plan" in plan:
        require(plan["unified_schedule_plan"] == derive_post_optimization_schedule_plan(plan["stage_profile"]),
                "unified schedule descriptors disagree with the stage profile")
    if "decode_micro_batch" in plan or "decode_micro_batch" in manifest:
        width = plan.get("decode_micro_batch")
        require(type(width) is int and 1 <= width <= 64
                and type(manifest.get("decode_micro_batch")) is int and manifest["decode_micro_batch"] == width
                and manifest.get("fast_runtime") is True and plan.get("placement", {}).get("policy") == "shared"
                and "deployment" not in plan,
                "inconsistent Decode micro-batch plan")
    if "lm_head" in plan or "pim_lm_head" in manifest:
        require(manifest.get("pim_lm_head") is True and manifest.get("fast_runtime") is True
                and plan.get("placement", {}).get("policy") == "shared" and not cfg["vocab_size"] % 32
                and plan.get("lm_head") == dict(engine="PIM", layout="panel32", batch_decode=True)
                and plan["lm_head"]["batch_decode"] is True,
                "inconsistent PIM lm_head plan")
    tp = manifest.get("tensor_parallel", 1)
    ffn_tp = manifest.get("ffn_tensor_parallel", tp)
    tensor = hybrid_tensor_plan(cfg, tp, ffn_tp if tp > 1 else None, paired_gqa_tp8=tp == 8)
    require(plan.get("tensor") == tensor and (not tensor or manifest.get("tail_tiles") is True),
            "inconsistent compiled tensor plan")
    auto = plan.get("tensor_auto_plan")
    if tp == 8 or "paired_gqa_version" in manifest or "paired_gqa_lowering" in plan:
        from .paired_gqa import verify_paired
        require(schema == 2 and tp == 8 and "tensor_lowering_version" not in manifest,
                "inconsistent paired GQA plan")
        verify_paired(bundle, cfg, plan, manifest)
    elif "tensor_lowering_version" in manifest or "tensor_lowering" in plan:
        require(tensor and manifest.get("tensor_lowering_version") == 1,
                "inconsistent tensor lowering version")
        verify_tensor_artifacts(bundle, cfg, plan, tp, ffn_tp)
    elif "tensor_auto_plan" in plan:
        # Early P8.7 captures use v1, the freeze uses v2. Neither has a
        # lowering receipt. They remain readable without earning v3 checks.
        require(tensor and isinstance(auto, dict) and type(auto.get("version")) is int
                and auto["version"] in (1, 2) and auto.get("mode") in AUTO_PLAN_MODES
                and (auto.get("tp_attn"), auto.get("tp_ffn")) == (tp, ffn_tp)
                and "l2_budget_divisor" not in auto and isinstance(auto.get("by_local_m"), dict),
                "inconsistent legacy tensor plan or missing lowering receipt")
        tensor_target(auto["mode"], auto["l2_bytes"], False)
    if ("joint_prefill" in plan or "joint_prefill_version" in manifest
            or "joint_catalog.h" in manifest["sha256"]):
        from .joint import verify_joint
        verify_joint(cfg, bundle, plan, manifest)
    if ("corun_prefill" in plan or "corun_prefill_version" in manifest
            or "corun_catalog.h" in manifest["sha256"]):
        from .corun_joint import verify_corun
        verify_corun(cfg, bundle, plan, manifest)
    if "placement" in plan:
        p = plan["placement"]
        require(plan_placement(cfg, p["policy"], p["replica_budget_bytes"], p["benefits"],
                               group_size=p.get("group_size", 1),
                               layer_skew=p.get("layer_skew")) == p,
                "cannot reproduce replica selection")
    if "deployment" in plan or "deployment_version" in manifest:
        d = plan.get("deployment", {})
        require(d.get("version") == manifest.get("deployment_version") == 1
                and d.get("placement") == plan.get("placement")
                and d.get("adaptive_policy") == plan.get("adaptive_policy")
                and d.get("pim_lm_head", False) is manifest.get("pim_lm_head", False)
                and d.get("tensor_parallel") == tp and d.get("ffn_tensor_parallel", tp) == ffn_tp,
                "compiled deployment mismatch")
    if "graph" in plan or "graph_version" in manifest:
        from .graph import _validate
        require(manifest.get("graph_version") == 1, "unrecognized graph ABI")
        _validate(plan.get("graph"), cfg["num_hidden_layers"], cfg["num_attention_heads"], plan["chunk_m"])
    return cfg, plan, manifest


def resolve_launch(plan, engine, threads=None, decoder=None, cores=None, private=None, detailed=None,
                   divisor=None, cacheable=None, host_turn=0, stagger=False, dual_buffer=False):
    """Keep legacy defaults while distinguishing omitted options from explicit conflicts."""
    paired = "paired_gqa_lowering" in plan
    hardware = paired and engine == "gem5"
    def option(name, value, default, locked, bind):
        if value is None:
            return locked if bind else default
        if bind:
            require(type(value) is type(locked) and value == locked,
                    f"paired TP8 requires {name}={locked}")
        return value
    if hardware:
        require(not (host_turn or stagger or dual_buffer),
                "paired TP8 uses dual-rank QoS0 without static arbitration overrides")
    return (option("prefill_threads", threads, 1, 8, paired),
            option("decode_thread", decoder, False, True, paired),
            option("num_cores", cores, 1, 9, hardware),
            option("private_l2", private, False, True, hardware),
            option("pim_detail", detailed, False, True, hardware),
            option("pim_quantum_divisor", divisor, 2, 8, hardware),
            option("pim_cacheable_io", cacheable, False, True, hardware))


def apply_tensor_l2(layout, plan, private_l2):
    """Propagate the compile target to the simulator without retuning an existing bundle."""
    auto = plan.get("tensor_auto_plan")
    if auto and auto["l2_bytes"] != DEFAULT_L2_BYTES:
        require(private_l2, "a custom tensor L2 target requires --private-l2 in gem5")
    if "paired_gqa_lowering" in plan:
        require(private_l2 and layout.get("paired_gqa_tp8"), "paired TP8 needs the private L2 target")
        layout["l2_streaming_policy"] = plan["compile_target"]["l2_streaming_policy"]
    if auto and private_l2:
        layout["tensor_l2_bytes"] = auto["l2_bytes"]


def prepare_batch(cfg, requests, slots, capture, decode_batch=1, memory_gib=None, abi=2,
                  placement=None, fast_runtime=False, prefill_slice_layers=0,
                  tensor_parallel=1, prefill_threads=1, min_slice_override=0,
                  joint_trace=False, corun_trace=False, *, paired_gqa_tp8=False):
    require(1 <= len(requests) <= 65536 and type(slots) is int and slots > 0,
            "invalid number of requests or slots")
    require(type(decode_batch) is int and decode_batch > 0 and abi in (1, 2),
            "invalid Decode batch or ABI")
    require(memory_gib is None or memory_gib in GUEST_GIB, "unsupported guest memory size")
    require(type(prefill_slice_layers) is int and 0 <= prefill_slice_layers <= cfg["num_hidden_layers"],
            "prefill_slice_layers must be in [0, num_hidden_layers]")
    rows = max(len(r["prompt"]) + r["max_new_tokens"] - 1 for r in requests)
    require(rows <= cfg["max_position_embeddings"], "capacity exceeds model context")
    require(not placement or abi == 2, "placement requires ABI 2")
    eff_slots = min(slots, len(requests))
    layout = memory_layout(cfg, eff_slots, rows + rows % 2, placement,
                           fast_runtime=fast_runtime, decode_batch=min(decode_batch, eff_slots))
    lanes = min(decode_batch, layout["slots"])
    layout.update(grid_layout(cfg, layout["capacity"], tensor_parallel, prefill_threads,
                              paired_gqa_tp8=paired_gqa_tp8))
    if tensor_parallel > 1:
        layout["tail_tiles"] = True
    if abi == 1:
        require(layout["arena_bytes"] <= 64 << 20 and lanes == 1 and memory_gib in (None, 2),
                "legacy bundle requires a 64 MiB window and one decoder, rebuild for ABI 2")
        layout["window_bytes"] = 64 << 20
        memory_gib = 2
    # Conservative CPU-side estimate including VNNI2 weights, one transient
    # row-major matrix, separate live lanes, prefix staging and trace storage.
    d, v, l = cfg["hidden_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    h = cfg["num_key_value_heads"]*cfg["head_dim"]
    f = cfg["intermediate_size"]
    history = 4*l*layout["capacity"]*h
    host = 2*d*v*(2-int(cfg["tie_word_embeddings"])) + layout.get("replica_bytes", layout["projection_bytes"])
    host += layout.get("prefix_bytes", layout["kv_bytes"]) + 2*d*max(d, f) + (64+lanes)*(32*d+12*f+8*h)
    host += 64*8*h*l + 16*d*l + 10*layout["capacity"] + 512*layout["slots"]*l
    host += layout.get("prefill_workspace_bytes", 0)
    if fast_runtime:
        hq, hkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        rx = max(lanes, hq // hkv) * max(d, f, layout["capacity"])
        ring_x_batch = max(lanes * max(d, f), lanes * hq * layout["capacity"], rx)
        host += 2 * ring_x_batch + 8 * lanes * hkv
    if placement and placement["policy"] == "cpu_ace":
        host += 16 * max(d, f) * 6
    if prefill_slice_layers:
        layout["prefill_slice_layers"] = prefill_slice_layers
    eff_slice = min_slice_override if min_slice_override > 0 else (prefill_slice_layers or l)
    slices = 1 + (l-1)//eff_slice
    host += sum(512 + 4*len(r["prompt"]) + 48*slices*((len(r["prompt"])+63)//64)
                + 64*r["max_new_tokens"] for r in requests)
    if joint_trace:
        # Upper bound on the separate per-epoch journal (C static assertion).
        host += 160 * sum(slices*((len(r["prompt"])+63)//64) + r["max_new_tokens"]-1
                          for r in requests)
    if corun_trace:
        host += 192 * sum(slices*((len(r["prompt"])+63)//64) + r["max_new_tokens"]-1
                          for r in requests)
    if capture:
        host += sum(4*v*r["max_new_tokens"] + history for r in requests)
    host += 64 << 20

    def window_base(gib):
        if layout.get("placement") in ("shared", "cpu", "cpu_ace"):
            return (gib << 30) - layout["window_bytes"]
        return (gib << 29) - layout.get("split_bytes", 0)

    def fits(gib):
        base = window_base(gib)
        return host <= base and base + layout["window_bytes"] <= gib << 30

    if memory_gib is None:
        memory_gib = next((n for n in GUEST_GIB if fits(n)), None)
    require(memory_gib and fits(memory_gib),
            f"guest memory budget exceeded (CPU estimate {host} B, PIM {layout['window_bytes']} B)")
    if placement:
        layout.update(window_base=window_base(memory_gib), host_budget_bytes=window_base(memory_gib),
                      memory_map="shared_ddr" if placement["policy"] in ("shared", "cpu", "cpu_ace") else "isolated_ch")
        if placement["policy"] in ("cpu", "cpu_ace"):
            layout.update(window_base=None, host_budget_bytes=memory_gib << 30)
            host += layout["window_bytes"]
    layout.update(abi=abi, decode_batch=lanes, memory_gib=memory_gib, host_estimate_bytes=host)
    return layout


def apply_head_layout(layout, cfg, manifest, memory_gib=None):
    """Move one [V,D] tensor into the shared PIM window. Reuse ring scratch."""
    if not manifest.get("pim_lm_head"):
        return
    require(layout.get("fast_runtime") and layout.get("placement") == "shared" and not cfg["vocab_size"] % 32
            and not layout.get("pim_lm_head"), "invalid PIM lm_head layout")
    lanes = layout["decode_batch"]
    d, f, v = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    kv, dh = cfg["num_key_value_heads"], cfg["head_dim"]
    g, rows = cfg["num_attention_heads"] // kv, layout["capacity"]
    def aligned(n):
        return (n + 15) // 16 * 16
    old_y = max(aligned(lanes*d) + 2*aligned(lanes*kv*dh), 2*aligned(lanes*f),
                lanes*kv*aligned(g*rows) + lanes*kv*aligned(g*dh), 64)
    extra = 4 * max(0, lanes*v - old_y)
    head = 2*d*v
    arena = layout["arena_bytes"] + head + extra
    window = (arena + 4095) // 4096 * 4096
    host = layout["host_estimate_bytes"] - head
    # Loading uses 32 rows of scratch, covered by prepare_batch's 2*D*max(D,F).
    gib = memory_gib or next((g for g in GUEST_GIB if host + window <= g << 30), None)
    require(gib and host + window <= gib << 30, "guest memory budget exceeded with PIM lm_head")
    base = (gib << 30) - window
    layout.update(pim_lm_head=True, lm_head_bytes=head, lm_head_extra_y_bytes=extra,
                  arena_bytes=arena, window_bytes=window, memory_gib=gib,
                  window_base=base, host_budget_bytes=base, host_estimate_bytes=host,
                  vector_bytes=layout["vector_bytes"] + extra)


def fit_replicas(cfg, requests, slots, capture, decode_batch, memory_gib, benefits=None, *,
                 fast_runtime=False, prefill_slice_layers=0, tensor_parallel=1, prefill_threads=1,
                 group_size=1, layer_skew=None, ffn_tensor_parallel=None):
    """Fit persistent replicas after reserving both KV regions and CPU workspace."""
    require(memory_gib in GUEST_GIB, "automatic selective placement requires --memory-gib")
    zero = plan_placement(cfg, "selective", 0, group_size=group_size, layer_skew=layer_skew)
    args = (cfg, requests, slots, capture, decode_batch, memory_gib)
    fixed = prepare_batch(*args, placement=zero, fast_runtime=fast_runtime,
                          tensor_parallel=tensor_parallel, prefill_threads=prefill_threads,
                          prefill_slice_layers=prefill_slice_layers)
    apply_ffn_grid_layout(fixed, cfg, tensor_parallel, prefill_threads, ffn_tensor_parallel)
    residual = fixed["host_budget_bytes"] - fixed["host_estimate_bytes"]
    budget = min(zero["projection_bytes"], residual)
    plan = plan_placement(cfg, "selective", budget, benefits,
                          group_size=group_size, layer_skew=layer_skew)
    layout = prepare_batch(*args, placement=plan, fast_runtime=fast_runtime,
                           tensor_parallel=tensor_parallel, prefill_threads=prefill_threads,
                           prefill_slice_layers=prefill_slice_layers)
    apply_ffn_grid_layout(layout, cfg, tensor_parallel, prefill_threads, ffn_tensor_parallel)
    layout.update(replica_budget_bytes=budget, unallocated_host_bytes=residual-plan["replica_bytes"])
    return layout


def encode(path, requests, layout, capture, serial):
    with path.open("xb") as f:
        f.write(struct.pack("<7I", 0x41434531, layout["abi"], layout["slots"], len(requests),
                            layout["capacity"], capture, int(serial)))
        if layout["abi"] == 2:
            f.write(struct.pack("<IQ", layout["decode_batch"], layout["window_bytes"]))
        for r in requests:
            prompt, eos = r["prompt"], r["eos_token"]
            f.write(struct.pack("<5I", r["id"], r["arrival_epoch"], len(prompt),
                                r["max_new_tokens"], 0xffffffff if eos is None else eos))
            f.write(struct.pack(f"<{len(prompt)}I", *prompt))


def launch(bundle, directory, engine, policy, simulator, layout, max_ticks, *, replay=False):
    if engine == "gem5":
        if policy == "adaptive" and layout.get("decode_thread"):
            policy_plan = read(bundle / "plan.json").get("adaptive_policy", {})
            require(policy_plan.get("private_l2", True) == layout.get("private_l2", False),
                    "dedicated adaptive policy/cache mismatch; use the compiled cache topology")
        threads = layout.get("prefill_threads", 1) + int(layout.get("decode_thread", False))
        require(layout.get("num_cores", 1) >= threads,
                "gem5 needs one CPU per Prefill thread plus the dedicated Decode thread")
    args = [bundle / "weights.bin", directory / "batch.bin", directory / "actual.bin"]
    if replay:
        args.insert(0, "--replay")
    if layout.get("fast_zero_weights"):
        args.insert(0, "--fast-zero-weights")
    if layout.get("decode_thread"):
        args.insert(0, "--decode-thread")
    args[0:0] = phase_args(layout, policy)
    if layout.get("joint_policy") and policy == "cross":
        args[0:0] = ["--joint-policy", layout["joint_policy"],
                     "--decode-budget-us", str(layout["decode_budget_us"])]
    if layout.get("corun_policy") and policy == "cross":
        args[0:0] = ["--corun-policy", layout["corun_policy"],
                     "--decode-budget-us", str(layout["decode_budget_us"])]
    if layout.get("prefill_threads", 1) > 1:
        args[0:0] = ["--prefill-threads", str(layout["prefill_threads"])]
    if layout.get("prefill_slice_layers"):
        args[0:0] = ["--prefill-slice-layers", str(layout["prefill_slice_layers"])]
    if layout.get("tpot_slo_ns"):
        args[0:0] = ["--tpot-slo-ns", str(int(layout["tpot_slo_ns"]))]
    if layout.get("ttft_slo_ns"):
        args[0:0] = ["--ttft-slo-ns", str(int(layout["ttft_slo_ns"]))]
    if layout.get("slice_coarse"):
        args[0:0] = ["--slice-coarse", str(int(layout["slice_coarse"]))]
    if layout.get("scheduler_policy") and layout["scheduler_policy"] != "cadence":
        if layout["scheduler_policy"] == "compiler-permuted" and layout.get("scheduler_perm_shift"):
            args[0:0] = ["--scheduler-perm-shift", str(int(layout["scheduler_perm_shift"]))]
        args[0:0] = ["--scheduler-policy", str(layout["scheduler_policy"])]
    if layout.get("attention_order"):
        args[0:0] = ["--attention-order", layout["attention_order"]]
    if engine == "host":
        command = [bundle / "ace-host", *args]
    elif engine == "sde":
        require("ACE_SDE" in os.environ, "source scripts/env_13950hx.sh to set ACE_SDE")
        command = [os.environ["ACE_SDE"], "-future-ag", "--", bundle / "ace-sde", *args]
    else:
        mapping = (["--wide-pim", "--pim-window-bytes", str(layout["window_bytes"]),
                    "--mem-size", f"{layout['memory_gib']}GiB"] if layout["abi"] == 2 else [])
        if layout["doorbell_va"] == WIDE_DOORBELL:
            mapping.append("--wide-mmio")
        if layout.get("pim_detail"):
            mapping.append("--pim-detail")
        if layout.get("pim_quantum_divisor", 2) != 2:
            mapping.extend(["--pim-quantum-divisor", str(layout["pim_quantum_divisor"])])
        if layout.get("pim_host_turn_ns", 0) > 0:
            mapping.extend(["--pim-host-turn-ns", str(layout["pim_host_turn_ns"])])
        if layout.get("pim_rank_stagger"):
            mapping.append("--pim-rank-stagger")
        if layout.get("pim_dual_row_buffer"):
            mapping.append("--pim-dual-row-buffer")
        if layout.get("pim_cacheable_io"):
            mapping.append("--pim-cacheable-io")
        if layout.get("num_cores", 1) != 1:
            mapping.extend(["--num-cores", str(layout["num_cores"])])
        if layout.get("private_l2"):
            mapping.append("--private-l2")
        if layout.get("paired_gqa_tp8"):
            from .paired_gqa import gem5_options
            mapping.extend(gem5_options(layout))
        if "tensor_l2_bytes" in layout:
            mapping.extend(["--l2-size", f"{layout['tensor_l2_bytes'] // 1024}KiB"])
        if layout.get("pim_channels") == 4:
            mapping.extend(["--pim-window-base", str(layout["window_base"])])
        if layout.get("placement") in ("cpu", "cpu_ace"):
            mapping.append("--cpu-only")
        if layout.get("stable_argv"):
            mapping.extend(["--guest-cwd", directory])
            args = [os.path.relpath(x, directory) if isinstance(x, Path) else x for x in args]
        command = [simulator, "-d", directory / "gem5", SE, "--addressed-pim",
                   "--dram", "ddr5_4ch", "--placement", layout.get("memory_map", "isolated_ch"),
                   "--prefill-channels", "2",
                   *mapping, "--max-ticks", str(max_ticks), bundle / "ace-gem5", *args]
    log = directory / "run.log"
    print(f"Running {engine}/{policy} in {directory}", file=sys.stderr, flush=True)
    with log.open("x") as f, ExitStack() as stack:
        if engine == "gem5" and layout.get("stable_argv"):
            # In SE, readlink("/proc/self/exe") exposes the canonical host
            # pathname even with a fixed argv[0]. Its length affects startup
            # and the cache/refresh state at ROI entry. Symlinks do not help.
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="ace-replay-"))
            guest = Path(tmp) / "ace-gem5"
            shutil.copy(bundle / "ace-gem5", guest)
            require(digest(guest) == digest(bundle / "ace-gem5"), "replay executable differs")
            command[command.index(bundle / "ace-gem5")] = guest
        proc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        data = log.read_text(errors="replace")
        # Preserve gem5's panic even when tests clean up their temporary logs.
        context = data.partition("--- BEGIN LIBC BACKTRACE ---")[0]
        raise RuntimeError(f"{engine} failed, see {log}: {context[-1500:]}")
    stream = (directory / "gem5/guest.bin") if engine == "gem5" else log
    lines = stream.read_text().splitlines()
    rows = [line.removeprefix("ACE_RUN_JSON ") for line in lines if line.startswith("ACE_RUN_JSON ")]
    require(len(rows) == 1, "missing or duplicate execution record")
    execution = json.loads(rows[0])
    phases = [line.removeprefix("ACE_PHASE_JSON ") for line in lines if line.startswith("ACE_PHASE_JSON ")]
    require(len(phases) == int(replay and ("pim_phase_aware" in layout or "joint_policy" in layout
                                           or "corun_policy" in layout)),
            "unexpected phase record count")
    if phases:
        counters = json.loads(phases[0])
        require(isinstance(counters, dict) and set(counters) == {"pim_gate_windows", "pim_gate_wait_ticks"}
                and counters.keys().isdisjoint(execution), "invalid replay phase record")
        execution.update(counters)
    return execution


def decode_output(path, requests, cfg, capture, tokenizer):
    results = []
    size = path.stat().st_size
    with path.open("rb") as f:
        def words(n):
            data = f.read(n*4)
            require(len(data) == n*4, "incomplete guest record")
            return list(struct.unpack(f"<{n}I", data))
        for r in requests:
            rid, p, g, t = words(4)
            require((rid, p, t) == (r["id"], len(r["prompt"]), p+g-1) and
                    0 < g <= r["max_new_tokens"], f"invalid result header for {r['id']}")
            require(words(p) == r["prompt"], f"prompt changed for {rid}")
            tokens = words(g)
            eos = r["eos_token"]
            require(max(tokens) < cfg["vocab_size"] and eos not in tokens[:-1] and
                    (g == r["max_new_tokens"] or tokens[-1] == eos), "invalid generated sequence")
            item = dict(id=rid, token_ids=tokens, valid_kv=t,
                        finish_reason="eos" if eos == tokens[-1] else "length")
            if tokenizer:
                item["text"] = decode_tokens(tokenizer, tokens)
            results.append(item)
            if capture:
                width = cfg["head_dim"]*cfg["num_key_value_heads"]
                f.seek(4*(g*cfg["vocab_size"]+cfg["num_hidden_layers"]*t*width), 1)
        require(f.tell() == size, "unexpected result length")
    return results


def check_slice(plan, layout, rid, begin, observed):
    """Return the exclusive endpoint after checking a guest's layer interval."""
    layers = plan["layers"]
    width = layout.get("prefill_slice_layers", 0)
    require(type(width) is int and 0 <= width <= layers, "invalid Prefill cadence")
    if layout.get("tpot_slo_ns") and observed is not None:
        require(len(observed) == 2 and all(type(v) is int for v in observed),
                "invalid dynamic Prefill layer range")
        if not rid:
            require(observed == [0, 0], "spurious dynamic Prefill range")
            return 0
        require(observed[0] == begin and begin < observed[1] <= layers,
                "disordered dynamic Prefill layer range")
        return observed[1]
    end = min(layers, begin + (width or layers)) if rid else 0
    if observed is None and not width:  # Legacy unsliced bundle.
        return end
    require(observed == [begin, end] and all(type(v) is int for v in observed),
            "missing or disordered Prefill layer range")
    return end


def serial_epoch(plan, mode, begin, rows, batch, kv_sum, *, decode_thread=False, end=None):
    """Mirror the runtime's dispatch decision for auditing and DAG expansion."""
    if not batch or not rows or mode == 1:
        return True
    if plan.get("dispatch_version") and uses_pool_windows(plan, decode_thread):
        if not has_pool_partner(plan, begin, end if end is not None else plan["layers"]):
            return True
    elif begin + plan.get("layer_skew", 0) >= plan["layers"]:
        return True
    ap = plan.get("adaptive_policy")
    if mode != 2 or not ap:
        return False
    mb = 0 if rows <= 16 else (1 if rows <= 32 else 2)
    bb = min(len(batch), 3) - 1
    tbl = (ap.get("min_kv_for_cross_dedicated", ap["min_kv_for_cross"])
           if decode_thread else ap["min_kv_for_cross"])
    return kv_sum // len(batch) < tbl[mb][bb]


def ring_command_count(plan, layout, batches, published):
    """The seven linear projections run once per micro-batch and layer.
    Attention remains per request. The head coalesces the complete snapshot.
    """
    width = plan.get("decode_micro_batch", layout["decode_batch"])
    if "decode_micro_batch" in plan or "decode_micro_batch" in layout:
        require("decode_micro_batch" in plan and layout.get("decode_thread") is True
                and type(layout.get("decode_micro_batch")) is int and width == layout["decode_micro_batch"],
                "Decode micro-batches need a dedicated worker")
    hkv = len({cmd[3] for cmd in plan["decode_program"] if cmd[0] == 2})
    groups = [len(b) for b in batches if b]
    cmds = plan["layers"] * sum(7*((n+width-1)//width) + 2*n*hkv for n in groups)
    require(bool(plan.get("lm_head")) == bool(layout.get("pim_lm_head")), "incorrect head placement")
    return cmds + (published + len(groups) if layout.get("pim_lm_head") else 0)


def audit_execution(g, requests, results, plan, layout, serial, host=False, *, bundle=None):
    """Replay logical dependencies independently of the queue implementation."""
    require(len(g["slots"]) == len(requests), "missing slot assignment")
    slots = {r["id"]: s for r, s in zip(requests, g["slots"])}
    inputs = {r["id"]: r for r in requests}
    lengths = {o["id"]: len(o["token_ids"]) for o in results}
    pre = dict.fromkeys(inputs, 0)
    count = dict.fromkeys(inputs, 0)
    active = {}
    last = -1
    chunks = pairs = steps = paired_decodes = peak = 0
    batches = g.get("decode_batches")
    if batches is None:
        require(layout.get("abi", 1) == 1, "missing Decode batches")
        batches = [[d] if d else [] for _, _, d, _ in g["events"]]
    limit = layout.get("decode_batch", 1)
    require(len(batches) == len(g["events"]), "incomplete Decode batches")
    ranges = g.get("layer_ranges", [None] * len(batches))
    require(len(ranges) == len(batches), "incomplete Prefill layer ranges")
    cursor = admitted = current = begin = 0
    dispatch = DispatchAudit(plan, layout)
    from .joint import JointAudit
    from .corun_joint import CorunAudit
    joint = JointAudit(bundle, plan, layout, serial, g, len(batches))
    corun = CorunAudit(bundle, plan, layout, serial, g, len(batches))
    layers = plan["layers"]
    for ordinal, ((epoch, p, d, valid), batch, observed) in enumerate(zip(g["events"], batches, ranges)):
        due = last + 1
        if not active and admitted < len(requests):
            due = max(due, requests[admitted]["arrival_epoch"])
        require(epoch == due and (p or d) and p != d, "invalid epoch or dependency")
        require(isinstance(batch, list) and len(batch) <= limit and len(set(batch)) == len(batch)
                and (batch[0] if batch else 0) == d and p not in batch
                and all(i in inputs for i in batch), "invalid Decode batch")
        # Reconstruct FIFO admissions and circular service from the previous
        # epoch's committed set. No lane may see a prompt that finishes here.
        if not current and admitted < len(requests) and len(active) < layout["slots"]:
            req = requests[admitted]
            if req["arrival_epoch"] <= epoch:
                current = req["id"]
                admitted += 1
        require(p == current, "out-of-order Prefill")
        end = check_slice(plan, layout, p, begin, observed)
        ready = sorted((s for s, i in active.items() if count[i]),
                       key=lambda s: (s-cursor) % layout["slots"])
        require(batch == [active[s] for s in ready[:limit]], "incorrect Decode rotation")
        if batch:
            cursor = (slots[batch[-1]]+1) % layout["slots"]
        last = epoch
        pos = pre[p] if p else 0
        if p:
            req = inputs[p]
            slot = slots[p]
            require(req["arrival_epoch"] <= epoch and count[p] == 0 and
                    0 <= slot < layout["slots"] and active.setdefault(slot, p) == p,
                    "invalid admission, ownership or slot reuse")
            require(valid == min(plan["chunk_m"], len(req["prompt"])-pre[p]),
                    "incorrect tail length")
            chunks += begin == 0
            if end == layers:
                pre[p] += valid
                if pre[p] == len(req["prompt"]):
                    count[p] += 1
                    current = 0
        else:
            require(valid == 0, "spurious Prefill rows")
        for i in batch:
            require(0 < count[i] < lengths[i] and active.get(slots[i]) == i,
                    "Decode without a live complete prefix")
            count[i] += 1
            steps += 1
        peak = max(peak, len(batch))
        kv_sum = sum(pre[i] + count[i] - 1 for i in batch)
        corun_ko = None
        if corun.policy:
            do_serial, corun_ko = corun.epoch(dispatch, valid, pos, begin, end, batch, kv_sum)
        elif joint.policy:
            do_serial = joint.epoch(dispatch, valid, pos, begin, end, batch, kv_sum)
        else:
            do_serial = serial_epoch(plan, int(serial), begin, valid, batch, kv_sum,
                                     decode_thread=bool(layout.get("decode_thread")), end=end)
        if not do_serial:
            dispatch.paired_epoch(ordinal, begin, end, pos=pos, count=len(batch), k_ovlp=corun_ko)
            pairs += 1
            paired_decodes += len(batch)
        begin = 0 if end == layers else end
        for i in (p, *batch):
            if i and count[i] == lengths[i]:
                del active[slots[i]]
    require(not active and count == lengths, "queue did not drain")
    joint.finish()
    corun.finish()
    dispatch.check(g)
    if layout.get("fast_runtime"):
        exp_cmds = ring_command_count(plan, layout, batches, len(inputs))
    else:
        exp_cmds = steps * layers * plan["decode_commands_per_layer"]
    expected = dict(epochs=len(g["events"]), chunks=chunks, paired_steps=pairs, decode_steps=steps,
                    plan_callbacks=0 if host else 7*layers*chunks, publications=len(inputs)*layers,
                    commands=exp_cmds,
                    arena_bytes=layout["arena_bytes"])
    if "paired_gqa_lowering" in plan:
        from .paired_gqa import paired_work
        expected["plan_callbacks"] = paired_work(g, plan["paired_gqa_lowering"]["ffn_width"])["callbacks"]
    if layout.get("abi") == 2 or "decode_batches" in g:
        expected.update(peak_decode_batch=peak, paired_decode_steps=paired_decodes)
    if layout.get("prefill_slice_layers") or "prefill_layers" in g:
        expected["prefill_layers"] = chunks * layers
    if "graph" in plan:
        expected["graph_events"] = graph_events(plan, chunks, steps, len(inputs), len(inputs))
    in_flight = g.get("paired_in_flight_ticks", 0)
    require(in_flight >= 0 and (pairs or not in_flight), "invalid paired in-flight ticks")
    for field, value in expected.items():
        require(g.get(field) == value, f"execution counter mismatch: {field}")


def graph_events(plan, chunks, steps, published, released, cancelled=0, prefill_layers=None):
    layers, heads = plan["layers"], plan["graph"]["heads"]
    executed = chunks*layers if prefill_layers is None else prefill_layers
    return (chunks + 13*executed + steps * (1+(16+3*heads)*layers)
            + 2*published*layers + 3*(published+steps) + released + cancelled)


def check_mapping(sim, summary, layout):
    """Check the instantiated gem5 objects against the requested split."""
    dram = layout["memory_gib"] << 30
    require(summary["mem_bytes"] == dram and summary["pim_window_pa"] == layout.get("window_base", dram//2)
            and summary["doorbell_va"] == layout["doorbell_va"]
            and summary["doorbell_pa"] == dram
            and summary["pim_window_bytes"] == layout["window_bytes"]
            and summary["wide_pim"] == (layout["abi"] == 2)
            and summary["pim_window_va"] == (0x1000000000 if layout["abi"] == 2 else 0x50000000),
            "guest PIM mapping disagrees with the batch")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(sim / "config.ini")
    if "tensor_l2_bytes" in layout:
        for core in range(layout.get("num_cores", 1)):
            cache = cfg[f"board.cache_hierarchy.l2caches{core}"]
            require(cache.getint("size") == layout["tensor_l2_bytes"] and cache.getint("assoc") == 16,
                    f"tensor L2 target differs from gem5 L2 on core {core}")
    if layout.get("paired_gqa_tp8"):
        from .paired_gqa import check_machine
        check_machine(cfg, layout)
    bell = cfg["board.cache_hierarchy.pim_doorbell"]
    for option, default in (("pim_quantum_divisor", 2), ("pim_host_turn_ns", 0),
                            ("pim_rank_stagger", False), ("pim_dual_row_buffer", False),
                            ("pim_cacheable_io", False)):
        require(summary.get(option, default) == layout.get(option, default),
                f"unexpected gem5 option {option}")
    require(bell.getboolean("pim_cacheable_io", fallback=False) == layout.get("pim_cacheable_io", False),
            "unexpected PIM cacheability")
    require(summary.get("cpu_only", False) == (layout.get("placement") in ("cpu", "cpu_ace")),
            "unexpected software Decode backend")
    if layout.get("pim_channels") == 4:
        pool = cfg["board.workload"]
        require(summary.get("weight_alias_va") == 0x3000000000
                and int(bell["pim_window_base"]) == int(pool["reserved_start"]) == layout["window_base"]
                and int(pool["reserved_size"]) == layout["window_bytes"], "unprotected PIM window")
    require(int(bell["pio_addr"]) == dram and int(bell["pio_size"]) == 4096
            and int(bell["pim_window_bytes"]) == layout["window_bytes"]
            and int(cfg["board"]["m5ops_base"]) >= dram + 4096, "invalid MMIO region")
    for ch in range(4):
        start = (ch//2)*(dram//2)
        ctrl = cfg[f"board.memory.mem_ctrl{ch}.dram"]
        turn = layout.get("pim_host_turn_ns", 0)
        require(ctrl.getint("pim_quantum_divisor", fallback=2) == layout.get("pim_quantum_divisor", 2)
                and ctrl.getint("pim_host_turn_window", fallback=0) == round(float(f"{turn:g}")*1000)
                and ctrl.getboolean("pim_rank_stagger", fallback=False) == layout.get("pim_rank_stagger", False)
                and ctrl.getboolean("pim_dual_row_buffer", fallback=False) == layout.get("pim_dual_row_buffer", False),
                f"PIM arbitration mismatch on channel {ch}")
        addr_range = (f"0:{dram}:{ch}:64:128" if layout.get("memory_map") == "shared_ddr"
                      else f"{start}:{start+dram//2}:{ch%2}:64")
        require(ctrl["range"] == addr_range
                and ctrl["addr_mapping"] == "RoRaBaCoCh" and int(ctrl["ranks_per_channel"]) == 2
                and int(ctrl["devices_per_rank"]) == 4 and int(ctrl["device_size"]) == dram//32
                and int(ctrl["bank_groups_per_rank"]) == 8 and int(ctrl["banks_per_rank"]) == 32,
                f"DDR geometry mismatch on channel {ch}")


def _check_overlap(rc, execution, fast_rt):
    # Only ACE_ASYNC_RING opens the Prefill markers and reads back this counter.
    # Legacy guests sum last-lane in-flight intervals. Their marker stays zero.
    expected = execution.get("paired_in_flight_ticks", 0) if fast_rt else 0
    require(0 <= rc["pimPrefillOverlapTicks"] <= rc["pimTrueOverlapTicks"] <= rc["pimActiveWindowTicks"]
            and expected == rc["pimPrefillOverlapTicks"]
            and (fast_rt or rc.get("pimRingCommands", 0) == 0),
            "ACE/PIM overlap counter invariant violated")


def check_device(directory, cfg, results, requests, execution, layout):
    import re
    sim = directory / "gem5"
    summary = read(sim / "summary.json")
    require(summary["addressed_pim"] and summary["placement"] == layout.get("memory_map", "isolated_ch") and
            summary["dram"] == "ddr5_4ch", "wrong device or memory configuration")
    check_mapping(sim, summary, layout)
    require(summary.get("num_cores", 1) == layout.get("num_cores", 1)
            and summary.get("private_l2", False) == layout.get("private_l2", False),
            "unexpected core count or L2 configuration")
    blocks = (sim / "stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")
    require(len(blocks) > 1, "missing simulation statistics")
    roi = blocks[1].split("---------- End Simulation Statistics", 1)[0]
    values = {k: int(v) for k, v in re.findall(r"^(\S+)\s+(\d+)\s", roi, re.M)}
    require(values["simTicks"] == summary["roi_end_tick"] - summary["roi_begin_tick"]
            and values["finalTick"] == summary["roi_end_tick"], "ROI marker mismatch")
    require(execution.get("paired_in_flight_ticks", 0) <= values["simTicks"],
            "paired intervals exceed ROI duration")
    d, h, f = cfg["hidden_size"], cfg["head_dim"]*cfg["num_key_value_heads"], cfg["intermediate_size"]
    layers = cfg["num_hidden_layers"]
    attn_matrices = d*(2*d+2*h)
    ffn_matrices = 3*d*f
    matrices = attn_matrices + ffn_matrices
    positions = sum(sum(range(len(r["prompt"])+1, o["valid_kv"]+1))
                    for r, o in zip(requests, results))
    macs = layers*(matrices*execution["decode_steps"] + 2*d*positions)
    head_outputs = (sum(len(o["token_ids"]) for o in results) * cfg["vocab_size"]
                    if layout.get("pim_lm_head") else 0)
    macs += d*head_outputs
    from .tensor_counters import core_counts
    observed = core_counts(roi, "MatrixOP", layout.get("num_cores", 1))
    matrix_ops = sum(observed)
    # Layer-weighted padded row counts include cancelled partial prompts.
    ranges = execution.get("layer_ranges")
    row_layers = 0
    per_core = [0] * layout.get("num_cores", 1)
    check_grid = layout.get("tensor_parallel", 1) > 1 and layout.get("placement") != "cpu_ace"
    for i, (_, p, _, v) in enumerate(execution["events"]):
        if p:
            begin, end = ranges[i] if ranges else (0, layers)
            dispatch = execution_grid(layout, v, end-begin)
            m = dispatch["padded_rows"]
            row_layers += m * (end - begin)
            if check_grid:
                active = dispatch["active_threads"]
                ffn_active = dispatch.get("ffn_active_threads", active)
                require(max(active, ffn_active) <= len(per_core), "tensor grid exceeds simulated cores")
                if "corun" in execution:
                    c4 = execution["corun"][i]["corun4_layers"]
                    s8 = execution["corun"][i]["solo8_layers"]
                    require(c4 + s8 == end - begin, "corun layer split mismatch")
                    for core in range(4):
                        per_core[core] += m * c4 * matrices // (512 * 4)
                    for core in range(active):
                        per_core[core] += m * s8 * attn_matrices // (512 * active)
                    for core in range(ffn_active):
                        per_core[core] += m * s8 * ffn_matrices // (512 * ffn_active)
                elif ffn_active == active:
                    for core in range(active):
                        per_core[core] += m * (end-begin) * matrices // (512 * active)
                else:
                    for core in range(active):
                        per_core[core] += m * (end-begin) * attn_matrices // (512 * active)
                    for core in range(ffn_active):
                        per_core[core] += m * (end-begin) * ffn_matrices // (512 * ffn_active)
    if layout.get("placement") == "cpu_ace":
        batches = execution.get("decode_batches") or []
        row_layers += layers * sum(((len(b) + 15) // 16) * 16 for b in batches if b)
    require(matrix_ops == row_layers*matrices//512, "ACE work mismatch")
    if check_grid:
        if layout.get("paired_gqa_tp8"):
            from .paired_gqa import paired_work
            work = paired_work(execution, cfg["intermediate_size"] // 8, workers=len(per_core))
            for core, delta in enumerate(work["row_tail_delta"]):
                per_core[core] += delta * 128 * d // 512
        require(observed == per_core, "per-core tensor work differs from compiled grid")
    counters = [{name: values[f"board.memory.mem_ctrl{i}.dram.pim{name}"]
                 for name in ("MacOps", "MatrixBytes", "OpsSubmitted", "ChunksCompleted",
                              "QuantaCompleted", "MaxQuantumTicks", "RefreshDeadlineMisses",
                              "WaitRefreshTicks", "WaitHostTicks", "CaBusCmds", "DqBusTicks",
                              "DqTransferBytes")} for i in range(4)]
    jobs = sum(c["OpsSubmitted"] for c in counters)
    if layout.get("placement") in ("cpu", "cpu_ace"):
        require(not any(any(c.values()) for c in counters) and not execution.get("paired_in_flight_ticks")
                and not any(summary.get("detail_counters", {}).values()), "CPU submitted hardware work")
        return dict(matrix_ops=matrix_ops, pim_macs=0, cpu_decode_macs=macs, rank_jobs=0,
                    **({"matrix_ops_per_core": observed} if check_grid else {}),
                    roi_begin_tick=summary["roi_begin_tick"], roi_end_tick=summary["roi_end_tick"],
                    channels=counters, detail_counters=summary.get("detail_counters", {}))
    shared = layout.get("memory_map") == "shared_ddr"
    if not shared:
        gs = layout.get("group_size", 1)
        g0 = sum(1 for i in range(layers) if ((i // gs) & 1) == 0) if layout.get("split_bytes") else 0
        even = g0 * (macs // layers)
        require(sum(c["MacOps"] for c in counters[:2]) == even, "layer/channel routing mismatch")
    fast_rt = bool(layout.get("fast_runtime"))
    require(sum(c["MacOps"] for c in counters) == macs and
            execution["commands"] <= jobs <= (8 if shared else 4)*execution["commands"] and
            all(c["RefreshDeadlineMisses"] == 0 and c["OpsSubmitted"] == c["ChunksCompleted"]
                and (c["MatrixBytes"] <= 2*c["MacOps"] if fast_rt else c["MatrixBytes"] == 2*c["MacOps"])
                and bool(c["MacOps"]) == bool(c["OpsSubmitted"]) == bool(c["DqTransferBytes"])
                for c in counters),
            "DDR counters disagree with the executed model")
    device = dict(matrix_ops=matrix_ops, pim_macs=macs, rank_jobs=jobs,
                  roi_begin_tick=summary["roi_begin_tick"], roi_end_tick=summary["roi_end_tick"],
                  channels=counters)
    if check_grid:
        device["matrix_ops_per_core"] = observed
    if summary.get("ring_counters"):
        rc = summary["ring_counters"]
        if "pimPrefillOverlapTicks" in rc:
            _check_overlap(rc, execution, fast_rt)
        device["ring_counters"] = rc
    require(summary.get("pim_detail", False) == layout.get("pim_detail", False),
            "unexpected PIM timing mode")
    if layout.get("pim_detail"):
        c = summary["detail_counters"]
        steps = execution["decode_steps"]
        outputs = layers*((4*d+2*h+2*f)*steps + cfg["num_attention_heads"]*positions) + head_outputs
        published = layers*sum(o["valid_kv"] for o in results)
        burst_ok = (c["pimBurstBytes"] == 0 if macs == 0
                    else (c["pimBurstBytes"] > 0 if fast_rt else c["pimBurstBytes"] >= 2*macs))
        vis_ok = (c["pimKvVisibilityTicks"] >= 20_000*c["pimKvPublications"]
                  if layout.get("pim_cacheable_io")
                  else c["pimKvVisibilityTicks"] == 20_000*c["pimKvPublications"])
        require(c["pimDetailedCommands"] == execution["commands"] and c["pimRankJobs"] == jobs
                and burst_ok and c["pimBurstBytes"] % 64 == 0
                and c["pimRowActivations"] >= c["pimBankTouches"] >= c["pimBgTouches"] >= jobs
                and jobs <= c["pimRowWaves"] <= c["pimRowActivations"]
                and bool(c["pimBankServiceTicks"]) == bool(jobs)
                and c["pimReductionAdds"] == c["pimPartialOutputs"] - outputs
                and bool(c["pimReductionTicks"]) == bool(c["pimReductionAdds"])
                and c["pimKvPublications"] == execution["publications"] + steps*layers
                and c["pimKvVisibleBytes"] == 4*h*published
                and vis_ok,
                "bank, reduction or KV visibility counts disagree with executed data")
        device.update(detail_parameters=summary["detail_parameters"], detail_counters=c)
    return device


def run(bundle, requests_path, out, *, slots=2, policy="cross", engine="sde",
        verify=False, tokenizer=None, simulator=GEM5, decode_batch=1, memory_gib=None,
        max_ticks=MAX_TICKS, pim_detail=None, pim_quantum_divisor=None,
        pim_host_turn_ns=0.0, pim_rank_stagger=False, pim_dual_row_buffer=False,
        pim_cacheable_io=None, num_cores=None, private_l2=None,
        prefill_threads=None, decode_thread=None, fast_zero_weights=False, prefill_slice_layers=0,
        attention_order="fused", stable_argv=False, pim_phase_aware=None,
        joint_policy=None, corun_policy=None, decode_budget_us=0):
    """Run new requests without rebuilding the kernels or changing the bundle."""
    require(engine in ("sde", "gem5", "host") and policy in ("cross", "serial", "adaptive"), "invalid execution mode")
    require(not (joint_policy and corun_policy), "cannot combine --joint-policy and --corun-policy")
    require(0 < max_ticks < 2**64, "invalid simulation tick limit")
    require(not pim_detail or engine == "gem5", "detailed PIM requires gem5")
    bundle, out = bundle.resolve(), out.resolve()
    cfg, plan, manifest = open_bundle(bundle)
    (prefill_threads, decode_thread, num_cores, private_l2, pim_detail,
     pim_quantum_divisor, pim_cacheable_io) = resolve_launch(
        plan, engine, prefill_threads, decode_thread, num_cores, private_l2, pim_detail,
        pim_quantum_divisor, pim_cacheable_io, pim_host_turn_ns, pim_rank_stagger, pim_dual_row_buffer)
    from .deployment import _launch_options
    _launch_options(dict(pim_rank_stagger=pim_rank_stagger, pim_dual_row_buffer=pim_dual_row_buffer,
                         pim_quantum_divisor=pim_quantum_divisor, pim_host_turn_ns=pim_host_turn_ns),
                    cfg["num_hidden_layers"])
    tp = check_backend(manifest, engine, fast_zero_weights, verify)
    ffn_tp = manifest.get("ffn_tensor_parallel", tp)
    require(not prefill_slice_layers or manifest.get("prefill_slice_version") == 1,
            "rebuild the bundle for sliced Prefill")
    requests = read_requests(requests_path, cfg, tokenizer)
    fast_rt = bool(manifest.get("fast_runtime"))
    layout = prepare_batch(cfg, requests, slots, verify, decode_batch, memory_gib, manifest["abi"],
                           tensor_parallel=tp, prefill_threads=prefill_threads, paired_gqa_tp8=tp == 8,
                           placement=plan.get("placement"), fast_runtime=fast_rt,
                           prefill_slice_layers=prefill_slice_layers,
                           joint_trace=joint_policy is not None,
                           corun_trace=corun_policy is not None)
    apply_ffn_grid_layout(layout, cfg, tp, prefill_threads, ffn_tp if tp > 1 else None)
    apply_head_layout(layout, cfg, manifest, memory_gib)
    if "decode_micro_batch" in plan:
        require(decode_thread, "Decode micro-batches need a dedicated worker")
        layout["decode_micro_batch"] = plan["decode_micro_batch"]
    if manifest.get("tail_tiles"):
        layout["tail_tiles"] = True
    set_attention_order(layout, manifest, engine, attention_order)
    if decode_thread:
        layout["decode_thread"] = True
    set_phase_policy(layout, plan, policy, pim_phase_aware)
    if fast_zero_weights:
        layout["fast_zero_weights"] = True
    if engine == "gem5":
        apply_tensor_l2(layout, plan, private_l2)
        layout["doorbell_va"] = manifest.get("doorbell_va", 0x80000000)
        if stable_argv:
            layout["stable_argv"] = True
        layout["pim_detail"] = pim_detail
        if pim_quantum_divisor != 2:
            layout["pim_quantum_divisor"] = pim_quantum_divisor
        if pim_host_turn_ns > 0:
            layout["pim_host_turn_ns"] = pim_host_turn_ns
        if pim_rank_stagger:
            layout["pim_rank_stagger"] = True
        if pim_dual_row_buffer:
            layout["pim_dual_row_buffer"] = True
        if pim_cacheable_io:
            layout["pim_cacheable_io"] = True
        if num_cores != 1:
            layout["num_cores"] = num_cores
        if private_l2:
            layout["private_l2"] = True
        require(layout["doorbell_va"] == WIDE_DOORBELL or
                (layout["doorbell_va"] == 0x80000000 and layout["host_estimate_bytes"] < 2**31),
                "guest heap may overlap the old MMIO region, rebuild the model bundle")
    if corun_policy is not None:
        from .corun_joint import configure as configure_corun
        configure_corun(layout, plan, engine, policy, corun_policy, decode_budget_us)
    else:
        from .joint import configure
        configure(layout, plan, engine, policy, joint_policy, decode_budget_us)
    out.mkdir(parents=True)
    write(out / "requests.json", requests)
    report = dict(abi=manifest["abi"], model=cfg["model_name"], source=manifest["source"],
                  rope=manifest.get("rope", "fp32-libm"),
                  bundle_sha256=digest(bundle / "manifest.json"), requests_sha256=digest(out / "requests.json"),
                  policy=policy, engine=engine, memory=layout, verified=False)
    if fast_zero_weights:
        report.update(source="zero-timing", timing_only=True)
    require(engine != "host" or "graph_version" in manifest, "host needs a current bundle")
    has_sde = bool(os.environ.get("ACE_SDE"))
    if engine == "gem5" and not has_sde:
        runs = [("gem5", policy)]
        if verify:
            other = "serial" if policy == "cross" else "cross"
            if other != policy:
                runs.append(("gem5", other))
        report["simulator_sha256"] = digest(simulator)
        report["max_ticks"] = max_ticks
    else:
        reference_engine = "host" if engine == "host" else "sde"
        runs = [(reference_engine, policy)]
        if verify:
            runs.append((reference_engine, "serial" if policy == "cross" else "cross"))
        if engine == "gem5":
            runs.append(("gem5", policy))
            report["simulator_sha256"] = digest(simulator)
            report["max_ticks"] = max_ticks
    reference = None
    reference_results = None
    mode_map = {"cross": 0, "serial": 1, "adaptive": 2}
    for backend, mode in runs:
        case = out / f"{backend}-{mode}"
        case.mkdir()
        encode(case / "batch.bin", requests, layout, verify, mode_map[mode])
        metrics = launch(bundle, case, backend, mode, simulator, layout, max_ticks)
        actual = case / "actual.bin"
        results = decode_output(actual, requests, cfg, verify, tokenizer)
        audit_execution(metrics, requests, results, plan, layout, mode_map[mode], backend == "host",
                        bundle=bundle)
        write(case / "execution.json", metrics)
        if reference is None:
            reference = digest(actual)
            reference_results = results
            if verify:
                eff_oracle_ftp = 4 if (corun_policy == "corun4" and mode == "cross") else ffn_tp
                oracle_script = ("tests/framework/oracle_paired_gqa.py" if tp == 8 else
                                 "tests/framework/oracle_hybrid.py" if eff_oracle_ftp != tp else
                                 "tests/framework/oracle.py")
                command = [sys.executable, "-B", ROOT / oracle_script,
                           "--config", bundle / "config.json", "--weights", bundle / "weights.bin",
                           "--actual", actual, "--tensor-parallel", str(tp)]
                if eff_oracle_ftp != tp:
                    command.extend(["--ffn-tensor-parallel", str(eff_oracle_ftp)])
                checked = subprocess.run(command, stdout=subprocess.PIPE, text=True)
                (out / "oracle.json").write_text(checked.stdout, encoding="utf-8")
                require(checked.returncode == 0, f"independent model check failed, see {out/'oracle.json'}")
                oracle = read(out / "oracle.json")
                require(oracle["passed"], "independent reference mismatch")
                report["reference"] = {key: oracle[key] for key in
                                       ("atol", "max_abs_logits", "max_abs_kv", "greedy_match")}
                if tp > 1:
                    report["reference"]["tensor_parallel"] = tp
                    if eff_oracle_ftp != tp:
                        report["reference"]["ffn_tensor_parallel"] = eff_oracle_ftp
                    elif "unsplit_reference" in oracle:
                        report["reference"]["ffn_tensor_parallel"] = tp
                    if "unsplit_reference" in oracle:
                        report["unsplit_reference"] = {key: oracle["unsplit_reference"][key] for key in
                                                       ("atol", "max_abs_logits", "max_abs_kv", "greedy_match", "passed")}
        elif verify and corun_policy in ("corun4", "joint", "joint_2b"):
            # CORUN4 uses 4-way FP32 K-reduction on Down while serial SOLO8 uses 8-way.
            # Greedy token sequences and valid KV lengths must match identically, and
            # the serial run must also pass the independent NumPy reference.
            require(results == reference_results,
                    f"{backend}/{mode} token sequence disagrees with the reference run")
            ser_cmd = [sys.executable, "-B", ROOT / "tests/framework/oracle_hybrid.py",
                       "--config", bundle / "config.json", "--weights", bundle / "weights.bin",
                       "--actual", actual, "--tensor-parallel", str(tp),
                       "--ffn-tensor-parallel", str(ffn_tp)]
            ser_chk = subprocess.run(ser_cmd, stdout=subprocess.PIPE, text=True)
            (out / "oracle_serial.json").write_text(ser_chk.stdout, encoding="utf-8")
            require(ser_chk.returncode == 0 and read(out / "oracle_serial.json")["passed"],
                    f"{backend}/{mode} failed independent NumPy check")
        else:
            require(digest(actual) == reference, f"{backend}/{mode} disagrees with the reference run")
        if backend == engine and mode == policy:
            report.update(requests=results, execution=metrics)
        if backend == "gem5":
            report["device"] = check_device(case, cfg, results, requests, metrics, layout)
    report.update(verified=verify, output_sha256=reference,
                  checks=[f"{backend}-{mode}" for backend, mode in runs])
    write(out / "result.json", report)
    return report
