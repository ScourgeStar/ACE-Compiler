"""Command line entry for the BF16 cross-request inference framework."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .auto_plan import AUTO_PLAN_MODES, DEFAULT_L2_BYTES
from .framework import (GEM5, GUEST_GIB, MAX_TICKS, OPT, apply_head_layout, build,
                        fit_replicas, open_bundle, prepare_batch, read, run)
from .prefill import apply_ffn_grid_layout
from .requests import read_requests
from .placement import plan_placement
from .weights import normalize_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    compile_model = actions.add_parser("build", help="compile one model into a reusable directory")
    compile_model.add_argument("--config", type=Path, help="JSON model description")
    compile_model.add_argument("--model", type=Path, help="local BF16 model directory")
    compile_model.add_argument("--timing-only", action="store_true",
                               help="compile from config without exporting weights, requires --fast-zero-weights")
    compile_model.add_argument("--ace-opt", type=Path, default=OPT)
    compile_model.add_argument("--tensor-n-block", type=int, choices=(0, 256),
                               help="tensor N strip width, 0 disables repeated strips, omit for pass default")
    compile_model.add_argument("--tensor-movement-timing", action="store_true",
                               help="opt in to the 7B TP4/FFN8 panel32 loop-work time model")
    compile_model.add_argument("--tensor-group-panels", action="store_true",
                               help="try wider ACE tiles over adjacent shared 32-column weight panels")
    compile_model.add_argument("--tensor-prefer-single-k", action="store_true",
                               help="try one reduction if the local M16 padded activation pack fits 256 KiB")
    compile_model.add_argument("--tensor-auto-plan", nargs="?", const="auto", default=False,
                               choices=AUTO_PLAN_MODES,
                               help="automatically select per-projection odd-stride aPack, N-block and K-block")
    compile_model.add_argument("--tensor-l2-bytes", type=int,
                               help="private L2 capacity in bytes for auto planning and gem5")
    compile_model.add_argument("--no-tensor-kv-fusion", action="store_true",
                               help="disable in-tile Bias/Residual and V BF16 fusion for a tensor-parallel ablation")
    compile_model.add_argument("--joint-prefill", action="store_true",
                               help="compile TF and TFP into one calibrated shared 7B TP4/FFN8 bundle")
    compile_model.add_argument("--joint-corun", action="store_true",
                               help="compile CORUN4 (TP4/FFN4) and SOLO8 (TP4/FFN8) into one 2A+2B bundle")
    compile_model.add_argument("--tensor-fuse-siblings", action="store_true",
                               help="enable intra-Kb shared-aPack fusion across Q+K+V and Gate+Up")
    compile_model.add_argument("--no-tensor-sw-pipeline", action="store_true",
                               help="disable double-buffered ZMM software pipelining and prefetch for ablation")
    compile_model.add_argument("--tensor-align-apack", action="store_true",
                               help="request 64-byte alignment of tensor activation scratch buffers")
    explain = actions.add_parser("tensor-plan", help="explain static work for one Prefill layer")
    explain.add_argument("--config", type=Path, required=True)
    for command in (compile_model, explain):
        command.add_argument("--l2-streaming-policy", choices=("lru", "streaming_bypass_brrip"),
                             help="TP8 replacement policy, default streaming_bypass_brrip")
    explain.add_argument("--ffn-tensor-parallel", type=int, choices=(2, 4, 8))
    explain.add_argument("--prefill-threads", type=int, choices=(2, 4, 8))
    explain.add_argument("--valid-rows", type=int, help="one chunk of 1 to 64 rows, omit for all buckets")
    explain.add_argument("--tensor-auto-plan", choices=AUTO_PLAN_MODES)
    explain.add_argument("--tensor-l2-bytes", type=int, default=DEFAULT_L2_BYTES)
    window = actions.add_parser("joint-plan", help="explain kernel and schedule choices for one paired window")
    window.add_argument("--bundle", type=Path, required=True)
    window.add_argument("--rows", type=int, required=True, help="valid prompt rows in this chunk")
    window.add_argument("--pos", type=int, required=True, help="previously committed prompt rows")
    window.add_argument("--prefill-layers", type=int, required=True)
    window.add_argument("--decode-layers", type=int, required=True)
    window.add_argument("--kv-before", type=int, nargs="+", required=True,
                        help="rows per Decode request before appending the current token")
    window.add_argument("--decode-budget-us", type=int, default=0)
    cwindow = actions.add_parser("corun-plan", help="explain 2A+2B corun kernel and gate choices for one paired window")
    cwindow.add_argument("--bundle", type=Path, required=True)
    cwindow.add_argument("--rows", type=int, required=True, help="valid prompt rows in this chunk")
    cwindow.add_argument("--pos", type=int, required=True, help="previously committed prompt rows")
    cwindow.add_argument("--prefill-layers", type=int, required=True)
    cwindow.add_argument("--decode-layers", type=int, required=True)
    cwindow.add_argument("--kv-before", type=int, nargs="+", required=True,
                         help="rows per Decode request before appending the current token")
    cwindow.add_argument("--decode-budget-us", type=int, default=0)
    audit = actions.add_parser("verify-tensor", help="verify a retained automatic or aligned tensor build")
    audit.add_argument("--bundle", type=Path, required=True)
    audit.add_argument("--result", type=Path, help="also check saved dispatch and gem5 ROI counters if present")
    compile_model.add_argument("--deployment", type=Path, help="bind a JSON plan created by recommend")
    compile_model.add_argument("--decode-micro-batch", type=int, default=0,
                               help="issue ready independent decoders in groups per dedicated dispatch")
    compile_model.add_argument("--pim-lm-head", action="store_true",
                               help="compile PIM output head for explicit shared fast-runtime builds")
    propose = actions.add_parser("recommend", help="search legal grid, memory, cadence and batch choices")
    propose.add_argument("--config", type=Path, required=True, help="use the checkpoint config for --model")
    propose.add_argument("--out", type=Path, required=True, help="new deployment JSON")
    propose.add_argument("--cores", type=int, default=5)
    propose.add_argument("--hybrid", action="store_true",
                         help="also rank a 2x4 attention / 1x8 FFN grid on eligible 8P cores")
    propose.add_argument("--slots", type=int, default=2)
    propose.add_argument("--memory-gib", type=int, choices=(*GUEST_GIB, 24), default=32)
    propose.add_argument("--max-seq", type=int)
    propose.add_argument("--generation", type=int, default=128)
    propose.add_argument("--decode-batch", type=int, default=4, help="maximum batch to search")
    propose.add_argument("--rows", type=int, default=64)
    propose.add_argument("--kv", type=int)
    propose.add_argument("--latency-goal", choices=("balanced", "ttft", "tpot"), default="balanced")
    propose.add_argument("--ttft-slo-ms", type=float, help="single chunk planning target")
    propose.add_argument("--tpot-slo-ms", type=float, help="token interval planning target")
    propose.add_argument("--strict-channel-isolation", action="store_true")
    propose.add_argument("--preserve-pairing", action="store_true",
                         help="retain staggered dispatch windows when placing dedicated Decode replicas")
    propose.add_argument("--shared-l2", action="store_true")
    propose.add_argument("--replica-budget-bytes", action="append", type=int, help="repeat for several budgets")
    propose.add_argument("--benefits", type=Path, help="net avoided ns per projection and chunk")
    propose.add_argument("--profile", type=Path, help="paired serial/cross observations for this model")
    propose.add_argument("--shape-calibration", type=Path,
                         help="analytical Qwen2.5-7B ranking with 42 standalone or 53 combined timings")
    propose.add_argument("--measured-only", action="store_true", help="require paired timing for each candidate")
    propose.add_argument("--verify", action="store_true", help="reserve logit and KV capture memory")
    cadence = actions.add_parser("fit-cadence", help="choose a fixed K/B from matched TP4 service controls")
    cadence.add_argument("--config", type=Path, required=True)
    cadence.add_argument("--training", type=Path, required=True, help="audited training cohort JSON")
    cadence.add_argument("--design", type=Path, required=True, help="fixed workload, SLO and candidate definitions")
    cadence.add_argument("--out", type=Path, required=True, help="new deployment JSON")
    compile_model.add_argument("--out", type=Path, required=True, help="new bundle directory")
    compile_model.add_argument("--fast-runtime", action="store_true",
                               help="enable Depth-64 async ring, batched/GQA multi-vector PIM, and AVX10.2 Non-GEMM")
    compile_model.add_argument("--tail-tiles", action="store_true",
                               help="compile shared-W_vnni M=16 and M=32 dynamic tail Prefill kernels")
    execute = actions.add_parser("run", help="execute a new request list on a compiled model")
    timed = actions.add_parser("replay", help="replay nanosecond arrivals and cancellations")
    timed.add_argument("--scheduler-policy", default="cadence",
                       choices=("cadence", "r-grid", "compiler-profile", "compiler-permuted"))
    timed.add_argument("--scheduler-perm-shift", type=int, choices=(1, 2, 3), default=2)
    for command in (timed, propose):
        fallback = 0 if command == timed else None
        command.add_argument("--tpot-slo-ns", type=int, default=fallback,
                             help="runtime TPOT target (ns) enabling dynamic K in replay only")
        command.add_argument("--ttft-slo-ns", type=int, default=fallback,
                             help="optional runtime TTFT SLO target (ns) for dynamic slice cadence")
        command.add_argument("--slice-coarse", type=int, default=fallback,
                             help="coarse Prefill slice upper bound for dynamic cadence (0=num_layers)")
    live = actions.add_parser("serve", help="run a local resident HTTP worker")
    live.add_argument("--port", type=int, default=0, help="loopback port, zero chooses an unused port")
    live.add_argument("--capacity", type=int, help="maximum KV rows per slot (default up to 512)")
    live.add_argument("--max-pending", type=int, default=256, help="queued and active requests")
    graph = actions.add_parser("graph", help="expand a single request or a complete execution graph")
    src = graph.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", type=Path)
    src.add_argument("--config", type=Path, help="compile the plan without importing weights")
    graph.add_argument("--ace-opt", type=Path, default=OPT)
    graph.add_argument("--result", type=Path, help="run, replay or serve result.json for this bundle")
    graph.add_argument("--id", type=int)
    graph.add_argument("--prompt-len", type=int)
    graph.add_argument("--generated", type=int)
    graph.add_argument("--out", type=Path, required=True, help="new JSON file")
    plan = actions.add_parser("memory-plan", help="check CPU and PIM capacity without compiling weights")
    for command in (propose, plan):
        command.add_argument("--pim-lm-head", action="store_true",
                             help="reserve PIM vocabulary projection on the shared fast-runtime path")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--verify", action="store_true", help="budget for logit and KV capture")
    plan.add_argument("--fast-runtime", action="store_true",
                      help="include Depth-64 async ring vector buffers in capacity planning")
    for command in (compile_model, plan):
        command.add_argument("--ffn-tensor-parallel", type=int, choices=(2, 4, 8), default=None,
                             help="optional decoupled FFN tensor degree (e.g. 8 with --tensor-parallel 4 on 8P)")
        command.add_argument("--placement", choices=("cpu", "cpu_ace", "full", "shared", "grouped", "staggered", "selective"),
                             help="use one CPU prefix and compile an explicit weight placement")
        command.add_argument("--group-size", default="1",
                             help="layers per channel group (1, 2, 4, ..., or 'half' for L/2)")
        command.add_argument("--layer-skew", type=int,
                             help="explicit cross-layer stagger distance in [0, L)")
        command.add_argument("--replica-budget-bytes", type=int, help="persistent CPU projection budget")
        command.add_argument("--benefits", type=Path, help="JSON nonnegative scores, seven per layer")
    for command in (compile_model, plan, explain):
        degree = command.add_mutually_exclusive_group()
        degree.add_argument("--tensor-parallel", type=int, choices=(2, 4, 8) if command == explain else (1, 2, 4, 8),
                            default=4 if command == explain else 1,
                            help="Prefill shards, 8 selects paired GQA with four KV heads")
        degree.add_argument("--paired-gqa-tp8", dest="tensor_parallel", action="store_const", const=8,
                            help="alias for --tensor-parallel 8")
    for command in (execute, timed, plan):
        command.add_argument("--requests", required=True, type=Path)
    for command in (execute, timed, live):
        command.add_argument("--bundle", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path, help="new results directory")
        command.add_argument("--policy", choices=("cross", "serial", "adaptive"), default="cross")
        command.add_argument("--engine", choices=("host", "sde") if command == live else ("host", "sde", "gem5"),
                             default="sde" if command == execute else "host")
    for command in (execute, timed, plan, live):
        command.add_argument("--prefill-threads", type=int, choices=(1, 2, 4, 8), default=None,
                             help="total Prefill workers, including the calling thread")
        command.add_argument("--prefill-slice-layers", type=int, default=0,
                             help="Prefill layers per Decode opportunity (0 = full chunk)")
        command.add_argument("--slots", type=int, default=2)
        command.add_argument("--decode-batch", type=int, default=1, help="maximum ready decoders per epoch")
        command.add_argument("--memory-gib", type=int, choices=GUEST_GIB, help="total guest memory")
        command.add_argument("--tokenizer", type=Path, help="optional local tokenizer.json")
    for command in (execute, timed, live):
        command.add_argument("--decode-thread", action="store_true", help="dedicated Decode dispatcher")
        phase = command.add_mutually_exclusive_group()
        phase.add_argument("--pim-phase-aware", action="store_true", default=None,
                           help="gate PIM at attention in eligible shared fast tensor windows")
        phase.add_argument("--pim-phase-basic", dest="pim_phase_aware", action="store_false", default=None,
                           help="immediate PIM control with the same guest argument length")
        command.add_argument("--attention-order", choices=("fused", "contiguous", "zigzag"), default="fused",
                             help="M-split attention ablation with a separate join for contiguous and zigzag")
    for command in (execute, timed):
        command.add_argument("--joint-policy", choices=("joint", "sequential", "tf", "tfp"),
                             help="choose a Prefill kernel and execution mode per queue epoch")
        command.add_argument("--corun-policy",
                             choices=("joint", "sequential", "joint_2a", "joint_2b", "corun4", "solo8"),
                             help="choose a 2A+2B Prefill concurrency kernel and Host/PIM gate per epoch")
        command.add_argument("--decode-budget-us", type=int, default=0,
                             help="predicted Decode worker budget per epoch, 0 disables filtering")
        command.add_argument("--fast-zero-weights", action="store_true",
                             help="use a zero projection fixture for timing only, incompatible with --verify")
        command.add_argument("--simulator", type=Path, default=GEM5)
        command.add_argument("--max-ticks", type=int, default=MAX_TICKS, help="gem5 limit per simulation interval")
        command.add_argument("--pim-detail", action="store_true", help="enable bank, reduction and KV timing")
        command.add_argument("--pim-cacheable-io", action="store_true",
                             help="enable cacheable x/y/KV I/O with CLWB/CLINV latency")
        command.add_argument("--num-cores", type=int, default=1, help="X86 O3 ACE core count")
        command.add_argument("--private-l2", action="store_true", help="private L2 per simulated core")
    for command in (execute, timed, propose):
        command.add_argument("--pim-quantum-divisor", type=int, default=None if command == propose else 2,
                             help="sub-quanta per tREFI window (2=legacy, 8=compiled deployment default)")
        command.add_argument("--pim-host-turn-ns", type=float, default=None if command == propose else 0.0,
                             help="row-amortized host turn window (ns) between PIM quanta when host waits")
        command.add_argument("--pim-rank-stagger", action="store_true", default=None if command == propose else False,
                             help="alternate dual-rank PIM execution when host packets wait")
        command.add_argument("--pim-dual-row-buffer", action="store_true", default=None if command == propose else False,
                             help="enable shadow row buffer on DDR5 PIM ranks (zero PREA row conflicts)")
    for command in (execute, timed):
        command.add_argument("--stable-argv", action="store_true",
                             help="stage gem5 guests under a fixed-length path and use relative input names")
    execute.add_argument("--verify", action="store_true",
                         help="compare logits, token IDs and all valid KV against NumPy and the other policy")
    # Distinguish omitted options from explicit conflicts when applying a deployment.
    defaults = {}
    for command in (execute, timed, live):
        command.add_argument("--use-deployment", action="store_true", help="load the compiled runtime settings")
        defaults[command.prog] = {name: command.get_default(name) for name in (
            "engine", "policy", "slots", "memory_gib", "decode_batch", "decode_thread", "attention_order",
            "prefill_threads", "prefill_slice_layers", "num_cores", "private_l2", "pim_detail",
            "pim_cacheable_io", "pim_quantum_divisor", "pim_host_turn_ns", "pim_rank_stagger",
            "pim_dual_row_buffer", "tpot_slo_ns", "ttft_slo_ns", "slice_coarse")}
        command.set_defaults(**dict.fromkeys(defaults[command.prog]))
    a = parser.parse_args()
    try:
        if a.action == "fit-cadence":
            from .cadence import fit_cadence
            response = fit_cadence(normalize_config(read(a.config)), read(a.training), read(a.design))
        elif a.action == "recommend":
            from .deployment import recommend, shape_costs
            launch = {key: getattr(a, key) for key in (
                "pim_quantum_divisor", "pim_host_turn_ns", "pim_rank_stagger", "pim_dual_row_buffer",
                "tpot_slo_ns", "ttft_slo_ns", "slice_coarse") if getattr(a, key) is not None}
            response = recommend(normalize_config(read(a.config)), mem_gib=a.memory_gib, cores=a.cores,
                                 slots_required=a.slots, max_seq=a.max_seq, generation=a.generation,
                                 decode_batch=a.decode_batch, rows=a.rows, kv=a.kv, capture=a.verify,
                                 tpot_slo_ms=a.tpot_slo_ms, ttft_slo_ms=a.ttft_slo_ms,
                                 strict_channel_isolation=a.strict_channel_isolation,
                                 preserve_pairing=a.preserve_pairing,
                                 latency_goal=a.latency_goal, private_l2=not a.shared_l2,
                                 measured_only=a.measured_only, hybrid=a.hybrid, launch=launch or None,
                                 pim_lm_head=a.pim_lm_head,
                                 costs=shape_costs(read(a.shape_calibration)) if a.shape_calibration else None,
                                 replica_budgets=a.replica_budget_bytes,
                                 benefits=read(a.benefits) if a.benefits else None,
                                 profile=read(a.profile) if a.profile else None)
        if a.action in ("recommend", "fit-cadence"):
            with a.out.open("x", encoding="utf-8") as f:
                json.dump(response, f, indent=2, allow_nan=False)
            print(json.dumps(dict(path=str(a.out), selected=response["selected"],
                                  candidates=len(response["candidates"]),
                                  max_slots=response["estimated_max_slots"],
                                  capacity_only=response["capacity_only"]), indent=2))
            return
        if a.action in ("run", "replay", "serve"):
            if a.use_deployment:
                if a.pim_phase_aware is not None:
                    parser.error("compiled deployments have no phase calibration")
                from .deployment import apply_compiled_options
                a.engine = a.engine or "sde"
                apply_compiled_options(a)
            for key, value in defaults[actions.choices[a.action].prog].items():
                if key in ("prefill_threads", "decode_thread", "num_cores", "private_l2", "pim_detail",
                           "pim_quantum_divisor", "pim_cacheable_io"):
                    continue  # Resolved after opening the compiled target.
                if getattr(a, key) is None:
                    setattr(a, key, value)
        if a.action in ("build", "memory-plan"):
            if a.placement != "selective" and (a.replica_budget_bytes is not None or a.benefits):
                parser.error("replica budget and benefits require --placement selective")
            benefits = read(a.benefits) if a.benefits else None
            gs = "half" if a.group_size == "half" else int(a.group_size)
        if a.action == "verify-tensor":
            from .tensor_audit import verify_tensor
            response = verify_tensor(a.bundle, a.result)
        elif a.action == "joint-plan":
            from .joint import explain
            response = explain(a.bundle, a.rows, a.pos, a.prefill_layers, a.decode_layers,
                               a.kv_before, a.decode_budget_us)
        elif a.action == "corun-plan":
            from .corun_joint import explain as explain_corun
            response = explain_corun(a.bundle, a.rows, a.pos, a.prefill_layers, a.decode_layers,
                                     a.kv_before, a.decode_budget_us)
        elif a.action == "tensor-plan":
            from .tensor_schedule import explain_tensor_plan
            response = explain_tensor_plan(normalize_config(read(a.config)), a.tensor_parallel,
                                           a.ffn_tensor_parallel, mode=a.tensor_auto_plan,
                                           l2_bytes=a.tensor_l2_bytes, prefill_threads=a.prefill_threads,
                                           valid_rows=a.valid_rows, l2_streaming_policy=a.l2_streaming_policy)
        elif a.action == "build":
            if not a.config and not a.model:
                parser.error("build requires --model or --config (synthetic weights)")
            if a.deployment and a.pim_lm_head:
                parser.error("deployment owns PIM lm_head placement")
            response = build(a.config, a.model, a.out, a.ace_opt, placement=a.placement,
                             deployment=read(a.deployment) if a.deployment else None,
                             skip_weights=a.timing_only,
                             replica_budget_bytes=a.replica_budget_bytes, benefits=benefits,
                             fast_runtime=a.fast_runtime, tail_tiles=a.tail_tiles,
                             group_size=gs, layer_skew=a.layer_skew, tensor_parallel=a.tensor_parallel,
                             ffn_tensor_parallel=a.ffn_tensor_parallel, pim_lm_head=a.pim_lm_head,
                             decode_micro_batch=a.decode_micro_batch,
                             tensor_group_panels=a.tensor_group_panels,
                             tensor_n_block=a.tensor_n_block,
                             tensor_prefer_single_k=a.tensor_prefer_single_k,
                             tensor_movement_timing=a.tensor_movement_timing,
                             tensor_auto_plan=a.tensor_auto_plan, tensor_l2_bytes=a.tensor_l2_bytes,
                             tensor_align_apack=a.tensor_align_apack,
                             tensor_kv_fusion=not a.no_tensor_kv_fusion,
                             tensor_fuse_siblings=a.tensor_fuse_siblings,
                             tensor_sw_pipeline=not a.no_tensor_sw_pipeline,
                             joint_prefill=a.joint_prefill,
                             joint_corun=a.joint_corun, l2_streaming_policy=a.l2_streaming_policy)
        elif a.action == "memory-plan":
            cfg = normalize_config(read(a.config))
            if a.prefill_threads is None:
                a.prefill_threads = 8 if a.tensor_parallel == 8 else 1
            if a.tensor_parallel == 8:
                from .paired_gqa import paired_target
                if not a.fast_runtime or a.ffn_tensor_parallel not in (None, 8) or a.pim_lm_head:
                    parser.error("TP8 requires fast runtime, FFN8 and host lm_head")
                paired_target(cfg, {"policy": a.placement}, DEFAULT_L2_BYTES, None)
            if a.pim_lm_head and (a.placement != "shared" or not a.fast_runtime or cfg["vocab_size"] % 32):
                parser.error("PIM lm_head requires shared fast runtime and a vocabulary divisible by 32")
            requests = read_requests(a.requests, cfg, a.tokenizer)
            args = (cfg, requests, a.slots, a.verify, a.decode_batch, a.memory_gib)
            dispatch = dict(fast_runtime=a.fast_runtime, prefill_slice_layers=a.prefill_slice_layers,
                            prefill_threads=a.prefill_threads, tensor_parallel=a.tensor_parallel)
            if a.placement == "selective" and a.replica_budget_bytes is None:
                response = fit_replicas(*args, benefits=benefits, group_size=gs,
                                        layer_skew=a.layer_skew, ffn_tensor_parallel=a.ffn_tensor_parallel,
                                        **dispatch)
            else:
                p = (plan_placement(cfg, a.placement, a.replica_budget_bytes, benefits,
                                    group_size=gs, layer_skew=a.layer_skew)
                     if a.placement else None)
                response = prepare_batch(*args, placement=p, paired_gqa_tp8=a.tensor_parallel == 8, **dispatch)
                apply_ffn_grid_layout(response, cfg, a.tensor_parallel, a.prefill_threads, a.ffn_tensor_parallel)
            if a.pim_lm_head:
                apply_head_layout(response, cfg, {"pim_lm_head": True}, a.memory_gib)
        elif a.action == "graph":
            from .graph import expand_graph, execution_from_result
            from .pipeline import compile_kernels
            if a.result:
                if not a.bundle or any(x is not None for x in (a.id, a.prompt_len, a.generated)):
                    parser.error("--result requires --bundle and reads all request shapes from the run")
                data = execution_from_result(a.bundle, a.result)
            else:
                if a.prompt_len is None or a.generated is None:
                    parser.error("provide --prompt-len and --generated for a single request")
                if a.bundle:
                    cfg, plan, _ = open_bundle(a.bundle)
                else:
                    cfg = normalize_config(read(a.config))
                    with tempfile.TemporaryDirectory() as temp:
                        plan = compile_kernels(cfg, Path(temp), a.ace_opt.resolve())
                if a.prompt_len + a.generated - 1 > cfg["max_position_embeddings"]:
                    raise ValueError("request exceeds model context")
                data = expand_graph(plan, 1 if a.id is None else a.id, a.prompt_len, a.generated)
            with a.out.open("x", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            response = dict(path=str(a.out), nodes=data["count"])
        elif a.action == "serve":
            from .service import serve
            response = serve(a.bundle, a.out, port=a.port, slots=a.slots, capacity=a.capacity,
                             engine=a.engine, tokenizer=a.tokenizer, decode_batch=a.decode_batch,
                             max_pending=a.max_pending, memory_gib=a.memory_gib, policy=a.policy,
                             prefill_threads=a.prefill_threads, decode_thread=a.decode_thread,
                             attention_order=a.attention_order, pim_phase_aware=a.pim_phase_aware,
                             prefill_slice_layers=a.prefill_slice_layers)
        else:
            options = dict(slots=a.slots, policy=a.policy, decode_batch=a.decode_batch,
                           joint_policy=a.joint_policy, corun_policy=a.corun_policy,
                           decode_budget_us=a.decode_budget_us,
                           fast_zero_weights=a.fast_zero_weights,
                           attention_order=a.attention_order, pim_phase_aware=a.pim_phase_aware,
                           prefill_slice_layers=a.prefill_slice_layers, prefill_threads=a.prefill_threads,
                           private_l2=a.private_l2, decode_thread=a.decode_thread,
                           memory_gib=a.memory_gib, max_ticks=a.max_ticks, pim_detail=a.pim_detail,
                           pim_quantum_divisor=a.pim_quantum_divisor,
                           pim_host_turn_ns=a.pim_host_turn_ns,
                           pim_rank_stagger=a.pim_rank_stagger,
                           pim_dual_row_buffer=a.pim_dual_row_buffer,
                           pim_cacheable_io=a.pim_cacheable_io, num_cores=a.num_cores,
                           engine=a.engine, tokenizer=a.tokenizer, simulator=a.simulator)
            if a.stable_argv:
                options["stable_argv"] = True
            if a.action == "run":
                response = run(a.bundle, a.requests, a.out, verify=a.verify, **options)
            else:
                from .replay import replay
                response = replay(a.bundle, a.requests, a.out,
                                  scheduler_policy=a.scheduler_policy,
                                  scheduler_perm_shift=a.scheduler_perm_shift,
                                  tpot_slo_ns=a.tpot_slo_ns, ttft_slo_ns=a.ttft_slo_ns,
                                  slice_coarse=a.slice_coarse, **options)
        print(json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
