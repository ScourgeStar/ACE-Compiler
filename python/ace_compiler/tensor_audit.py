"""Reconcile a saved run or replay with the compiled Prefill kernels, without executing it."""

from .tensor_counters import core_counts

from .framework import check_device, digest, open_bundle, read, require
from .graph import expand_execution
from .stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from .tensor_link import verify_linked_projections
from .tensor_schedule import projection_grid, projection_instructions


def read_roi_counters(path, cores):
    # The second dump includes code after work_end. Never add the mirrored
    # commit.committedInstType_0 counters to the commitStats0 counters.
    roi = path.read_text(encoding="utf-8").partition("---------- Begin Simulation Statistics ----------")[2]
    roi, end, _ = roi.partition("---------- End Simulation Statistics")
    require(end and "Begin Simulation Statistics" not in roi, "missing complete gem5 ROI")
    return dict(matrix_op=core_counts(roi, "MatrixOP", cores),
                matrix_mov=core_counts(roi, "MatrixMov", cores))


def predict_instructions(cfg, plan, kernels, epochs, workers, *, tp_override=None, ftp_override=None):
    """Sum local instructions across actual slices, including a cancelled partial chunk."""
    tp = plan["tensor"]["degree"] if tp_override is None else tp_override
    ftp = (plan["tensor"].get("ffn_degree", tp) if ftp_override is None else ftp_override)
    fusion = plan.get("compiler_plan", {}).get("prefill", {}).get("fusion", {})
    fused = fusion.get("sibling_shared_apack", False)
    preseed = cfg["qkv_bias"] and fusion.get("bias_residual_tile", True)
    per_core = dict(matrix_op=[0] * workers, matrix_mov=[0] * workers)
    totals = {}
    for epoch in epochs:
        if not epoch["prefill"]:
            continue
        layers = epoch.get("layer_end", plan["layers"]) - epoch.get("layer_begin", 0)
        for name, active, m in projection_grid(tp, ftp, epoch["prefill_dispatch"], fused=fused):
            require(active <= workers, "tensor work exceeds available workers")
            require(name in kernels[m], f"missing dispatched tensor_m{m}_{name}_proj")
            s = kernels[m][name]
            counts = projection_instructions(s, preseed and name in ("q", "k", "v", "qkv"))
            for key, count in counts.items():
                totals[key] = totals.get(key, 0) + layers * active * count
                if key in per_core:
                    for i in range(active):
                        per_core[key][i] += layers * count
    return dict(totals=totals, per_core=per_core)


def verify_execution(bundle, cfg, plan, path):
    """Check a trace against an already verified bundle and the original guest records."""
    report = read(path)
    layout = report["memory"]
    engine = report["engine"]
    require(engine in ("sde", "gem5") and report["policy"] in ("cross", "serial", "adaptive"),
            "expected an SDE or gem5 run or replay")
    require(layout.get("placement") != "cpu_ace", "ACE Decode shares counters with Prefill")
    case = path.parent / f"{engine}-{report['policy']}"
    inputs = path.with_name("requests.json")
    require(report["bundle_sha256"] == digest(bundle / "manifest.json")
            and report["requests_sha256"] == digest(inputs)
            and report["output_sha256"] == digest(case / "actual.bin")
            and report["execution"] == read(case / "execution.json"), "tensor execution records disagree")
    requests = read(inputs)
    graph = expand_execution(plan, requests, report, bundle=bundle)
    workers = layout["num_cores"] if engine == "gem5" else layout["prefill_threads"]
    expected = dict(totals={}, per_core=dict(matrix_op=[0]*workers, matrix_mov=[0]*workers))
    paired = plan.get("paired_gqa_lowering")
    if paired:
        from .paired_gqa import paired_work
        expected = paired_work(report["execution"], paired["ffn_width"], receipt=paired, workers=workers)
    elif "corun_prefill" in plan and any("corun" in e for e in graph["epochs"]):
        c4_epochs, s8_epochs = [], []
        for e in graph["epochs"]:
            if not e["prefill"]:
                continue
            cr = e.get("corun")
            if cr:
                c4_l, s8_l = cr["corun4_layers"], cr["solo8_layers"]
                if c4_l:
                    ec4 = dict(e, layer_begin=0, layer_end=c4_l,
                               prefill_dispatch=dict(e["prefill_dispatch"],
                                                     active_threads=4, ffn_active_threads=4))
                    c4_epochs.append(ec4)
                if s8_l:
                    es8 = dict(e, layer_begin=0, layer_end=s8_l)
                    s8_epochs.append(es8)
            else:
                s8_epochs.append(e)
        for subset, folder, tp_ov, ftp_ov in ((c4_epochs, bundle/"corun", 4, 4),
                                              (s8_epochs, bundle, 4, 8)):
            if not subset:
                continue
            kernels = {m: parse_mlir_access_profiles((folder / f"tensor_m{m}.opt.mlir").read_text(),
                                                     require_movement=True, include_fused=True)
                       for m in BUCKET_ROWS}
            work = predict_instructions(cfg, plan, kernels, subset, workers,
                                        tp_override=tp_ov, ftp_override=ftp_ov)
            for k, v in work["totals"].items():
                expected["totals"][k] = expected["totals"].get(k, 0) + v
            for k, v in work["per_core"].items():
                expected["per_core"][k] = [a+b for a, b in zip(expected["per_core"][k], v, strict=True)]
    else:
        for tag, folder in (("TFP", bundle), ("TF", bundle/"tf")):
            subset = [e for e in graph["epochs"] if e["prefill"] and
                      e.get("joint", {}).get("kernel", "TFP") == tag]
            if not subset:
                continue
            kernels = {m: parse_mlir_access_profiles((folder / f"tensor_m{m}.opt.mlir").read_text(),
                                                     require_movement=True, include_fused=True) for m in BUCKET_ROWS}
            work = predict_instructions(cfg, plan, kernels, subset, workers)
            for k, v in work["totals"].items():
                expected["totals"][k] = expected["totals"].get(k, 0) + v
            for k, v in work["per_core"].items():
                expected["per_core"][k] = [a+b for a, b in zip(expected["per_core"][k], v, strict=True)]
    result = dict(engine=engine, result_sha256=digest(path), epochs=len(graph["epochs"]),
                  graph_events=graph["count"], expected_prefill=expected, counters_checked=False)
    if engine == "gem5":
        if paired:
            require(layout.get("l2_streaming_policy") == plan["compile_target"]["l2_streaming_policy"],
                    "L2 insertion policy differs from the compiler plan")
        target = plan["compile_target"]["l2_bytes"] if paired else plan["stage_profile"]["l2_capacity_bytes"]
        if "tensor_auto_plan" in plan and layout.get("private_l2"):
            require(layout.get("tensor_l2_bytes") == target, "gem5 L2 target differs from the compiler plan")
        emitted = [(r, o) for r, o in zip(requests, report["requests"], strict=True) if o["token_ids"]]
        device = check_device(case, cfg, [o for _, o in emitted], [r for r, _ in emitted],
                              report["execution"], layout)
        require(device == report["device"], "gem5 counters disagree with the result")
        stats = case / "gem5/stats.txt"
        actual = read_roi_counters(stats, workers)
        for key, predicted in expected["per_core"].items():
            require(actual[key] == predicted, f"ROI {key} by core {actual[key]}, expected {predicted}")
        result.update(counters_checked=True, observed_per_core=actual, stats_sha256=digest(stats),
                      pim_macs=device["pim_macs"], paired_in_flight_ticks=report["execution"].get(
                          "paired_in_flight_ticks", 0))
    return result


def verify_tensor(bundle, result=None):
    cfg, plan, manifest = open_bundle(bundle)
    paired = plan.get("paired_gqa_lowering")
    require(paired or "tensor_lowering" in plan, "this build has no verified tensor lowering receipt")
    fused = plan.get("compiler_plan", {}).get("prefill", {}).get("fusion", {}).get("sibling_shared_apack", False)
    response = dict(model=cfg["model_name"], source=manifest["source"],
                    l2_bytes=(plan["compile_target"]["l2_bytes"] if paired else
                              plan["stage_profile"]["l2_capacity_bytes"]),
                    mode=plan.get("tensor_auto_plan", {}).get("mode", "manual"),
                    lowering=paired or plan["tensor_lowering"],
                    linked=verify_linked_projections(bundle, fused=fused,
                                                     paired_width=paired["ffn_width"] if paired else None))
    if "joint_prefill" in plan:
        from .joint import linked_pair
        response["joint"] = dict(catalog=plan["joint_prefill"]["sha256"], linked=linked_pair(bundle))
    if "corun_prefill" in plan:
        from .corun_joint import linked_pair as corun_linked_pair
        response["corun"] = dict(catalog=plan["corun_prefill"]["sha256"], linked=corun_linked_pair(bundle))
    if result is not None:
        response["execution"] = verify_execution(bundle, cfg, plan, result)
    return response
