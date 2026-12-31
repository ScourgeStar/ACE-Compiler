"""Compiled Prefill sharding contract and derived work, independent of DDR placement."""

from .auto_plan import validate_tensor_grid


def tensor_plan(cfg, tp, *, paired_gqa_tp8: bool = False):
    if type(paired_gqa_tp8) is not bool:
        raise ValueError("paired_gqa_tp8 must be a boolean")
    if paired_gqa_tp8:
        if type(tp) is not int or tp != 8:
            raise ValueError("paired_gqa_tp8 requires tensor_parallel == 8")
        validate_tensor_grid(cfg, 8, 8, paired_gqa_tp8=True)
        d, f = cfg["hidden_size"], cfg["intermediate_size"]
        kv = cfg["num_key_value_heads"] * cfg["head_dim"]
        n_kv = cfg["num_key_value_heads"]
        return dict(version=2, degree=8, paired_gqa_tp8=True,
                    workers_per_kv_group=8 // n_kv,
                    local_rows=[16, 32, 64],
                    query_heads=cfg["num_attention_heads"] // n_kv,
                    kv_heads=1,
                    local_widths=dict(q=d//8, k=kv//8, v=kv//8, gate=f//8, up=f//8),
                    k_splits=dict(o=d//8, down=f//8),
                    panel_stride_elements=dict(o=d*32, down=f*32),
                    reduction="fp32-shard-order-residual-once", partial_bytes=64*d*8*4)
    if type(tp) is not int or tp not in (1, 2, 4):
        raise ValueError("tensor_parallel must be 1, 2 or 4")
    if tp == 1:
        return None
    validate_tensor_grid(cfg, tp)
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    return dict(version=1, degree=tp, local_rows=[16, 32, 64],
                query_heads=cfg["num_attention_heads"] // tp,
                kv_heads=cfg["num_key_value_heads"] // tp,
                local_widths=dict(q=d//tp, k=kv//tp, v=kv//tp, gate=f//tp, up=f//tp),
                k_splits=dict(o=d//tp, down=f//tp),
                panel_stride_elements=dict(o=d*32, down=f*32),
                reduction="fp32-shard-order-residual-once", partial_bytes=64*d*tp*4)


def grid_layout(cfg, capacity, tp, threads, *, paired_gqa_tp8: bool = False):
    plan = tensor_plan(cfg, tp, paired_gqa_tp8=paired_gqa_tp8)
    if (type(threads) is not int or threads not in (1, 2, 4, 8)
            or threads % tp or threads // tp > 4):
        raise ValueError("prefill_threads must be 1, 2, 4 or 8 and provide 1, 2 or 4 full tensor groups")
    if threads == 1:
        return {}
    # Per-worker score vector, K and V in BF16. A single FP32 partial buffer
    # is reused across both reductions and every layer of every request.
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    kv_rows = 64 // tp if plan else 32
    scratch = threads * (4*kv_rows*kv + (4*capacity + 63)//64*64)
    partial = plan["partial_bytes"] if plan else 0
    out = dict(prefill_threads=threads, tensor_parallel=tp, prefill_grid=f"{threads//tp}x{tp}",
               partial_bytes=partial, prefill_workspace_bytes=scratch + partial)
    if paired_gqa_tp8:
        out["paired_gqa_tp8"] = True
    return out


def hybrid_tensor_plan(cfg, tp, ffn_tp=None, *, paired_gqa_tp8: bool = False):
    """Optional decoupled FFN tensor plan (e.g. Attn tp=4 + FFN ffn_tp=8, or Paired-GQA TP8/FFN8)."""
    if paired_gqa_tp8:
        eff_ftp = tp if ffn_tp is None else ffn_tp
        validate_tensor_grid(cfg, tp, eff_ftp, paired_gqa_tp8=True)
        return tensor_plan(cfg, tp, paired_gqa_tp8=True)
    if ffn_tp is None or ffn_tp == tp:
        return tensor_plan(cfg, tp)
    if tp == 1:
        raise ValueError("ffn_tensor_parallel requires tensor_parallel > 1")
    validate_tensor_grid(cfg, tp, ffn_tp)
    plan = tensor_plan(cfg, tp)
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    plan["ffn_degree"] = ffn_tp
    plan["local_widths"]["gate"] = f // ffn_tp
    plan["local_widths"]["up"] = f // ffn_tp
    plan["k_splits"]["down"] = f // ffn_tp
    plan["partial_bytes"] = 64 * d * max(tp, ffn_tp) * 4
    return plan


def apply_ffn_grid_layout(layout, cfg, tp, threads, ffn_tp=None):
    """Extend a prepared layout with decoupled FFN tensor metadata when ffn_tp != tp."""
    if ffn_tp is None or ffn_tp == tp:
        return layout
    plan = hybrid_tensor_plan(cfg, tp, ffn_tp)
    if (type(threads) is not int or threads not in (1, 2, 4, 8)
            or threads % ffn_tp or threads // ffn_tp > 4):
        raise ValueError("prefill_threads must provide 1, 2 or 4 full FFN tensor groups")
    extra_partial = plan["partial_bytes"] - layout.get("partial_bytes", 0)
    layout["ffn_tensor_parallel"] = ffn_tp
    layout["ffn_grid"] = f"{threads // ffn_tp}x{ffn_tp}"
    layout["partial_bytes"] = plan["partial_bytes"]
    layout["prefill_workspace_bytes"] = layout.get("prefill_workspace_bytes", 0) + extra_partial
    if "host_estimate_bytes" in layout:
        layout["host_estimate_bytes"] += extra_partial
        if "host_budget_bytes" in layout and layout["host_estimate_bytes"] > layout["host_budget_bytes"]:
            raise ValueError("guest memory budget exceeded with decoupled FFN partial buffer")
    return layout


def execution_grid(layout, valid, layers):
    """Describe dispatch for an observed slice. Counts are logical, never DRAM bytes."""
    tp = layout.get("tensor_parallel", 1)
    ftp = layout.get("ffn_tensor_parallel", tp)
    m = (16 if valid <= 16 else 32 if valid <= 32 else 64) if layout.get("tail_tiles") else 64
    groups = min(layout.get("prefill_threads", 1) // tp, m // 16) if layout.get("tail_tiles") else 1
    order = layout.get("attention_order", "fused") if groups > 1 else "fused"
    extra = {}
    if ftp != tp:
        fgroups = min(layout.get("prefill_threads", 1) // ftp, m // 16)
        extra["ffn_active_grid"] = f"{fgroups}x{ftp}"
        extra["ffn_active_threads"] = fgroups * ftp
    # The scratch allocation covers the larger shard count. O writes tp
    # partial tiles, Down writes ftp, and all row groups together cover M.
    one_shard = layout.get("partial_bytes", 0) // max(tp, ftp)
    return dict(active_grid=f"{groups}x{tp}", active_threads=groups*tp, local_rows=m//groups,
                **extra, attention_order=order, attention_join=order != "fused",
                padded_rows=m, prefix_barrier=groups > 1 or layout.get("paired_gqa_tp8", False),
                reductions=2*layers if tp > 1 else 0,
                partial_write_bytes=one_shard*m//64*(tp+ftp)*layers)


def check_backend(manifest, engine, fast_zero_weights=False, verify=False):
    tp = manifest.get("tensor_parallel", 1)
    if tp > 1 and engine == "host":
        raise ValueError("tensor Prefill requires sde or gem5")
    if manifest.get("timing_only") and not fast_zero_weights:
        raise ValueError("timing-only bundle requires fast_zero_weights")
    if fast_zero_weights and verify:
        raise ValueError("zero-weight timing cannot verify model accuracy")
    return tp


def set_attention_order(layout, manifest, engine, order):
    if layout.get("prefill_threads", 1) > 1 and (engine == "host" or not layout.get("tail_tiles")):
        raise ValueError("multicore Prefill requires sde or gem5 and a tensor or --tail-tiles bundle")
    if order == "fused":
        return
    if (order not in ("contiguous", "zigzag") or manifest.get("attention_order_version") != 1
            or layout.get("tensor_parallel") != 1 or layout.get("prefill_threads", 1) < 2):
        raise ValueError("attention_order requires a current M-split --tail-tiles bundle and sde or gem5")
    layout["attention_order"] = order
