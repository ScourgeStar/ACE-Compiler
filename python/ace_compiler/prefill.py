"""Compiled Prefill sharding contract and derived work, independent of DDR placement."""

from .tensor_kernels import validate_tensor_grid


def tensor_plan(cfg, tp):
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


def grid_layout(cfg, capacity, tp, threads):
    plan = tensor_plan(cfg, tp)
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
    return dict(prefill_threads=threads, tensor_parallel=tp, prefill_grid=f"{threads//tp}x{tp}",
                partial_bytes=partial, prefill_workspace_bytes=scratch + partial)


def execution_grid(layout, valid, layers):
    """Describe dispatch for an observed slice. Counts are logical, never DRAM bytes."""
    tp = layout.get("tensor_parallel", 1)
    m = (16 if valid <= 16 else 32 if valid <= 32 else 64) if layout.get("tail_tiles") else 64
    groups = min(layout.get("prefill_threads", 1) // tp, m // 16) if layout.get("tail_tiles") else 1
    order = layout.get("attention_order", "fused") if groups > 1 else "fused"
    return dict(active_grid=f"{groups}x{tp}", active_threads=groups*tp, local_rows=m//groups,
                attention_order=order, attention_join=order != "fused",
                padded_rows=m, prefix_barrier=groups > 1,
                reductions=2*layers if tp > 1 else 0,
                partial_write_bytes=layout.get("partial_bytes", 0)*m//64*2*layers)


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
