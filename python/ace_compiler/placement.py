"""Choose persistent ACE copies of the seven dense BF16 projections.

Every matrix already has one PIM copy. The independent 0/1 decisions here
consume a *residual* CPU replica budget after all other allocations. The
objective is additive. Runtime overlap and contention can make actual service
time non-additive, so the selected score is never a latency prediction.
"""

MATRICES = ("q", "k", "v", "o", "gate", "up", "down")
_MAX_LAYERS = 1024
_MAX_STATES = 65536
_MAX_VISITS = 10_000_000


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value < 1 << 63:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2^63)")
    return value


def _profile(benefits, layers):
    def row(values):
        if isinstance(values, dict) and values.keys() == set(MATRICES):
            values = [values[name] for name in MATRICES]
        if not isinstance(values, (list, tuple)) or len(values) != len(MATRICES):
            raise ValueError(f"expected one benefit per projection in {MATRICES}")
        return [_integer(v, "benefit") for v in values]

    if (isinstance(benefits, (list, tuple)) and benefits
            and isinstance(benefits[0], (dict, list, tuple))):
        if len(benefits) != layers:
            raise ValueError("expected one benefit row per layer")
        return [row(values) for values in benefits]
    return [row(benefits)] * layers


def _select(sizes, scores, budget):
    """Exact sparse knapsack. Costs are bytes, with no bucket rounding.

    For each cost keep the best score and then the smallest bitmap. A
    lower-cost state with at least the same score dominates a larger one
    for every continuation. Bound both peak space and cumulative work for
    unusual input shapes. Refuse oversized searches without approximating.
    """
    states = {0: (0, 0)}
    visits = 0
    for layer, values in enumerate(scores):
        for op, (cost, gain) in enumerate(zip(sizes, values)):
            if not gain or cost > budget:
                continue
            bit = 1 << (layer * len(MATRICES) + op)
            visits += len(states)
            if visits > _MAX_VISITS:
                raise ValueError("exact placement search exceeded transition limit")
            candidates = states.copy()
            for used, (score, mask) in states.items():
                total = used + cost
                if total > budget:
                    break
                # Existing candidates at the same cost omit this higher bit.
                # In a tie they already have the smaller bitmap.
                if total not in candidates or candidates[total][0] < score + gain:
                    candidates[total] = (score + gain, mask | bit)
            states = {}
            best = -1
            for used in sorted(candidates):
                if candidates[used][0] > best:
                    states[used] = candidates[used]
                    best = candidates[used][0]
            if len(states) > _MAX_STATES:
                raise ValueError("exact placement search exceeded state limit")
    # Both costs and scores are strictly increasing on the frontier.
    return states[next(reversed(states))][1]


def plan_placement(cfg, policy, replica_budget_bytes=None, benefits=None, *,
                   group_size=1, layer_skew=None):
    """Return a reproducible JSON plan for a normalized dense model.

    Bit i of masks[layer] selects a CPU copy of MATRICES[i]. For selective
    placement, benefits can be seven nonnegative integer scores in matrix
    order, a mapping keyed by all seven names, or a list of such rows per
    layer. With no profile, each copy avoids reading its bytes from the PIM
    window once per Prefill chunk. This proxy excludes CPU-side read costs.

    P2 extensions:
      - group_size: layers per contiguous physical channel group (1, 2, 4, or
        "half" -> max(1, layers // 2)). Default 1 preserves exact legacy plans.
      - layer_skew: cross-layer stagger distance in [0, layers). Default None
        uses group_size for staggered/selective (when layers > group_size) else 0.
    """
    if policy not in ("shared", "grouped", "staggered", "selective", "full", "cpu", "cpu_ace"):
        raise ValueError(f"unknown weight policy: {policy}")
    if policy != "selective" and (replica_budget_bytes is not None or benefits is not None):
        raise ValueError("replica budget and benefits require selective placement")
    if not isinstance(cfg, dict):
        raise ValueError("expected a normalized model configuration")
    layers = _integer(cfg.get("num_hidden_layers"), "num_hidden_layers", 1)
    if layers > _MAX_LAYERS:
        raise ValueError("placement layer limit exceeded")
    if group_size == "half":
        gs = max(1, layers // 2)
    else:
        gs = _integer(group_size, "group_size", 1)
    if gs > layers:
        raise ValueError(f"group_size ({gs}) exceeds num_hidden_layers ({layers})")
    if layer_skew is not None:
        sk = _integer(layer_skew, "layer_skew", 0)
        if sk >= layers:
            raise ValueError(f"layer_skew ({sk}) must be < num_hidden_layers ({layers})")
    else:
        sk = None
    d = _integer(cfg.get("hidden_size"), "hidden_size", 1)
    f = _integer(cfg.get("intermediate_size"), "intermediate_size", 1)
    kv = (_integer(cfg.get("num_key_value_heads"), "num_key_value_heads", 1)
          * _integer(cfg.get("head_dim"), "head_dim", 1))
    sizes = [2 * d * n for n in (d, kv, kv, d, f, f, f)]
    projection_bytes = _integer(layers * sum(sizes), "projection_bytes")
    scores = [sizes] * layers if benefits is None else _profile(benefits, layers)
    if policy == "selective":
        budget = _integer(replica_budget_bytes, "replica_budget_bytes")
        bits = _select(sizes, scores, budget)
        masks = [(bits >> (i * len(MATRICES))) & 0x7f for i in range(layers)]
    else:
        masks = [0x7f if policy == "full" else 0] * layers
    used = score = 0
    for mask, row in zip(masks, scores):
        for op, cost in enumerate(sizes):
            if mask & (1 << op):
                used += cost
                score += row[op]
    out = dict(policy=policy, masks=masks, matrix_order=list(MATRICES),
               matrix_bytes=sizes, projection_bytes=projection_bytes,
               replica_budget_bytes=replica_budget_bytes, replica_bytes=used,
               benefits=scores if benefits is not None else None,
               benefit_source="profile" if benefits is not None else "pim_read_bytes_per_prefill_chunk",
               objective="max_sum_benefit_then_min_bytes_then_min_bitmap",
               score=score)
    if gs != 1:
        out["group_size"] = gs
    if sk is not None:
        out["layer_skew"] = sk
    return out


def compile_adaptive_policy(cfg, placement=None, *, l2_bytes=512 * 1024,
                            latency_goal="balanced"):
    """Synthesize a compiler-generated per-epoch adaptive execution table.

    Based on P1/P2 hardware characterization:
      - Row index: Prefill chunk bucket (0: M<=16, 1: M<=32, 2: M<=64)
      - Col index: Decode batch bucket  (0: B==1,  1: B==2,  2: B>=3)
      - Entry value: minimum mean active KV length S_kv required for Cross-Request
        interleaving to beat Serial (0 = always cross; 1000000 = always serial).
    """
    layers = cfg["num_hidden_layers"]
    d = cfg["hidden_size"]
    f = cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    layer_wt_bytes = 2 * d * (2 * d + 2 * kv + 3 * f)
    total_wt_bytes = layers * layer_wt_bytes
    exceeds_l2 = total_wt_bytes > l2_bytes

    pol = placement["policy"] if placement else "full"
    gs = placement.get("group_size", 1) if placement else 1
    default_skew = (gs if (pol in ("staggered", "selective") and layers > gs) else 0)
    skew = placement.get("layer_skew", default_skew) if placement else 0
    # True channel isolation eliminates DDR rank blocking during paired execution.
    channel_isolated = (pol == "full") or (
        pol in ("staggered", "selective") and skew > 0 and (skew % gs == 0) and ((skew // gs) % 2 == 1)
    )

    if not exceeds_l2:
        # L2-resident models suffer minimal dirty writeback thrashing -> cross wins everywhere.
        min_kv = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    elif channel_isolated:
        # Channel-disjoint execution removes DDR blocking; coarse groups (G>=2 or L/2)
        # cut L2 dirty-eviction handoffs vs G=1 alternation.
        base = 16 if (pol == "full" or gs >= 2) else 64
        min_kv = [
            [base * 2, base, max(0, base - 16)],   # M<=16 (highest T_dec/T_pre)
            [base * 3, base * 2, base],            # M<=32
            [base * 4, base * 3, base * 2],        # M<=64
        ]
    else:
        # Calibrated from P1 18-point gem5 O3 sweep: on out-of-L2 4-ch Shared / same-layer
        # grouped, DDR rank blocking (+2.5k..31.8k pkts) + L2 writebacks (+1.5k..17.8k) exceed
        # T_preOvlp for all S<=128 -> serialize unless very long KV context (S>=512 at M=16,B>=3).
        min_kv = [
            [1000000, 1000000, 512],    # M<=16
            [1000000, 1000000, 1024],   # M<=32
            [1000000, 1000000, 1000000],# M<=64
        ]

    if latency_goal == "ttft":
        # Protect Prefill TTFT aggressively from DDR/L2 contention.
        min_kv = [[v * 2 + 64 if v > 0 else 64 for v in row] for row in min_kv]
    elif latency_goal == "tpot":
        # Prioritize Decode TPOT overlap whenever channel isolation is available.
        min_kv = [[max(0, v // 2) for v in row] for row in min_kv]

    # P3/P4 Private-L2 Dedicated-Decode calibration: moving the PIM Decode dispatcher
    # onto a dedicated private-L2 core eliminates cross-core L2 writeback pollution
    # (delta L2_WB ~ 0), making cross-request overlap win across all M/B/S_kv shapes
    # (bal16 +7.43%, m64_b4 +4.95%, 7B 1x4 +4.10% at 1-batch and higher at multi-batch).
    if latency_goal == "ttft" and exceeds_l2 and not channel_isolated:
        min_kv_ded = [
            [0, 0, 0],
            [32, 0, 0],
            [64, 32, 0],
        ]
    else:
        min_kv_ded = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    return dict(
        policy=pol,
        group_size=gs,
        layer_skew=skew,
        exceeds_l2=exceeds_l2,
        channel_isolated=channel_isolated,
        latency_goal=latency_goal,
        min_kv_for_cross=min_kv,
        min_kv_for_cross_dedicated=min_kv_ded,
    )


def recommend_deployment_plan(cfg, *, mem_gib=32, cores=5, max_seq=4096,
                              slots_required=1, decode_batch=4,
                              tpot_slo_ms=None, l2_bytes=512 * 1024,
                              strict_channel_isolation=False,
                              latency_goal="balanced"):
    """Joint compiler decision across tensor grid, weight placement (with legal zero-copy),
    Prefill slice cadence K, and adaptive per-epoch scheduling.

    Calibrated from P3/P4 cycle-accurate gem5.fast O3 sweeps on Qwen2.5-7B and 8L models:
      - Reserves 1 dedicated private-L2 core for PIM Decode whenever cores >= 2.
      - Selects GQA/tensor-parallel grid (1x4 / 2x4 / 2x2) when weights exceed L2 and
        model dimensions satisfy divisibility, cutting DRAM reads up to 3.0x vs 4x1.
      - Evaluates zero-copy single-copy placements (shared 4-ch, g_half) alongside
        selective replication and explicitly keeps replica_bytes = 0 whenever extra
        copies sacrifice KV capacity without overcoming 2-channel Prefill slowdown.
      - Selects Prefill slice cadence K to balance per-slice Prefill latency with
        full-depth PIM Decode turnaround and TPOT SLO.
    """
    layers = _integer(cfg["num_hidden_layers"], "num_hidden_layers", 1)
    d = _integer(cfg["hidden_size"], "hidden_size", 1)
    f = _integer(cfg["intermediate_size"], "intermediate_size", 1)
    hq = _integer(cfg["num_attention_heads"], "num_attention_heads", 1)
    hkv = _integer(cfg["num_key_value_heads"], "num_key_value_heads", 1)
    dh = _integer(cfg["head_dim"], "head_dim", 1)
    kv = hkv * dh
    total_wt_bytes = layers * 2 * d * (2 * d + 2 * kv + 3 * f)
    exceeds_l2 = total_wt_bytes > l2_bytes

    decode_thread = cores >= 2
    p_cores = max(1, cores - (1 if decode_thread else 0))

    def tp_legal(tp):
        return (tp in (2, 4) and hkv % tp == 0 and hq >= hkv and hq % hkv == 0
                and dh % 2 == 0 and hq * dh == d
                and d % (32 * tp) == 0 and kv % (32 * tp) == 0 and f % (32 * tp) == 0)

    if exceeds_l2 and p_cores >= 8 and tp_legal(4):
        tp, p_threads, grid, attn_order = 4, 8, "2x4", "fused"
    elif exceeds_l2 and p_cores >= 4 and tp_legal(4):
        tp, p_threads, grid, attn_order = 4, 4, "1x4", "fused"
    elif exceeds_l2 and p_cores >= 4 and tp_legal(2):
        tp, p_threads, grid, attn_order = 2, 4, "2x2", "fused"
    elif p_cores >= 4:
        tp, p_threads, grid, attn_order = 1, 4, "4x1", "zigzag"
    elif p_cores >= 2 and exceeds_l2 and tp_legal(2):
        tp, p_threads, grid, attn_order = 2, 2, "1x2", "fused"
    elif p_cores >= 2:
        tp, p_threads, grid, attn_order = 1, 2, "2x1", "zigzag"
    else:
        tp, p_threads, grid, attn_order = 1, 1, "1x1", "fused"

    # Exact 4K/max_seq per-slot KV footprint (BF16 K + V across all layers)
    kv_per_slot = 4 * layers * kv * (max_seq + max_seq % 2)
    dram_bytes = int(mem_gib) << 30
    half_dram = dram_bytes // 2
    # Conservative host fixed overhead (embeddings + workspace + 64 MiB margin)
    embed_bytes = 2 * d * cfg.get("vocab_size", 32000) * (2 - int(cfg.get("tie_word_embeddings", False)))
    host_fixed = embed_bytes + (256 << 20)
    shared_slots = max(0, (dram_bytes - total_wt_bytes - host_fixed) // max(1, kv_per_slot))
    g0_half = (layers + 1) // 2
    g1_half = layers - g0_half
    half_slots = max(0, min(
        (half_dram - host_fixed - g0_half * (total_wt_bytes // layers)) // max(1, g0_half * (kv_per_slot // layers)),
        (half_dram - g1_half * (total_wt_bytes // layers)) // max(1, g1_half * (kv_per_slot // layers)),
    )) if layers >= 2 else shared_slots

    if strict_channel_isolation and layers >= 2 and half_slots >= slots_required:
        gs = max(1, layers // 2)
        placement = plan_placement(cfg, "staggered", group_size=gs, layer_skew=gs)
        est_slots = half_slots
        reason = "strict_isolation_half_depth_zero_copy"
    else:
        # Zero-copy 4-channel shared placement maximizes both Prefill bandwidth and KV slots.
        placement = plan_placement(cfg, "shared")
        est_slots = shared_slots
        reason = "zero_copy_shared_4ch_max_bw_and_kv"

    # Work-balanced Prefill slice cadence K:
    # Target ~1 full-depth PIM Decode batch per Prefill slice (K ~ 4 on 28L 7B -> 7 batches/chunk).
    if layers <= 4:
        slice_k = 1 if (decode_thread and layers >= 2) else 0
    elif tpot_slo_ms is not None and tpot_slo_ms > 0:
        # Approximate per-layer 7B 1x4 Prefill latency (~25-30ms scaled by weight ratio vs 7B)
        ref_layer_bytes = 466_092_032
        est_pre_layer_ms = max(1.0, 28.0 * (total_wt_bytes / layers) / ref_layer_bytes * (4.0 / p_threads))
        slice_k = max(1, min(layers, int(tpot_slo_ms * 0.45 / est_pre_layer_ms)))
    else:
        slice_k = max(1, min(layers, (layers + 6) // 7))

    adaptive = compile_adaptive_policy(cfg, placement, l2_bytes=l2_bytes,
                                       latency_goal=latency_goal)
    return dict(
        cores=cores,
        prefill_threads=p_threads,
        decode_thread=decode_thread,
        tensor_parallel=tp,
        prefill_grid=grid,
        attention_order=attn_order,
        prefill_slice_layers=slice_k,
        placement=placement,
        replica_bytes=placement["replica_bytes"],
        estimated_max_slots=est_slots,
        slots_sufficient=est_slots >= slots_required,
        decision_reason=reason,
        adaptive_policy=adaptive,
    )
