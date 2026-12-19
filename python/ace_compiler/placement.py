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


def plan_placement(cfg, policy, replica_budget_bytes=None, benefits=None):
    """Return a reproducible JSON plan for a normalized dense model.

    Bit i of masks[layer] selects a CPU copy of MATRICES[i]. For selective
    placement, benefits can be seven nonnegative integer scores in matrix
    order, a mapping keyed by all seven names, or a list of such rows per
    layer. With no profile, each copy avoids reading its bytes from the PIM
    window once per Prefill chunk. This proxy excludes CPU-side read costs.
    """
    if policy not in ("shared", "grouped", "staggered", "selective", "full", "cpu"):
        raise ValueError(f"unknown weight policy: {policy}")
    if policy != "selective" and (replica_budget_bytes is not None or benefits is not None):
        raise ValueError("replica budget and benefits require selective placement")
    if not isinstance(cfg, dict):
        raise ValueError("expected a normalized model configuration")
    layers = _integer(cfg.get("num_hidden_layers"), "num_hidden_layers", 1)
    if layers > _MAX_LAYERS:
        raise ValueError("placement layer limit exceeded")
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
    return dict(policy=policy, masks=masks, matrix_order=list(MATRICES),
                matrix_bytes=sizes, projection_bytes=projection_bytes,
                replica_budget_bytes=replica_budget_bytes, replica_bytes=used,
                benefits=scores if benefits is not None else None,
                benefit_source="profile" if benefits is not None else "pim_read_bytes_per_prefill_chunk",
                objective="max_sum_benefit_then_min_bytes_then_min_bitmap",
                score=score)
