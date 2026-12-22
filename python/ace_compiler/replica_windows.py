"""Conservative replica candidate for the dedicated, colored Decode worker."""

from .dispatch import pool_windows, weight_mask
from .placement import MATRICES, plan_placement


def _covers(baseline, candidate, width):
    """Check the original concurrent Prefill and Decode ranges, slice by slice."""
    depth = baseline["layers"]
    for start in range(0, depth, width):
        end = min(start + width, depth)
        windows = [(p, pe, d, de) for p, pe, d, de in pool_windows(candidate, start, end)
                   if p < pe and d < de]
        index = 0
        for p, pe, d, de in pool_windows(baseline, start, end):
            if p == pe or d == de:
                continue
            # Each layer is issued exactly once within a slice, in order.
            while index < len(windows) and windows[index][1] <= p:
                index += 1
            if index == len(windows):
                return False
            a, b, c, f = windows[index]
            if not (a <= p and b >= pe and c <= d and f >= de):
                return False
    return True


def conservative_plan(cfg, pl, k):
    """Keep an existing mask or re-solve on layers with unchanged read channels.

    This is a conservative alternative to the unconstrained knapsack, not an
    optimal search over every mask preserving the original dispatch ranges.
    Use only for the dedicated Decode worker. The returned placement replays
    through plan_placement with its own (possibly restricted) benefit table.
    """
    depth = cfg["num_hidden_layers"]
    if type(k) is not int or not 0 <= k <= depth:
        raise ValueError("invalid Prefill slice width")
    group = pl.get("group_size", 1)
    skew = pl.get("layer_skew", group if group < depth else 0)
    if pl["policy"] != "selective" or not skew or not pl["replica_bytes"]:
        return pl
    channels = [12 if (i // group) % 2 else 3 for i in range(depth)]
    plan = dict(layers=depth, layer_channels=channels, placement=pl)
    base = dict(plan, placement=dict(policy="staggered", masks=[0]*depth))
    if _covers(base, plan, k or depth):
        return pl

    # All CPU copies use the same pool. If a complete replica preserves the
    # panel's original read mask, then any subset also preserves that mask.
    full = dict(plan, placement=dict(masks=[(1 << len(MATRICES)) - 1]*depth))
    scores = pl["benefits"] if pl["benefits"] is not None else [pl["matrix_bytes"]]*depth
    restricted = [row if weight_mask(base, i) == weight_mask(full, i) else [0]*len(MATRICES)
                  for i, row in enumerate(scores)]
    return plan_placement(cfg, "selective", pl["replica_budget_bytes"], restricted,
                          group_size=group, layer_skew=pl.get("layer_skew"))
