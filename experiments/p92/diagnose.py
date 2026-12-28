"""Post hoc accounting on the two P92 records. No simulation, fitting or policy changes."""
import json
from math import isclose
from pathlib import Path

RESULTS = Path(__file__).resolve().parent/"results"
# The guest prints durations in microseconds with three fractional digits.
HALF_UNIT_US = 0.0005


def overlap_limits(layers, end_ticks, decode_us, ffn_us):
    """Bound FFN time inside one ungated Decode service interval.

    The third column is a lower bound on FFN start: dispatch_timed() counts
    Norm + QKV + Attn before ReduceO and FFN. The last column includes
    ReduceDown. Use the entire remaining interval, never call it pure FFN.
    Round each displayed endpoint outwards before intersecting intervals.
    """
    q = HALF_UNIT_US
    end = end_ticks / 1e6
    start = end - decode_us
    shared_cap = outside_cap = 0.0
    for _, _, attn, finish in layers:
        a, b = attn - q, finish + q
        shared_cap += max(0.0, min(b, end) - max(a, start-q))
        outside_cap += max(0.0, min(b, start+q) - a) + max(0.0, b - max(a, end))
    lo, hi = max(0.0, ffn_us-q-outside_cap), min(ffn_us+q, shared_cap)
    if lo > hi:
        raise ValueError("logged FFN cannot fit within its layer intervals")
    return lo, hi


def inspect(record, variant):
    g = record["guest"]
    if (record["mode"] != "immediate" or g["gate_enabled"] or g["gate_wait_us"]
            or g["dec_batches"] != 1 or not g["d_thread"]):
        raise ValueError("bounds require one continuous ungated Decode worker interval")
    layers = g["p_layers_us"]
    service = variant["ffn_service"]
    if service["rows"] != g["padded_m"] or len(layers) != g["p_count"]:
        raise ValueError("different bucket or layer count")
    f = g["ffn_us"]
    c = len(layers) * variant["solo_ffn_us_per_layer"]
    loss = service["lost_service"]
    if not 0 < loss < 1:
        raise ValueError("need a positive bounded service loss")
    lo, hi = overlap_limits(layers, g["joint"]["decode_end_ticks"], g["decode_us"], f)
    # The frozen FFN progress law is 1 when alone and 1-loss under overlap.
    # Hence C = F - loss*O. Test consistency with the measured F, do not
    # replace the predicted timeline with a measured one in either policy.
    q = HALF_UNIT_US
    min_error, max_error = f-q-c-loss*hi, f+q-c-loss*lo
    return dict(kernel=record["kernel"],
                critical_worker="prefill" if record["prefill_end_us"] > record["decode_end_us"] else "decode",
                roi_actual_minus_predicted_us=round(record["roi_us"]-record["predicted_roi_us"], 6),
                observed_ffn_us=f, frozen_solo_ffn_us=round(c, 6), frozen_loss=loss,
                feasible_overlap_outer_bounds_us=[round(lo, 6), round(hi, 6)],
                required_overlap_us=round((f-c)/loss, 6),
                ffn_actual_minus_model_bounds_us=[round(min_error, 6), round(max_error, 6)],
                consistent_with_fixed_service=min_error <= 0 <= max_error)


def diagnose(transfer, plan):
    if not transfer["matched_work"] or transfer["budget_us"]:
        raise ValueError("diagnostic applies to the matched unbounded transfer only")
    rows = transfer["measured"]
    by_policy = {name: inspect(r, plan["variants"][r["kernel"]]) for name, r in rows.items()}
    j, s = rows["joint"], rows["sequential"]
    def delta(field, guest=False):
        a, b = (j["guest"], s["guest"]) if guest else (j, s)
        return round(a[field]-b[field], 6)
    pre, ffn = delta("prefill_us", True), delta("ffn_us", True)
    total, selector = delta("roi_us"), delta("selector_us")
    components = dict(ffn=ffn, remaining_prefill=round(pre-ffn, 6), selection=selector,
                      remaining_window=round(total-pre-selector, 6))
    if not isclose(sum(components.values()), -transfer["net_us_saved"], abs_tol=1e-6):
        raise ValueError("interval accounting failed")
    return dict(scope="post hoc timing identity, no tuning or new measurements",
                freeze_sha256=transfer["freeze_sha256"], policies=by_policy,
                joint_minus_sequential_us=dict(
                    total=total, additive_components=components,
                    decode_end=delta("decode_end_us"), prefill_end=delta("prefill_end_us"),
                    barrier_already_in_prefill=delta("barrier_us", True),
                    layer_end=[round(a[-1]-b[-1], 6) for a, b in
                               zip(j["guest"]["p_layers_us"], s["guest"]["p_layers_us"], strict=True)]))


if __name__ == "__main__":
    inputs = [json.loads((RESULTS/(key+".json")).read_text()) for key in ("transfer", "explain")]
    print(json.dumps(diagnose(*inputs), indent=2, allow_nan=False))
