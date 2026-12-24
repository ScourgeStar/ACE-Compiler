"""Freeze P7.1 body-only predictions, then score complete P8 O3 comparisons.

python3 -B experiments/placement/p8_analysis.py --check
python3 -B experiments/placement/p8_analysis.py --rows INPUT.json --out REPORT.json

The caller audits the simulator, ELF, run receipts and equal-work counters.
This module consumes at most one observed ROI per case and arm, in microseconds.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import p71_service as svc

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "p8_predictions.json"
ARMS = ("prefill", "decode", "serial", "basic", "aware")
CONTRASTS = {"serial_minus_basic": ("serial", "basic"),
             "serial_minus_aware": ("serial", "aware"),
             "basic_minus_aware": ("basic", "aware")}
DELTA = "basic_minus_aware"


def cases():
    """The twelve prospective 4P28D probes and four A-only depth controls."""
    # stage, case, committed prefix, first Prefill layer, valid rows, KV per lane
    design = [
        ("A", "moderate", 448, 0, 64, [1280, 1280]),
        ("A", "long", 960, 0, 64, [4032, 4032]),
        ("B", "no_gate", 64, 0, 64, [1280, 1280]),
        ("B", "threshold", 128, 0, 64, [1280, 1280]),
        ("B", "uniform", 704, 24, 64, [1225, 1225]),
        ("B", "mixed", 704, 24, 64, [1142, 1308]),
        ("B", "one", 704, 0, 64, [1246]),
        ("C", "cross1", 448, 0, 64, [4032, 4032]),
        ("C", "cross2", 960, 0, 64, [1280, 1280]),
        ("C", "tail17", 448, 0, 17, [1280, 1280]),
        ("C", "tail32", 448, 0, 32, [1280, 1280]),
        ("C", "uncovered_b3", 256, 24, 64, [432, 1238, 1118]),
    ]
    result = []
    for p, d in ((4, 28), (2, 2), (2, 14)):
        for stage, name, pos, start, n, lanes in (design if p == 4 else design[:2]):
            case = name if p == 4 else f"{name}_{p}p{d}d"
            result.append(dict(stage=stage, case=case, valid=n, padded_m=32 if n <= 32 else 64,
                               pos=pos, p_start=start, p_layers=p, d_layers=d, groups=1,
                               batch=len(lanes), input_kv=list(lanes), gate=pos >= svc.GATE))
    return result


def predict(spec, model, anchors):
    lanes = spec["input_kv"]
    avg = mean(lanes)
    support, (basic, aware) = svc.match(
        anchors, "same_mb", spec["padded_m"], spec["pos"], spec["batch"], avg,
        uniform=len(set(lanes)) == 1)
    p = round(model.prefill_28l(spec["valid"], spec["pos"])[0] * (spec["p_layers"]/svc.LAYERS))
    d = round(model.decode_28l(spec["batch"], avg)[0] * (spec["d_layers"]/svc.LAYERS))
    roi = dict(prefill=p, decode=d, serial=p+d, basic=p+d-round(min(p, d)*basic),
               aware=p+d-round(min(p, d)*aware))
    return dict(**spec, shape_match_only=support, supported=support != "unsupported",
                efficiency=dict(basic=basic, aware=aware), predicted_ns=roi,
                delta_ns=roi["basic"] - roi["aware"])


def predictions():
    """Use only pre-P8 inputs. Never incorporate a P8 measurement or fit."""
    model, anchors = svc.calibrate()
    paths = [HERE / f"{name}.json" for name in (*svc.INPUTS, "p71_pairs")]
    paths += [Path(m.__file__).resolve() for m in (svc, svc.p6, svc.p7, svc.p7.p3, svc.p7.p4)]
    paths.append(svc.ROOT / "include/ace/Runtime/ace_phase.h")
    return dict(
        version=1, model="P7.1 same_mb, one joint body, integer ns, no head or queue costs",
        scope="A depth checks. B diagnostics. C reserved for one frozen-model evaluation.",
        scoring=["Delta = basic minus aware. Positive favors aware. A predicted tie selects basic.",
                 "Exact shape refers to padded M, position, B and uniform input KV only.",
                 "Unsupported zero savings are a fallback. Exclude these cases from forecast accuracy.",
                 "Report 2P2D guest checks and 2P14D ratio checks separately from the 4P28D targets."],
        sha256_lf={p.relative_to(svc.ROOT).as_posix(): hashlib.sha256(
            p.read_text(encoding="utf-8").encode()).hexdigest() for p in paths},
        cases=[predict(spec, model, anchors) for spec in cases()])


def checked_predictions(path=FROZEN):
    frozen = svc.read(path)
    svc.require(frozen == predictions(), "prediction plan, source hashes or expected times changed")
    return frozen


def save_new(path, value):
    """Create a new archive, never replace a prior prediction or report."""
    data = json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(data)


def sign(value):
    return (value > 0) - (value < 0)


def _comparison(spec, roi, name):
    """Split predicted-minus-observed error at fixed overlap efficiency.

    Measured standalone times enter only the diagnostic counterfactual. The
    reference for serial savings is always the observed serial ROI itself.
    """
    left, right = CONTRASTS[name]
    actual = roi[left] - roi[right]
    result = dict(measured_us=actual, measured_pct=100 * actual / roi[left])
    if not spec["supported"]:
        return result
    ns = spec["predicted_ns"]
    estimated = (ns[left] - ns[right]) / 1000
    eff = spec["efficiency"]
    observed_limit = min(roi["prefill"], roi["decode"])
    # Keep the same per-arm rounding as the original forecast.
    replaced = (round(observed_limit * 1000 * eff[right])
                - round(observed_limit * 1000 * eff.get(left, 0))) / 1000
    return dict(**result, predicted_us=estimated, signed_error_us=estimated - actual,
                abs_error_us=abs(estimated - actual), same_direction=sign(actual) == sign(estimated),
                error_at_least_abs_effect=abs(estimated - actual) >= abs(actual),
                with_measured_standalones_us=replaced, standalone_component_us=estimated - replaced,
                residual_us=replaced - actual)


def _history(spec, roi, archive):
    """Guest consistency check only. Never substitute a missing same-shape arm."""
    key = "M%d_pos%d_B%d_S%d_db1" % (
        spec["padded_m"], spec["pos"], spec["batch"], spec["input_kv"][0])
    old = archive[key]["roi_us"]
    names = dict(basic="cross_legacy", aware="cross_awpim")
    previous = {a: old.get(names.get(a, a)) for a in ARMS}
    return dict(
        key=key, p71_us=previous,
        new_minus_p71_us={a: roi[a]-t if t is not None else None for a, t in previous.items()},
        new_minus_p71_pct={a: 100*(roi[a]-t)/t if t is not None else None for a, t in previous.items()},
        delta_change_us=(roi["basic"]-roi["aware"]) - (previous["basic"]-previous["aware"]))


def _case_report(spec, roi, archive):
    forecasts = {a: value / 1000 for a, value in spec["predicted_ns"].items()}
    contrasts = {k: _comparison(spec, roi, k) for k in CONTRASTS}
    chosen = ("aware" if spec["delta_ns"] > 0 else "basic") if spec["supported"] else None
    result = dict(
        stage=spec["stage"], gate=spec["gate"], shape_match_only=spec["shape_match_only"],
        roi_us=roi, predicted_us=forecasts, contrasts=contrasts,
        arm_signed_error_us={a: forecasts[a]-roi[a] for a in ARMS
                             if spec["supported"] or a in ("prefill", "decode", "serial")},
        serial_minus_standalones_us=roi["serial"] - roi["prefill"] - roi["decode"],
        chosen=chosen, regret_us=roi[chosen]-min(roi["basic"], roi["aware"]) if chosen else None)
    if spec["d_layers"] == 2:
        result["history"] = _history(spec, roi, archive)
    return result


def _aggregate(rows):
    scored = [r for r in rows if r["chosen"]]
    effects = [r["contrasts"][DELTA] for r in scored]
    return dict(
        complete=len(rows), scored=len(scored), support=dict(Counter(r["shape_match_only"] for r in rows)),
        direction_matches=sum(e["same_direction"] for e in effects),
        predicted_ties=sum(e["predicted_us"] == 0 for e in effects),
        measured_ties=sum(e["measured_us"] == 0 for e in effects),
        delta_mae_us=mean(e["abs_error_us"] for e in effects) if effects else None,
        residual_mae_us=mean(abs(e["residual_us"]) for e in effects) if effects else None,
        mean_abs_effect_us=mean(abs(e["measured_us"]) for e in effects) if effects else None,
        max_regret_us=max((r["regret_us"] for r in scored), default=None),
        worst_aware_slowdown_pct=max((max(0., -r["contrasts"][DELTA]["measured_pct"]) for r in rows),
                                     default=None))


def summarize(rows, *, predictions_path=FROZEN):
    """Return diagnostics for completed cases and identify every absent arm.

    Input rows contain case, arm and roi_us. Repeated or invalid arms fail
    closed. Repetitions, if desired, must be scored as separate matched runs.
    """
    frozen = checked_predictions(predictions_path)
    specs = {c["case"]: c for c in frozen["cases"]}
    received = {case: {} for case in specs}
    for row in rows:
        svc.require(isinstance(row, dict), "each ROI must be a record")
        case, arm, value = (row.get(k) for k in ("case", "arm", "roi_us"))
        svc.require(isinstance(case, str) and case in specs and arm in ARMS, "unknown case or arm")
        svc.require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                    f"invalid roi_us for {case} {arm}")
        svc.require(arm not in received[case], f"duplicate {case} {arm}")
        received[case][arm] = value

    archive = svc.read(HERE / "p71_pairs.json")["pairs"]
    completed, missing = {}, {}
    for case, spec in specs.items():
        if len(received[case]) < len(ARMS):
            missing[case] = [a for a in ARMS if a not in received[case]]
        else:
            roi = {a: received[case][a] for a in ARMS}
            completed[case] = _case_report(spec, roi, archive)

    # Keep the two shorter-depth checks separate from the target population.
    stages = {stage: _aggregate([r for k, r in completed.items()
                                 if r["stage"] == stage and specs[k]["d_layers"] == 28])
              for stage in "ABC"}
    controls = {f"2p{d}d": _aggregate([r for k, r in completed.items() if specs[k]["d_layers"] == d])
                for d in (2, 14)}
    # Within-shape, new-guest checks. Never feed these corrections into forecasts.
    depth = {}
    for name in ("moderate", "long"):
        base = f"{name}_2p2d"
        if base not in completed:
            continue
        ref = completed[base]["roi_us"]
        for key in (f"{name}_2p14d", name):
            if key in completed:
                r, spec = completed[key]["roi_us"], specs[key]
                depth[key] = dict(
                    reference=base,
                    prefill_minus_scaled_us=r["prefill"] - ref["prefill"] * spec["p_layers"]/2,
                    decode_minus_scaled_us=r["decode"] - ref["decode"] * spec["d_layers"]/2)

    paired = {}
    for left, right in (("mixed", "uniform"), ("tail17", "tail32"), ("threshold", "no_gate")):
        if left in completed and right in completed:
            x, y = completed[left], completed[right]
            paired[f"{left}_minus_{right}"] = dict(
                roi_us={a: x["roi_us"][a]-y["roi_us"][a] for a in ARMS},
                measured_delta_change_us=x["contrasts"][DELTA]["measured_us"]-y["contrasts"][DELTA]["measured_us"],
                predicted_delta_change_us=(specs[left]["delta_ns"]-specs[right]["delta_ns"])/1000)
    return dict(
        scope="Body-only ROI. Positive basic-minus-aware favors gating. Errors are prediction minus measurement.",
        prediction_sha256_lf=hashlib.sha256(Path(predictions_path).read_text(encoding="utf-8").encode()).hexdigest(),
        complete=not missing, missing=missing, cases=completed, by_stage=stages, controls=controls,
        depth_checks=depth, paired_checks=paired)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path, help="create a new prospective prediction archive")
    mode.add_argument("--check", action="store_true", help="recompute and compare the frozen predictions")
    mode.add_argument("--rows", type=Path, help="JSON list of verified ROI records or object with a rows field")
    ap.add_argument("--out", type=Path, help="new comparison report, default stdout")
    args = ap.parse_args()
    if args.out and not args.rows:
        ap.error("--out requires --rows")
    if args.freeze:
        save_new(args.freeze, predictions())
    elif args.check:
        print(f"{len(checked_predictions()['cases'])} frozen P8 predictions verified")
    else:
        data = svc.read(args.rows)
        data = data.get("rows") if isinstance(data, dict) else data
        svc.require(isinstance(data, list), "expected a list of verified rows")
        result = summarize(data)
        if args.out:
            save_new(args.out, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
