"""Re-score existing controls only. No new labels are fitted and no timing is launched."""
import argparse
import json
from pathlib import Path

from ace_compiler.framework import digest, open_bundle, read, require
from ace_compiler.joint import CALIBRATION, KERNELS, MODES, probe
from calibrate import fit


def case(wave, idx):
    path, = (wave/"results").glob(f"{idx:03d}_*.json")
    a = read(path)
    dirs = [d for prefix in ("runs", "runs_6h") if
            (d := wave/prefix/path.stem).joinpath("summary.json").is_file()
            and read(d/"summary.json")["roi_us"] == a["roi_us"]]
    require(len(dirs) == 1, "ambiguous P91 case")
    s = read(dirs[0]/"summary.json")
    require(a["pim_quantum_divisor"] == s["pim_quantum_divisor"] == 8 and
            a["l2_kib"] == 512 and a["refresh_deadline_misses"] == 0 and
            a["guest_args"] == s["guest_args"] and s["num_cores"] == 9 and
            s["private_l2"] and s["pim_cacheable_io"], "P91 configuration drift")
    args = a["guest_args"]
    solo = args[0] == "preonly"
    require(solo or args[0] in ("serial0", "cross00"), "use fixed controls only")
    mode = 0 if args[0] != "cross00" else 1 + int(args[10])
    before = list(map(int, args[14].split(","))) if not solo else []
    window = dict(rows=int(args[1]), pos=int(args[4]), p_layers=int(args[12]),
                  d_layers=0 if solo else int(args[13]), batch=len(before),
                  kv_sum=sum(before)+len(before), budget_us=0)
    kernel = KERNELS.index(a["bundle"].removeprefix("b28l_"))
    return dict(index=idx, kernel=KERNELS[kernel], mode="solo" if solo else MODES[mode],
                window=window, roi_us=a["roi_us"], worker_service_us=round(a["decode_ms"]*1000, 6),
                summary_sha256=digest(dirs[0]/"summary.json")), (kernel, mode)


def replay(bundle, wave):
    _, plan, _ = open_bundle(bundle)
    require(fit(wave) == read(CALIBRATION) and plan["joint_prefill"]["calibration_sha256"] ==
            digest(CALIBRATION), "calibration was changed")
    # Only 031-042 enter the service terms. 046-065 include prior fixed-action
    # controls for TFP alone. Do not impute an unobserved TF or immediate timing.
    sets = [[i, i+6] for i in range(31, 37)]
    sets += [[start, start+1, start+2] for start in (46, 54, 58, 62)]
    out = []
    for indices in sets:
        rows, keys = zip(*(case(wave, i) for i in indices))
        w = rows[0]["window"]
        require(all(r["window"] == w for r in rows), "mixed controls")
        joint = probe(bundle, "joint", [w])[0]
        seq = probe(bundle, "sequential", [w])[0]
        scores = {(p["kernel"], p["mode"]): p for p in joint["options"]}
        for r, key in zip(rows, keys, strict=True):
            r["pred_roi_us"] = scores[key]["roi_us"]
            r["pred_decode_us"] = scores[key]["decode_us"]
        def label(d):
            p = d["selected"]
            k = (p["kernel"], p["mode"])
            return dict(kernel=KERNELS[k[0]], mode=MODES[k[1]] if w["batch"] else "solo",
                        observed_control=indices[keys.index(k)] if k in keys else None)
        fastest = min(rows, key=lambda r: r["roi_us"])
        predicted = min(rows, key=lambda r: r["pred_roi_us"])
        out.append(dict(scope="in_sample" if indices[0] < 37 else "prior_TFP_only",
                        joint=label(joint), sequential=label(seq), controls=list(rows),
                        fastest_observed_index=fastest["index"],
                        fastest_predicted_among_observed_index=predicted["index"],
                        prediction_regret_us_within_controls=predicted["roi_us"]-fastest["roi_us"]))
    return dict(scope="retrospective fixed controls, no timed P92 policy effect",
                catalog=plan["joint_prefill"]["sha256"], records=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("wave", type=Path)
    a = ap.parse_args()
    print(json.dumps(replay(a.bundle, a.wave), indent=2, allow_nan=False))
