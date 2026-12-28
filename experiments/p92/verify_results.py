"""Verify the portable P92 tables, or rebuild them from a trusted raw archive."""
import argparse
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
import tempfile

from ace_compiler.framework import ROOT, SE, digest, read, require
from ace_compiler.joint import CALIBRATION, KERNELS, MODES, budget_ranges, explain, linked_pair, probe
from ace_compiler.weights import prepare_weights
from collect import collect, compare
from diagnose import diagnose
from inputs import generate
from replay_controls import replay
from transfer import BUDGET, HERE, MAPPING, POLICY, WINDOW, arguments
from verify_stage1 import check_cases, verify

FROZEN = HERE/"frozen"
RESULTS = HERE/"results"


def check_calibration(frozen, cases, objects, plan):
    calib = read(CALIBRATION)
    require(plan["calibration_sha256"] == digest(CALIBRATION) and
            frozen["ace_opt_sha256"] == cases["ace_opt_sha256"] and
            frozen["bundle_sha256"] == objects["bundle_sha256"], "different artifacts")
    for tag, key in zip(KERNELS, ("tf_linked", "linked"), strict=True):
        records = [frozen["driver"]["linked"][tag], cases["linked"][tag], objects[key]]
        expected = {f"tensor_m{m}.o": c["text_sha256"] for m, c in calib["kernels"][tag].items()}
        for r in records:
            require(r["text_sha256"] == expected and r["functions_per_binary"] == 27 and
                    r["callback_sites_per_binary"] == 78, "unmatched code " + tag)
        for c in calib["kernels"][tag].values():
            require(isclose(c["lost_service"], (c["shared_us"]-c["solo_us"])/c["overlap_us"]),
                    "wrong service coefficient")
        v = plan["variants"][tag]
        service = v["ffn_service"]
        row = calib["kernels"][tag]["16"]
        require(v["window_instructions"] == frozen["expected"]["ace"]["totals"] and
                service["rows"] == 16 and all(service[k] == row[k] for k in
                                               ("text_sha256", "work_per_us", "lost_service")) and
                isclose(v["stage_work_per_layer"]["ffn"]["time_work"] / service["work_per_us"],
                        v["solo_ffn_us_per_layer"]) and
                isclose(v["solo_ffn_us_per_layer"], row["solo_us"]),
                "work in the explained window differs from the freeze")
        functional, record = frozen["functional"][tag.lower()], cases["cases"]["e0-"+tag.lower()]
        require(record["output_sha256"] == functional["output_sha256"] and
                record["requests_sha256"] == functional["requests_sha256"] and
                record["result_sha256"] == functional["audit"]["result_sha256"] and
                record["verification"]["serial_capture_equal"] and
                record["verification"]["split"] == functional["reference"] and
                record["verification"]["unsplit"] == functional["unsplit"], "functional record changed")
    check_cases(cases["cases"])
    tf, tfp = (calib["kernels"][tag] for tag in KERNELS)
    loss = sum(tfp[m]["active_decode_us"] - tf[m]["active_decode_us"] for m in tf)
    require(isclose(loss / sum(c["overlap_us"] for c in tfp.values()), calib["pipeline_decode_loss"]),
            "Decode coefficient changed")
    c = cases["config"]
    d, f, kv = c["hidden_size"], c["intermediate_size"], c["num_key_value_heads"]*c["head_dim"]
    per_row = (d + 2*kv + 4*d + 2*f + 8*d) + (d + 2*kv + 2*f)
    require(objects["elements_per_m"] == {str(m): 2*m*per_row for m in (16, 32, 64)}
            and objects["exact_elements"] == sum(objects["elements_per_m"].values())
            and objects["probe_source"] == digest(ROOT/"tests/framework/test_tensor_kernels.c")
            and objects["scheduler_source"] == digest(ROOT/"runtime/ace_scheduler.c"),
            "incomplete projection probe")


def check_controls(folder, data):
    groups = data["records"]
    require(len(groups) == 10 and [r["index"] for g in groups for r in g["controls"]] ==
            [j for i in range(31, 37) for j in (i, i+6)] +
            [i+j for i in (46, 54, 58, 62) for j in range(3)], "unexpected P91 archive selection")
    for g in groups:
        rows = g["controls"]
        w = rows[0]["window"]
        require(all(x["window"] == w for x in rows), "mixed controls")
        for policy in POLICY:
            q = probe(folder, policy, [w])[0]
            def key(p):
                return KERNELS[p["kernel"]], MODES[p["mode"]] if w["batch"] else "solo"
            options = {key(p): p for p in q["options"]}
            observed = {(x["kernel"], x["mode"]): x for x in rows}
            k = key(q["selected"])
            require(g[policy] == dict(kernel=k[0], mode=k[1], observed_control=observed.get(k, {}).get("index")),
                    "wrong policy result on an existing control")
            for k, x in observed.items():
                require(isclose(options[k]["roi_us"], x["pred_roi_us"]) and
                        isclose(options[k]["decode_us"], x["pred_decode_us"]), "control prediction changed")
        pred = min(rows, key=lambda x: x["pred_roi_us"])
        best = min(rows, key=lambda x: x["roi_us"])
        require(best["index"] == g["fastest_observed_index"] and
                pred["index"] == g["fastest_predicted_among_observed_index"] and
                g["prediction_regret_us_within_controls"] == pred["roi_us"]-best["roi_us"],
                "incorrect control comparison")


def portable():
    frozen = read(FROZEN/"freeze.json")
    plan, cases, objects, controls, measured = (read(RESULTS/(k+".json")) for k in
        ("explain", "7b_nonzero_correctness", "objects", "controls", "transfer"))
    require(frozen["protocol_sha256"] == digest(HERE/"PROTOCOL.md") and
            frozen["script_sha256"] == digest(HERE/"transfer.py") and frozen["se_sha256"] == digest(SE)
            and frozen["mapping"] == MAPPING and frozen["args"] == {p: arguments(p) for p in POLICY}
            and frozen["catalog"] == plan["catalog_sha256"] == controls["catalog"]
            and frozen["transfer"] == plan["inputs"] == WINDOW and frozen["protection_check"] == BUDGET,
            "different experiment or protocol")
    env = read(RESULTS/"environment.json")
    validation = read(RESULTS/"validation.json")
    rebuilt = validation["clean_rebuild"]
    require(rebuilt["matching_o3_driver_sha256"] == frozen["driver"]["guest_sha256"] and
            rebuilt["matching_case_journals"] == len(cases["cases"]) and
            rebuilt["matching_exact_element_count"] == objects["exact_elements"],
            "rebuild and original experiments differ")
    require(env["source_commit"] == frozen["source_commit"]
            and env["sha256"]["ace_opt"] == frozen["ace_opt_sha256"]
            and env["sha256"]["transfer"] == frozen["script_sha256"]
            and env["sha256"]["protocol"] == frozen["protocol_sha256"]
            and env["sha256"]["se_ace_pim"] == frozen["se_sha256"]
            and env["sha256"]["freeze"] == digest(FROZEN/"freeze.json")
            and env["sha256"]["guest"] == frozen["driver"]["guest_sha256"]
            and env["sha256"]["gem5_fast"] == frozen["simulator_sha256"]
            and env["sha256"]["calibration"] == digest(CALIBRATION), "wrong environment identity")
    check_calibration(frozen, cases, objects, plan)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        subprocess.run(["gcc", "-std=c11", "-O2", "-ffp-contract=off", "-I", ROOT/"include",
                        "-I", FROZEN, ROOT/"tools/ace-run/joint_probe.c", "-o", folder/"ace-joint-probe"],
                       check=True)
        for policy in POLICY:
            scores = probe(folder, policy, [WINDOW, BUDGET])
            require(scores == frozen["predictions"][policy], "new decision or model coefficients")
            require(budget_ranges(folder, policy, WINDOW, scores[0]["options"]) ==
                    plan["predicted_budget_ranges"][policy], "inconsistent budget intervals")
            p, label = scores[0]["selected"], plan["decisions"][policy]
            require((KERNELS[p["kernel"]], MODES[p["mode"]], p["roi_us"], p["decode_us"]) ==
                    (label["kernel"], label["mode"], label["predicted_roi_us"], label["predicted_decode_us"]),
                    "model and explanation disagree")
        check_controls(folder, controls)
    require(measured == compare(frozen, digest(FROZEN/"freeze.json"), measured["measured"]),
            "comparison cannot be reproduced")
    diagnostic = diagnose(measured, plan)
    require(diagnostic == read(RESULTS/"diagnosis.json"), "FFN time accounting changed")
    return dict(freeze=digest(FROZEN/"freeze.json"), exact_projection_elements=objects["exact_elements"],
                functional_cases=len(cases["cases"]), prior_windows=len(controls["records"]),
                measured_roi_us={k: m["roi_us"] for k, m in measured["measured"].items()},
                roi_reduction_pct=measured["roi_reduction_pct"],
                decode_completion_reduction_pct=measured["decode_completion_reduction_pct"],
                transfer_improved=measured["transfer_improved"],
                ffn_consistent_with_fixed_service={p: v["consistent_with_fixed_service"]
                                                   for p, v in diagnostic["policies"].items()})


def raw(root):
    """Re-read the original binaries and first ROI dumps without running SDE or gem5."""
    sys.path.insert(0, str(ROOT/"tests/framework"))
    from check_tensor_objects import check
    timing, o3 = root/"t02", root/"o3"
    frozen = read(FROZEN/"freeze.json")
    verification = root/"verification"
    validation = read(RESULTS/"validation.json")
    for name, expected in validation["local_verification_sha256"].items():
        require(digest(verification/name) == expected, "verification record changed: " + name)
    require(digest(verification/"rebuilt/qwen7b-tp-gem5") == frozen["driver"]["guest_sha256"],
            "timed driver not reproduced")
    require(digest(o3/"freeze.json") == digest(FROZEN/"freeze.json") and
            digest(timing/"manifest.json") == frozen["bundle_sha256"] and
            linked_pair(timing, [o3/"qwen7b-tp-gem5"]) == frozen["driver"]["linked"],
            "wrong timing program")
    for path in ("joint_catalog.h", "stage_profile.h", "tf/stage_profile.h"):
        require(digest(timing/path) == digest(FROZEN/path), "changed compiler output " + path)
    require(check(timing, root/"objects", audit=True) == read(RESULTS/"objects.json"), "projection probe")
    require(explain(timing, 13, 64, 4, 28, [1024, 1536]) == read(RESULTS/"explain.json"), "explanation")
    require(replay(timing, root/"p91") == read(RESULTS/"controls.json"), "control reproduction")
    require(collect(o3) == read(RESULTS/"transfer.json"), "raw ROI records")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        generate(tmp/"inputs")
        for path in (tmp/"inputs").iterdir():
            require(read(path) == read(root/"inputs"/path.name), "changed synthetic input")
        nz = root/"nz01"
        if not (nz/"weights.bin").exists():
            # The portable archive omits the 449 MiB deterministic synthetic weights.
            # Leave the archive untouched and verify the regenerated digest in open_bundle.
            copy = tmp/"nonzero"
            copy.mkdir()
            for path in nz.iterdir():
                (copy/path.name).symlink_to(path.resolve())
            prepare_weights(read(copy/"config.json"), None, copy/"weights.bin")
            nz = copy
        require(verify(root, nz, timing) == read(RESULTS/"7b_nonzero_correctness.json"), "raw queue records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="trusted extracted archive with original Linux executables")
    args = ap.parse_args()
    summary = portable()
    if args.raw:
        raw(args.raw.resolve())
    print(json.dumps(dict(summary, raw_checked=bool(args.raw)), indent=2, allow_nan=False))
