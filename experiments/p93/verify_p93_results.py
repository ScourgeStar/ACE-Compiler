"""Offline integrity audit of frozen P93 calibration, SDE object checks and 4P28D O3 results."""
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.corun_joint import CALIBRATION, KERNELS
from ace_compiler.framework import SE, digest, read, require

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen/freeze.json"
RESULTS = HERE / "results"


def verify():
    calib = read(CALIBRATION)
    frozen = read(FROZEN)
    objects = read(RESULTS / "objects.json")
    evaluation = read(RESULTS / "evaluation.json")

    require(frozen["calibration_sha256"] == evaluation["calibration_sha256"] == digest(CALIBRATION)
            and evaluation["freeze_sha256"] == digest(FROZEN)
            and frozen["catalog"] == evaluation["catalog"]
            and frozen["se_sha256"] == digest(SE)
            and frozen["bundle_sha256"] == objects["bundle_sha256"],
            "P93 artifact digest mismatch")

    for tag, key in zip(KERNELS, ("corun_linked", "linked"), strict=True):
        expected = {f"tensor_m{m}.o": c["text_sha256"] for m, c in calib["kernels"][tag].items()}
        for r in (frozen["driver"]["linked"][tag], objects[key]):
            require(r["text_sha256"] == expected
                    and r["functions_per_binary"] == 27
                    and r["callback_sites_per_binary"] == 78,
                    f"unmatched machine code for {tag}")

    require(objects["probe_source"] == digest(ROOT / "tests/framework/test_corun_kernels.c")
            and objects["scheduler_source"] == digest(ROOT / "runtime/ace_scheduler.c")
            and objects["kernels"] == ["CORUN4", "SOLO8"],
            "incomplete P93 SDE projection probe")

    require(evaluation["matched_matrix_op_per_window"]
            and evaluation["matched_pim_macs"]
            and evaluation["zero_refresh_deadline_misses"]
            and evaluation["all_budgets_met"]
            and len(evaluation["runs"]) == 11,
            "incomplete or invalid P93 O3 evaluation summary")

    for name, run in evaluation["runs"].items():
        pred = frozen["predictions"][name]["selected"]
        require(isclose(run["predicted_roi_us"], pred["roi_us"], rel_tol=1e-10)
                and isclose(run["predicted_decode_us"], pred["decode_us"], rel_tol=1e-10)
                and run["budget_met"] is True,
                f"prediction or budget mismatch in {name}")

    summary = {
        wid: dict(
            sequential_ms=round(c["sequential_roi_us"] / 1e3, 3),
            joint_ms=round(c["joint_roi_us"] / 1e3, 3),
            saved_ms=round(c["net_us_saved"] / 1e3, 3),
            reduction_pct=c["roi_reduction_pct"],
            joint_decode_ms=round(c["joint_decode_end_us"] / 1e3, 3),
            budget_met=c["joint_budget_met"],
        )
        for wid, c in evaluation["comparisons"].items()
    }
    print(json.dumps(dict(freeze_sha256=evaluation["freeze_sha256"],
                          calibration_sha256=evaluation["calibration_sha256"],
                          exact_projection_elements=objects["exact_elements"],
                          o3_runs_verified=len(evaluation["runs"]),
                          windows=summary), indent=2))


if __name__ == "__main__":
    verify()
