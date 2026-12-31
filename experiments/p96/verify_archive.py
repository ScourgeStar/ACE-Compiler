#!/usr/bin/env python3
"""Reconstruct the P96 paper-facing numbers from a pinned local archive.

Python >=3.11. No binaries or Python files from the archive are executed.
Optional --numerics runs the NumPy references from this checkout.
"""
import argparse
import hashlib
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/p94")]
from ace_compiler.framework import digest, read, require
from ace_compiler.graph import execution_from_result
from ace_compiler.target_binding import verify_p95_gem5_run
from ace_compiler.tensor_audit import verify_tensor
from ace_compiler.weights import prepare_weights
from compare_same_hardware import compare
import cache_crossover
import verify_model
import verify_pipeline


def restore_synthetic(bundle):
    """A deterministic weight stream is smaller to regenerate than to distribute."""
    manifest = read(bundle / "manifest.json")
    require(manifest["source"] == "synthetic", "Only deterministic fixtures may be regenerated")
    path = bundle / "weights.bin"
    if not path.exists():
        prepare_weights(read(bundle / "config.json"), None, path)
    require(digest(path) == manifest["sha256"][path.name], "Synthetic weight fingerprint changed")


def check_models(data, results, *, numerics=False):
    locked = data / "locked"
    dual = verify_pipeline.inspect(locked, data / "validation", data / "pipeline")
    require(dual == read(data / "pipeline/pipeline.json") == read(results / "pipeline.json"),
            "Dual-target lowering does not match recorded build")
    for name in ("nonzero", "qwen_layer"):
        folder = data / name
        restore_synthetic(folder / "bundle")
        saved = read(folder / "verification.json")
        require(saved == read(results / f"{name}.json"), f"Published {name} receipt changed")
        exceptions = {} if numerics and name == "nonzero" else None
        actual = verify_model.inspect(folder, locked / "bundle_frozen", layer=name == "qwen_layer",
                                      simulate=name == "nonzero", recheck=numerics, discrepancies=exceptions)
        if exceptions is not None:
            require(exceptions == read(results / "kv_rounding.json") and
                    all(r["actual"] == r["tp8"] and r["bf16_steps"] == 1
                        for rows in exceptions.values() for r in rows),
                    "Unsharded exceptions differ from the element-wise comparison")
            print("Verified 7 single-step BF16 differences in K, including 2 in the O3 subset")
        if not numerics:
            for case in ("forced", "sim"):
                if case in saved:
                    saved[case].pop("reductions")
        require(actual == saved, f"{name} execution does not match its saved result")
    stream = data / "streams"
    bundle = stream / "bundle"
    restore_synthetic(bundle)
    tokens = []
    for mode in ("run", "replay", "live"):
        path = stream / mode / "result.json"
        if mode != "live":
            verify_tensor(bundle, path)
        execution_from_result(bundle, path)
        tokens.append([r["token_ids"] for r in read(path)["requests"]])
    require(tokens[0] == tokens[1] == tokens[2], "Live, replay and regular executions differ")
    print("Matched both cache policies, linked kernels, 9 SDE records and the frozen guest")
    print("Matched nonzero serial/cross captures, gem5 per-core counters and replay/live tokens")
    print("NumPy references recomputed" if numerics else "NumPy reference receipts checked (use --numerics to rerun)")


def check_controls(data):
    locked = data / "locked"
    negatives = read(data / "logs/negative.json")
    expected_failures = {"empty", "missing_one", "same_plan_wrong_guest", "different_plan",
                         "shape_conflict", "kv_counter_conflict", "launch_conflict"}
    require(negatives.get("all") == {"accepted": True, "checks": 15} and
            negatives.get("matched") == {"accepted": True, "checks": 1} and
            set(negatives) == expected_failures | {"all", "matched"} and
            all(negatives[k]["accepted"] is False for k in expected_failures),
            "Incomplete archive controls")
    # Reproduce the original false positive on real files, without editing any capture.
    case = read(locked / "eval_cases.json")[6]
    run = locked / "eval_runs" / f"06_{case['name']}"
    alt = data / "validation/bundle_init"
    require(digest(alt / "compiler_plan.json") == digest(locked / "bundle_frozen/compiler_plan.json")
            and digest(alt / "ace-p94-gem5") != case["guest_sha256"],
            "Need two different guests with the same compiler plan")
    try:
        verify_p95_gem5_run(alt, run)
    except ValueError as exc:
        require("Case guest SHA-256 mismatch" in str(exc), "Unexpected rejection reason")
    else:
        raise ValueError("Wrong executable accepted for the evaluated plan")
    print("Matched seven negative controls and rejected a second executable with the same plan")


def check_timing(data, results, manifest):
    comparison = compare(data / "locked", data / "controls")
    require(comparison == read(results / "same_hardware.json"), "Timing reconstruction differs")
    require(digest(data / "sim/se_ace_pim.py") == comparison["frozen_se_script_sha256"] ==
            manifest["se_script_sha256"] and digest(data / "sim/gem5.fast") ==
            comparison["frozen_gem5_sha256"] == manifest["gem5_sha256"] and
            comparison["frozen_guest_sha256"] == read(results / "pipeline.json")["rebuilt_frozen"]["ace-p94-gem5"],
            "The measured executable chain differs from the rebuilt one")
    require(comparison["policy_suite"]["results"][0]["gem5_sha256"] ==
            read(results / "nonzero.json")["sim"]["simulator_sha256"], "Functional and timing simulators differ")
    crossover = cache_crossover.collect(data / "cache", data / "locked")
    require(crossover == read(results / "cache_crossover.json") == read(data / "cache/crossover.json"),
            "M64 mechanism comparison differs")
    pipeline = read(results / "pipeline.json")
    require(hashlib.sha256((data / "cache/full.bin").read_bytes()[8:]).hexdigest() ==
            pipeline["sde"]["nonzero_payloads"]["64"]["payload_sha256"],
            "M64 cache and transfer probes do not share the same nonzero result")
    for key, policy in cache_crossover.TARGET.items():
        require(digest(data / "cache" / key / "tensor_m64.o") == pipeline[policy]["matched"]["tensor_m64.o"],
                "The cache comparison does not use the kernel generated by the ordinary model build")
    require(all(r["machine_sha256"] == comparison["machine_sha256"] for r in crossover["cells"]
                if r["hardware"] == cache_crossover.DEFAULT_POLICY),
            "Streaming policy hardware differs between the M64 and concurrent windows")
    for policy, record in crossover["comparison"].items():
        print(f"M64 {policy}   observed faster kernel {record['observed_faster']}")
    for name, suite in manifest["tests"].items():
        log = (data / "logs" / name).read_text(encoding="utf-8")
        runs = re.findall(r"^Ran (\d+) tests? in .*", log, re.M)
        skips = re.findall(r"^OK \(skipped=(\d+)\)$", log, re.M)
        require(runs == [str(suite["discovered"])] and skips == [str(suite["skipped"])] and
                suite["passed"] + suite["skipped"] == suite["discovered"], f"Test log differs for {name}")
    for row in comparison["rows"]:
        print(f"M{row['rows']}  B0 {row['b0_ticks']/1e9:.7f} ms  "
              f"Fixed_QoS0 {row['fixed_qos0_ticks']/1e9:.7f} ms  "
              f"saved {row['software_saved_pct']:.4f}%")
    print(f"Three-window time reduction {comparison['totals']['software_saved_pct']:.6f}%")
    for label, ticks in comparison["policy_suite"]["suite_totals"]["roi_ticks"].items():
        print(f"Four windows  {label}  {ticks/1e9:.7f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--numerics", action="store_true", help="Recompute TP8 and unsharded NumPy checks")
    args = parser.parse_args()
    results = Path(__file__).resolve().parent / "results"
    manifest = read(results / "archive.json")
    require(args.archive.stat().st_size == manifest["archive_bytes"] and
            digest(args.archive) == manifest["sha256"], "Incorrect or incomplete P96 archive")
    with TemporaryDirectory() as tmp:
        data = Path(tmp)
        with ZipFile(args.archive) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)) == manifest["members"], "Unexpected archive inventory")
            for name in names:
                require((data / name).resolve().is_relative_to(data) and "\\" not in name and ":" not in name,
                        "Invalid evidence path")
            archive.extractall(data)
        check_models(data, results, numerics=args.numerics)
        for key, path in (("timing", "logs/release_rev"), ("model", "logs/implementation_rev"),
                          ("cache", "cache/revision.txt")):
            require((data / path).read_text().strip() == manifest[key + "_revision"],
                    f"Incorrect {key} revision")
        check_controls(data)
        check_timing(data, results, manifest)
    print("P96 archive verified")


if __name__ == "__main__":
    main()
