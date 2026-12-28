"""Match retained P8 tensor objects and IR to captured per-core ROI counts. Never launch a guest."""
import argparse
import json
from pathlib import Path
import re

import p8_capture as cap
import p8_verify
from ace_compiler.framework import digest, read, require
from ace_compiler.prefill import execution_grid, hybrid_tensor_plan
from ace_compiler.stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from ace_compiler.tensor_audit import predict_instructions, read_roi_counters
from ace_compiler.tensor_link import verify_linked_projections
from ace_compiler.tensor_schedule import verify_tensor_lowering


def retained(root):
    """Compact historical archives retain receipts, MLIR and objects but omit the linked ELF."""
    f = read(root / "fixture.json")
    require(re.fullmatch(r"experiment-[0-9a-f]{24}", f["exp"]), "invalid experiment name")
    bundle = root / f["exp"] / ("bundle_" + cap.fx.BUNDLE)
    hashes = f["files"]

    def fixture_hash(name):
        return hashes[(bundle / name).relative_to(root).as_posix()]

    require(digest(bundle / "receipt.json") == fixture_hash("receipt.json"), "changed driver receipt")
    receipt = read(bundle / "receipt.json")
    inputs, bound = receipt["inputs"], receipt["sha256"]
    require(inputs["config"] == hashes[f["exp"] + "/model.json"]
            and bound[cap.fx.ELF] == fixture_hash(cap.fx.ELF), "inconsistent driver identity")
    for name in ("plan.json", "manifest.json"):
        require(digest(bundle / name) == bound[name] == fixture_hash(name), f"changed {name}")
    plan, manifest = read(bundle / "plan.json"), read(bundle / "manifest.json")
    require(plan["tensor"] == hybrid_tensor_plan(f["cfg"], 4, 8)
            and plan["placement"]["policy"] == "shared" and manifest["source"] == "zero-timing"
            and manifest["sha256"]["plan.json"] == bound["plan.json"], "unexpected P8 tensor plan")
    spec = plan.get("tensor_auto_plan")
    receipt_v = manifest.get("tensor_lowering_version")
    if receipt_v is not None:
        # Current fixtures carry the full compiler receipt. Require the complete bundle here.
        cap.fx.load(root)
        verify_linked_projections(bundle, [bundle / cap.fx.ELF])
    else:
        require("tensor_lowering" not in plan and (spec is None or spec.get("version") in (1, 2)),
                "missing tensor lowering receipt")
    variants = {}
    for m in BUCKET_ROWS:
        for suffix in (".o", ".opt.mlir"):
            path = bundle / f"tensor_m{m}{suffix}"
            require(digest(path) == bound[path.name], f"changed {path.name}")
        ir = bundle / f"tensor_m{m}.opt.mlir"
        require(bound[ir.name] == plan["stage_profile"]["mlir_sha256_by_local_m"][str(m)],
                "MLIR and stage profile disagree")
        variants[m] = ir.read_text(encoding="utf-8")
    align = plan.get("tensor_lowering", {}).get("apack_alignment_bytes") == 64
    build = inputs["build"]
    require(build.get("tensor_n_block") == plan.get("tensor_n_block")
            and build.get("tensor_prefer_single_k", False) is plan.get("tensor_prefer_single_k", False)
            and build.get("tensor_group_panels", False) is ("tensor_panel32_groups" in plan)
            and build.get("tensor_align_apack", False) is align, "P8 flags disagree with the plan")
    mode = build.get("tensor_auto_plan", False)
    require(("auto" if mode is True else mode) == (spec["mode"] if spec else False),
            "P8 automatic schedule mode differs from driver receipt")
    verify_tensor_lowering(f["cfg"], plan, 4, 8, variants, auto_spec=spec, align_apack=align)
    kernels = {m: parse_mlir_access_profiles(ir, require_movement=True, include_fused=True) for m, ir in variants.items()}
    return f, plan, kernels, build, bound[cap.fx.ELF]


def verify_window(root, capture, retained_build):
    f, plan, kernels, build, elf = retained_build
    inputs = read(capture / "receipt.json")["inputs"]
    case, arm = inputs["case"], inputs["arm"]
    record = cap.receipt(capture, cap.identity(root, f, case, arm))
    row = p8_verify.verify(capture, case, arm, f["cfg"], f["window"], f["mem_gib"])
    layout = dict(tensor_parallel=4, ffn_tensor_parallel=8, prefill_threads=8, tail_tiles=True)
    grid = execution_grid(layout, case["valid"], case["p_layers"])
    begin = case["p_start"]
    epoch = dict(prefill=arm != "decode", layer_begin=begin, layer_end=begin + case["p_layers"],
                 prefill_dispatch=grid)
    prediction = predict_instructions(f["cfg"], plan, kernels, [epoch], 9)
    observed = read_roi_counters(capture / "stats.txt", 9)
    require(observed == prediction["per_core"], f"ACE instruction counts disagree for {capture}")
    return dict(case=case["case"], arm=arm, valid=case["valid"], build=build,
                prefill_layers=case["p_layers"] if arm != "decode" else 0,
                fixture_sha256=inputs["fixture"], stats_sha256=record["sha256"]["stats.txt"],
                driver_sha256_from_receipt=elf, predicted=prediction["totals"], observed=observed,
                commands=row["commands"], pim_macs=row["macs"])


def audit(fixtures, captures):
    index = {}
    for path in fixtures.rglob("fixture.json"):
        key = digest(path)
        require(key not in index, f"duplicate fixture {path}")
        index[key] = path.parent
    retained_builds, rows, seen = {}, [], set()
    for stats in sorted(captures.rglob("stats.txt")):
        folder = stats.parent
        key = read(folder / "receipt.json")["inputs"]["fixture"]
        require(key in index, f"no fixture for {folder}")
        if key not in retained_builds:
            retained_builds[key] = retained(index[key])
        row = verify_window(index[key], folder, retained_builds[key])
        require(row["stats_sha256"] not in seen, "duplicate ROI statistics")
        seen.add(row["stats_sha256"])
        rows.append(row)
    require(rows, "no retained P8 captures")
    return dict(scope="P8 body ROI, TP4/FFN8, receipt-bound instructions, no timing comparison",
                fixtures=len(retained_builds), captures=len(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path, help="tree containing P8 fixture.json files")
    parser.add_argument("--captures", required=True, type=Path, help="tree of completed P8 capture directories")
    args = parser.parse_args()
    print(json.dumps(audit(args.fixtures, args.captures), indent=2))
