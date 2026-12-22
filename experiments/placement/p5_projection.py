"""Reproduce the 53-anchor projection or restore its exact delta against P4 v2."""
import argparse
import hashlib
import json
from pathlib import Path

import p4_qwen7b_azure_eval as replay
from ace_compiler.deployment import shape_costs
from ace_compiler.framework import digest, read, require
from p5_pair_audit import save

HERE = Path(__file__).resolve().parent
BASE = HERE/"p4_qwen7b_azure_projection_v2.json"
STANDALONE = HERE/"p4_7b_shape_calibration.json"
PAIRS = HERE/"p5_7b_pairs.json"
DELTA = HERE/"p5_projection_delta.json"


def encoded_hash(obj):
    return hashlib.sha256((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode()).hexdigest()


def combined():
    rows = read(STANDALONE) + read(PAIRS)
    shape_costs(rows)
    return rows


def difference(base, new):
    require(base.keys() == new.keys(), "projection schema changed")
    return {k: v for k, v in new.items() if v != base[k]}


def patch(path):
    old, new = read(BASE), read(path)
    require(new["kind"] == "analytical_projection" and len(new["runs"]) == 576
            and new["sources"]["calibration_sha256"] == encoded_hash(combined()), "wrong projection")
    require(difference(old["sources"], new["sources"]).keys() == {"calibration_sha256"}
            and set(difference(old, new)) == {"calibration", "sources", "runs"},
            "unexpected change to code, workload, assumptions or capacity")
    anchors = {k: difference(old["calibration"][k], v) for k, v in new["calibration"].items()
               if v != old["calibration"][k]}
    changes = {}
    for i, (left, right) in enumerate(zip(old["runs"], new["runs"], strict=True)):
        if left == right:
            continue
        require(all(left[k] == right[k] for k in ("trace", "mem_gib", "dram", "system", "slots",
                "offered_rps", "completed", "total", "oom", "decode_steps", "prefill_chunks")),
                "unmatched projection scenarios")
        require(right["system"] in anchors, "timing changed without a new calibration")
        changes[str(i)] = difference(left, right)
    return dict(kind="analytical_projection_delta", version=1, base_sha256=digest(BASE),
                combined_sha256=new["sources"]["calibration_sha256"], projection_sha256=digest(path),
                total=len(new["runs"]), calibration=anchors, runs=changes)


def restore(delta):
    require(delta["kind"] == "analytical_projection_delta" and delta["version"] == 1
            and delta["base_sha256"] == digest(BASE) and delta["combined_sha256"] == encoded_hash(combined()),
            "wrong projection input digest")
    report = read(BASE)
    report["sources"]["calibration_sha256"] = delta["combined_sha256"]
    for k, updates in delta["calibration"].items():
        report["calibration"][k].update(updates)
    for i, updates in delta["runs"].items():
        report["runs"][int(i)].update(updates)
    require(len(report["runs"]) == delta["total"] and encoded_hash(report) == delta["projection_sha256"],
            "projection digest mismatch")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    ap.add_argument("--rerun", action="store_true", help="also recompute all scenarios on Linux")
    ns = ap.parse_args()
    delta = read(DELTA)
    projection = restore(delta)
    ns.out.mkdir(parents=True, exist_ok=False)
    save(ns.out/"combined.json", combined())
    save(ns.out/"projection.json", projection)
    if ns.rerun:
        replay.main(["--calibration-json", str(ns.out/"combined.json"), "--out", str(ns.out/"rerun.json")])
        require(patch(ns.out/"rerun.json") == delta, "rerun differs from archive")
    print(f"Restored {len(projection['runs'])} scenarios, {len(delta['runs'])} differ from P4 v2")


if __name__ == "__main__":
    main()
