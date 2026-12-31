#!/usr/bin/env python3
"""Link ordinary TP8 model bundles to the exact kernels and guest of a locked run.

Use --out for a fresh build or --inspect to recheck its artifacts without a
compiler. Validation can be a separate directory when reusing earlier probes.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import build, digest, open_bundle, read, require, write
from ace_compiler.p94_coopt import DEFAULT_OPT, QWEN7B_CFG, build_p94_variant
from ace_compiler.paired_gqa import DEFAULT_POLICY
from ace_compiler.target_binding import verify_p95_bundle_contract
from ace_compiler.tensor_audit import verify_tensor
from ace_compiler.tensor_schedule import explain_tensor_plan


BUCKETS = (16, 32, 64)
ARTIFACTS = tuple(f"tensor_m{m}.{s}" for m in BUCKETS for s in ("o", "mlir", "opt.mlir"))
PROGRAMS = ("plan.h", "metadata.h", "placement.h", "p94_kernels.h", "compiler_plan.json",
            "ace_nn_ops_avx10.o", *ARTIFACTS, "ace-p94-sde", "ace-p94-gem5", "ace-p94-host")


def match(path, reference):
    value = digest(path)
    require(value == digest(reference), f"Build mismatch between {path} and {reference}")
    return value


def rebuild(work, folder, opt, workers):
    folder.mkdir(parents=True)
    cfg = folder / "qwen7b.json"
    write(cfg, dict(QWEN7B_CFG, model_type="qwen2"))
    for policy in (DEFAULT_POLICY, "lru"):
        build(cfg, None, folder / policy, opt, placement="shared", fast_runtime=True,
              tensor_parallel=8, l2_streaming_policy=policy, skip_weights=True)
    rates = read(work / "p95_calibration_frozen.json")["frozen_rates"]
    build_p94_variant(folder / "frozen", ace_opt=opt, d1_datapath=True, d2_frontend=True,
                      d3_loadbal=True, d4_cache=False, l2_streaming_policy=DEFAULT_POLICY,
                      ddr_pim_arbitration="doorbell_dynamic_qos", qos_rates=rates,
                      include_m128=False, compile_workers=workers)


def verify_sde(validation, frozen):
    """Verify the 9 nonzero payload receipts and identity of the kernels they exercise."""
    init = validation / "bundle_init"
    records = read(validation / "p95_p0_p1a_verification.json")["sde_records"]
    scenarios = ("idle", "active", "active_forced_transfer")
    require(len(records) == 9 and {(r["rows"], r["scenario"]) for r in records} ==
            {(m, label) for m in (13, 32, 64) for label in scenarios}, "Incomplete SDE verification")
    binary = digest(init / "ace-p94-sde")
    result = {}
    for m in (13, 32, 64):
        rows = {r["scenario"]: r for r in records if r["rows"] == m}
        require(len({(r["outputs_and_kv_sha256"], r["payload_bytes"]) for r in rows.values()}) == 1 and
                all(r["sde_bin_sha256"] == binary and r["payload_bytes"] > 0 and
                    r["passed"] and r["max_abs_err"] == r["kv_max_ulp"] == 0 for r in rows.values()) and
                rows["idle"]["stolen_gu"] == 0 and rows["active_forced_transfer"]["stolen_gu"] >= 5,
                f"M{m} SDE functional verification differs")
        result[str(m)] = dict(payload_sha256=rows["idle"]["outputs_and_kv_sha256"],
                              forced_tail_transfers=rows["active_forced_transfer"]["stolen_gu"])
    for name in ("compiler_plan.json", "p94_kernels.h", *ARTIFACTS):
        match(init / name, frozen / name)
    return dict(sde_sha256=binary, checked=len(records), nonzero_payloads=result)


def inspect(work, validation, folder):
    frozen = work / "bundle_frozen"
    freeze = read(work / "p95_calibration_frozen.json")
    result = {"sde": verify_sde(validation, frozen)}
    for policy, ref in ((DEFAULT_POLICY, frozen), ("lru", validation / "bundle_lru_check")):
        info = verify_p95_bundle_contract(ref)
        bundle = folder / policy
        cfg, plan, manifest = open_bundle(bundle)
        require(cfg["num_hidden_layers"] == 28 and manifest["source"] == "zero-timing",
                "Expected the full 28-layer timing-only model")
        projection = explain_tensor_plan(cfg, 8, l2_streaming_policy=policy)
        require(info["plan_sha256"] == plan["compiler_plan"]["sha256"] ==
                projection["compiler_plan_sha256"], f"{policy}: ordinary and window plans differ")
        kernels = {name: match(bundle / name, ref / name) for name in ARTIFACTS}
        kernels["tensor_kernels.h"] = match(bundle / "tensor_kernels.h", ref / "p94_kernels.h")
        choices = {m: p["selected"] for m, p in plan["tensor_auto_plan"]["fused_ffn_by_local_m"].items()}
        require(choices["64"] == ("half_k" if policy == "lru" else "full_k"),
                "Unexpected M64 automatic cache-aware selection")
        result[policy] = dict(plan_sha256=info["plan_sha256"], matched=kernels,
                              linked=verify_tensor(bundle)["linked"], ffn=choices,
                              logical_commands_per_layer=plan["decode_commands_per_layer"])
    same = {n: match(folder / "frozen" / n, frozen / n) for n in PROGRAMS}
    require(same["ace-p94-gem5"] == freeze["frozen_guest_sha256"] and
            result[DEFAULT_POLICY]["plan_sha256"] == freeze["compiler_plan_sha256"] and
            all(c["guest_sha256"] == same["ace-p94-gem5"] for c in read(work / "eval_cases.json")),
            "The reproduced guest differs from the evaluation case lock")
    result["rebuilt_frozen"] = same
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Build in a new directory")
    action.add_argument("--inspect", type=Path, help="Read-only verification of a prior --out directory")
    parser.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    folder = (args.out or args.inspect).resolve()
    if args.out:
        rebuild(args.work_dir, folder, args.ace_opt.resolve(), args.workers)
    data = inspect(args.work_dir, args.validation_dir or args.work_dir, folder)
    path = folder / "pipeline.json"
    if args.out:
        write(path, data)
    else:
        require(data == read(path), "Saved pipeline receipt differs from the reconstructed evidence")
    print(f"Matched both targets, {data['sde']['checked']} SDE records and the full evaluation guest")
    print(data["rebuilt_frozen"]["ace-p94-gem5"])


if __name__ == "__main__":
    main()
