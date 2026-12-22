"""Freeze a measured K/B selection and score it on an independent request stream."""
import argparse
import hashlib
import json
from pathlib import Path

import p5_cadence as bench
from ace_compiler.cadence import fit_cadence, validate_cohort
from ace_compiler.deployment import validate_deployment
from ace_compiler.framework import digest, read, require
from ace_compiler.weights import normalize_config
from p4_provenance import fingerprint
from p5_pair_audit import save

HERE = Path(__file__).resolve().parent
CFG = normalize_config(bench.CONFIG)


def design():
    """Derive workload identities and mathematical work without any timings."""
    d, f, h, depth = (CFG[k] for k in ("hidden_size", "intermediate_size", "head_dim", "num_hidden_layers"))
    w = d*(2*d+2*h*CFG["num_key_value_heads"]+3*f)
    spec = dict(version=1, model_sha256=fingerprint(CFG), slots=5, capacity=64,
                ttft_ns=bench.TTFT, tpot_ns=bench.TPOT, slice_layers=[2, 4], batch_caps=[3, 4])
    for split in ("train", "test"):
        workload = bench.workload(split)
        sizes = [(len(r["prompt"]), r["max_new_tokens"]) for r in workload]
        require(len(sizes) == spec["slots"] and max(m+n-1 for m, n in sizes) == spec["capacity"],
                "unexpected fixture size")
        padded = sum(next(p for p in (16, 32, 64) if p >= m) for m, _ in sizes)
        steps = sum(n-1 for _, n in sizes)
        attn = sum(sum(range(m+1, m+n)) for m, n in sizes)
        spec[split] = dict(
            workload_sha256=hashlib.sha256((json.dumps(workload, indent=2)+"\n").encode()).hexdigest(),
            total_tokens=steps+len(sizes), matrix_ops=depth*w*padded//512, pim_macs=depth*(w*steps+2*d*attn))
    return spec


def freeze(train_path):
    plan = fit_cadence(CFG, read(train_path), design())
    validate_deployment(CFG, plan)
    return dict(objective=plan["decision_reason"], k=plan["prefill_slice_layers"], batch=plan["decode_batch"],
                policy=plan["runtime_policy"], train_sha256=digest(train_path),
                baseline=dict(k=2, batch=3, policy="cross"))


def assess(train_path, lock_path, test_path):
    lock = read(lock_path)
    require(lock == freeze(train_path), "locked decision differs from training")
    train, test = read(train_path), read(test_path)
    validate_cohort(CFG, test, design(), split="test")
    for key in ("hardware", "execution", "model_sha256", "elf_sha256", "weights_sha256",
                "tools", "provenance_sha256"):
        require(train[key] == test[key], f"changed {key} across train and test")
    require(train["workload_sha256"] != test["workload_sha256"], "reused train input")
    report = dict(kind="fixed_cross_validation", decision=lock, test_sha256=digest(test_path))
    for cohort in (train, test):
        cases = {(r["k"], r["batch"]): r for r in cohort["cases"]}
        selected = cases[lock["k"], lock["batch"]]
        baseline = lock["baseline"]
        base = cases[baseline["k"], baseline["batch"]]["cross"]
        best, control = selected["cross"], selected["serial"]
        report[cohort["split"]] = dict(
            vs_serial=control["elapsed_ns"]/best["elapsed_ns"],
            vs_fixed_cross=base["elapsed_ns"]/best["elapsed_ns"],
            elapsed_reduction_pct=100*(1-best["elapsed_ns"]/base["elapsed_ns"]),
            delta_good_requests=best["good_requests"]-base["good_requests"],
            delta_ttft_p99_ns=best["ttft_p99_ns"]-base["ttft_p99_ns"],
            delta_tpot_p99_ns=best["tpot_p99_ns"]-base["tpot_p99_ns"],
            delta_itl_p99_ns=best["itl_p99_ns"]-base["itl_p99_ns"],
            selected_elapsed_ns=best["elapsed_ns"], baseline_elapsed_ns=base["elapsed_ns"],
            selected_good_requests=best["good_requests"],
            paired_epochs=sum(len(c["samples"]) for c in cases.values()),
            slower_cross_epochs=sum(s["cross_ns"] > s["serial_ns"]
                                    for c in cases.values() for s in c["samples"]))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("design", "freeze", "score"))
    ap.add_argument("--train", type=Path, default=HERE/"p5_depth28_train.json")
    ap.add_argument("--test", type=Path, default=HERE/"p5_depth28_test.json")
    ap.add_argument("--lock", type=Path, default=HERE/"p5_locked.json")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.action == "design":
        result = design()
    elif args.action == "freeze":
        result = freeze(args.train)
    else:
        result = assess(args.train, args.lock, args.test)
    if args.out:
        save(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
