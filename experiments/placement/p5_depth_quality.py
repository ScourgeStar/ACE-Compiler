"""Compare TP4 SDE and NumPy on both saved depth-28 preflights.

Run with OPENBLAS_NUM_THREADS=1 and --work build/p5-depth/experiment-... .
The reference TP1 path is unsplit. To isolate feedback after a greedy
disagreement, replay TP1 with exactly the tokens consumed by TP4. Never
treat a post-divergence free-running logit gap as a numerical error bound.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

import p5_cadence as bench
from p4_provenance import fingerprint, reuse
from p5_quality import ROOT, compare, margins, max_error, require, validate
from p5_quality_sde import layout_for, read_captures
from ace_compiler.framework import audit_execution, decode_output, digest, open_bundle, read
from ace_compiler.requests import normalize_requests
from ace_compiler.weights import normalize_config
from framework.oracle import Reference

ATOL = 1e-2


def force_history(ref, prompt, tokens):
    """Reuse Reference.forward, replacing only its previous-token lookup.

    The first lookup includes the complete prompt. Each later lookup uses
    a single prior output ID. Check this contract against the recorded
    predictions so a future change in the oracle cannot silently alter it.
    """
    seen = []

    class Embeddings:
        def __getitem__(self, indices):
            step = len(seen)
            seen.append(indices.copy())
            if not step:
                require(np.array_equal(indices, prompt), "expected prompt lookup")
                return ref.embedding[indices]
            require(step < len(tokens) and indices.shape == (1,), "expected one decode input")
            return ref.embedding[tokens[step-1:step]]

    forced = copy.copy(ref)
    forced.embedding = Embeddings()
    output = forced.forward(prompt, len(tokens))
    require(len(seen) == len(tokens) and
            [int(i[0]) for i in seen[1:]] == output[0][:-1].tolist(), "unexpected reference feedback")
    validate(output)
    return output


def full_sequence(a, b):
    return dict(mismatch_steps_1based=(np.flatnonzero(a[0] != b[0])+1).tolist(),
                max_abs_logits=max_error(a[1], b[1]), max_abs_kv=max_error(a[2], b[2]))


def compare_request(ref1, ref4, prompt, actual):
    n = len(actual[0])
    split = ref4.forward(prompt, n)
    own = compare(split, actual, len(prompt))
    require(own["token_match"] and max(own["max_abs_logits"], own["max_abs_kv"]) < ATOL,
            "TP4 SDE differs from its own oracle")
    unsplit = ref1.forward(prompt, n)
    prefix = compare(unsplit, actual, len(prompt))
    step = prefix["first_different_step_1based"]
    row = dict(prompt_length=len(prompt), generated=n,
               tp4_vs_sde={k: own[k] for k in ("max_abs_logits", "max_abs_kv", "token_match",
                                              "checked_logits", "checked_kv", "margin_certified_steps")},
               tp1_common={k: prefix[k] for k in ("common_input_steps", "kv_rows",
                          "first_different_step_1based", "max_abs_logits", "max_abs_kv",
                          "step_margin_a", "step_max_abs_logits", "step_max_abs_kv",
                          "margin_certified_steps")},
               tp1_free=full_sequence(unsplit, actual))
    aligned = unsplit
    if step is not None:
        row["divergence"] = dict(step_1based=step, tp1_token=int(unsplit[0][step-1]),
                                 tp4_token=int(actual[0][step-1]),
                                 tp1_margin=prefix["step_margin_a"][-1],
                                 tp4_margin=prefix["step_margin_b"][-1],
                                 max_abs_logits=prefix["step_max_abs_logits"][-1])
        if step < n:
            aligned = force_history(ref1, prompt, actual[0])
            end = prefix["kv_rows"]
            require(np.array_equal(unsplit[1][:step], aligned[1][:step]) and
                    np.array_equal(unsplit[2][:, :, :end], aligned[2][:, :, :end]),
                    "teacher forcing changed common input history")
    errors = np.abs(aligned[1].astype(np.float64) - actual[1]).max(axis=1)
    certified = margins(aligned[1]) > 2*errors
    require(np.all(aligned[0][certified] == actual[0][certified]), "violated margin bound")
    row["tp1_on_tp4_inputs"] = dict(**full_sequence(aligned, actual),
                                    margin_certified_steps=int(certified.sum()))
    return row


def summarize(rows):
    result = dict(requests=len(rows), generated=sum(r["generated"] for r in rows),
                  matching_tp1_sequences=sum(not r["tp1_free"]["mismatch_steps_1based"] for r in rows),
                  common_input_steps=sum(r["tp1_common"]["common_input_steps"] for r in rows))
    for key in ("tp4_vs_sde", "tp1_common", "tp1_free", "tp1_on_tp4_inputs"):
        metrics = [r[key] for r in rows]
        out = {k: max(m[k] for m in metrics) for k in ("max_abs_logits", "max_abs_kv")}
        if "margin_certified_steps" in metrics[0]:
            out["margin_certified_steps"] = sum(m["margin_certified_steps"] for m in metrics)
        if "mismatch_steps_1based" in metrics[0]:
            out["mismatched_steps"] = sum(len(m["mismatch_steps_1based"]) for m in metrics)
        result[key] = out
    return result


def audit_split(work, split, bundle, cfg, plan, refs):
    folder = work/f"functional_{split}"
    source = work/f"{split}.json"
    require(read(source) == bench.workload(split), "workload mismatch")
    plain = [dict(id=r["id"], prompt=r["prompt"], max_new_tokens=r["max_new_tokens"])
             for r in bench.workload(split)]
    requests = normalize_requests(plain, cfg)
    inputs = dict(bundle=digest(bundle/"receipt.json"), workload=fingerprint(plain))
    require(reuse(folder, inputs, ["result.json", "oracle.json", "sde-cross/actual.bin",
                                   "sde-serial/actual.bin"]), "missing SDE results")
    record = read(folder/"result.json")
    raw = folder/"sde-cross/actual.bin"
    layout = layout_for(cfg, plan, 4, 2, 4, requests)
    require(record["engine"] == "sde" and record["verified"] and record["memory"] == layout
            and record["bundle_sha256"] == digest(bundle/"manifest.json")
            and record["output_sha256"] == digest(raw) == digest(folder/"sde-serial/actual.bin")
            and record["requests_sha256"] == digest(folder/"requests.json")
            and requests == read(folder/"requests.json"), "inconsistent SDE inputs or outputs")
    results = decode_output(raw, requests, cfg, True, None)
    require(results == record["requests"], "changed greedy outputs")
    for mode, policy in enumerate(("cross", "serial")):
        events = read(folder/f"sde-{policy}"/"execution.json")
        audit_execution(events, requests, results, plan, layout, mode)
        require((mode or events == record["execution"]) and bool(events["paired_steps"]) == (mode == 0),
                "unexpected dispatch")
    actual = read_captures(raw, requests, cfg)
    oracle = read(folder/"oracle.json")
    rows = []
    for req, saved, baseline in zip(requests, oracle["requests"],
                                    oracle["unsplit_reference"]["requests"], strict=True):
        rid = req["id"]
        row = compare_request(*refs, np.asarray(req["prompt"], dtype=np.uint32), actual[rid])
        for previous, key in ((saved, "tp4_vs_sde"), (baseline, "tp1_free")):
            require(previous["request_id"] == rid and
                    all(previous[k] == row[key][k] for k in ("max_abs_logits", "max_abs_kv")) and
                    [s+1 for s in previous["mismatched_steps"]] == row[key].get("mismatch_steps_1based", []),
                    "saved oracle differs from recomputed trajectory")
        rows.append(dict(id=rid, **row))
    return dict(workload_sha256=digest(source), receipt_sha256=digest(folder/"receipt.json"),
                output_sha256=digest(raw), tokens_sha256=fingerprint([r["token_ids"] for r in results]),
                requests=rows, summary=summarize(rows))


def audit(work):
    source = work/"provenance.json"
    provenance = read(source)
    paths = ("experiments/placement/p5_cadence.py", "tests/framework/oracle.py")
    require(provenance["suite"] == "depth28" and provenance["runner"] == "p5_cadence.py"
            and all(provenance["files"][p] == digest(ROOT/p) for p in paths), "wrong driver or oracle")
    bundle = work/f"bundle_{bench.BUNDLE}"
    build = dict(provenance=digest(source), config=digest(work/"config.json"), build=bench.OPTIONS)
    require(reuse(bundle, build, bench.BUILD_FILES), "missing model bundle")
    cfg, plan, manifest = open_bundle(bundle)
    require(cfg == normalize_config(bench.CONFIG) and manifest["source"] == "synthetic" and
            manifest["tensor_parallel"] == 4 and plan["placement"]["policy"] == "shared",
            "incorrect model or placement")
    refs = [Reference(cfg, bundle/"weights.bin", tp) for tp in (1, 4)]
    return dict(version=1, scope="Synthetic H128, 28 layers, TP4, K2 B4 SDE Serial/Cross, no timing.",
                comparison="NumPy TP1 or TP4 vs SDE TP4. Free runs feed back their own greedy tokens. "
                           "TP1 on TP4 inputs forces previous SDE tokens after divergence.",
                model_sha256=fingerprint(cfg), weights_sha256=digest(bundle/"weights.bin"),
                elf_sha256=digest(bundle/"ace-sde"), provenance_sha256=digest(source),
                audit_sha256=digest(Path(__file__)), metrics_sha256=digest(bench.HERE/"p5_quality.py"),
                reader_sha256=digest(bench.HERE/"p5_quality_sde.py"), numpy=np.__version__,
                reference_sha256=digest(ROOT/paths[1]), atol_strict=ATOL,
                splits={s: audit_split(work, s, bundle, cfg, plan, refs) for s in ("train", "test")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    data = audit(args.work)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for split, item in data["splits"].items():
        print(split, item["summary"], [r["divergence"] for r in item["requests"] if "divergence" in r])
