"""Capture real per-step logits and logical KV for a synthetic long GQA fixture.

Run from a configured ACE host. The raw captures remain in the private work
directory, while audit writes a portable, aggregate-only JSON file.
"""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from p5_quality import ROOT, compare, require, validate
from ace_compiler.framework import (build, digest, read, write, open_bundle, prepare_batch, encode,
                                    launch, decode_output, audit_execution)
from ace_compiler.requests import normalize_requests
from ace_compiler.weights import normalize_config
from cross_request.oracle import Reader
from framework.oracle import Reference


MODEL = dict(model_type="qwen2", model_name="Qwen2.5-8L-TP4-9MiB", hidden_size=256,
             num_attention_heads=8, num_key_value_heads=4, head_dim=32, intermediate_size=512,
             num_hidden_layers=8, vocab_size=256, max_position_embeddings=512,
             tie_word_embeddings=False, rms_norm_eps=1e-6, rope_theta=10000.0, qkv_bias=True)
MODES = dict(cross=0, serial=1, adaptive=2)
# Compare the same trajectory across scheduling modes and two cadence settings.
CASES = [(tp, k, b, mode) for tp in (1, 4) for k, b in ((2, 3), (4, 4))
         for mode in MODES]


def fixture():
    # ID 5 reuses a known near-tie prompt from conv_w1. Request IDs 1-4
    # force partial tiles and B=3/4. The final entry fills all 512 KV rows.
    rows = [dict(id=i, prompt=[(i*7 + j*11) % 256 for j in range(n)], max_new_tokens=g)
            for i, (n, g) in enumerate(((17, 48), (63, 40), (66, 32), (97, 20)), 1)]
    rows.append(dict(id=5, prompt=[(52+19*i) % 256 for i in range(16)], max_new_tokens=17))
    rows.append(dict(id=6, prompt=[(13+31*i) % 256 for i in range(481)], max_new_tokens=32))
    return normalize_requests(rows, MODEL)


def case_name(tp, k, batch, mode):
    return f"tp{tp}-k{k}-b{batch}-{mode}"


def layout_for(cfg, plan, tp, k, batch, requests):
    layout = prepare_batch(cfg, requests, len(requests), True, batch, 2,
                           tensor_parallel=tp, prefill_threads=4, placement=plan["placement"],
                           fast_runtime=True, prefill_slice_layers=k)
    layout.update(tail_tiles=True, decode_thread=True)
    return layout


def capture(work):
    work.mkdir(parents=True)
    write(work/"model.json", MODEL)
    requests = fixture()
    write(work/"requests.json", requests)
    for tp in (1, 4):
        bundle = work/f"tp{tp}"
        build(work/"model.json", None, bundle, placement="shared", fast_runtime=True,
              tail_tiles=True, tensor_parallel=tp)
    for tp, k, batch, mode in CASES:
        bundle = work/f"tp{tp}"
        cfg, plan, _ = open_bundle(bundle)
        case = work/case_name(tp, k, batch, mode)
        case.mkdir()
        layout = layout_for(cfg, plan, tp, k, batch, requests)
        encode(case/"batch.bin", requests, layout, True, MODES[mode])
        execution = launch(bundle, case, "sde", mode, None, layout, 0)
        raw = case/"actual.bin"
        results = decode_output(raw, requests, cfg, True, None)
        audit_execution(execution, requests, results, plan, layout, MODES[mode])
        write(case/"record.json", dict(execution=execution, bundle_sha256=digest(bundle/"manifest.json"),
                                       input_sha256=digest(case/"batch.bin"), output_sha256=digest(raw)))


def read_captures(raw, requests, cfg):
    decode_output(raw, requests, cfg, True, None)
    reader = Reader(raw)
    frames = {}
    for req in requests:
        rid, p, g, t = map(int, reader.read("<u4", 4))
        require((rid, p, g, t) == (req["id"], len(req["prompt"]), req["max_new_tokens"], p+g-1),
                "invalid capture extent")
        require(reader.read("<u4", p).tolist() == req["prompt"], "wrong prompt")
        out = (reader.read("<u4", g), reader.read("<f4", g, cfg["vocab_size"]),
               reader.bf(cfg["num_hidden_layers"], 2, t, cfg["head_dim"] * cfg["num_key_value_heads"]))
        validate(out)
        frames[rid] = out
    require(reader.pos == len(reader.data), "trailing capture data")
    return frames


def validate_case(work, tp, k, batch, mode, requests):
    bundle = work/f"tp{tp}"
    cfg, plan, manifest = open_bundle(bundle)
    require(cfg == normalize_config(MODEL) and manifest["source"] == "synthetic"
            and plan["placement"]["policy"] == "shared" and manifest.get("tensor_parallel", 1) == tp
            and manifest["fast_runtime"] and manifest["tail_tiles"], "unexpected benchmark model")
    case = work/case_name(tp, k, batch, mode)
    rec = read(case/"record.json")
    ex = rec["execution"]
    raw = case/"actual.bin"
    layout = layout_for(cfg, plan, tp, k, batch, requests)
    with tempfile.TemporaryDirectory() as tmp:
        expected = Path(tmp)/"batch.bin"
        encode(expected, requests, layout, True, MODES[mode])
        require(rec["input_sha256"] == digest(case/"batch.bin") == digest(expected),
                "input or policy mismatch")
    require(rec["bundle_sha256"] == digest(bundle/"manifest.json")
            and rec["output_sha256"] == digest(raw), "changed capture or model")
    results = decode_output(raw, requests, cfg, True, None)
    audit_execution(ex, requests, results, plan, layout, MODES[mode])
    require(ex["peak_decode_batch"] == batch and bool(ex["paired_steps"]) == (mode != "serial")
            and ex["chunks"] > len(requests), "expected multi-chunk, full batches and legal overlap")
    keys = ("epochs", "chunks", "decode_steps", "paired_steps", "peak_decode_batch",
            "paired_decode_steps", "prefill_layers", "dispatch_windows", "commands")
    entry = {name: ex[name] for name in keys}
    entry.update(output_sha256=rec["output_sha256"], input_sha256=rec["input_sha256"],
                 bundle_sha256=rec["bundle_sha256"], elf_sha256=manifest["sha256"]["ace-sde"])
    return manifest["sha256"]["weights.bin"], raw, entry


def audit(work):
    requests = read(work/"requests.json")
    require(requests == fixture() and read(work/"model.json") == MODEL, "fixture mismatch")
    runs = {}
    weights, outputs, captures = set(), {}, {}
    for tp, k, batch, mode in CASES:
        digest_weights, raw, row = validate_case(work, tp, k, batch, mode, requests)
        weights.add(digest_weights)
        require(len(weights) == 1, "TP1 and TP4 must use identical BF16 weights")
        runs[case_name(tp, k, batch, mode)] = row
        require(outputs.setdefault(tp, row["output_sha256"]) == row["output_sha256"],
                "changed logits, KV or tokens under a schedule change")
        if tp not in captures:
            captures[tp] = read_captures(raw, requests, MODEL)
    checks = {}
    passed = True
    for tp in (1, 4):
        ref = Reference(MODEL, work/f"tp{tp}"/"weights.bin", tp)
        results = []
        for req in requests:
            prompt = np.asarray(req["prompt"], dtype=np.uint32)
            expected = ref.forward(prompt, req["max_new_tokens"])
            record = compare(expected, captures[tp][req["id"]], len(prompt))
            record.update(id=req["id"], prompt_length=len(prompt),
                          passed=record["token_match"] and max(record["max_abs_logits"],
                                                               record["max_abs_kv"]) < 1e-2)
            results.append(record)
            passed &= record["passed"]
        checks[f"tp{tp}"] = results
    drift = [dict(id=req["id"], prompt_length=len(req["prompt"]),
                  **compare(captures[1][req["id"]], captures[4][req["id"]], len(req["prompt"])))
             for req in requests]
    return dict(scope="Synthetic BF16 GQA. Full SDE captures, no timing claim.",
                model=MODEL, weights_sha256=next(iter(weights)), requests_sha256=digest(work/"requests.json"),
                reference_code_sha256=digest(ROOT/"tests/framework/oracle.py"),
                audit_sha256=digest(Path(__file__)),
                metrics_sha256=digest(Path(__file__).with_name("p5_quality.py")),
                numpy=np.__version__, runs=runs, captured_bytes_equal_within_tp=True,
                oracle_a_vs_sde_b=checks, sde_tp1_a_vs_tp4_b=drift,
                sequences_with_tp_drift=sum(not r["token_match"] for r in drift),
                atol_strict=1e-2, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true", help="reuse a completed capture")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    if not args.audit_only:
        capture(args.work.resolve())
    report = audit(args.work.resolve())
    write(args.out, report)
    print("All own-reference checks passed", report["passed"],
          "TP1/TP4 sequences with drift", report["sequences_with_tp_drift"])
    raise SystemExit(0 if report["passed"] else 1)
