"""Capture full SDE tensors for the same Qwen2.5-7B TP4 requests as P4."""
import argparse
from pathlib import Path

from p5_quality import require
from ace_compiler.framework import (audit_execution, decode_output, digest, encode,
                                    launch, open_bundle, prepare_batch, read, write)
import qwen7b_reference as pinned


def setup(bundle):
    ref = read(pinned.REFERENCE)
    cfg, plan, manifest = open_bundle(bundle)
    require(ref["revision"] == pinned.REVISION and ref["sha256"] == pinned.FILES
            and ref["requests_sha256"] == digest(pinned.REQUESTS)
            and manifest["source"] == "checkpoint"
            and manifest["sha256"]["weights.bin"] == pinned.EXPORTED
            and manifest["tensor_parallel"] == 4 and manifest["tail_tiles"]
            and manifest["fast_runtime"] and plan["placement"]["policy"] == "shared"
            and cfg["num_hidden_layers"] == 28, "unexpected checkpoint or TP4 configuration")
    requests = [{k: r[k] for k in ("id", "prompt", "max_new_tokens", "eos_token")}
                | {"arrival_epoch": 0} for r in ref["requests"]]
    layout = prepare_batch(cfg, requests, 2, True, 1, 32, placement=plan["placement"],
                           fast_runtime=True, prefill_slice_layers=4, tensor_parallel=4,
                           prefill_threads=4)
    layout.update(tail_tiles=True, decode_thread=True)
    return cfg, plan, requests, layout


def capture(bundle, case):
    cfg, plan, requests, layout = setup(bundle)
    case.mkdir(parents=True)
    write(case/"requests.json", requests)
    encode(case/"batch.bin", requests, layout, True, 0)
    ex = launch(bundle, case, "sde", "cross", None, layout, 0)
    results = decode_output(case/"actual.bin", requests, cfg, True, None)
    audit_execution(ex, requests, results, plan, layout, 0)
    write(case/"record.json", dict(execution=ex, bundle_sha256=digest(bundle/"manifest.json"),
                                  input_sha256=digest(case/"batch.bin"),
                                  output_sha256=digest(case/"actual.bin"),
                                  capture_sha256=digest(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    args = parser.parse_args()
    capture(args.bundle.resolve(), args.case.resolve())
