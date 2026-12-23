"""Verify Hybrid TP4/TP8 and the PIM head directly against pinned Qwen BF16 shards."""
import argparse
import os
from pathlib import Path
import tempfile
import numpy as np

from p5_quality import ROOT, require
from p5_quality_capture import setup
from p5_quality_qwen import ShardReference, compare_capture, pinned, shard_index
from p5_quality_sde import read_captures
from framework.oracle_hybrid import HybridReference
from ace_compiler.framework import (apply_head_layout, audit_execution, decode_output, digest,
                                    encode, launch, prepare_batch, read, write)
from ace_compiler.prefill import apply_ffn_grid_layout


def inputs(bundle):
    cfg, plan, requests, _ = setup(bundle)
    meta = read(bundle/"manifest.json")
    require(meta.get("ffn_tensor_parallel") == 8 and meta.get("pim_lm_head")
            and "decode_micro_batch" not in plan, "expected Hybrid and PIM vocabulary projection")
    layout = prepare_batch(cfg, requests, 2, True, 1, 32, placement=plan["placement"],
                           fast_runtime=True, prefill_slice_layers=4, tensor_parallel=4,
                           prefill_threads=8)
    apply_ffn_grid_layout(layout, cfg, 4, 8, 8)
    apply_head_layout(layout, cfg, meta, 32)
    layout.update(tail_tiles=True, decode_thread=True)
    return cfg, plan, requests, layout


def capture(bundle, case, args):
    _, _, requests, layout = args
    case.mkdir(parents=True)
    encode(case/"batch.bin", requests, layout, True, 0)
    execution = launch(bundle, case, "sde", "cross", None, layout, 0)
    write(case/"execution.json", execution)


def audit(bundle, case, checkpoint, args):
    cfg, plan, requests, layout = args
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)/"batch.bin"
        encode(batch, requests, layout, True, 0)
        require(digest(batch) == digest(case/"batch.bin"), "wrong input batch or capacity")
    raw = case/"actual.bin"
    results = decode_output(raw, requests, cfg, True, None)
    execution = read(case/"execution.json")
    audit_execution(execution, requests, results, plan, layout, 0)
    require(execution["paired_steps"] == 1 and execution["commands"] == 423,
            "expected 28 layers and three vocabulary projections")
    frames = read_captures(raw, requests, cfg)
    ref = read(pinned.REFERENCE)
    model = ShardReference(cfg, shard_index(checkpoint))
    model.tp, model.ffn_tp = 4, 8
    rows = []
    for r, guest, prior in zip(requests, results, ref["requests"], strict=True):
        require(r["id"] == guest["id"] == prior["id"]
                and guest["token_ids"] == prior["token_ids"]
                and guest["finish_reason"] == prior["finish_reason"], "Transformers token mismatch")
        print("Comparing complete capture for", r["id"], flush=True)
        expected = HybridReference.forward(model, np.asarray(r["prompt"], dtype=np.uint32),
                                           len(guest["token_ids"]))
        stats = compare_capture(expected, frames[r["id"]], len(r["prompt"]))
        rows.append(dict(id=r["id"], transformers_match=True, **stats))
    sources = ["experiments/placement/" + name + ".py" for name in
               ("p5_quality", "p5_quality_qwen", "p5_quality_sde", "p5_quality_capture", "p61_quality_qwen")]
    sources.extend(["tests/framework/oracle_hybrid.py", "tests/framework/oracle.py",
                    "tests/cross_request/oracle.py"])
    return dict(model=ref["model"], revision=ref["revision"], layers=model.depth,
                engine="sde", scope="Two short requests, 3 greedy tokens. No throughput inference.",
                numpy=np.__version__, tensor_parallel=model.tp, ffn_tensor_parallel=model.ffn_tp,
                prefill_threads=8, decode_thread=True, placement="shared", pim_lm_head=True,
                slice_layers=4, paired_steps=execution["paired_steps"], commands=execution["commands"],
                bundle_sha256=digest(bundle/"manifest.json"), weights_sha256=pinned.EXPORTED,
                elf_sha256=digest(bundle/"ace-sde"), sde_sha256=digest(Path(os.environ["ACE_SDE"])),
                transformers_reference_sha256=digest(pinned.REFERENCE),
                shard_index_sha256=pinned.FILES["model.safetensors.index.json"],
                code_sha256={f:digest(ROOT/f) for f in sources},
                raw_sha256={f:digest(case/f) for f in ("batch.bin", "actual.bin", "execution.json")},
                atol_strict=1e-2, requests=rows, passed=all(r["passed"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture", action="store_true", help="first execute SDE in a fresh case")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    require(not opt.out.exists(), "output file already exists")
    bundle, case = opt.bundle.resolve(), opt.case.resolve()
    args = inputs(bundle)
    if opt.capture:
        capture(bundle, case, args)
    report = audit(bundle, case, opt.checkpoint, args)
    write(opt.out, report)
    print("SDE versus Hybrid shard reference", report["passed"])
    raise SystemExit(0 if report["passed"] else 1)
