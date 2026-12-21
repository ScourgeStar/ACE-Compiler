"""Summarize the short TP4/Shared/K4 SDE checkpoint check. No timing claims."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests/framework")]
from ace_compiler.framework import digest, open_bundle, read, require, write
from ace_compiler.graph import execution_from_result
import qwen7b_reference as reference


def verify(work):
    bundle, result = work/"bundle", work/"run/result.json"
    cfg, plan, manifest = open_bundle(bundle)
    run = read(result)
    mem = run["memory"]
    require(run["engine"] == "sde" and cfg["num_hidden_layers"] == 28
            and plan["tensor"]["degree"] == 4 and mem["prefill_grid"] == "1x4"
            and mem["decode_thread"] and mem["placement"] == "shared"
            and mem["replica_bytes"] == 0 and mem["prefill_slice_layers"] == 4,
            "expected 28-layer TP4 shared K=4 SDE")
    graph = execution_from_result(bundle, result)
    require(sum(e.get("dispatch_verified", False) for e in graph["epochs"]) == 1,
            "expected a single audited cross-request dispatch")
    expected = read(reference.REFERENCE)
    require(expected["revision"] == reference.REVISION and expected["sha256"] == reference.FILES
            and expected["requests_sha256"] == digest(reference.REQUESTS)
            and reference.compare(bundle, result, expected["requests"]), "greedy reference mismatch")
    return dict(model=expected["model"], revision=expected["revision"],
                scope="greedy token IDs and finish reasons for two short requests",
                engine="sde", placement="shared", grid="1x4", slice_layers=4,
                source="checkpoint", reference_sha256=digest(reference.REFERENCE),
                weights_sha256=manifest["sha256"]["weights.bin"],
                compiler_sha256=manifest["ace_opt_sha256"], sde_elf_sha256=manifest["sha256"]["ace-sde"],
                bundle_sha256=run["bundle_sha256"], requests_sha256=run["requests_sha256"],
                output_sha256=run["output_sha256"], greedy_match=True,
                tokens=[dict(id=r["id"], token_ids=r["token_ids"]) for r in run["requests"]],
                execution={k: run["execution"][k] for k in
                           ("epochs", "prefill_layers", "decode_steps", "paired_steps", "commands",
                            "publications", "dispatch_windows", "dispatch_checksum")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    summary = verify(args.work)
    write(args.out, summary)
    print("TP4 checkpoint greedy match", summary["tokens"])
