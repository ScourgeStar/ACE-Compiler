"""Offline greedy BF16 reference for Qwen/Qwen2.5-7B (base model).

Pass --model LOCAL_DIRECTORY to regenerate the token reference from the
original four shards. With --compare RUN/result.json and --bundle BUNDLE
alone, compare a saved ACE run with the committed reference using stdlib only.
This is a token-level check. It does not certify all logits or KV elements.
"""

import argparse
import hashlib
import json
from pathlib import Path


REVISION = "d149729398750b98c0af14eb82c78cfe92750796"
REQUESTS = Path(__file__).with_name("qwen7b_requests.json")
REFERENCE = Path(__file__).with_name("qwen7b_reference.json")
EXPORTED = "36ec41ac952f60f62dc83c0bed9fd7d280c453e856556afc92acfafb1fa4221d"
# Official HF revision. The four LFS digests also identify byte-equivalent
# shards from the official Qwen ModelScope repository.
FILES = {
    "config.json": "267ce68584c5f24c3b267d934db2de68dd21d1ca677fb78ed809eb60067f7642",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors.index.json": "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
    "model-00001-of-00004.safetensors": "b6d4b6e881d17e9235934419b1c17a8bb0f1108579404e0a468a6afdeae6e868",
    "model-00002-of-00004.safetensors": "687e8d08dc82b5f7d69322f1d8691d49b59db9039b07e7ea71010fb6434d5274",
    "model-00003-of-00004.safetensors": "32652eb23537597cca8c7a56ec85b5d5f1c7245b16269a904d57e85aa1aff30e",
    "model-00004-of-00004.safetensors": "b5a2298dddcf228129975a9a271912a9f8dc817957deecde523e3154481ec3fb",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(directory):
    if (directory / "model.safetensors").exists():
        raise ValueError("A single-file checkpoint would shadow the verified shards")
    for name, expected in FILES.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Official checkpoint hash mismatch for {name}")
    # These helpers call Transformers on each independent request. No ACE
    # graph, weight converter, tokenizer wrapper or execution code is used.
    from qwen_reference import generate, requests
    import tokenizers
    import torch
    import transformers
    torch.set_num_threads(4)
    tok = tokenizers.Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    model, info = transformers.Qwen2ForCausalLM.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, output_loading_info=True,
        dtype=torch.bfloat16, attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {info}")
    count = sum(p.numel() for p in model.parameters())
    if count != 7615616512 or model.device.type != "cpu" or model.dtype != torch.bfloat16:
        raise ValueError("Expected the complete BF16 base model on CPU")
    model.eval()
    outputs = [generate(model, tok, *row) for row in requests(REQUESTS, tok, model.config)]
    return dict(model="Qwen/Qwen2.5-7B", revision=REVISION, license="Apache-2.0",
                parameters=count, sha256=FILES, requests_sha256=digest(REQUESTS),
                reference="Qwen2ForCausalLM.forward", torch=torch.__version__,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                device=str(model.device), dtype=str(model.dtype), attention="eager",
                rule="greedy argmax of raw logits", requests=outputs)


def compare(bundle, result, expected):
    manifest = read(bundle / "manifest.json")
    run = read(result)
    if run["source"] != "checkpoint" or manifest["source"] != "checkpoint":
        raise ValueError("Expected a trained checkpoint")
    if (run["bundle_sha256"] != digest(bundle / "manifest.json")
            or manifest["sha256"]["weights.bin"] != EXPORTED
            or digest(bundle / "weights.bin") != EXPORTED):
        raise ValueError("Run or model weights do not match the verified 7B export")
    workload = result.with_name("requests.json")
    if digest(workload) != run["requests_sha256"]:
        raise ValueError("Modified workload")
    actual = result.parent / f"{run['engine']}-{run['policy']}" / "actual.bin"
    if digest(actual) != run["output_sha256"]:
        raise ValueError("Modified output")
    fields = ("id", "prompt", "max_new_tokens", "eos_token")
    inputs = [{k: row[k] for k in fields} | {"arrival_epoch": 0} for row in expected]
    if read(workload) != inputs:
        raise ValueError("Prompt IDs or stopping conditions do not match")
    if run["policy"] != "cross" or run["execution"]["paired_steps"] != 1:
        raise ValueError("Expected one independent Prefill/Decode pair")
    keys = ("id", "token_ids", "finish_reason")
    return [[r[k] for k in keys] for r in expected] == [
        [r[k] for k in keys] for r in run["requests"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if not (args.model or args.compare) or bool(args.bundle) != bool(args.compare):
        parser.error("Specify --model and/or both --bundle and --compare")
    report = reference(args.model) if args.model else read(REFERENCE)
    if (report["revision"] != REVISION or report["sha256"] != FILES
            or report["requests_sha256"] != digest(REQUESTS)):
        raise ValueError("The saved reference does not match the input files")
    if args.compare:
        report["greedy_match"] = compare(args.bundle, args.compare, report["requests"])
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if report.get("greedy_match", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
