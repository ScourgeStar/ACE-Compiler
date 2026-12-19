"""Offline CPU reference for Qwen2.5-0.5B-Instruct, independent of ACE.

From the repository root, with CPU PyTorch 2.9.1, Transformers 4.57.6 and
tokenizers 0.22.1 installed in an isolated environment, run

    python3 -B tests/framework/qwen_reference.py \
        --model build/qwen05-official --requests examples/framework/qwen_prompts.json

The local directory contains config.json, tokenizer.json and model.safetensors.
Use --compare RUN/result.json to check RUN/requests.json and generated IDs.
The FP32 logits need not equal BF16 runtime logits, especially near ties.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_TORCH"] = "1"

import tokenizers
import torch
import transformers
from transformers import Qwen2ForCausalLM


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def requests(path, tokenizer, config):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON request list")
    seen = set()
    for row in rows:
        rid, limit = row["id"], row["max_new_tokens"]
        if type(rid) is not int or not 0 < rid < 2**32 or rid in seen:
            raise ValueError(f"Invalid or duplicate request ID {rid}")
        seen.add(rid)
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"Invalid generation budget for {rid}")
        if ("text" in row) == ("prompt" in row):
            raise ValueError(f"Request {rid} requires exactly one text or prompt")
        if "text" in row and (not isinstance(row["text"], str) or not row["text"]):
            raise ValueError(f"Expected nonempty text for {rid}")
        # ChatML is already in the workload. Do not add a BOS or a template.
        prompt = (tokenizer.encode(row["text"], add_special_tokens=False).ids
                  if "text" in row else row["prompt"])
        eos = row.get("eos_token")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"Empty or invalid prompt for {rid}")
        if any(type(i) is not int or not 0 <= i < config.vocab_size
               for i in prompt + ([] if eos is None else [eos])):
            raise ValueError(f"Token out of range for {rid}")
        if len(prompt) + limit - 1 > config.max_position_embeddings:
            raise ValueError(f"Context exceeded for {rid}")
        yield rid, prompt, limit, eos


@torch.inference_mode()
def generate(model, tokenizer, rid, prompt, limit, eos):
    """Run one independent sequence. No generation settings or logits processors."""
    ids = torch.tensor([prompt], dtype=torch.long, device="cpu")
    cache = None
    output, margins = [], []
    for _ in range(limit):
        result = model(input_ids=ids, past_key_values=cache, use_cache=True,
                       logits_to_keep=1, return_dict=True)
        scores = result.logits[0, -1].float()
        if not torch.isfinite(scores).all():
            raise ValueError(f"Non-finite logits for request {rid}")
        token = int(scores.argmax())
        output.append(token)
        best, second = scores.topk(2).values.tolist()
        margins.append(round(best - second, 5))
        if token == eos:
            break
        cache = result.past_key_values
        ids = torch.tensor([[token]], dtype=torch.long, device="cpu")
    return dict(id=rid, prompt=prompt, max_new_tokens=limit, eos_token=eos,
                token_ids=output, top_two_logit_gaps=margins,
                text=tokenizer.decode(output, skip_special_tokens=True),
                finish_reason="eos" if output[-1] == eos else "length")


def compare(result_path, outputs):
    run = json.loads(result_path.read_text(encoding="utf-8"))
    workload = result_path.with_name("requests.json")
    if run.get("source") != "checkpoint" or sha256(workload) != run["requests_sha256"]:
        raise ValueError("Expected a checkpoint run with an intact requests.json")
    actual = json.loads(workload.read_text(encoding="utf-8"))

    def records(rows, *keys):
        return sorted(tuple(row[key] for key in ("id", *keys)) for row in rows)

    inputs = ("prompt", "max_new_tokens", "eos_token")
    if records(outputs, *inputs) != records(actual, *inputs):
        raise ValueError("Prompt IDs or stopping rules differ from the framework run")
    fields = ("token_ids", "finish_reason")
    return records(outputs, *fields) == records(run["requests"], *fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = parser.parse_args()
    torch.set_num_threads(4)
    hashes = {name: sha256(args.model / name)
              for name in ("config.json", "tokenizer.json", "model.safetensors")}
    tokenizer = tokenizers.Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    model, info = Qwen2ForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, output_loading_info=True,
        dtype=getattr(torch, args.dtype), attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {info}")
    model.eval()
    outputs = [generate(model, tokenizer, *request)
               for request in requests(args.requests, tokenizer, model.config)]
    report = dict(reference="Qwen2ForCausalLM.forward", torch=torch.__version__,
                  transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                  device=str(model.device), dtype=str(model.dtype), attention="eager",
                  rule="greedy argmax of raw logits", sha256=hashes,
                  requests_sha256=sha256(args.requests), requests=outputs)
    if args.compare:
        report["greedy_match"] = compare(args.compare, outputs)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if report.get("greedy_match", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
