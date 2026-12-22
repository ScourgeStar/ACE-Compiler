"""Bounded-memory NumPy TP1/TP4 replay directly from pinned Qwen2.5-7B shards.

Compare the original P4 tokens with two independent reduction orders and
check the P5 SDE capture against the TP4 reference. No timing is inferred.
"""
import argparse
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from p5_quality import compare, require, ROOT
from ace_compiler.framework import audit_execution, digest, read, write, decode_output, encode
from framework.oracle import Reference
import qwen7b_reference as pinned
import p5_quality_capture as capture
from p5_quality_sde import read_captures


def shard_index(directory):
    """Accept only the exact seven pinned inputs, including all four shards."""
    mapping = {}
    for name, sha in pinned.FILES.items():
        path = directory / name
        require(digest(path) == sha, f"checkpoint mismatch for {name}")
        if path.suffix != ".safetensors":
            continue
        with path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            metadata = json.loads(stream.read(size))
        for key, tensor in metadata.items():
            if key == "__metadata__":
                continue
            begin, end = tensor["data_offsets"]
            shape = tuple(tensor["shape"])
            require(key not in mapping and tensor["dtype"] == "BF16" and
                    end - begin == 2*int(np.prod(shape)), "invalid shard tensor")
            mapping[key] = path, 8 + size + begin, shape
    index = read(directory / "model.safetensors.index.json")["weight_map"]
    require(index == {k: v[0].name for k, v in mapping.items()}, "inconsistent HF index")
    return mapping


def expand(words):
    # Transpose from PyTorch's [out, in] once per matrix. The oracle reads
    # contiguous K slices. The output always owns a separate writable buffer.
    output = np.array(words, dtype=np.uint32, order="C", copy=True)
    output <<= 16
    return output.view(np.float32)


def tensor(mapping, name):
    path, offset, shape = mapping[name]
    return np.memmap(path, "<u2", mode="r", offset=offset, shape=shape)


class _Embedding:
    def __init__(self, mapping):
        self.mapping = mapping

    def __getitem__(self, ids):
        return expand(tensor(self.mapping, "model.embed_tokens.weight")[ids])


class _Layers:
    """Create one layer at a time so the 15 GB export never enters RAM."""
    def __init__(self, mapping, depth):
        self.mapping, self.depth = mapping, depth

    def __iter__(self):
        for layer in range(self.depth):
            def fetch(name):
                return expand(tensor(self.mapping, f"model.layers.{layer}.{name}").T)
            weights = dict(attn_norm=fetch("input_layernorm.weight"),
                           ffn_norm=fetch("post_attention_layernorm.weight"))
            for proj in ("q", "k", "v", "o", "gate", "up", "down"):
                part = "self_attn" if proj in ("q", "k", "v", "o") else "mlp"
                key = f"{part}.{proj}_proj"
                weights[proj] = fetch(key + ".weight")
                if proj in ("q", "k", "v"):
                    weights[proj + "_bias"] = fetch(key + ".bias")
            yield weights


class ShardReference(Reference):
    """Inherit the arithmetic only. Read original HF tensors without ACE conversion."""
    def __init__(self, cfg, mapping):
        self.vocab, self.depth = cfg["vocab_size"], cfg["num_hidden_layers"]
        self.hq, self.hkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.dh = cfg["hidden_size"] // self.hq
        self.kv = self.dh * self.hkv
        self.eps = np.float32(cfg["rms_norm_eps"])
        self.freq = np.array([float(cfg["rope_theta"]) ** (-2*i/self.dh)
                              for i in range(self.dh//2)], dtype=np.float32)
        self.scale = np.float32(1) / np.sqrt(np.float32(self.dh))
        self.embedding = _Embedding(mapping)
        self.final_norm = expand(tensor(mapping, "model.norm.weight"))
        self.head = expand(tensor(mapping, "lm_head.weight").T).T
        self.layers = _Layers(mapping, self.depth)
        self.tp = 1


def references(directory, work):
    ref = read(pinned.REFERENCE)
    run = read(work/"run/result.json")
    require(ref["revision"] == pinned.REVISION and ref["sha256"] == pinned.FILES
            and ref["requests_sha256"] == digest(pinned.REQUESTS)
            and run["engine"] == "sde" and run["memory"].get("tensor_parallel") == 4
            and run["memory"].get("prefill_slice_layers") == 4
            and run["memory"]["placement"] == "shared"
            and pinned.compare(work/"bundle", work/"run/result.json", ref["requests"]),
            "unverified original SDE run")
    cfg = read(directory/"config.json")
    mapping = shard_index(directory)
    actual = decode_output(work/"run/sde-cross/actual.bin", read(work/"run/requests.json"),
                           cfg, False, None)
    model = ShardReference(cfg, mapping)
    rows, expected = [], {}
    for source, guest in zip(ref["requests"], actual, strict=True):
        require(guest["id"] == source["id"] and guest["token_ids"] == source["token_ids"]
                and guest["finish_reason"] == source["finish_reason"], "raw SDE output differs")
        outputs = []
        for tp in (1, 4):
            model.tp = tp
            print("Reference", source["id"], "TP", tp, flush=True)
            outputs.append(model.forward(np.asarray(source["prompt"], dtype=np.uint32),
                                         len(source["token_ids"])))
        stats = compare(*outputs, len(source["prompt"]))
        expected[source["id"]] = outputs[1]
        rows.append(dict(id=source["id"], prompt_length=len(source["prompt"]),
                         transformers_gaps=source["top_two_logit_gaps"],
                         tp1_matches_sde=outputs[0][0].tolist() == guest["token_ids"],
                         tp4_matches_sde=outputs[1][0].tolist() == guest["token_ids"],
                         tp1_vs_tp4=stats))
    report = dict(model=ref["model"], revision=pinned.REVISION, layers=model.depth,
                scope="P4 SDE tokens, NumPy TP1/TP4 drift, and P5 TP4 SDE logits/KV on two short requests.",
                numpy=np.__version__, sde_output_sha256=run["output_sha256"],
                transformers_reference_sha256=digest(pinned.REFERENCE),
                shard_index_sha256=pinned.FILES["model.safetensors.index.json"],
                reference_code_sha256=digest(ROOT/"tests/framework/oracle.py"),
                audit_sha256=digest(Path(__file__)),
                metrics_sha256=digest(Path(__file__).with_name("p5_quality.py")),
                sde_matches_transformers=True, requests=rows,
                all_tp4_tokens_match_sde=all(row["tp4_matches_sde"] for row in rows))
    return report, expected


def compare_capture(reference, actual, prompt_length):
    row = compare(reference, actual, prompt_length)
    row["passed"] = row["token_match"] and max(row["max_abs_logits"], row["max_abs_kv"]) < 1e-2
    return row


def audit(work, case, report, expected):
    bundle = work/"bundle"
    cfg, plan, requests, layout = capture.setup(bundle)
    previous = read(work/"run/result.json")
    rec = read(case/"record.json")
    raw = case/"actual.bin"
    require(requests == read(case/"requests.json") == read(work/"run/requests.json"),
            "unmatched capture requests")
    with tempfile.TemporaryDirectory() as temp:
        batch = Path(temp)/"batch.bin"
        encode(batch, requests, layout, True, 0)
        require(rec["input_sha256"] == digest(case/"batch.bin") == digest(batch),
                "capture workload changed")
    require(rec["bundle_sha256"] == previous["bundle_sha256"] == digest(bundle/"manifest.json")
            and rec["capture_sha256"] == digest(Path(capture.__file__))
            and rec["output_sha256"] == digest(raw), "capture or bundle changed")
    results = decode_output(raw, requests, cfg, True, None)
    execution = rec["execution"]
    audit_execution(execution, requests, results, plan, layout, 0)
    require(execution == previous["execution"], "P4 and P5 execution records differ")
    frames = read_captures(raw, requests, cfg)
    for r, source, guest in zip(report["requests"], requests, results, strict=True):
        require(r["id"] == source["id"] == guest["id"], "wrong request order")
        r["tp4_oracle_vs_sde"] = compare_capture(expected[r["id"]], frames[r["id"]],
                                                len(source["prompt"]))
    report["capture"] = dict(bundle_sha256=rec["bundle_sha256"], output_sha256=rec["output_sha256"],
                             input_sha256=rec["input_sha256"], capture_sha256=rec["capture_sha256"],
                             reader_sha256=digest(Path(__file__).with_name("p5_quality_sde.py")),
                             bytes=raw.stat().st_size, matched_execution=True, atol_strict=1e-2,
                             paired_steps=execution["paired_steps"], commands=execution["commands"])
    report["passed"] = (report["all_tp4_tokens_match_sde"]
                        and all(r["tp4_oracle_vs_sde"]["passed"] for r in report["requests"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="existing SDE TP4 work directory")
    parser.add_argument("--case", type=Path, required=True, help="new TP4 SDE capture directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    report = audit(args.work, args.case, *references(args.checkpoint, args.work))
    write(args.out, report)
    print("SDE TP4 logits and KV pass", report["passed"])
    raise SystemExit(0 if report["passed"] else 1)
