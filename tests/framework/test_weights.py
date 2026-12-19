"""Run with python3 -B tests/framework/test_weights.py.

Set ACE_TEST_LLAMA_MODEL to the original tiny Llama directory for the
optional local checkpoint regression. All other cases use generated inputs.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler import weights
from ace_compiler.weights import normalize_config, prepare_weights


LLAMA = json.loads((ROOT / "models/llama-tiny-cross.json").read_text())
QWEN = json.loads((ROOT / "models/qwen-tiny-cross.json").read_text())
SMALL = dict(model_type="qwen2", hidden_size=4, num_attention_heads=2,
             num_key_value_heads=1, intermediate_size=6, num_hidden_layers=1,
             vocab_size=5, max_position_embeddings=16)


def fixture():
    """Construct an independent non-square, nonuniform one-layer ABI example."""
    tensors = {}
    stream = bytearray()

    def add(name, rows, cols=None, transpose=False):
        shape = [rows, cols] if cols else [rows]
        words = list(range(0x3d00 + len(stream)//2, 0x3d00 + len(stream)//2 + rows*(cols or 1)))
        fmt = f"<{len(words)}H"
        tensors[name] = (shape, struct.pack(fmt, *words))
        if transpose:
            words = [value for col in range(cols) for value in words[col::cols]]
        stream.extend(struct.pack(fmt, *words))

    add("model.embed_tokens.weight", 5, 4)
    add("model.norm.weight", 4)
    add("lm_head.weight", 5, 4)
    prefix = "model.layers.0."
    add(prefix + "input_layernorm.weight", 4)
    add(prefix + "post_attention_layernorm.weight", 4)
    for name, n in (("q", 4), ("k", 2), ("v", 2)):
        add(prefix + f"self_attn.{name}_proj.bias", n)
    for name, n in (("q", 4), ("k", 2), ("v", 2), ("o", 4)):
        add(prefix + f"self_attn.{name}_proj.weight", n, 4, True)
    add(prefix + "mlp.gate_proj.weight", 6, 4, True)
    add(prefix + "mlp.up_proj.weight", 6, 4, True)
    add(prefix + "mlp.down_proj.weight", 4, 6, True)
    return tensors, bytes(stream)


def write_shard(path, tensors, mutate=None):
    header, payload = {}, bytearray()
    for name, (shape, data) in reversed(list(tensors.items())):
        header[name] = dict(dtype="BF16", shape=shape,
                            data_offsets=[len(payload), len(payload) + len(data)])
        payload.extend(data)
    if mutate:
        mutate(header)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.cfg = self.directory / "config.json"
        self.cfg.write_text(json.dumps(SMALL))
        self.shard = self.directory / "model.safetensors"
        self.output = self.directory / "prepared" / "weights.bin"

    def test_defaults_and_model_geometry(self):
        c = normalize_config(SMALL)
        self.assertEqual(c["head_dim"], 2)
        self.assertNotIn("head_dim", SMALL)
        self.assertTrue(c["qkv_bias"])
        self.assertFalse(c["tie_word_embeddings"])
        self.assertEqual(c, normalize_config(c))
        self.assertFalse(normalize_config(dict(SMALL, model_type="llama"))["qkv_bias"])
        for key in ("vocab_size", "max_position_embeddings", "hidden_size", "num_hidden_layers"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                normalize_config({k: v for k, v in SMALL.items() if k != key})
        for key, bad in dict(model_type="mixtral", num_attention_heads=0, num_key_value_heads=3,
                             head_dim=3, hidden_size=6, vocab_size=-1, num_local_experts=2,
                             num_experts_per_tok=2, qkv_bias="false", tie_word_embeddings=1,
                             torch_dtype="float16", dtype="int8", mlp_bias=True, hidden_act="gelu",
                             rms_norm_eps=0, rope_theta=float("nan"), rope_scaling={},
                             use_sliding_window=True, quantization_config={}).items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                normalize_config(dict(SMALL, **{key: bad}))

    def test_synthetic_streams(self):
        for cfg, size, sha in (
            (LLAMA, 1312000, "ce5bd38745c5893726dfc409479c7922ef463dcde4bb3b1381275bc9a6ac2484"),
            (QWEN, 723200, "926f6eef5e684151f4f70c19b3c0a85175c46c2ff3bd6884390a08cabc183829"),
        ):
            with self.subTest(model=cfg["model_type"]):
                prepare_weights(cfg, None, self.output)
                self.assertEqual(self.output.stat().st_size, size)
                self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(), sha)

    def test_untied_bias_and_transpose(self):
        tensors, expected = fixture()
        write_shard(self.shard, tensors)
        # Block cuts at every word, inside rows, and across rows. Dimensions
        # include 6x4 and 4x6 so a wrong final seek corrupts the next tensor.
        for width in (1, 3, 4, 5, 7, 13, 23, 24, weights._BLOCK_WORDS):
            with self.subTest(block=width), patch.object(weights, "_BLOCK_WORDS", width):
                prepare_weights(SMALL, self.directory, self.output)
                self.assertEqual(self.output.read_bytes(), expected)
        with self.assertRaises(ValueError):
            prepare_weights(SMALL, self.directory, self.shard)

    @patch.object(weights, "_BLOCK_WORDS", 5)
    def test_sharded_and_incorrect_index(self):
        tensors, expected = fixture()
        index, mapping = self.directory / "model.safetensors.index.json", {}
        for i in range(2):
            subset = dict(list(tensors.items())[i::2])
            filename = f"part-{i}.safetensors"
            write_shard(self.directory / filename, subset)
            mapping.update(dict.fromkeys(subset, filename))
        index.write_text(json.dumps(dict(weight_map=mapping)))
        prepare_weights(SMALL, self.directory, self.output)
        self.assertEqual(self.output.read_bytes(), expected)
        mapping["lm_head.weight"] = "part-1.safetensors"
        index.write_text(json.dumps(dict(weight_map=mapping)))
        with self.assertRaisesRegex(ValueError, "Index disagrees"):
            prepare_weights(SMALL, self.directory, self.output)

    @patch.object(weights, "_BLOCK_WORDS", 7)
    def test_tied_head(self):
        cfg = dict(SMALL, tie_word_embeddings=True)
        self.cfg.write_text(json.dumps(cfg))
        tensors, expected = fixture()
        shape, data = tensors["model.embed_tokens.weight"]
        tensors["lm_head.weight"] = shape, data[:-1] + bytes([data[-1] ^ 1])
        write_shard(self.shard, tensors)
        with self.assertRaisesRegex(ValueError, "Tied LM head"):
            prepare_weights(cfg, self.directory, self.output)
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
        for redundant in (True, False):
            if not redundant:
                del tensors["lm_head.weight"]
            write_shard(self.shard, tensors)
            prepare_weights(cfg, self.directory, self.output)
            # Embedding (40 B) and norm (8 B) remain. The head (40 B) is omitted.
            self.assertEqual(self.output.read_bytes(), expected[:48] + expected[88:])

    @patch.object(weights, "_BLOCK_WORDS", 32768)
    def test_bounded_payload_memory(self):
        # 2 MiB embedding, redundant tied head and multi-block projections.
        # Exclude fixture setup from the allocation measurement.
        cfg = normalize_config(dict(SMALL, hidden_size=256, intermediate_size=1030,
                                    vocab_size=4096, tie_word_embeddings=True))
        self.cfg.write_text(json.dumps(cfg))
        tensors = {name: (list(shape), b"\x80\x3f" * math.prod(shape))
                   for name, shape, _ in weights._specs(cfg)}
        expected_size = sum(len(data) for _, data in tensors.values())
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
        write_shard(self.shard, tensors)
        for source in (self.directory, None):
            with self.subTest(source=source):
                tracing = tracemalloc.is_tracing()
                if not tracing:
                    tracemalloc.start()
                try:
                    prepare_weights(cfg, source, self.output)
                    if not tracing:
                        self.assertLess(tracemalloc.get_traced_memory()[1], 1 << 20)
                finally:
                    if not tracing:
                        tracemalloc.stop()
                self.assertEqual(self.output.stat().st_size, expected_size)
                with self.output.open("rb") as f:
                    if source:
                        while data := f.read(65536):
                            self.assertEqual(data, b"\x80\x3f" * (len(data) // 2))
                    else:
                        # Independent digests avoid repeating the first SHAKE block.
                        self.assertNotEqual(f.read(65536), f.read(65536))

    def test_bad_checkpoint_preserves_output(self):
        tensors, _ = fixture()
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous")
        for mutate in (lambda h: h["lm_head.weight"].update(dtype="F16"),
                       lambda h: h["lm_head.weight"].update(shape=[4, 5]),
                       lambda h: h["lm_head.weight"].update(shape=[5.0, 4]),
                       lambda h: h["lm_head.weight"].update(data_offsets=[0, 40]),
                       lambda h: h.pop("lm_head.weight")):
            write_shard(self.shard, tensors, mutate)
            with self.assertRaises(ValueError):
                prepare_weights(SMALL, self.directory, self.output)
        write_shard(self.shard, tensors)
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            prepare_weights(dict(SMALL, vocab_size=7), self.directory, self.output)
        with self.assertRaisesRegex(ValueError, "model_type"):
            prepare_weights(dict(SMALL, model_type="llama", qkv_bias=True),
                            self.directory, self.output)
        self.shard.write_bytes(self.shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            prepare_weights(SMALL, self.directory, self.output)
        self.assertEqual(self.output.read_bytes(), b"previous")

    @unittest.skipUnless(os.getenv("ACE_TEST_LLAMA_MODEL"), "set ACE_TEST_LLAMA_MODEL for local Llama")
    def test_original_llama_checkpoint(self):
        prepare_weights(LLAMA, Path(os.environ["ACE_TEST_LLAMA_MODEL"]), self.output)
        self.assertEqual(hashlib.sha256(self.output.read_bytes()).hexdigest(),
                         "621eba76f5b247530ac8ba4d9fd7ddaf5f2bb6ec9335403e471d00557c29eaca")


if __name__ == "__main__":
    unittest.main()
