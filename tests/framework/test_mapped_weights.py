"""Compare the mapped and eager readers with identical reference arithmetic."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework import mapped_weights, oracle
from framework.mapped_weights import MappedWeights


class MappedWeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "weights.bin"

    def test_rows_and_transpose(self):
        # Include negative zero, subnormals and the largest finite BF16.
        words = np.array([0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x3f80, 0xbf80,
                          0x1234, 0x5678, 0x9abc, 0xdef0], dtype="<u2")
        self.path.write_bytes(words.tobytes())
        with patch.object(mapped_weights, "_BLOCK_WORDS", 5):
            reader = MappedWeights(self.path)
            matrix = reader.bf(3, 4)
        expected = oracle.Reader(self.path).bf(3, 4)
        self.assertEqual(reader.pos, len(reader.data))
        with self.assertRaises(TypeError):
            reader.data[0] = 1
        rows = np.array([2, 0, 2, 1], dtype=np.uint32)
        self.assertEqual(matrix[rows].tobytes(), expected[rows].tobytes())
        for value, ref in ((matrix, expected), (matrix.T, expected.T), (matrix, expected)):
            self.assertEqual(value.shape, ref.shape)
            for i in (-1, *range(len(value))):
                self.assertEqual(value[i].tobytes(), ref[i].tobytes())

    def test_finite_and_size_validation(self):
        # The invalid value is outside the first block and must be rejected
        # without the caller needing to fetch the affected row.
        for word in (0x7f80, 0xff80, 0x7fc0, 0xffff):
            with self.subTest(word=word), patch.object(mapped_weights, "_BLOCK_WORDS", 5):
                self.path.write_bytes(bytes(22) + word.to_bytes(2, "little"))
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    MappedWeights(self.path).bf(3, 4)
        for n in (0, 23):
            self.path.write_bytes(bytes(n))
            with self.assertRaisesRegex(ValueError, "truncated"):
                MappedWeights(self.path).bf(3, 4)
        cfg = dict(model_type="llama", hidden_size=2, intermediate_size=2, num_hidden_layers=1,
                   num_attention_heads=1, vocab_size=3, tie_word_embeddings=True)
        self.path.write_bytes(bytes(2*(6 + 2 + 4 + 7*4) + 1))
        with patch.object(oracle, "EAGER_LIMIT", 0), self.assertRaisesRegex(ValueError, "trailing"):
            oracle.Reference(cfg, self.path)

    def test_exact_prefill_and_decode(self):
        # Exercise GQA, tied/untied LM heads, projection biases, odd prompts,
        # feedback and repeated forward calls while crossing many blocks.
        d, f, kv, v, layers = 32, 48, 16, 37, 2
        for family, tied, bias in (("qwen2", False, True), ("llama", True, False)):
            cfg = dict(model_type=family, hidden_size=d, intermediate_size=f,
                       num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                       vocab_size=v, qkv_bias=bias, tie_word_embeddings=tied)
            count = d*v*(2-int(tied)) + d + layers*(
                2*d + bias*(d+2*kv) + d*(2*d+2*kv+3*f))
            weights = np.random.default_rng(72).standard_normal(count, dtype=np.float32) * 0.25
            path = self.path.with_suffix("." + family)
            path.write_bytes((weights.view(np.uint32) >> 16).astype("<u2").tobytes())
            eager = oracle.Reference(cfg, path)
            with patch.object(oracle, "EAGER_LIMIT", 0), patch.object(mapped_weights, "_BLOCK_WORDS", 119):
                mapped = oracle.Reference(cfg, path)
            for ids in ([1, 14, 1, 3, 36], [0]):
                with self.subTest(model=family, prompt=ids):
                    prompt = np.array(ids, dtype=np.uint32)
                    a, b = eager.forward(prompt, 4), mapped.forward(prompt, 4)
                    for x, y in zip(a, b, strict=True):
                        self.assertEqual(x.shape, y.shape)
                        self.assertEqual(x.dtype, y.dtype)
                        self.assertEqual(x.tobytes(), y.tobytes())


if __name__ == "__main__":
    unittest.main()
