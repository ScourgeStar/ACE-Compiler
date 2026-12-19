"""Small analytic fixtures. Run with python3 -B tests/framework/test_oracle.py."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.oracle import Reference, check, project


def bf_words(values):
    # Fixture entries are all exactly representable in BF16.
    return b"".join(struct.pack("<f", x)[2:] for x in values)


class OracleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.config = root / "config.json"
        self.weights = root / "weights.bin"
        self.actual = root / "actual.bin"
        cfg = dict(model_type="qwen2", hidden_size=2, intermediate_size=2,
                   num_hidden_layers=1, num_attention_heads=1, vocab_size=3,
                   max_position_embeddings=16, qkv_bias=True, tie_word_embeddings=False)
        self.config.write_text(json.dumps(cfg))
        emb = [1, 0, 0, 1, -1, -1]
        head = [0, 1, 2, 0, -1, -1]
        biases = [2, 3, 1, 0, 2, -1]
        self.weights.write_bytes(bf_words(emb + [1, 1] + head + [1] * 4 + biases + [0] * 28))
        # All projections have zero weights. Each output is therefore the
        # normalized embedding of the previous ID times the separate LM head.
        # K rotates [1,0] by 0, then 1 radian. V is the constant [2,-1].
        a = 1.4140625  # BF16 RMSNorm of [1,0] in the nonzero lane
        self.output = (struct.pack("<7I", 42, 1, 2, 2, 0, 1, 0) +
                       struct.pack("<6f", 0, 2*a, -a, a, 0, -a) +
                       bf_words([1, 0, 0.5390625, 0.83984375, 2, -1, 2, -1]))
        self.actual.write_bytes(self.output)
        self.model = Reference(cfg, self.weights)

    def test_qwen2_bias_untied_and_greedy_feedback(self):
        result = check(self.model, self.actual, 0.0)
        self.assertTrue(result["passed"])
        record, = result["requests"]
        self.assertEqual(record["token_ids"], [1, 0])
        self.assertEqual(record["logits_checked"], 6)
        self.assertEqual(record["kv_checked"], 8)
        np.testing.assert_array_equal(self.model.layers[0]["q_bias"], [2, 3])

    def test_bias_rounding_order(self):
        # Adding 1 before the first pair loses it to nearest-even rounding.
        # Adding the same bias after a scalar GEMV preserves it.
        z = np.ones((1, 4), dtype=np.float32)
        w = {"q": np.array([[2**24], [0], [-2**24], [0]], dtype=np.float32),
             "q_bias": np.ones(1, dtype=np.float32)}
        self.assertEqual(project(z, w, "q", True)[0, 0], 0)
        self.assertEqual(project(z, w, "q", False)[0, 0], 1)

    def test_cli_rejects_corruption(self):
        for case, data in {
            "cache": self.output[:-2] + bf_words([0]),
            "logit": self.output[:28] + struct.pack("<f", 0.5) + self.output[32:],
            "greedy": self.output[:20] + struct.pack("<I", 0) + self.output[24:],
            "truncated": self.output[:-1],
            "duplicate": self.output * 2,
        }.items():
            with self.subTest(case=case):
                self.actual.write_bytes(data)
                proc = subprocess.run([
                    sys.executable, "-B", Path(__file__).with_name("oracle.py"),
                    "--config", self.config, "--weights", self.weights, "--actual", self.actual
                ], text=True, capture_output=True)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertFalse(json.loads(proc.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
