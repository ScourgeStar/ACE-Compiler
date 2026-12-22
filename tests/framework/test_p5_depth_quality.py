"""Portable checks for TP4 H128 SDE captures and the forced feedback experiment."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"experiments/placement"
sys.path.insert(0, str(HERE))
import p5_cadence as bench

try:
    import numpy as np
except ImportError:
    np = None
else:
    import p5_depth_quality as quality


class DepthQualityArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE/"p5_depth_quality.json").read_text(encoding="utf-8"))
        cls.splits = cls.report["splits"]

    def test_provenance(self):
        self.assertEqual(set(self.splits), {"train", "test"})
        self.assertEqual(self.report["atol_strict"], 1e-2)
        for key, path in (("audit", HERE/"p5_depth_quality.py"), ("metrics", HERE/"p5_quality.py"),
                          ("reader", HERE/"p5_quality_sde.py"), ("reference", ROOT/"tests/framework/oracle.py")):
            self.assertEqual(self.report[key + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        for name, split in self.splits.items():
            data = json.loads((HERE/f"p5_depth28_{name}.json").read_text(encoding="utf-8"))
            for key in ("model_sha256", "weights_sha256", "provenance_sha256"):
                self.assertEqual(self.report[key], data[key])
            for key in ("workload_sha256", "tokens_sha256"):
                self.assertEqual(split[key], data[key])
                self.assertNotEqual(self.splits["test"][key], self.splits["train"][key])

    def test_equal_history_and_tolerance(self):
        for name, split in self.splits.items():
            rows = split["requests"]
            if np is not None:
                self.assertEqual(quality.summarize(rows), split["summary"])
            for row, req in zip(rows, bench.workload(name), strict=True):
                p, n = len(req["prompt"]), req["max_new_tokens"]
                self.assertEqual((row["id"], row["prompt_length"], row["generated"]), (req["id"], p, n))
                own = row["tp4_vs_sde"]
                self.assertTrue(own["token_match"])
                self.assertLess(max(own["max_abs_logits"], own["max_abs_kv"]), 1e-2)
                self.assertEqual(own["checked_logits"], 256*n)
                self.assertEqual(own["checked_kv"], 28*2*128*(p+n-1))
                self.assertEqual(own["margin_certified_steps"], n)
                common = row["tp1_common"]
                free = row["tp1_free"]
                aligned = row["tp1_on_tp4_inputs"]
                wrong = free["mismatch_steps_1based"]
                step = wrong[0] if wrong else None
                self.assertEqual(common["first_different_step_1based"], step)
                self.assertEqual(common["common_input_steps"], step or n)
                self.assertEqual(common["kv_rows"], p+(step or n)-1)
                for field in ("max_abs_logits", "max_abs_kv"):
                    per_step = common["step_"+field]
                    self.assertEqual(len(per_step), step or n)
                    self.assertEqual(max(per_step), common[field])
                    for trajectory in (aligned, free):
                        self.assertLessEqual(common[field], trajectory[field])
                        if not wrong:
                            self.assertEqual(common[field], trajectory[field])
                certified = [m > 2*e for m, e in zip(common["step_margin_a"],
                                                     common["step_max_abs_logits"], strict=True)]
                self.assertEqual(sum(certified), common["margin_certified_steps"])
                if wrong:
                    self.assertFalse(certified[-1])
                    self.assertEqual(aligned["mismatch_steps_1based"][0], step)
                    self.assertEqual(row["divergence"]["tp1_margin"], common["step_margin_a"][-1])
                else:
                    self.assertNotIn("divergence", row)
                    self.assertFalse(aligned["mismatch_steps_1based"])

    def test_feedback_amplification(self):
        train = self.splits["train"]["summary"]
        test = self.splits["test"]["summary"]
        self.assertEqual((train["matching_tp1_sequences"], test["matching_tp1_sequences"]), (5, 4))
        self.assertEqual((train["generated"], test["generated"]), (109, 119))
        self.assertEqual((train["common_input_steps"], test["common_input_steps"]), (109, 73))
        self.assertEqual(train["tp1_common"]["margin_certified_steps"], 97)
        self.assertEqual(test["tp1_common"]["margin_certified_steps"], 64)
        self.assertLess(test["tp1_common"]["max_abs_logits"], 1e-2)
        self.assertGreater(test["tp1_common"]["max_abs_kv"], 1e-2)
        self.assertGreater(train["tp1_common"]["max_abs_logits"], 1e-2)
        row = self.splits["test"]["requests"][0]
        d = row["divergence"]
        self.assertEqual((d["step_1based"], d["tp1_token"], d["tp4_token"]), (5, 218, 89))
        self.assertLessEqual(d["tp1_margin"], 2*d["max_abs_logits"])
        self.assertEqual(row["tp1_free"]["mismatch_steps_1based"], list(range(5, 52)))
        self.assertEqual(row["tp1_on_tp4_inputs"]["mismatch_steps_1based"], [5])
        self.assertEqual(test["tp1_free"]["mismatched_steps"], 47)
        self.assertEqual(test["tp1_on_tp4_inputs"]["mismatched_steps"], 1)


@unittest.skipIf(np is None, "requires NumPy")
class ForcedFeedback(unittest.TestCase):
    class Toy:
        def __init__(self):
            self.embedding = np.eye(3, dtype=np.float32)

        def forward(self, prompt, n):
            logits = np.empty((n, 3), dtype=np.float32)
            tokens = np.empty(n, dtype=np.uint32)
            for i in range(n):
                logits[i] = self.embedding[prompt if not i else tokens[i-1:i]][-1]
                tokens[i] = logits[i].argmax()
            return tokens, logits, np.zeros((1, 2, n+len(prompt)-1, 1))

    def test_lookup_is_previous_token_and_oracle_survives(self):
        model = self.Toy()
        prompt = np.array([1, 2])
        history = np.array([0, 1, 2, 1])
        result = quality.force_history(model, prompt, history)
        self.assertEqual(result[0].tolist(), [2, 0, 1, 2])
        self.assertEqual(model.forward(prompt, 4)[0].tolist(), [2]*4)

    def test_invalid_oracle_cannot_silently_bypass_forcing(self):
        class Bypassed(self.Toy):
            def forward(self, prompt, n):
                return ForcedFeedback.Toy().forward(prompt, n)
        with self.assertRaisesRegex(ValueError, "feedback"):
            quality.force_history(Bypassed(), np.array([0]), np.array([1, 2]))


if __name__ == "__main__":
    unittest.main()
