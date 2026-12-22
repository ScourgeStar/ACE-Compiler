"""Long-request error bounds, binary capture failures and archived evidence."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path.insert(0, str(HERE))
try:
    import numpy as np
except ImportError:
    np = None
else:
    import p5_quality as quality
    import p5_quality_sde as sde
    import p5_quality_qwen as qwen
    from ace_compiler.deployment import recommend, runtime_options


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(np is None, "requires NumPy")
class QualityTests(unittest.TestCase):
    def frame(self):
        scores = np.array([[2., 1.], [0., 0.01], [4., 0.]], dtype=np.float32)
        cache = np.zeros((1, 2, 4, 1), dtype=np.float32)
        return scores.argmax(axis=1), scores, cache

    def test_common_prefix_and_margin_bound(self):
        a = self.frame()
        tb, lb, cb = self.frame()
        lb[1, 0] = 0.02
        tb[1] = 0
        # Different sampled inputs make later differences non-comparable.
        lb[2, 0] = 200
        cb[0, 0, :, 0] = [1, 2, 3, 200]
        r = quality.compare(a, (tb, lb, cb), 2)
        self.assertEqual((r["first_different_step_1based"], r["kv_rows"]), (2, 3))
        self.assertEqual(r["step_max_abs_kv"], [2, 3])
        self.assertEqual(r["margin_certified_steps"], 1)
        self.assertAlmostEqual(r["max_abs_logits"], 0.02)
        self.assertEqual(r["max_abs_kv"], 3)
        self.assertEqual(r["checked_logits"], 4)
        self.assertEqual(r["checked_kv"], 6)

    def test_exact_tie_is_not_certified(self):
        t, l, c = self.frame()
        l[0, 1] = l[0, 0]
        r = quality.compare((t, l, c), (t, l, c), 2)
        self.assertTrue(r["token_match"])
        self.assertEqual(r["margin_certified_steps"], 2)
        self.assertEqual(r["min_margin_b"], 0)
        self.assertIsNone(r["first_different_step_1based"])

    def test_reject_nonfinite_wrong_choice_and_wrong_context(self):
        a = self.frame()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            quality.compare(a, a, 3)
        t, l, c = self.frame()
        with self.assertRaisesRegex(ValueError, "greedy"):
            quality.validate((1-t, l, c))
        for slot in (l, c):
            bad = slot.copy()
            bad.flat[-1] = np.nan
            with self.assertRaisesRegex(ValueError, "non-finite"):
                quality.validate((t, bad, c) if slot is l else (t, l, bad))

    def test_binary_capture_integrity(self):
        cfg = dict(vocab_size=2, head_dim=1, num_key_value_heads=1, num_hidden_layers=1)
        requests = [dict(id=3, prompt=[1], max_new_tokens=1, eos_token=None)]
        good = struct.pack("<6I2f2H", 3, 1, 1, 1, 1, 0, 2., 1., 0x3f80, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"actual.bin"
            path.write_bytes(good)
            out = sde.read_captures(path, requests, cfg)
            self.assertEqual(out[3][2][0, 0, 0, 0], 1.)
            for bad in (good[:-1], good+b"x", b"\x04"+good[1:],
                        good[:-4]+struct.pack("<2H", 0x7f80, 0)):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    sde.read_captures(path, requests, cfg)

    def test_context_capacity_boundary(self):
        requests = sde.fixture()
        self.assertEqual(max(len(r["prompt"])+r["max_new_tokens"]-1 for r in requests), 512)
        requests[-1]["max_new_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            sde.normalize_requests(requests, sde.MODEL)

    def test_capture_must_pass_every_check(self):
        a = self.frame()
        t, l, c = self.frame()
        self.assertTrue(qwen.compare_capture(a, (t, l, c), 2)["passed"])
        cache = c.astype(np.float64)
        cache[0, 1, -1, 0] = 0.01
        self.assertFalse(qwen.compare_capture(a, (t, l, cache), 2)["passed"])
        bad = l.copy()
        bad[0, 0] += 0.05
        self.assertFalse(qwen.compare_capture(a, (t, bad, c), 2)["passed"])
        bad = l.copy()
        bad[1] = [0.006, 0.005]
        # Both changes are below atol but cause an incorrect greedy result.
        self.assertFalse(qwen.compare_capture(a, (bad.argmax(axis=1), bad, c), 2)["passed"])

    def test_relative_norm_and_layer_error(self):
        a, b = self.frame(), self.frame()
        b[2][0, 0, 3, 0] = 0.5
        result = quality.compare(a, b, 2)
        self.assertEqual(result["layer_max_abs_kv"], [0.5])
        self.assertIsNone(result["key"]["relative_l2_vs_a"])
        self.assertEqual(result["key"]["mean_abs_error"], 0.125)
        self.assertEqual(quality.compare(b, a, 2)["key"]["relative_l2_vs_a"], 1)

    def test_original_shards_are_pinned_and_expanded_as_k_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"config.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                qwen.shard_index(Path(tmp))
            values = np.array([[1, -2, 3], [0.5, -1.25, 0]], dtype="<f4")
            raw = (values.view("<u4") >> 16).astype("<u2")
            path.write_bytes(b"header00" + raw.tobytes())
            memory = qwen.tensor({"weight": (path, 8, (2, 3))}, "weight")
            expanded = qwen.expand(memory.T)
            del memory
            np.testing.assert_equal(expanded, values.T)
            self.assertTrue(expanded.flags.c_contiguous)


@unittest.skipUnless(np is not None and os.getenv("ACE_TEST_FRAMEWORK") == "1",
                     "needs ACE compiler, NumPy and SDE")
class QualityDeploymentIntegration(unittest.TestCase):
    def test_mixed_dispatch_preserves_full_capture(self):
        # The default dedicated policy chooses Cross for every eligible pair.
        # Exercise both decisions in a single request stream under the TTFT goal.
        cfg, requests = sde.normalize_config(sde.MODEL), sde.fixture()
        decision = recommend(cfg, cores=5, mem_gib=2, slots_required=len(requests),
                             max_seq=512, generation=48, decode_batch=4, rows=64, kv=48,
                             capture=True, replica_budgets=[], latency_goal="ttft")
        opts = runtime_options(decision, "sde")
        self.assertEqual(decision["prefill_grid"], "1x4")
        self.assertTrue(opts["decode_thread"])
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            bundle = case/"bundle"
            sde.write(case/"model.json", sde.MODEL)
            sde.build(case/"model.json", None, bundle, deployment=decision)
            _, plan, manifest = sde.open_bundle(bundle)
            archived = load(HERE/"p5_quality_sde.json")
            self.assertEqual(manifest["sha256"]["weights.bin"], archived["weights_sha256"])
            layout = sde.layout_for(cfg, plan, 4, opts["prefill_slice_layers"],
                                    opts["decode_batch"], requests)
            layout["attention_order"] = opts["attention_order"]
            mode = sde.MODES[opts["policy"]]
            sde.encode(case/"batch.bin", requests, layout, True, mode)
            ex = sde.launch(bundle, case, "sde", opts["policy"], None, layout, 0)
            raw = case/"actual.bin"
            results = sde.decode_output(raw, requests, cfg, True, None)
            sde.audit_execution(ex, requests, results, plan, layout, mode)
            eligible = sum(bool(p and d) for _, p, d, _ in ex["events"])
            self.assertGreater(ex["paired_steps"], 0)
            self.assertLess(ex["paired_steps"], eligible)
            self.assertEqual(sha(raw), archived["runs"]["tp4-k4-b4-serial"]["output_sha256"])


class QualityArchiveTests(unittest.TestCase):
    def check_code(self, data, source):
        self.assertEqual(data["reference_code_sha256"], sha(ROOT/"tests/framework/oracle.py"))
        self.assertEqual(data["metrics_sha256"], sha(HERE/"p5_quality.py"))
        self.assertEqual(data["audit_sha256"], sha(HERE/source))

    def check_metrics(self, row, prompt, generated, depth, vocab, kv_dim):
        n = row["first_different_step_1based"] or generated
        self.assertEqual(row["generated"], generated)
        self.assertEqual(row["common_input_steps"], n)
        self.assertEqual(row["token_match"], row["first_different_step_1based"] is None)
        self.assertEqual(row["kv_rows"], prompt+n-1)
        self.assertEqual(row["checked_logits"], vocab*n)
        self.assertEqual(row["checked_kv"], depth*2*kv_dim*row["kv_rows"])
        self.assertEqual(len(row["layer_max_abs_kv"]), depth)
        self.assertEqual(max(row["layer_max_abs_kv"]), row["max_abs_kv"])
        self.assertEqual(max(row["max_abs_k"], row["max_abs_v"]), row["max_abs_kv"])
        for k in ("step_max_abs_logits", "step_max_abs_kv", "step_margin_a", "step_margin_b"):
            self.assertEqual(len(row[k]), n)
            self.assertTrue(all(math.isfinite(x) and x >= 0 for x in row[k]))
        for k in ("logits", "kv"):
            self.assertEqual(max(row[f"step_max_abs_{k}"]), row[f"max_abs_{k}"])
        for k in ("a", "b"):
            self.assertEqual(min(row[f"step_margin_{k}"]), row[f"min_margin_{k}"])
        certified = [margin > 2*error for margin, error in
                     zip(row["step_margin_a"], row["step_max_abs_logits"])]
        self.assertEqual(sum(certified), row["margin_certified_steps"])
        if not row["token_match"]:
            self.assertFalse(certified[-1])

    def test_7b_scope_and_provenance(self):
        real = load(HERE/"p5_quality_qwen.json")
        short = load(HERE/"p4_checkpoint_tp4.json")
        source = ROOT/"tests/framework/qwen7b_reference.json"
        self.assertEqual(real["sde_output_sha256"], short["output_sha256"])
        self.assertEqual(real["revision"], short["revision"])
        self.check_code(real, "p5_quality_qwen.py")
        self.assertEqual(real["transformers_reference_sha256"], sha(source))
        self.assertEqual(real["shard_index_sha256"], load(source)["sha256"]["model.safetensors.index.json"])
        capture = real["capture"]
        self.assertEqual(capture["bundle_sha256"], short["bundle_sha256"])
        self.assertEqual(capture["capture_sha256"], sha(HERE/"p5_quality_capture.py"))
        self.assertEqual(capture["reader_sha256"], sha(HERE/"p5_quality_sde.py"))
        self.assertNotEqual(capture["output_sha256"], short["output_sha256"])
        self.assertTrue(capture["matched_execution"])
        self.assertEqual(capture["paired_steps"], short["execution"]["paired_steps"])
        self.assertEqual(capture["commands"], short["execution"]["commands"])
        self.assertEqual(capture["atol_strict"], 1e-2)
        self.assertTrue(real["sde_matches_transformers"])
        self.assertTrue(real["all_tp4_tokens_match_sde"])
        self.assertEqual(real["layers"], 28)
        self.assertEqual(len(real["requests"]), 2)
        expected_bytes = 0
        for row, original in zip(real["requests"], load(source)["requests"], strict=True):
            p, g = len(original["prompt"]), len(original["token_ids"])
            self.assertEqual(row["id"], original["id"])
            self.assertEqual(row["prompt_length"], p)
            self.assertTrue(row["tp1_matches_sde"] and row["tp4_matches_sde"])
            self.assertEqual(row["transformers_gaps"], original["top_two_logit_gaps"])
            self.check_metrics(row["tp1_vs_tp4"], p, g, 28, 152064, 512)
            self.assertEqual(row["tp1_vs_tp4"]["margin_certified_steps"], g)
            actual = row["tp4_oracle_vs_sde"]
            self.check_metrics(actual, p, g, 28, 152064, 512)
            self.assertTrue(actual["passed"] and actual["token_match"])
            self.assertEqual(actual["margin_certified_steps"], g)
            self.assertEqual(actual["max_abs_kv"], 0)
            self.assertLess(max(actual["max_abs_logits"], actual["max_abs_kv"]), 1e-2)
            expected_bytes += 4*(4+p+g+g*152064) + 2*28*2*512*(p+g-1)
        self.assertEqual(capture["bytes"], expected_bytes)
        self.assertEqual(sum(r["tp4_oracle_vs_sde"]["checked_logits"] for r in real["requests"]), 456192)
        self.assertEqual(sum(r["tp4_oracle_vs_sde"]["checked_kv"] for r in real["requests"]), 372736)
        self.assertTrue(real["passed"])

    def test_synthetic_archived_evidence(self):
        report = load(HERE/"p5_quality_sde.json")
        self.assertTrue(report["passed"])
        self.check_code(report, "p5_quality_sde.py")
        self.assertEqual(report["weights_sha256"], load(HERE/"p4_precision.json")["weights_sha256"])
        self.assertEqual(len(report["runs"]), 12)
        for tp in (1, 4):
            hashes = set()
            for k, b in ((2, 3), (4, 4)):
                for mode in ("serial", "cross", "adaptive"):
                    row = report["runs"][f"tp{tp}-k{k}-b{b}-{mode}"]
                    hashes.add(row["output_sha256"])
                    self.assertEqual(row["peak_decode_batch"], b)
                    self.assertEqual(row["decode_steps"], 183)
                    self.assertEqual(row["chunks"], 15)
                    self.assertEqual(bool(row["paired_steps"]), mode != "serial")
            self.assertEqual(len(hashes), 1)
            rows = report["oracle_a_vs_sde_b"][f"tp{tp}"]
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(r["generated"] for r in rows), 189)
            self.assertEqual(max(r["kv_rows"] for r in rows), 512)
            for r in rows:
                self.assertTrue(r["passed"] and r["token_match"])
                self.check_metrics(r, r["prompt_length"], r["generated"], 8, 256, 128)
                for metric in ("logits", "kv"):
                    self.assertLess(r[f"max_abs_{metric}"], 1e-2)
        near_tie = next(r for r in report["sde_tp1_a_vs_tp4_b"] if r["id"] == 5)
        self.assertEqual(near_tie["first_different_step_1based"], 3)
        self.assertEqual(near_tie["common_input_steps"], 3)
        drift = report["sde_tp1_a_vs_tp4_b"]
        for r in drift:
            self.check_metrics(r, r["prompt_length"], r["generated"], 8, 256, 128)
        self.assertEqual([r["first_different_step_1based"] for r in drift], [31, 6, None, None, 3, None])
        self.assertEqual(sum(r["common_input_steps"] for r in drift), 124)
        self.assertEqual(sum(r["margin_certified_steps"] for r in drift), 115)


if __name__ == "__main__":
    unittest.main()
