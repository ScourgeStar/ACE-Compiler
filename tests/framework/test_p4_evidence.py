"""Portable checks on the P4 evidence and the two analytical consumers."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path.insert(0, str(HERE))
import p4_qwen7b_azure_eval as replay
from ace_compiler import deployment as deploy
from ace_compiler.framework import read, digest, _check_overlap
from ace_compiler.placement import plan_placement

SHAPES = HERE / "p4_7b_shape_calibration.json"
CFG = replay.normalize_config(read(replay.p3.QWEN7B_CFG_PATH))


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(SHAPES)
        cls.costs = deploy.shape_costs(cls.rows)
        cls.systems = replay.build_p4_calibration(HERE / "p3_qwen7b_summary.json",
                                                 HERE / "p4_7b_tp_baseline.json",
                                                 HERE / "p4_7b_tp_opt.json", SHAPES)

    def test_recompute_calibrated_archive(self):
        report = read(HERE / "p4_qwen7b_azure_projection_v2.json")
        self.assertEqual(report["sources"]["calibration_sha256"], digest(SHAPES))
        self.assertEqual(report["kind"], "analytical_projection")
        self.assertEqual(len(report["runs"]), 576)
        self.assertEqual(json.loads(json.dumps(self.systems)), report["calibration"])
        self.assertTrue(all(r["oom"] == (r["slots"] == 0) for r in report["runs"]))

    def test_every_roi_and_calibration_bucket(self):
        models = {place: replay.Projection(self.systems[f"p4_opt_{tag}_k4_crs"])
                  for place, tag in (("shared", "1x4"), ("full", "full"))}
        for row in self.rows:
            model = models[row["placement"]]
            self.assertEqual(row["refresh_deadline_misses"], 0)
            self.assertEqual(row["roi_2l_us"], (row["roi_end_tick"]-row["roi_begin_tick"])/1e6)
            self.assertEqual(len(row["artifacts"]["stats.txt"]), 64)
            m, b, kv = row["m"], row["b"], row["s_kv"]+1
            pre, dec, _ = deploy._base_latency(CFG, plan_placement(CFG, row["placement"]),
                                                "1x4", m, kv, b, None, self.costs)
            expected = row["roi_2l_us"]*14e-6
            if row["mode"] == "prefill":
                self.assertAlmostEqual(model.prefill(m, 0)[0], expected)
                self.assertAlmostEqual(pre/1000, expected)
                self.assertEqual(row["matrix_ops"], [227584*m]*4)
            else:
                self.assertAlmostEqual(model.decode(b, b*kv)[0], expected)
                self.assertAlmostEqual(dec/1000, expected)
                self.assertEqual(row["commands"], 14+16*b)
                self.assertEqual(row["kv_publications"], 2*b)
                self.assertGreater(row["max_quantum_ns"], 0)
        for model in models.values():
            for b in range(1, 5):
                costs = [model.decode(b, b*(n+1))[0] for n in deploy._CONTEXTS]
                self.assertEqual(costs, sorted(costs))
                self.assertAlmostEqual(model.decode(b, b*321)[0], sum(costs[:2])/2)
        eight = replay.Projection(self.systems["p4_opt_2x4_k4_crs"])
        self.assertEqual(eight.prefill(16, 0), models["shared"].prefill(16, 0))
        self.assertFalse(eight.s["overlap"])

    def test_standalone_is_never_a_paired_training_sample(self):
        opts = dict(costs=self.costs, slots_required=16, rows=16, kv=513)
        result = deploy.recommend(CFG, **opts)
        self.assertEqual(result["selected"]["source"], "analytical-with-standalone-costs")
        self.assertEqual(deploy.validate_deployment(CFG, result), result)
        self.assertEqual({p["batch"] for p in result["candidates"]}, {1, 2, 3, 4})
        self.assertFalse(result["adaptive_policy"]["fit"])
        for change in (dict(measured_only=True), dict(decode_batch=5), dict(private_l2=False)):
            with self.assertRaises(ValueError):
                deploy.recommend(CFG, **opts, **change)
        with self.assertRaises(ValueError):
            deploy.recommend(dict(CFG, num_hidden_layers=2), **opts)
        for rows in (self.rows[:-1], self.rows[:-1]+self.rows[:1],
                     [dict(self.rows[0], refresh_deadline_misses=1)]+self.rows[1:]):
            with self.assertRaises(ValueError):
                deploy.shape_costs(rows)

    def test_legacy_inflight_and_ring_markers_have_distinct_meanings(self):
        rc = dict(pimPrefillOverlapTicks=0, pimTrueOverlapTicks=50, pimActiveWindowTicks=60,
                  pimRingCommands=0)
        guest = dict(paired_in_flight_ticks=29)
        _check_overlap(rc, guest, False)
        fast = dict(rc, pimPrefillOverlapTicks=29, pimRingCommands=3)
        _check_overlap(fast, guest, True)
        for data, ring in ((rc, True), (fast, False), (dict(fast, pimTrueOverlapTicks=28), True),
                           (dict(rc, pimRingCommands=1), False)):
            with self.assertRaisesRegex(ValueError, "overlap counter"):
                _check_overlap(data, guest, ring)

    def test_window_and_numerical_scope(self):
        audit = read(HERE / "p4_heldout_audit.json")
        summary = HERE / "p4_heldout_conv_w1.json"
        self.assertEqual(audit["summary_sha256"], digest(summary))
        self.assertTrue(audit["cross_adaptive_same_windows"])
        self.assertEqual(audit["dedicated_thresholds"], [[0]*3]*3)
        for row in read(summary)["runs"]:
            run = audit["runs"][row["policy"]]
            self.assertAlmostEqual(row["elapsed_ms"], run["elapsed_ns"]/1e6)
            self.assertEqual(run["refresh_deadline_misses"], 0)
            self.assertEqual(run["good_requests"], 8)
        self.assertEqual(audit["numpy_greedy_only"]["tp4"]["matching_requests"], 8)
        self.assertEqual(audit["numpy_greedy_only"]["tp1"]["matching_requests"], 7)
        precision = read(HERE / "p4_precision.json")
        self.assertEqual(set(precision["matched_own_reference"].values()), {48})
        self.assertEqual(precision["different_reference_sequences"], 4)
        checkpoint = read(HERE / "p4_checkpoint_tp4.json")
        self.assertTrue(checkpoint["greedy_match"])
        self.assertEqual(checkpoint["execution"]["prefill_layers"], 56)
        self.assertEqual(sum(len(r["token_ids"]) for r in checkpoint["tokens"]), 3)


if __name__ == "__main__":
    unittest.main()
