"""P7.1 fixed-width replay invariants and comparisons to frozen inputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[2] / "experiments" / "placement"
sys.path.insert(0, str(HERE))
import p71_service as svc
import p71_calibration as calibration


class MatchedService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.grid = svc.calibrate()

    def simulate(self, trace, arm="legacy", **kwargs):
        return svc.replay(trace, self.model, self.grid, arm=arm, **kwargs)

    def test_no_policy_difference_before_gate(self):
        # Frozen P7 assigned M16 pos0 B1 S128 two different efficiencies
        # despite identical runtime dispatch. Include pos64 and tail tiles.
        for length in (16, 32, 64, 80, 128):
            trace = [(0, 128, 20), (0, length, 1)]
            for rule in svc.RULES:
                with self.subTest(length=length, rule=rule):
                    self.assertEqual(self.simulate(trace, rule=rule),
                                     self.simulate(trace, "aw_pim", rule=rule))

    def test_threshold_and_shape_support(self):
        self.assertEqual(svc.capacity(), 79)
        self.assertNotIn((64, 0, 4, 128), self.grid)
        for pos in (0, 64, 127):
            for m in (16, 32, 64):
                for b in range(1, 5):
                    _, (legacy, aw) = svc.match(self.grid, "nearest", m, pos, b, 4032)
                    self.assertEqual(legacy, aw)
        label, pair = svc.match(self.grid, "same_mb", 64, 128, 1, 128)
        self.assertEqual((label, pair), ("context", self.grid[64, 320, 1, 1280]))
        self.assertEqual(svc.match(self.grid, "same_mb", 64, 320, 3, 1280),
                         ("unsupported", (0., 0.)))
        self.assertEqual(svc.match(self.grid, "nearest", 64, 320, 3, 1280)[0], "other_mb")

    def test_exact_requires_uniform_context(self):
        # B2 with positions 1279 and 1281 has mean 1280 and is still a proxy.
        key = (64, 448, 2, 1280)
        self.assertEqual(svc.match(self.grid, "exact", *key), ("exact", self.grid[key]))
        self.assertEqual(svc.match(self.grid, "exact", *key, uniform=False),
                         ("unsupported", (0., 0.)))
        self.assertEqual(svc.match(self.grid, "same_mb", *key, uniform=False)[0], "context")

    def test_mismatched_arm_rejected(self):
        def tamper(path):
            data = svc.p7.read(path)
            if path.stem == "p7_7b_aw_pim":
                next(r for r in data if r["tag"].endswith("_cross_awpim"))["phase_mode"] = 0
            return data
        with patch.object(svc, "read", tamper), self.assertRaisesRegex(ValueError, "mismatched arm"):
            svc.calibrate()

    def test_no_same_request_overlap_or_early_sampling(self):
        events = []
        out = self.simulate([(0, 129, 3)], arm="aw_pim", events=events)
        self.assertEqual(out["saved_ns"], 0)
        self.assertEqual([i for i, e in enumerate(events) if e["first"]], [20])
        self.assertTrue(all(e["head_ns"] == 0 and not e["decode"] for e in events[:20]))
        self.assertEqual([e["decode"] for e in events[20:]], [[], [0], [0]])
        self.assertTrue(all(e["head_ns"] == self.model.head_cost[1][0] for e in events[20:]))

    def test_first_free_reuse_and_cursor_wrap(self):
        events = []
        self.simulate([(0, 16, n) for n in (10, 80, 80, 80, 80, 80, 80)],
                      events=events, slots=8)
        self.assertEqual([events[i]["slot"] for i in range(0, 49, 7)], [0, 1, 2, 0, 3, 4, 5])
        self.assertEqual(events[42]["decode"], [2, 4, 5, 3])
        self.assertEqual(events[48]["head_ns"], self.model.head_cost[1][0] + self.model.head_cost[4][0])
        for e in events:
            self.assertNotIn(e["prefill"], e["decode"])
            self.assertEqual(len(set(e["decode"])), len(e["decode"]))
            self.assertLessEqual(len(e["decode"]), 4)

    def test_serial_costs_match_p7(self):
        trace = [(0, 150, 8), (0, 65, 1), (0, 195, 12)]
        archived = svc.p7.simulate_p7(trace, self.model)
        replayed = self.simulate(trace, "serial")
        for metric in ("ttft_p99_ms", "tpot_p99_ms", "itl_p99_ms", "goodput_rps"):
            self.assertAlmostEqual(archived[metric], replayed[metric], places=5)
        self.assertEqual(archived["good_requests"], replayed["good"])

    def test_reject_invalid_trace(self):
        for trace in ([], [(0, 4096, 2)], [(0, 0, 2)], [(0, 1, 0)], [(1, 2, 3), (0, 3, 4)]):
            with self.assertRaises(ValueError):
                self.simulate(trace)

    def test_panel_preserves_input_lanes_and_gate_boundary(self):
        e = dict(valid=13, pos=128, layer=8, prefill=0, decode=[2, 1], input_kv=[1700, 300])
        key, point = calibration.shape(e)
        self.assertEqual(key, (16, 2, (128, 448), (1024, 2048)))
        self.assertEqual(point, (128, 13, 8, (1700, 300)))
        points = [point, (192, 2, 4, (900, 1100)), (384, 15, 0, (1600, 301))]
        self.assertIn(calibration.representative(points), points)
        self.assertNotEqual(key, calibration.shape(dict(e, pos=64))[0])
        with self.assertRaises(ValueError):
            calibration.shape(dict(e, prefill=2))


if __name__ == "__main__":
    unittest.main()
