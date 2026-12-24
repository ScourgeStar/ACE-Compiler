"""P8 prediction and scoring tests using synthetic ROI rows only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/placement"))
import p8_analysis as p8


def rows(name, times=(90, 35, 130, 112, 109)):
    return [dict(case=name, arm=a, roi_us=t) for a, t in zip(p8.ARMS, times)]


class Prospective(unittest.TestCase):
    def test_design_and_frozen_audit_targets(self):
        frozen = p8.checked_predictions()
        design = p8.cases()
        self.assertEqual(len(design), 16)
        self.assertEqual(len({r["case"] for r in design}), 16)
        self.assertEqual([c["delta_ns"] for c in frozen["cases"][:12]],
                         [27498030, 4230604, 0, 27498030, 27321015, 27321015,
                          23846487, 4230604, 27498030, 14308812, 14308812, 0])
        for spec, pred in zip(design, frozen["cases"]):
            self.assertEqual(spec, {k: pred[k] for k in spec})
            self.assertIs(type(spec["gate"]), bool)
            self.assertEqual(spec["gate"], spec["pos"] >= 128)
            self.assertEqual(spec["groups"], 1)
            self.assertEqual(len(spec["input_kv"]), spec["batch"])
            self.assertLessEqual(spec["p_start"] + spec["p_layers"], spec["d_layers"])
            if spec["stage"] == "C":
                self.assertEqual((spec["p_layers"], spec["d_layers"]), (4, 28))

    def test_changed_archive_fails_before_scoring(self):
        frozen = p8.checked_predictions()
        frozen["cases"][0]["delta_ns"] += 1
        original = p8.svc.read
        def read(path):
            return frozen if path == p8.FROZEN else original(path)
        with patch.object(p8.svc, "read", side_effect=read), self.assertRaisesRegex(
                ValueError, "changed"):
            p8.summarize(rows("moderate"))

    def test_known_shape_vs_uncovered_and_heterogeneous_lanes(self):
        c = {p["case"]: p for p in p8.checked_predictions()["cases"]}
        self.assertEqual(c["uncovered_b3"]["shape_match_only"], "unsupported")
        self.assertFalse(c["uncovered_b3"]["supported"])
        self.assertEqual(c["tail17"]["shape_match_only"], "exact")
        self.assertEqual(c["mixed"]["input_kv"], [1142, 1308])
        self.assertEqual(c["mixed"]["predicted_ns"], c["uniform"]["predicted_ns"])
        self.assertEqual(c["tail17"]["predicted_ns"], c["tail32"]["predicted_ns"])
        self.assertEqual(c["no_gate"]["delta_ns"], 0)
        self.assertTrue(c["threshold"]["gate"])


class Score(unittest.TestCase):
    def test_measured_serial_and_decomposition(self):
        report = p8.summarize(rows("moderate", (90000, 35000, 130000, 112000, 109000)))
        case = report["cases"]["moderate"]
        self.assertEqual(case["serial_minus_standalones_us"], 5000)
        x = case["contrasts"]
        self.assertEqual(x["serial_minus_basic"]["measured_us"], 18000)
        self.assertEqual(x["serial_minus_aware"]["measured_us"], 21000)
        self.assertEqual(x[p8.DELTA]["measured_us"], 3000)
        self.assertAlmostEqual(x[p8.DELTA]["measured_pct"], 100*3000/112000)
        self.assertEqual(x[p8.DELTA]["predicted_us"], 27498.03)
        self.assertAlmostEqual(x[p8.DELTA]["with_measured_standalones_us"],
                               (round(35e6*.9021209675049456)-round(35e6*.31314474491475813))/1000)
        for e in x.values():
            self.assertAlmostEqual(e["signed_error_us"], e["standalone_component_us"] + e["residual_us"])
        self.assertEqual(report["by_stage"]["A"]["direction_matches"], 1)

    def test_partial_and_invalid_arms(self):
        incomplete = rows("long")[:-1]
        report = p8.summarize(incomplete)
        self.assertFalse(report["complete"])
        self.assertEqual(report["cases"], {})
        self.assertEqual(report["missing"]["long"], ["aware"])
        self.assertEqual(report["by_stage"]["A"]["scored"], 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p8.summarize(incomplete * 2)
        for edit in [dict(arm="other"), dict(case="invalid"), dict(roi_us=0), dict(roi_us=True),
                     dict(roi_us=float("nan")), dict(roi_us=float("inf"))]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                p8.summarize([{**incomplete[0], **edit}])

    def test_negative_effect_retained_and_fallback_not_scored(self):
        report = p8.summarize(rows("cross1", (90, 35, 130, 120, 150)) + rows("uncovered_b3"))
        case = report["cases"]["cross1"]
        self.assertEqual(case["regret_us"], 30)
        self.assertEqual(case["contrasts"]["serial_minus_aware"]["measured_us"], -20)
        self.assertFalse(case["contrasts"][p8.DELTA]["same_direction"])
        fallback = report["cases"]["uncovered_b3"]
        self.assertIsNone(fallback["regret_us"])
        self.assertNotIn("signed_error_us", fallback["contrasts"][p8.DELTA])
        summary = report["by_stage"]["C"]
        self.assertEqual((summary["complete"], summary["scored"]), (2, 1))
        self.assertEqual(summary["worst_aware_slowdown_pct"], 25)
        self.assertEqual(summary["delta_mae_us"], 4230.604 + 30)

    def test_2p2d_history_and_depth_checks_separate(self):
        report = p8.summarize(rows("long_2p2d") + rows("long_2p14d") +
                              rows("long", (190, 480, 680, 650, 620)))
        history = report["cases"]["long_2p2d"]["history"]
        self.assertIsNone(history["p71_us"]["prefill"])
        self.assertIsNone(history["new_minus_p71_pct"]["prefill"])
        self.assertAlmostEqual(history["delta_change_us"], 3 - 302.186)
        self.assertEqual(report["by_stage"]["A"]["complete"], 1)
        self.assertEqual(report["controls"]["2p14d"]["complete"], 1)
        self.assertEqual(report["depth_checks"]["long"]["prefill_minus_scaled_us"], 10)
        self.assertEqual(report["depth_checks"]["long"]["decode_minus_scaled_us"], -10)

    def test_all_cases_and_order_invariance(self):
        inputs = [r for c in p8.cases() for r in rows(c["case"])]
        report = p8.summarize(inputs)
        self.assertTrue(report["complete"])
        self.assertEqual(report["missing"], {})
        self.assertEqual(report, p8.summarize(reversed(inputs)))
        self.assertEqual(report["paired_checks"]["mixed_minus_uniform"]["predicted_delta_change_us"], 0)
        self.assertEqual(report["cases"]["no_gate"]["chosen"], "basic")


if __name__ == "__main__":
    unittest.main()
