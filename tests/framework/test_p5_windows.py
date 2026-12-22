"""Portable checks for the P5 matched window archive and contrast estimator."""
import copy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[2] / "experiments/placement"
sys.path.insert(0, str(HERE))
import p5_windows as w


def example(name, baseline, candidate):
    return dict(window=name, runs={
        "serial": dict(elapsed_ns=baseline, good_requests=3),
        "cross": dict(elapsed_ns=candidate, good_requests=4)})


class ContrastTests(unittest.TestCase):
    def test_strata_and_pairing(self):
        sample = [example(n, 100, 50) for n in w.NAMES]
        scenarios = list(w.resamples(sample))
        self.assertEqual(len(scenarios), 3**6)
        for row in scenarios:
            self.assertEqual(sum(r["window"].startswith("code_") for r in row), 3)
            self.assertEqual(len(row), 6)
        fewer = [r for r in sample if r["window"] != w.CONTROL]
        self.assertEqual(len(list(w.resamples(fewer))), 3**3 * 2**2)
        contrast = w.contrast(fewer, "serial", "cross")
        self.assertEqual(contrast["faster_windows"], 5)
        self.assertEqual(contrast["speedup_interval_95"], [2, 2])

    def test_ratio_of_sums_and_small_samples(self):
        a, b = example("code_w0", 100, 50), example("code_w1", 200, 200)
        result = w.contrast([a, b], "serial", "cross")
        self.assertEqual(result["elapsed_speedup"], 300/250)
        self.assertEqual(result["goodput_delta_rps"], 8e9/250 - 6e9/300)
        self.assertEqual(result["speedup_interval_95"], [1, 2])
        self.assertIsNone(w.contrast([a], "serial", "cross")["speedup_interval_95"])


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = w.read(HERE / "p5_windows.json")
        cls.data = cls.archive["evidence"]
        cls.summary = cls.archive["summary"]

    def test_recompute_and_window_separation(self):
        self.assertEqual(w.fingerprint(self.data), self.archive["evidence_sha256"])
        self.assertEqual(w.summarize(self.data), self.summary)
        groups = self.summary["groups"]
        self.assertEqual(groups["primary"]["requests"], 40)
        self.assertEqual(groups["retained"]["windows"], [w.CONTROL])
        self.assertEqual(groups["all_matched"]["tp4_matching"], 48)
        self.assertEqual(groups["all_matched"]["tp1_matching"], 40)
        self.assertEqual(groups["all_matched"]["numpy_tp1_vs_tp4"]["common_steps"], 583)
        self.assertEqual(groups["all_matched"]["numpy_tp1_vs_tp4"]["margin_certified_steps"], 531)
        self.assertEqual(groups["all_matched"]["same_dispatch_windows"], 6)
        self.assertEqual(groups["all_matched"]["same_cross_adaptive_schedule"], 6)
        self.assertEqual(groups["all_matched"]["cross_vs_serial"]["bootstrap_draws"], 729)
        for kind in w.TARGETS:
            cursor = 1200
            for name in groups[kind]["windows"]:
                start, end = self.data["windows"][name]["rows_half_open"]
                self.assertGreaterEqual(start, cursor)
                self.assertEqual(end-start, 8)
                cursor = end
        self.assertEqual(groups["all_matched"]["output_tokens"],
                         groups["primary"]["output_tokens"] + groups["retained"]["output_tokens"])

    def test_same_schedule_sensitivity(self):
        groups = self.summary["groups"]
        for key in ("all_matched", "primary"):
            full = groups[key]
            fixed = groups[key + "_same_schedule"]
            self.assertEqual(set(full["windows"]) - set(fixed["windows"]), {"conv_w0"})
            self.assertEqual(full["same_schedule_all_policies"], len(fixed["windows"]))
            self.assertEqual(full["cross"]["pim_commands"] - full["serial"]["pim_commands"], 56)
            self.assertEqual(fixed["cross"]["pim_commands"], fixed["serial"]["pim_commands"])
            for counter in ("matrix_ops", "pim_macs", "kv_publications"):
                self.assertEqual(len({full[p][counter] for p in w.POLICIES}), 1)

    def test_reject_missing_window_or_conflicting_elf(self):
        data = copy.deepcopy(self.data)
        del data["windows"][w.CONTROL]
        with self.assertRaisesRegex(ValueError, "six matched"):
            w.summarize(data)
        data = copy.deepcopy(self.data)
        old = next(s for s in data["origins"] if s["retained_control"])
        old["identity"]["bundle"]["ace-gem5"] = "unrelated"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            w.summarize(data)

    def test_reject_control_and_counter_substitution(self):
        name = "conv_w2"
        meta = self.summary["trace_meta"][name]
        for kind, value in (("ttft_slo_ns", 1), ("rows_half_open", [1201, 1209]),
                            ("source_requests_sha256", "different")):
            with self.subTest(key=kind), self.assertRaises(ValueError):
                w.check_window(name, dict(self.data["windows"][name], **{kind: value}), meta)
        for kind, value in (("refresh_deadline_misses", 1), ("pim_commands", 1),
                            ("matrix_ops_by_core", [1]*5), ("pim_macs", 1), ("kv_publications", 1),
                            ("quanta_by_channel", [1]*4), ("rank_jobs", 0), ("kv_visibility_ticks", 0),
                            ("dispatch_windows", 99),
                            ("batch_histogram", [1, 1, 1, 1]), ("latency_ns", [[1, 0]]*8),
                            ("goodput_rps", -1), ("max_quantum_ns", 0)):
            row = copy.deepcopy(self.data["windows"][name])
            row["runs"]["cross"][kind] = value
            with self.subTest(key=kind), self.assertRaises(ValueError):
                w.check_window(name, row, meta)

    def test_reject_short_reference_and_false_margin(self):
        name = "conv_w0"
        meta = self.summary["trace_meta"][name]
        for diverged in (True, False):
            row = copy.deepcopy(self.data["windows"][name])
            target = next(x for x in row["numpy_tp1_vs_tp4"] if ("divergence" in x) == diverged)
            if diverged:
                target["divergence"]["tp1_margin"] = 3*target["max_abs_logits"] + 1
            else:
                target["common_steps"] -= 1
            with self.assertRaises(ValueError):
                w.check_window(name, row, meta)


if __name__ == "__main__":
    unittest.main()
