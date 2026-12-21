"""Fast tests of reproducible P4 benchmark selection and archived statistics."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "experiments/placement"
sys.path.insert(0, str(BENCH))
import bench_p4_7b_tp as tp
import bench_p4_cadence_azure as replay
import p4_provenance as cache
import p4_report as report


class P4ProvenanceTests(unittest.TestCase):
    def test_incomplete_and_modified_runs_are_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "runs" / "pre_1x4"
            files = ["summary.json", "stats.txt"]
            inputs = {"elf": "aa", "args": [1, "cross"]}
            self.assertFalse(cache.reuse(entry, inputs, files))
            entry.mkdir(parents=True)
            for name in files:
                (entry / name).write_bytes(b"initial")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                cache.reuse(entry, inputs, files)
            cache.finish(entry, inputs, files)
            self.assertTrue(cache.reuse(entry, inputs, files))
            with self.assertRaisesRegex(ValueError, "changed"):
                cache.reuse(entry, dict(inputs, elf="bb"), files)
            (entry / files[1]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                cache.reuse(entry, inputs, files)
            self.assertTrue((entry / files[0]).exists())

    def test_historical_version_guard(self):
        rev, opt = cache.BASE_REVISION, cache.BASE_OPT
        cache.validate_suite("baseline", rev, opt, False)
        for version in ((rev, opt, True), ("new", opt, False), (rev, "rebuilt", False)):
            with self.assertRaisesRegex(ValueError, "historical baseline"):
                cache.validate_suite("baseline", *version)
        with self.assertRaisesRegex(ValueError, "baseline"):
            cache.validate_suite("opt", "new", opt, False)
        cache.validate_suite("current", None, "new", True)

    def test_timing_counters(self):
        roi = "".join(f"board.memory.mem_ctrl{i}.dram.pimMaxQuantumTicks {1000+i}\n"
                      f"board.memory.mem_ctrl{i}.dram.pimRefreshDeadlineMisses 0\n"
                      for i in range(4))
        self.assertEqual(cache.timing_counters(roi)["max_quantum_ns"], 1.003)
        with self.assertRaisesRegex(ValueError, "deadline"):
            cache.timing_counters(roi.replace("Misses 0", "Misses 1", 1))
        with self.assertRaisesRegex(ValueError, "four"):
            cache.timing_counters(roi.replace("ctrl1", "ctrl2"))

    def test_calibration_matrix(self):
        root = Path("unused")
        standard = tp.cases(root, "standard")
        self.assertEqual(len(cache.select(standard, None)), 17)
        cases = tp.cases(root, "calibration")
        tail = cache.select(cases, "cal_pre_1x4_m(16|32)_pos0")
        self.assertEqual([t[7] for t in tail], [16, 32])
        self.assertTrue(all(t[4] == t[11] == t[12] == 4 for t in tail))
        self.assertEqual({t[8] for t in cases if t[6] == "decode"}, {1, 2, 3, 4})
        pairs = cache.select(cases, "cal_pair_2x4_m16_b3_s512_(serial|cross)")
        self.assertEqual([t[11:14] for t in pairs], [(9, 8, 1)] * 2)
        self.assertEqual(max(t[9] for t in tp.cases(root, "long")), 4096)
        self.assertNotEqual(cache.result_path(root, "summary", tail),
                            cache.result_path(root, "summary", cases))
        with self.assertRaisesRegex(ValueError, "no benchmark"):
            cache.select(cases, "wrong")

    def test_replay_windows_and_controls(self):
        for kind in ("conv", "code"):
            csv = ROOT / "experiments/traces" / f"AzureLLMInferenceTrace_{kind}.csv"
            cursor = 1200
            windows = replay.extract_multi_windows(csv, kind=kind)
            self.assertEqual(len(windows), 3)
            for name, rows, meta in windows:
                self.assertGreaterEqual(meta["window_start_idx"], cursor)
                cursor = meta["window_stop_idx"]
                self.assertEqual(cursor - meta["window_start_idx"], len(rows))
                times = [r["arrival_ns"] for r in rows]
                self.assertEqual(times, sorted(times))
                self.assertEqual((times[0], times[-1]), (0, meta["scaled_span_ns"]))
        capture = StringIO()
        with patch.object(sys, "argv", ["bench", "--list", "--out", "unused"]), redirect_stdout(capture):
            replay.main()
        tags = set(capture.getvalue().splitlines())
        for kind in ("conv", "code"):
            for win in range(3):
                for policy in ("ser", "crs", "adp"):
                    self.assertIn(f"{kind}_w{win}_1x4_k2_{policy}", tags)
        n = replay.plan_placement(replay.MODEL_8L_TP4, "shared")["projection_bytes"]
        self.assertEqual(n, 9 << 20)
        sel = replay.plan_placement(replay.MODEL_8L_TP4, "selective", n // 8,
                                    group_size="half", layer_skew=4)
        self.assertEqual(sel["replica_bytes"] * 8, n)

    def test_tables_and_p3_overlap(self):
        doc = (BENCH / "P4_PERF_OPT_RESULTS.md").read_text(encoding="utf-8")
        self.assertEqual(doc, report.render(doc))
        self.assertIn("1x4_k0_crs | 39/48", doc)
        self.assertIn("1x4_k2_ser | 45/48", doc)
        self.assertIn("1x4_k2_adp | 40/40", doc)
        obj = report.read(BENCH / "p4_cadence_azure_summary.json")
        p3 = report.read(BENCH / "p3_azure_replay_summary.json")
        self.assertEqual(report.p3_overlap(obj["meta"], p3["meta"]), {"conv_w0"})
        obj["runs"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.azure(obj)

    def test_report_rejects_bad_metrics_and_workload(self):
        obj = report.read(BENCH / "p4_cadence_azure_summary.json")
        obj["runs"][-1]["request_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "workload"):
            report.azure(obj)
        obj["runs"][-1]["good_requests"] = 0
        with self.assertRaisesRegex(ValueError, "statistics"):
            report.azure(obj)


if __name__ == "__main__":
    unittest.main()
