"""Lightweight checks on stored evidence. No gem5 or NumPy needed."""
from pathlib import Path
import json
import shutil
import tempfile
import unittest

from roi import counters
from summary import summarize

HERE = Path(__file__).resolve().parent


class CalibrationTests(unittest.TestCase):
    def test_snapshot(self):
        self.assertEqual(summarize(HERE), (HERE / "RESULTS.md").read_text(encoding="utf-8").strip())

    def test_reject_mixed_or_corrupted_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in HERE.glob("*/*.json"):
                (root / p.parent.name).mkdir(exist_ok=True)
                shutil.copy(p, root / p.parent.name / p.name)
            for file, keys in (
                ("ddr/result.json", ("simulator_sha256",)),
                ("onednn/result.json", ("output_sha256",)),
                ("pim/result.json", ("measured_reduction_delta",)),
                ("projection/result.json", ("profiles", "ddr5_2ch", "mlir", "matrix_ops")),
                ("serving/baseline.json", ("cases", "two_lanes", "cross", "pim", "roi_begin_tick")),
                ("serving/baseline.json", ("cases", "one_slot", "cross", "paired_epochs")),
            ):
                path = root / file
                good = path.read_bytes()
                obj = json.loads(good)
                node = obj
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = -1
                path.write_text(json.dumps(obj))
                with self.subTest(field=keys), self.assertRaises(ValueError):
                    summarize(root)
                path.write_bytes(good)

    def test_ignore_exit_stats_and_reject_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.txt"
            header = "---------- Begin Simulation Statistics ----------\n"
            footer = "---------- End Simulation Statistics   ----------\n"
            raw = header+"simTicks 100\n"+footer+header+"simTicks 555\n"+footer
            path.write_text(raw)
            self.assertEqual(counters(path)["simTicks"], 100)
            path.write_text(raw.replace(footer, "", 1))
            with self.assertRaises(ValueError):
                counters(path)


if __name__ == "__main__":
    unittest.main()
