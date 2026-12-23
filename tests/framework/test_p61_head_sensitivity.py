"""Portable checks for the P6.1 output-head sensitivity, with no simulator."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[2] / "experiments/placement"
sys.path.insert(0, str(HERE))
import p61_head_sensitivity as sens


class HeadSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sens.read(sens.HEAD)["rows"]
        cls.report = sens.read(sens.OUT)
        cls.base = sens.baseline()

    def test_source_identity_and_no_interpolation(self):
        self.assertEqual(self.report["head_rows_sha256"], sens.fingerprint(self.rows))
        self.assertEqual(self.report["p6_service_sha256"], sens.fingerprint(self.base))
        costs = sens.measured_costs(self.rows)
        for row in self.rows:
            b = row["batch"]
            ns, host, pim = costs[b]
            result = self.report["head_roi"][str(b)]
            self.assertEqual(ns, round(row["roi_ms"] * 10**6))
            self.assertEqual(ns, result["p61_ns"])
            self.assertEqual(result["p6_ns"], self.base["meta"]["head_costs"]["pim_4ch"][str(b)][0])
            self.assertEqual(result["change_ns"], ns - result["p6_ns"])
            self.assertGreater(host, 0)
            self.assertEqual(pim, 2 * 152064 * 3584 / 1e9)
        self.assertNotEqual(3*costs[2][0], 2*costs[1][0] + costs[4][0])

    def test_missing_duplicate_or_mixed_batch_rejected(self):
        for cases in (self.rows[:-1], [*self.rows[:-1], self.rows[0]]):
            with self.assertRaises(ValueError):
                sens.measured_costs(cases)
        for field, bad in (("refresh_deadline_misses", 1), ("cores", 8), ("weights", "real"),
                           ("elf_sha256", "0"*64), ("provenance_sha256", "a"*64),
                           ("pim_burst_mib", 0), ("roi_ms", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                sens.measured_costs([dict(self.rows[0], **{field: bad}), *self.rows[1:]])

    def test_same_splits_and_deltas(self):
        for group in sens.LOADS:
            self.assertEqual(set(self.report[group]), set(sens.POLICIES))
            for sid, updated in self.report[group].items():
                old = self.base[group][sid]
                rows = updated["splits"]
                self.assertEqual(len(rows), 6)
                for a, b in zip(old["splits"], rows, strict=True):
                    self.assertEqual((a["trace"], a["rps"]), (b["trace"], b["rps"]))
                    self.assertEqual(b["delta_good"], b["good"] - a["good"])
                    self.assertEqual(b["delta_head_ns"], b["head_ns"] - a["head_ns"])
                self.assertEqual(sum(r["good"] for r in rows), updated["good_of_1200"])
                self.assertEqual(updated["delta_good"], updated["good_of_1200"] - old["good_of_1200"])
                self.assertEqual(updated["delta_head_ns"], sum(r["delta_head_ns"] for r in rows))
                for k in ("ttft", "tpot", "itl"):
                    self.assertEqual(updated[f"worst_{k}_p99_ms"], max(r[f"{k}_p99_ms"] for r in rows))


if __name__ == "__main__":
    unittest.main()
