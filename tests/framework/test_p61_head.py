"""Replay and perturb the four matched PIM output-head measurements."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/placement")]
import p61_head as head


class HeadAudit(unittest.TestCase):
    def setUp(self):
        self.data = head.read(head.ARCHIVE)
        self.source = self.data["source"]
        self.evidence = self.data["evidence"]
        self.b4 = self.evidence[head.tag(4)]

    def test_all_batches_reconstruct_original_table(self):
        with patch.object(head.bench, "run_one") as launch:
            head.check(self.data)
            launch.assert_not_called()
        self.assertEqual([row["batch"] for row in self.data["rows"]], [1, 2, 3, 4])
        self.assertEqual(head.file_hash(self.data["rows"]), self.source["timings_sha256"])
        for b in range(1, 5):
            row, e = self.data["rows"][b-1], self.evidence[head.tag(b)]
            self.assertEqual(row["pim_burst_mib"], 1039.5)
            self.assertEqual(row["refresh_deadline_misses"], 0)
            self.assertEqual(sum(e["channels"]["pimMacOps"]), b*544997376)
            self.assertEqual(e["guest"]["tokens"], [0]*b)
            self.assertGreater(row["roi_ms"], row["lm_head_ms"]+row["argmax_ms"])

    def test_no_missing_or_interpolated_batches(self):
        self.data["rows"][1]["roi_ms"] = (self.data["rows"][0]["roi_ms"]+self.data["rows"][2]["roi_ms"])/2
        with self.assertRaisesRegex(ValueError, "archive mismatch"):
            head.check(self.data)
        del self.evidence[head.tag(3)]
        with self.assertRaisesRegex(ValueError, "four matched"):
            head.report(self.source, self.evidence)

    def test_tokens_checked_individually_and_timing_nonoverlapping(self):
        g = self.b4["guest"]
        for k, v in (("tokens", [7, 7, 0, 0]), ("vocab", 256), ("argmax_us", 0.0),
                     ("lm_head_us", float("inf")), ("total_us", g["total_us"]-1)):
            with self.subTest(field=k), patch.dict(g, {k: v}), self.assertRaises(ValueError):
                head.timing(self.source, 4, self.b4)
        self.b4["roi_end_tick"] += 500
        with self.assertRaisesRegex(ValueError, "ROI"):
            head.timing(self.source, 4, self.b4)

    def test_reject_channel_and_work_corruption(self):
        counters = self.b4["channels"]
        for k in ("pimRefreshCount", "pimRefreshDeadlineMisses", "pimMacOps", "pimMatrixBytes",
                  "pimDqTransferBytes", "pimChunksCompleted", "pimOpsSubmitted"):
            modified = list(counters[k])
            modified[1] += 10
            with self.subTest(counter=k), patch.dict(counters, {k: modified}), self.assertRaises(ValueError):
                head.timing(self.source, 4, self.b4)
        self.b4["reduction_adds"] -= 1
        with self.assertRaisesRegex(ValueError, "reduction"):
            head.timing(self.source, 4, self.b4)

    def test_sources_and_receipts_are_bound(self):
        for field in ("elf_sha256", "timings_sha256", "provenance_sha256"):
            with self.subTest(field=field), patch.dict(self.source, {field: "b"*64}), self.assertRaises(ValueError):
                head.report(self.source, self.evidence)
        self.b4["artifacts"]["guest.bin"] = "0"*64
        with self.assertRaisesRegex(ValueError, "receipt"):
            head.report(self.source, self.evidence)

    def test_incomplete_runs_cannot_launch(self):
        with TemporaryDirectory() as tmp, patch.object(head.bench.subprocess, "run") as launch:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                head.completed(root, self.source, 4)
            run = root/"runs"/head.tag(4)
            run.mkdir(parents=True)
            (run/"receipt.json").write_text("{}")
            with self.assertRaises(ValueError):
                head.completed(root, self.source, 4)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
