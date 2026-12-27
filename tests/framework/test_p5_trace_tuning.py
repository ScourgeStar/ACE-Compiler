"""Matched holdout selection and scope checks for P5's 7B trace projection."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[2]/"experiments/placement"
sys.path.insert(0, str(HERE))
import p5_trace_tuning as tune
from archive_inputs import p5_planning_hash


class Selection(unittest.TestCase):
    def test_rank_and_core_budget(self):
        scores = [[0, 1.0] for _ in tune.CANDIDATES]
        def candidate(c, k, b, good, seconds):
            scores[tune.CANDIDATES.index((c, k, b))] = [good, seconds]
        def winner(budget):
            return tune.CANDIDATES[tune.choose(scores, budget)]
        candidate(5, 2, 4, 1, 100)
        candidate(9, 4, 4, 2, 200)
        self.assertEqual(winner(5), (5, 2, 4))
        self.assertEqual(winner(9), (9, 4, 4))
        candidate(5, 14, 2, 2, 201)
        self.assertEqual(winner(9), (9, 4, 4))
        candidate(5, 14, 2, 2, 200)
        self.assertEqual(winner(9), (5, 14, 2))
        candidate(5, 0, 3, 2, 200)
        self.assertEqual(winner(9), (5, 0, 3))
        candidate(5, 0, 1, 2, 200)
        self.assertEqual(winner(9), (5, 0, 1))
        with self.assertRaises(ValueError):
            tune.choose(scores[:-1], 9)

    def test_reject_overlapping_splits(self):
        for intervals in (((1100, 1300), (1400, 1600)), ((1200, 1400), (1399, 1599)),
                          ((2200, 2400), (2500, 2700))):
            with self.subTest(intervals=intervals), patch.dict(tune.SPLITS, train=intervals[0],
                                                               holdout=intervals[1]):
                with self.assertRaises(ValueError):
                    tune.load_split("code", "train")


class TraceArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tune.read(HERE/"p5_trace_tuning.json")
        cls.specs, cls.slots, cls.sources = tune.inputs()

    def test_sources_capacity_and_clipping(self):
        d = self.data
        self.assertEqual(d["kind"], "analytical_projection")
        # Historical identities come from the measured revision. Capacity
        # and replay below still exercise the live planner on every grid.
        self.assertEqual(d["sources_sha256"], dict(self.sources, planning=p5_planning_hash()))
        self.assertEqual(len(self.slots), 40)
        self.assertEqual(set(self.slots.values()), {d["settings"]["slots"]})
        self.assertEqual(d["settings"]["projection_bytes"], 13_050_576_896)
        self.assertEqual(d["settings"]["replica_bytes"], 0)
        self.assertEqual(d["settings"]["ttft_tpot_s"], {"code": [120., .5], "conv": [60., .4]})
        for kind in tune.RATES:
            for section, name in (("training", "train"), ("holdout", "holdout")):
                rows, meta = tune.load_split(kind, name)
                self.assertEqual(d[section]["traces"][kind], meta)
                self.assertEqual(len(rows), 200)
                self.assertLessEqual(max(g for _, _, g in rows), 256)
                self.assertLessEqual(max(c+g-1 for _, c, g in rows), 4096)

    def test_all_training_decisions_and_holdout_controls(self):
        train = self.data["training"]
        self.assertEqual(tune.fingerprint(train), self.data["training_sha256"])
        self.assertEqual(train["candidates"], [list(c) for c in tune.CANDIDATES])
        self.assertEqual(len(train["trials"]), 6)
        self.assertEqual(len(self.data["holdout"]["cases"]), 12)
        for kind, rates in tune.RATES.items():
            for rps in rates:
                trial, = [t for t in train["trials"] if (t["trace"], t["rps"]) == (kind, rps)]
                self.assertEqual(len(trial["scores"]), 40)
                self.assertTrue(all(0 <= g <= 200 and math.isfinite(s) and s > 0
                                    for g, s in trial["scores"]))
                for budget in tune.GRIDS:
                    selected = tune.choose(trial["scores"], budget)
                    self.assertEqual(trial["winner_indices"][str(budget)], selected)
                    case, = [r for r in self.data["holdout"]["cases"]
                             if (r["trace"], r["rps"], r["budget"]) == (kind, rps, budget)]
                    self.assertEqual(case["tuned"]["config"], train["candidates"][selected])
                    self.assertEqual(case["serial"]["config"], case["tuned"]["config"])
                    self.assertEqual(case["serial"]["policy"], "serial")
                    self.assertEqual(case["serial"]["paired_batches"], 0)
                    self.assertEqual(case["fixed"]["config"], [budget, 4, 4])
                    self.assertEqual(case["fixed_same_grid"]["config"], [case["tuned"]["config"][0], 4, 4])
                    for key in ("fixed", "fixed_same_grid", "tuned"):
                        self.assertEqual(case[key]["policy"], "cross")
                        self.assertGreater(case[key]["paired_batches"], 0)

    def test_replay_one_selection_and_serial_counterfactual(self):
        case = self.data["holdout"]["cases"][0]
        rows, _ = tune.load_split(case["trace"], "holdout")
        for label in ("tuned", "serial", "fixed"):
            recorded = case[label]
            candidate = tuple(recorded["config"])
            replay = tune.replay(rows, self.specs[candidate[0]], self.slots[candidate], candidate,
                                 case["trace"], case["rps"], recorded["policy"])
            self.assertEqual(replay, recorded)

    def test_keep_adverse_results(self):
        for budget, counts in ((5, [957, 959, 939]), (9, [989, 993, 978])):
            cases = [r for r in self.data["holdout"]["cases"] if r["budget"] == budget]
            totals = tune.totals(cases)
            self.assertEqual(totals, self.data["totals"][str(budget)])
            self.assertEqual(totals["scored_requests"], 1200)
            self.assertEqual([totals["good_requests"][k] for k in ("tuned", "fixed", "serial")], counts)
            self.assertEqual(totals["wins_ties_losses"]["fixed"][2], 3)


if __name__ == "__main__":
    unittest.main()
