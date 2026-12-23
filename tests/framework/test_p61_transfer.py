"""Check context reconstruction and historical transfer without starting gem5."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/placement")]
import p61_transfer as audit
from test_p61_pairs import fake_row, fake_source


class Transfer(unittest.TestCase):
    def test_reconstruct_context_and_tail(self):
        trace = [(i, length, 15 if i < 2 else 1) for i, length in enumerate((10, 11, 81))]
        events = [dict(width=4, first=j == 6, decode=[]) for j in range(7)] * 2
        events += [dict(width=4, first=j == 13, decode=[1, 0]) for j in range(14)]
        seen = audit.contexts(trace, events)
        self.assertEqual(sum(seen.values()), 14)
        self.assertEqual(seen[64, 0, 2, 10.5], 1)
        self.assertEqual(seen[32, 64, 2, 17.5], 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.contexts(trace, events[:-1])
        events[-1]["decode"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "ownership"):
            audit.contexts(trace, events)

    def test_shape_coverage_and_two_layer_units(self):
        src = fake_source()
        rows = {k: fake_row(t, src) for k, t in audit.pairs.tasks(ROOT).items()}
        result = audit.evaluate(audit.pairs.report(src, rows, []))
        coverage = [result["coverage"][k] for k in audit.heads.LOADS]
        self.assertEqual([(r["pairs"], r["exact"]) for r in coverage], [(21636, 0), (36480, 1)])
        first = next(iter(result["estimates"].values()))
        self.assertAlmostEqual(first["projected_us"]["decode"], 2773.320225)
        self.assertEqual(first["measured_saving_us"], 195)
        self.assertAlmostEqual(first["error_pct"]["decode"], 100 * (2773.320225 / 390 - 1))
        rows.pop(next(iter(rows)))
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.evaluate(audit.pairs.report(src, rows, [], partial=True))


if __name__ == "__main__":
    unittest.main()
