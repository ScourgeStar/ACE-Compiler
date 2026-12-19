"""Placement can be tested without a checkpoint, compiler build or simulator."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.placement import MATRICES, plan_placement


def model(name):
    return json.loads((ROOT / f"models/{name}.json").read_text())


TINY = model("qwen-tiny-cross")
QWEN = model("qwen2.5-7b")


class PlacementTests(unittest.TestCase):
    def test_fixed_policies(self):
        for policy, mask in (("full", 127), ("shared", 0), ("staggered", 0)):
            plan = plan_placement(QWEN, policy)
            self.assertEqual(plan["matrix_order"], ["q", "k", "v", "o", "gate", "up", "down"])
            self.assertEqual(plan["matrix_bytes"],
                             [25690112, 3670016, 3670016, 25690112] + [135790592] * 3)
            self.assertEqual(plan["projection_bytes"], 13050576896)
            self.assertEqual(plan["replica_bytes"], 13050576896 if mask else 0)
            self.assertEqual(plan["masks"], [mask] * 28)

    def test_qwen_budget(self):
        base = plan_placement(QWEN, "shared")
        for cap, expected in ((0, 0), (3670015, 0), (3670016, 3670016),
                              (base["projection_bytes"] // 4, base["projection_bytes"] // 4),
                              (1 << 34, base["projection_bytes"])):
            plan = plan_placement(QWEN, "selective", cap)
            self.assertEqual(plan["score"], expected)
            self.assertEqual(plan["replica_bytes"], expected)
            self.assertEqual(plan["benefit_source"], "pim_read_bytes_per_prefill_chunk")
            if cap == 3670016:
                self.assertEqual(plan["masks"], [2] + [0] * 27)

    def test_exhaustive_two_layers(self):
        # Independent enumeration checks exact score, cost and tie breaking.
        profile = [[8, 5, 4, 8, 1, 15, 11], [0, 4, 4, 7, 10, 12, 15]]
        costs = [32768, 16384, 16384, 32768, 65536, 65536, 65536] * 2
        scores = profile[0] + profile[1]
        candidates = []
        for bits in range(1 << 14):
            indices = [i for i in range(14) if (bits >> i) & 1]
            used = sum(costs[i] for i in indices)
            score = sum(scores[i] for i in indices)
            candidates.append((score, -used, -bits))
        for limit in range(0, sum(costs) + 16384, 16384):
            plan = plan_placement(TINY, "selective", limit + 17, profile)
            a, b = plan["masks"]
            best = max(p for p in candidates if -p[1] <= limit + 17)
            self.assertEqual((plan["score"], -plan["replica_bytes"], -(a | b << 7)), best)
            self.assertEqual(plan["benefit_source"], "profile")

    def test_profile_replay(self):
        scores = [12, 5, 6, 0, 0, 0, 0]
        per_op = dict(zip(MATRICES, scores))
        expected = plan_placement(TINY, "selective", 32768, scores)
        self.assertEqual(expected["masks"], [1, 0])
        for spec in (per_op, [per_op] * 2, [scores] * 2):
            self.assertEqual(plan_placement(TINY, "selective", 32768, spec), expected)
        plan = plan_placement(TINY, "selective", 32768, [[0] * 7, per_op])
        self.assertEqual(plan["masks"], [0, 1])
        obj = json.loads(json.dumps(plan))
        self.assertEqual(plan_placement(TINY, obj["policy"], obj["replica_budget_bytes"],
                                       obj["benefits"]), obj)
        self.assertEqual(plan_placement(TINY, "selective", 1 << 30, [0]*7)["replica_bytes"], 0)

    def test_invalid_inputs(self):
        for budget in (None, -1, True, 2.0, "1", 1 << 63):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                plan_placement(TINY, "selective", budget)
        for data in ([], {}, {"q": 1}, [1] * 8, [[1] * 7], [0] * 6 + [-1],
                     [0] * 6 + [False], [0] * 6 + [1.0], [[1] * 7, [2] * 6]):
            with self.subTest(profile=data), self.assertRaises(ValueError):
                plan_placement(TINY, "selective", 0, data)
        for policy, cap, data in (("bad", None, None), ("full", 0, None),
                                  ("shared", None, [1] * 7), ("staggered", 512, None)):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                plan_placement(TINY, policy, cap, data)
        for cfg in ({}, dict(TINY, hidden_size=0), dict(TINY, num_hidden_layers=1 << 24)):
            with self.assertRaises(ValueError):
                plan_placement(cfg, "shared")

    def test_limit_does_not_silently_approximate(self):
        for limit in ("_MAX_VISITS", "_MAX_STATES"):
            with patch("ace_compiler.placement." + limit, 1), self.assertRaisesRegex(ValueError, "limit"):
                plan_placement(TINY, "selective", 1 << 20)


if __name__ == "__main__":
    unittest.main()
