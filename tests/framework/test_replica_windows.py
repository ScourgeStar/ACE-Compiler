"""Range-level guards for dedicated cross-request selective replication."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path[:0] = [str(ROOT / "python"), str(HERE)]
from ace_compiler.deployment import recommend, validate_deployment
from ace_compiler.dispatch import pool_windows
from ace_compiler.framework import read
from ace_compiler.placement import plan_placement
from ace_compiler.replica_windows import conservative_plan
import p5_replica_windows as trial
import p5_replica_confirm_audit as audit


def paired(pl, k):
    depth = len(pl["masks"])
    group = pl.get("group_size", 1)
    plan = dict(layers=depth, placement=pl,
                layer_channels=[12 if i//group % 2 else 3 for i in range(depth)])
    width = k or depth
    return [[(a, b, c, d) for a, b, c, d in pool_windows(plan, start, min(depth, start + width))
             if a < b and c < d] for start in range(0, depth, width)]


class WindowGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = trial.bench.config()
        cls.profile = read(trial.PROFILE)
        cls.base = plan_placement(cls.cfg, "staggered", group_size=2, layer_skew=2)
        cls.original = plan_placement(cls.cfg, "selective", cls.profile["budget_bytes"],
                                      cls.profile["benefits"], group_size=2, layer_skew=2)

    def test_restore_lost_window_and_replay(self):
        before = copy.deepcopy(self.original)
        self.assertEqual(before["masks"], [7, 0, 1, 10])
        self.assertEqual(paired(before, 2), [[(0, 2, 2, 4)], []])
        guarded = conservative_plan(self.cfg, self.original, 2)
        self.assertEqual(self.original, before)
        self.assertEqual(guarded["masks"], [15, 1, 0, 0])
        self.assertEqual(guarded["replica_bytes"], 32768)
        self.assertEqual(guarded["score"], 7282)
        self.assertEqual(guarded["benefits"][:2], before["benefits"][:2])
        self.assertEqual(guarded["benefits"][2:], [[0]*7]*2)
        self.assertEqual(paired(guarded, 2), paired(self.base, 2))
        self.assertEqual(guarded, plan_placement(self.cfg, "selective", before["replica_budget_bytes"],
                         guarded["benefits"], group_size=2, layer_skew=2))
        self.assertIs(conservative_plan(self.cfg, guarded, 2), guarded)

    def test_keep_unaffected_or_unsliced_masks(self):
        # The tail had no paired work even in the unsliced baseline.
        self.assertIs(conservative_plan(self.cfg, self.original, 0), self.original)
        self.assertIs(conservative_plan(self.cfg, self.original, 4), self.original)
        self.assertIs(conservative_plan(self.cfg, self.base, 1), self.base)
        control = plan_placement(self.cfg, "selective", self.profile["budget_bytes"],
                                 group_size=2, layer_skew=2)
        self.assertEqual(control["masks"], [27, 0, 0, 0])
        self.assertIs(conservative_plan(self.cfg, control, 2), control)
        no_skew = plan_placement(self.cfg, "selective", 36864, self.profile["benefits"],
                                 group_size=2, layer_skew=0)
        self.assertIs(conservative_plan(self.cfg, no_skew, 2), no_skew)
        for k in (-1, True, 5, 2.0):
            with self.assertRaisesRegex(ValueError, "slice"):
                conservative_plan(self.cfg, self.original, k)

    def test_shortened_window_with_equal_pair_count(self):
        # A count-only check cannot detect that the original [2,4) now starts at 3.
        scores = [[0]*7 for _ in range(4)]
        scores[2][0] = 1
        pl = plan_placement(self.cfg, "selective", 8192, scores, group_size=2, layer_skew=2)
        self.assertEqual(paired(pl, 2), [[(0, 2, 2, 4)], [(3, 4, 0, 2)]])
        self.assertEqual(conservative_plan(self.cfg, pl, 2)["replica_bytes"], 0)
        # K=3 places this layer in an already serial suffix.
        self.assertIs(conservative_plan(self.cfg, pl, 3), pl)

    def test_all_widths_and_groups(self):
        for depth in (3, 4, 7, 28):
            cfg = dict(self.cfg, num_hidden_layers=depth)
            for group in (1, 2, depth//2):
                base = plan_placement(cfg, "staggered", group_size=group)
                for budget in (0, 73728*depth//3, 73728*depth):
                    orig = plan_placement(cfg, "selective", budget, group_size=group)
                    for k in (0, 1, 2, 3, depth):
                        out = conservative_plan(cfg, orig, k)
                        self.assertLessEqual(out["replica_bytes"], budget)
                        self.assertEqual(out, plan_placement(cfg, "selective", budget,
                                                            out["benefits"], group_size=group))
                        for before, after in zip(paired(base, k), paired(out, k), strict=True):
                            for p, pe, d, de in before:
                                self.assertTrue(any(a <= p < pe <= b and c <= d < de <= f
                                                    for a, b, c, f in after))

    def test_exploratory_capture_is_separate(self):
        validation = read(trial.VALIDATION)
        frozen = trial.archive.decision(self.profile, validation)
        data = read(trial.SUMMARY)
        self.assertEqual(set(trial.check(data, self.profile, validation)), {"train", "holdout"})
        self.assertEqual(frozen["rows"], 40)
        self.assertEqual(frozen["selected"], "baseline")
        for key, value in (("work", {}), ("paired_steps", 1), ("refresh_misses", 1),
                           ("max_abs_logits", 1), ("masks", self.original["masks"])):
            changed = copy.deepcopy(data)
            changed["samples"]["holdout"][key] = value
            with self.assertRaises(ValueError):
                trial.check(changed, self.profile, validation)

    def test_fixed_confirmation_and_negative_controls(self):
        data = read(audit.SUMMARY)
        summary = audit.check(data)
        self.assertFalse(data["design"]["selection"])
        self.assertEqual(summary["guarded"], dict(wins=4, losses=1, ties=0, min_ticks=-1483000,
                                                 median_ticks=695000, max_ticks=2671500))
        self.assertEqual(summary["measured"]["losses"], 5)
        self.assertEqual(summary["byte_control"]["wins"], 3)
        for field, value in (("elf", "other"), ("masks", [0]*4), ("max_abs_kv", 0.01),
                             ("refresh_misses", 1), ("dispatch_windows", 2)):
            changed = copy.deepcopy(data)
            changed["groups"][0]["rows"]["guarded"][field] = value
            with self.assertRaises(ValueError):
                audit.check(changed)
        for key in ("seed", "work"):
            changed = copy.deepcopy(data)
            changed["groups"][0][key] = changed["groups"][1][key]
            with self.assertRaises(ValueError):
                audit.check(changed)

    def test_deployment_opt_in_and_exact_profile_identity(self):
        opts = dict(rows=16, kv=8, slots_required=2, cores=2, mem_gib=2, decode_batch=1,
                    max_seq=16, generation=3, capture=True, benefits=self.profile["benefits"],
                    replica_budgets=[self.profile["budget_bytes"]])
        old = recommend(self.cfg, **opts)
        new = recommend(self.cfg, **opts, preserve_pairing=True)
        self.assertNotIn("preserve_pairing", old["inputs"])
        self.assertTrue(new["inputs"]["preserve_pairing"])

        def replicas(plan, k, worker):
            return [r["replica_bytes"] for r in plan["candidates"] if r["placement"] == "selective"
                    and r["group_size"] == 2 and r["k"] == k and r["decode_thread"] == worker
                    and r["grid"] == "1x1"]

        self.assertEqual(replicas(old, 2, True), [36864])
        self.assertEqual(replicas(new, 2, True), [32768])
        self.assertEqual(replicas(new, 0, True), [36864])
        self.assertEqual(replicas(new, 2, False), [36864])
        # These paired timings exercise the identity filter, not the H64 multi-chunk data.
        fixture = dict(grid="1x1", placement="selective", group_size=2, k=2, private_l2=True,
                       decode_thread=True, batch=1, kv=8, rows=16, masks=[15, 1, 0, 0],
                       replica_bytes=32768, serial_ms=2.0, cross_ms=1.0)
        profile = dict(version=1, model_sha256=new["model_sha256"], points=[fixture])
        exact = recommend(self.cfg, **opts, preserve_pairing=True, measured_only=True, profile=profile)
        self.assertEqual(exact["placement"], conservative_plan(self.cfg, self.original, 2))
        self.assertEqual(validate_deployment(self.cfg, exact), exact)
        with self.assertRaisesRegex(ValueError, "paired observations"):
            recommend(self.cfg, **opts, measured_only=True, profile=profile)


if __name__ == "__main__":
    unittest.main()
