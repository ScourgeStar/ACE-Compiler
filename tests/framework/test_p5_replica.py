"""Portable, matched-control checks for the archived H64 replica experiment."""
import copy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[2] / "experiments/placement"
sys.path.insert(0, str(HERE))
import p5_replica_export as export
import p5_replica_profile as study
from ace_compiler.deployment import recommend
from ace_compiler.framework import read
from ace_compiler.placement import plan_placement


class ReplicaEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = read(HERE/"p5_replica_profile.json")
        cls.validation = read(HERE/"p5_replica_validation.json")

    def samples(self, layer=1):
        rows = {}
        for r in self.profile["training"]:
            if r["layer"] == layer:
                sample = dict(r, identity=self.profile["identity"], work=self.profile["work"])
                key = sample.pop("layer"), sample.pop("mask")
                rows[key] = sample
        return rows

    def test_full_sweep_and_frozen_holdout(self):
        self.assertEqual(export.check(self.profile, self.validation), 40)
        self.assertEqual(self.profile["layers"], [0, 1, 2, 3])
        self.assertNotEqual(self.validation["splits"]["holdout"]["work"]["requests"],
                            self.profile["work"]["requests"])
        self.assertEqual(len(self.profile["training"]), 4*(1+7))
        self.assertEqual(self.profile["budget_bytes"], 36864)
        self.assertTrue(any(n < 0 for row in self.profile["signed_ns_per_chunk"] for n in row))
        self.assertEqual(self.profile["benefits"],
                         [[max(0, n) for n in row] for row in self.profile["signed_ns_per_chunk"]])

    def test_conditional_net_sign_and_missing_positions(self):
        self.assertEqual([study.net_ns(t, 2) for t in (-3000, -999, 0, 999, 3000)], [-2, 0, 0, 0, 2])
        p = study.fit(self.samples(), [1], 24576)
        self.assertEqual(p["signed_ns_per_chunk"][0], [None]*7)
        self.assertEqual(p["benefits"][0], [0]*7)
        self.assertEqual(p["measured"]["masks"][0], 0)
        self.assertEqual(p["byte_control"]["masks"][0], 0)
        self.assertEqual(study.fit(self.samples(), [1], 0)["measured"]["replica_bytes"], 0)
        for budget in (True, -1, 1 << 30):
            with self.assertRaisesRegex(ValueError, "budget"):
                study.fit(self.samples(), [1], budget)

    def test_reject_changed_identity_outputs_and_mixed_training(self):
        for top, field in (("identity", "hardware"), ("identity", "weights"), ("identity", "model"),
                           ("work", "requests"), ("work", "output"), ("work", "events")):
            altered = self.samples()
            sample = altered[1, 1]
            sample[top] = dict(sample[top], **{field: "changed"})
            with self.assertRaisesRegex(ValueError, "unmatched"):
                study.fit(altered, [1], 24576)
        altered = self.samples()
        altered[1, 6] = altered[1, 1]
        with self.assertRaisesRegex(ValueError, "training set"):
            study.fit(altered, [1], 24576)
        for row in self.samples().values():
            self.assertTrue(row["work"]["split"] == "train")
        holdout = self.samples()
        for r in holdout.values():
            r["work"] = dict(r["work"], split="holdout")
        with self.assertRaisesRegex(ValueError, "training inputs"):
            study.fit(holdout, [1], 24576)

    def test_reject_tampered_profile_or_holdout(self):
        bad = copy.deepcopy(self.profile)
        bad["benefits"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "validation source"):
            export.check(bad, self.validation)
        bad = copy.deepcopy(self.validation)
        bad["splits"]["holdout"]["work"] = dict(self.profile["work"], split="holdout")
        with self.assertRaisesRegex(ValueError, "overlaps training"):
            export.check(self.profile, bad)
        bad = copy.deepcopy(self.validation)
        bad["splits"]["holdout"]["measured"]["speedup"] += 1
        with self.assertRaisesRegex(ValueError, "stale validation"):
            export.check(self.profile, bad)

    def test_compiler_consumes_derived_benefits(self):
        cfg, p = study.bench.config(), self.profile
        chosen = plan_placement(cfg, "selective", p["budget_bytes"], p["benefits"],
                                group_size=2, layer_skew=2)
        self.assertEqual(chosen["masks"], p["measured"]["masks"])
        result = recommend(cfg, rows=16, kv=8, slots_required=2, cores=2, mem_gib=2,
                           decode_batch=1, max_seq=16, generation=3, capture=True,
                           benefits=p["benefits"], replica_budgets=[p["budget_bytes"]])
        controls = [r for r in result["candidates"] if r["placement"] == "selective" and
                    r["grid"] == "1x1" and r["decode_thread"] and r["k"] == 2 and r["group_size"] == 2]
        self.assertEqual([r["replica_bytes"] for r in controls], [chosen["replica_bytes"]])
        self.assertTrue(all(r["source"] == "analytical" for r in controls))

    def test_train_only_selection_and_holdout_veto(self):
        train, valid = (self.validation["splits"][k] for k in ("train", "holdout"))
        self.assertEqual(export.choose_train(train), "byte_control")
        with self.assertRaisesRegex(ValueError, "training combinations"):
            export.choose_train(valid)
        tie = copy.deepcopy(train)
        tie["byte_control"]["roi_ticks"] = tie["baseline"]["roi_ticks"]
        self.assertEqual(export.choose_train(tie), "baseline")
        result = export.decision(self.profile, self.validation)
        self.assertEqual(result["train_winner"], "byte_control")
        self.assertFalse(result["holdout_passed"])
        self.assertEqual(result["selected"], "baseline")
        self.assertEqual(result["build_options"], study.bench.build_options(0, 0))
        self.assertEqual(result["replica_bytes"], 0)

    def test_never_rerank_on_holdout(self):
        trial = copy.deepcopy(self.validation)
        valid = trial["splits"]["holdout"]
        for label, saved in (("measured", 1000), ("byte_control", 500)):
            row = valid[label]
            row["roi_ticks"] = valid["baseline"]["roi_ticks"] - saved
            row["observed_ns_per_chunk"] = saved / 2000
            row["residual_ns_per_chunk"] = saved / 2000 - row["predicted_ns_per_chunk"]
            row["speedup"] = valid["baseline"]["roi_ticks"] / row["roi_ticks"]
            result = export.decision(self.profile, trial)
            self.assertEqual(result["selected"], "baseline" if label == "measured" else "byte_control")
        self.assertTrue(result["holdout_passed"])
        self.assertEqual(result["build_options"], study.options_for(self.profile, "byte_control"))

    def test_compact_dispatch_and_work_replay(self):
        for label, field, error in (("work", "events", "workload"),
                                    ("work", "pim_macs", "workload"),
                                    ("measured", "paired_steps", "dispatch"),
                                    ("baseline", "replica_bytes", "footprint"),
                                    ("byte_control", "dispatch_windows", "dispatch"),
                                    ("byte_control", "elf", "binary"),
                                    ("measured", "refresh_misses", "numerical or DDR")):
            trial = copy.deepcopy(self.validation)
            trial["splits"]["holdout"][label][field] = 999
            with self.assertRaisesRegex(ValueError, error):
                export.decision(self.profile, trial)


if __name__ == "__main__":
    unittest.main()
