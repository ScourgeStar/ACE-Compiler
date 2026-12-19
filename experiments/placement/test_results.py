"""Check the archived experiment without gem5, SDE, LLVM or checkpoints."""
import unittest

import compare
from compare import HERE, MODES, cases, ids, read, train
from ace_compiler.framework import WIDE_DOORBELL, prepare_batch
from ace_compiler.placement import plan_placement
from ace_compiler.replay import metrics


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(HERE/"report.json")
        cls.cfg = cls.data["config"]
        cls.cases = cls.data["cases"]

    def test_capacity(self):
        cap = read(HERE/"capacity.json")
        self.assertEqual(cap, compare.capacity.scan())
        self.assertEqual(len(cap["rows"]), 40)
        self.assertEqual(cap["checkpoint_bytes"], 15_231_233_024)
        self.assertEqual(cap["projection_bytes"], 13_050_576_896)

    def test_profile_and_plans(self):
        profile = self.data["profile"]
        self.assertEqual(profile["inputs"], train.TRAIN)
        self.assertEqual(self.data["requests"], read(compare.BATCH))
        self.assertEqual(self.cfg["model_name"], profile["model"])
        self.assertEqual(self.data["slo_ns"], compare.SLO)
        probes = profile["measurements"]
        base = probes[0]["roi_ticks"]
        gains = []
        for record, (tag, cost, scores) in zip(probes, train.probes(), strict=True):
            plan = plan_placement(self.cfg, "selective", cost, scores)
            self.assertEqual(record["probe"], tag)
            self.assertEqual(record["masks"], plan["masks"])
            self.assertEqual(record["replica_bytes"], cost)
            self.assertGreater(record["roi_ticks"], 0)
            self.assertEqual(record["saved_ticks"], base - record["roi_ticks"])
            gains.append(max(0, record["saved_ticks"]))
        self.assertEqual(profile["benefits"], [gains[1:8], gains[8:15]])
        options = dict(cases(profile["benefits"]))
        self.assertEqual(set(self.cases), set(options))
        for name, kw in options.items():
            plan = plan_placement(self.cfg, kw["placement"], kw.get("replica_budget_bytes"),
                                  kw.get("benefits"))
            case = self.cases[name]
            self.assertEqual(case["placement"], plan)
            self.assertEqual(case["layer_skew"], int(plan["policy"] in ("selective", "staggered")))
            channels = {"cpu": [15, 15], "shared": [15, 15], "full": [12, 12]}
            self.assertEqual(case["channels"], channels.get(name, [3, 12]))
            memory = prepare_batch(self.cfg, self.data["requests"], 3, False, 2, 2, placement=plan)
            memory.update(doorbell_va=WIDE_DOORBELL, pim_detail=True, stable_argv=True)
            self.assertEqual(case["memory"], memory)

    def test_equal_work_and_timing(self):
        ref = self.cases["shared"]
        base = ref["serial"]
        for name, case in self.cases.items():
            self.assertEqual(case["weights_sha256"], self.data["profile"]["work"][3])
            self.assertEqual(case["output_sha256"], ref["output_sha256"])
            self.assertTrue(case["reference"]["greedy_match"])
            for target in ("max_abs_logits", "max_abs_kv"):
                self.assertLessEqual(case["reference"][target], case["reference"]["atol"])
            self.assertEqual(case["serial"]["device"]["roi_begin_tick"],
                             case["cross"]["device"]["roi_begin_tick"])
            for mode in MODES:
                row = case[mode]
                device, roi, econ = row["device"], row["roi"], row["economics"]
                with self.subTest(name=name, mode=mode):
                    self.assertEqual(ids(row["requests"]), ids(base["requests"]))
                    self.assertEqual(row["metrics"], metrics(row["requests"], econ["elapsed_ns"]))
                    self.assertEqual(roi["config"], base["roi"]["config"])
                    self.assertEqual(roi["ticks"], device["roi_end_tick"] - device["roi_begin_tick"])
                    self.assertEqual(roi["matrix_ops"], device["matrix_ops"])
                    self.assertEqual(roi["matrix_ops"], 147456)
                    self.assertEqual(device["pim_macs"], 0 if name == "cpu" else 1781248)
                    self.assertEqual(device.get("cpu_decode_macs", 0), 1781248 if name == "cpu" else 0)
                    self.assertEqual(row["logical_commands"], 180)
                    self.assertEqual(row["paired_ticks"] > 0, name != "cpu" and mode == "cross")
                    self.assertEqual(econ["simulator_sha256"], self.data["profile"]["simulator_sha256"])
                    self.assertEqual(econ["roi_ticks"], roi["ticks"])
                    self.assertEqual((econ["good_requests"], econ["good_tokens"]), (4, 10))
                    self.assertEqual(row["vs_shared_serial"], compare.compare(base["economics"], econ))

    def test_equivalent_guests(self):
        for key in ("guest_sha256", *MODES):
            self.assertEqual(self.cases["staggered"][key], self.cases["zero"][key])

    def test_different_path_lengths(self):
        from repeat import JOBS
        training = {row["probe"]: row["roi_ticks"] for row in self.data["profile"]["measurements"]}
        for (name, policy), check in zip(JOBS, read(HERE/"repeat.json"), strict=True):
            self.assertEqual((check["case"], check["policy"]), (name, policy))
            self.assertEqual(check["simulator_sha256"], self.data["profile"]["simulator_sha256"])
            ticks = (training[name.split("/")[1]] if name.startswith("training/")
                     else self.cases[name][policy]["roi"]["ticks"])
            self.assertEqual(check["ticks"], ticks)

    def test_odd_layers(self):
        odd = read(HERE/"odd.json")
        result = odd["result"]
        self.assertTrue(result["verified"] and result["reference"]["greedy_match"])
        self.assertEqual(result["simulator_sha256"], self.data["profile"]["simulator_sha256"])
        self.assertEqual(result["memory"]["replica_masks"], [16, 1, 8])
        self.assertEqual(len(odd["batch"][1]["prompt"]), 65)
        self.assertEqual(result["execution"]["chunks"], 3)
        self.assertEqual([(r["prefill"], r["decode"], r["pim_mask"], r["replica_mask"])
                          for r in odd["layer_order"]],
                         [(None, 0, 3, 0), (0, 1, 12, 16), (1, 2, 3, 1), (2, None, 0, 8)])


if __name__ == "__main__":
    unittest.main()
