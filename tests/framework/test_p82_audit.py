"""Portable checks for the read-only P8 review and proposed training matrix."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[2] / "experiments/placement"
sys.path.insert(0, str(HERE))
import p82_audit as audit
import p82_design as plan


def archive():
    return json.loads((HERE / "p8_opt_7b_stage_a_final.json").read_text(encoding="utf-8"))


class Review(unittest.TestCase):
    def test_independent_denominators_and_regression(self):
        data = archive()
        result = audit.review(data)
        self.assertEqual(result["verified_rows"], 30)
        self.assertEqual(len(result["other_attempts"]), 1)
        self.assertLess(result["cases"]["moderate_2p14d"]["gate_saved_pct"], 0)
        for item in result["cases"].values():
            t = item["roi_us"]
            self.assertAlmostEqual(item["parallel_saved_pct"], 100*(1-t["basic"]/t["serial"]))
            self.assertAlmostEqual(item["gate_saved_pct"], 100*(1-t["aware"]/t["basic"]))
            self.assertAlmostEqual(item["total_saved_pct"], 100*(1-t["aware"]/t["serial"]))

    def test_tiny(self):
        data = json.loads((HERE / "p8_smoke.json").read_text(encoding="utf-8"))
        self.assertEqual(audit.review(data)["verified_rows"], 20)

    def test_invalid_reports_rejected(self):
        for edit in (lambda d: d.update(stage="C"),
                     lambda d: d["rows"].pop(),
                     lambda d: d["rows"].append(d["rows"][0]),
                     lambda d: d["rows"][0].update(commands=-1),
                     lambda d: d["rows"][0].update(refresh_deadline_misses=1),
                     lambda d: d["rows"][0].update(roi_us=float("nan")),
                     lambda d: d["mapping"].pop(),
                     lambda d: d.update(complete=False)):
            data = archive()
            edit(data)
            with self.assertRaises(ValueError):
                audit.review(data)

    def test_proposal(self):
        d = plan.design()
        self.assertEqual(d["counts"], dict(B0=25, B1=15, B2=12, B3=20, B4=15))
        self.assertEqual(d["total"], len({j["id"] for j in d["jobs"]}))
        self.assertTrue(all(j["spec"].get("stage") != "C" for j in d["jobs"]))
        self.assertEqual(d["original_b1_minus_uniform_ticks"], -448000)
        for j in d["jobs"]:
            if j["group"] == "B1":
                self.assertEqual(plan.work(j["spec"]), d["b1_common_joint_work"])
                self.assertEqual(j["ring"]["stride"], 1536)
                self.assertIs(j["expected_stream"], None if j["arm"] == "prefill" else True)
            if j["group"] == "B2":
                r = j["ring"]
                self.assertEqual(r["legacy_fp32"]-r["used_fp32"], 4352)
                self.assertEqual(r["pv_fp32"], 7168)
                self.assertEqual(j["expected_stream"], j["logical_fp32"] >= r["used_fp32"]+r["pv_fp32"])
            if j["group"] == "B3":
                s = j["spec"]
                self.assertEqual((s["p_layers_total"], s["decode_steps"]), (8, 4))
                self.assertTrue(s["drain"])
        ws = [j["kv_bytes_per_core"] for j in d["jobs"] if j["group"] == "B4"]
        self.assertLess(min(ws), 512*1024)
        self.assertGreater(max(ws), 512*1024)


if __name__ == "__main__":
    unittest.main()
