"""Regression tests for controlled launch, the 2L/28L boundary and calibration."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"experiments/placement"
sys.path.insert(0, str(HERE))
import p5_pair_audit as audit
import p5_channels
import p5_projection as projection
from ace_compiler import deployment
from ace_compiler.framework import read, write, digest
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = projection.combined()
        cls.by_tag = {r["tag"]: r for r in cls.rows}
        cls.costs = deployment.shape_costs(cls.rows)
        cls.cfg = normalize_config(read(ROOT/"models/qwen2.5-7b.json"))
        cls.two = normalize_config(read(HERE/"p5_7b_config.json"))
        cls.profile = read(HERE/"p5_7b_profile.json")

    def test_controlled_build_and_first_attempt_are_separate(self):
        rows = self.rows[42:]
        self.assertEqual(set(audit.tasks(HERE)), {r["tag"] for r in rows})
        self.assertEqual({r["guest_path_bytes"] for r in rows}, {46})
        self.assertEqual(rows[0]["source"]["runner_sha256"], digest(HERE/"bench_p4_7b_tp.py"))
        diagnostic = read(HERE/"p5_initial.json")
        done = [r for r in diagnostic["runs"] if r["status"] == "complete"]
        self.assertEqual(len(done), 5)
        self.assertEqual(len(diagnostic["runs"]), 11)
        for r in done:
            current = self.by_tag[r["tag"]]
            self.assertNotEqual(current["receipt_sha256"], r["receipt_sha256"])
            self.assertAlmostEqual(r["delta_pct"], 100*(current["roi_2l_us"]/r["roi_2l_us"]-1))
        self.assertLess(max(abs(r["delta_pct"]) for r in done), 0.4)

    def test_exact_profile_and_analytical_estimates(self):
        self.assertEqual(len(self.profile["points"]), 5)
        for p in self.profile["points"]:
            a, c = [self.by_tag[tag] for tag in p["source_tags"]]
            self.assertEqual(a["roi_2l_us"]/1000, p["serial_ms"])
            self.assertEqual(c["roi_2l_us"]/1000, p["cross_ms"])
            self.assertEqual(a["matrix_ops"], c["matrix_ops"])
            self.assertEqual(a["s_kv"]+1, p["kv"])
            standalone = self.by_tag[f"cal_dec_shared_t4_b{p['batch']}_s128"]
            pl = plan_placement(self.cfg, "shared")
            _, _, eff = deployment._base_latency(self.cfg, pl, p["grid"], 64, 129, p["batch"],
                                                 None, self.costs, dedicated=True)
            self.assertAlmostEqual(eff, (a["roi_2l_us"]-c["roi_2l_us"])/standalone["roi_2l_us"])
        args = dict(cores=9, slots_required=5, kv=129, rows=64)
        d = deployment.recommend(self.two, measured_only=True, profile=self.profile, **args)
        self.assertEqual(len(d["candidates"]), 5)
        self.assertEqual(d["selected"]["source"], "matched-profile")
        self.assertEqual(d["selected"]["grid"], "2x4")
        self.assertAlmostEqual(d["selected"]["chunk_ms"], 48.989923)
        self.assertEqual(deployment.validate_deployment(self.two, d), d)
        with self.assertRaises(ValueError):
            deployment.recommend(self.cfg, measured_only=True, profile=self.profile, **args)
        with self.assertRaises(ValueError):
            deployment.recommend(self.cfg, measured_only=True, costs=self.costs, **args)
        plan = deployment.recommend(self.cfg, costs=self.costs, **args)
        self.assertEqual(deployment.validate_deployment(self.cfg, plan), plan)
        self.assertEqual(plan["selected"]["source"], "analytical-with-2l-calibration")
        self.assertFalse(plan["selected"]["sample_count"])
        self.assertEqual((plan["prefill_grid"], plan["prefill_slice_layers"], plan["decode_batch"]),
                         ("2x4", 2, 2))
        self.assertEqual(plan["selected"]["pair_anchor"]["batch"], 3)
        self.assertTrue(plan["selected"]["pair_anchor"]["borrowed_batch"])

    def test_scope_of_overlap_and_tail(self):
        def latency(m=64, b=4, dedicated=True, policy="shared"):
            return deployment._base_latency(self.cfg, plan_placement(self.cfg, policy), "2x4",
                                            m, 129, b, None, self.costs, dedicated=dedicated)
        self.assertAlmostEqual(latency(16)[0], self.costs["tail_8p"]*14)
        self.assertEqual(latency(16)[2], 0)
        self.assertEqual(latency(32)[2], 0)
        self.assertEqual(latency(b=2)[2], latency(b=3)[2])
        self.assertEqual(latency(dedicated=False)[2], 0)
        self.assertEqual(latency(policy="full")[2], 0)
        self.assertGreater(latency()[2], 0)

    def test_malformed_observations_fail_closed(self):
        for i, field, bad in [(0, "roi_2l_us", 1), (25, "elf_sha256", "0"*64),
                              (42, "rank_jobs", 0), (42, "commands", 0), (42, "matrix_ops", [0]),
                              (42, "guest_path_bytes", 134), (42, "dec_batches", 4),
                              (42, "pre_ovlp_2l_us", 0), (45, "mode", "cross"),
                              (47, "num_cores", 5), (-1, "max_quantum_ns", -1.0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[i] = dict(rows[i], **{field: bad})
                deployment.shape_costs(rows)
        rows = copy.deepcopy(self.rows)
        for r in rows[42:]:
            r["source"]["ddr"]["tREFI"] = 1
        with self.assertRaises(ValueError):
            deployment.shape_costs(rows)
        with self.assertRaises(ValueError):
            deployment.shape_costs(self.rows[:-1])
        with self.assertRaises(ValueError):
            deployment.shape_costs(self.rows[:-1]+[self.rows[42]])

    def test_projection_delta_and_controls(self):
        delta = read(projection.DELTA)
        data = projection.restore(delta)
        self.assertEqual(len(data["runs"]), 576)
        self.assertEqual(len(delta["runs"]), 96)
        for grid in ("1x4", "2x4"):
            c = data["calibration"][f"p4_opt_{grid}_k4_crs"]
            self.assertEqual(len(c["overlap"]), 3)
            for m, pos, b, kv, coeff in c["overlap"]:
                self.assertEqual((m, pos, kv), (64, 0, 128))
                if grid == "1x4" and b == 4:
                    continue
                _, _, eff = deployment._base_latency(self.cfg, plan_placement(self.cfg, "shared"),
                                                     grid, m, kv+1, b, None, self.costs, dedicated=True)
                self.assertAlmostEqual(eff, coeff)
        self.assertFalse(data["calibration"]["p4_opt_2x4_k4_crs"]["active_grid_tail_proxy"])
        delta["runs"].pop(next(iter(delta["runs"])))
        with self.assertRaisesRegex(ValueError, "digest"):
            projection.restore(delta)

    def test_all_channel_counters_and_refresh_frequency(self):
        data = read(HERE/"p5_channels.json")
        result = p5_channels.check(data)
        self.assertEqual(result["channel_observations"], 180)
        self.assertLess(result["max_count_error"], 2)
        self.assertEqual(result["refresh_deadline_misses"], 0)
        self.assertEqual(result["max_quantum_ns"], 611.621)
        for key in ("pimRefreshCount", "pimRefreshDeadlineMisses", "pimMacOps", "pimChunksCompleted"):
            broken = copy.deepcopy(data)
            broken["rows"]["cal_pair_2x4_b4_s128_cross"][key][0] += 10
            with self.subTest(key=key), self.assertRaises(ValueError):
                p5_channels.check(broken)

    def test_failed_sweep_keeps_completed_rows_without_a_valid_summary(self):
        bench = audit.bench
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            write(out/"provenance.json", {})
            tag = "cal_pair_1x4_b1_s128_"
            def fake(task):
                if task[1].endswith("serial"):
                    raise RuntimeError("intentional simulation failure")
                return self.by_tag[task[1]]
            argv = ["bench", "--out", td, "--matrix", "long", "--only", tag+"(serial|cross)"]
            with patch.object(sys, "argv", argv), patch.object(bench.cache, "experiment", return_value=out), \
                 patch.object(bench, "build_drivers"), patch.object(bench, "run_case", side_effect=fake), \
                 contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(SystemExit, "incomplete report"):
                bench.main()
            summaries = list((out/"long").glob("p4_7b_tp_current-*.json"))
            self.assertEqual(len(summaries), 1)
            self.assertTrue(summaries[0].name.endswith(".incomplete.json"))
            result = read(summaries[0])
            self.assertEqual(result["failed"], [tag+"serial"])
            self.assertEqual(result["completed"], [self.by_tag[tag+"cross"]])


if __name__ == "__main__":
    unittest.main()
