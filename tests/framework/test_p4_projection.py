"""P4 28-layer projections use the runtime planner and the P3 queue."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path.insert(0, str(HERE))
import p4_qwen7b_azure_eval as model


INPUTS = (HERE / "p3_qwen7b_summary.json", HERE / "p4_7b_tp_baseline.json",
          HERE / "p4_7b_tp_opt.json")
SHARED = "p4_opt_1x4_k4_crs"


class P4ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.systems = model.build_p4_calibration(*INPUTS)
        cls.rows = {r["tag"]: r for r in model.read(INPUTS[2])}

    def test_tail_buckets_and_fixed_weight_traffic(self):
        for name, system in self.systems.items():
            with self.subTest(system=name):
                proj = model.Projection(system)
                for pos in (0, 512, 2048):
                    costs = [proj.prefill(m, pos) for m in (1, 16, 17, 32, 33, 64)]
                    self.assertEqual(costs[::2], costs[1::2])
                    for value in zip(*costs):
                        self.assertEqual(list(value), sorted(value))
                    self.assertGreaterEqual(costs[0][1], 13.050576896)
        proj = model.Projection(self.systems[SHARED])
        for pos, key in ((0, "pre_1x4"), (512, "pre_1x4_pos512")):
            sec, gb = proj.prefill(64, pos)
            self.assertAlmostEqual(sec, self.rows[key]["roi_2l_us"] * 14e-6)
            self.assertAlmostEqual(gb, self.rows[key]["dram_rd_mib"] * 14 * (1 << 20) / 1e9)
        self.assertGreater(proj.prefill(17, 0)[0], proj.prefill(16, 0)[0])

    def test_single_batch_overlap_and_no_borrowed_8p_speedup(self):
        proj = model.Projection(self.systems["p4_opt_1x4_k0_crs"])
        pt, _ = proj.prefill(64, 0)
        dt, _, _ = proj.decode(4, 4 * 129)
        ok, saved = proj.overlap(0, 28, pt, dt, 64, 0, 4, 4 * 129)
        self.assertTrue(ok)
        pair = "pair_1x4_shared_t4_"
        delta = (self.rows[pair+"serial"]["roi_2l_us"] - self.rows[pair+"cross"]["roi_2l_us"])
        self.assertAlmostEqual(saved, delta * 14e-6)
        eight = model.Projection(self.systems["p4_opt_2x4_k4_crs"])
        self.assertEqual(eight.overlap(0, 4, pt/7, dt, 64, 0, 4, 512), (True, 0.0))
        t = eight.prefill(64, 512)[0] - eight.prefill(64, 0)[0]
        self.assertAlmostEqual(t, proj.prefill(64, 512)[0] - proj.prefill(64, 0)[0])

    def test_disjoint_windows_and_replica_masks(self):
        system = self.systems["p4_opt_ghalf_k4_crs"]
        model_gh = model.Projection(system)
        self.assertEqual(model_gh.windows[24, 28], [(1.0, 0.5)])
        paired, saved = model_gh.overlap(24, 28, 2.0, 1.0, 64, 0, 4, 512)
        self.assertTrue(paired)
        self.assertGreater(saved, 0)
        self.assertLessEqual(saved, 0.5)
        # Partial replicas use both pools when the panel is in the high pool.
        partial = dict(system, replica_masks=[0]*24 + [1]*4)
        self.assertEqual(model.Projection(partial).overlap(
            24, 28, 2.0, 1.0, 64, 0, 4, 512), (False, 0.0))

    def test_queue_equivalence_and_work_conservation(self):
        trace = [(0, 16, 17), (0, 33, 4), (0, 65, 2), (0, 80, 3)]
        system = self.systems[SHARED]
        events = []
        split = model.simulate_with_pos_slope(trace, system, slots=3, events=events)
        old_events = []
        model.p3.simulate_trace(trace, model.p3.extract_calibration(INPUTS[0])["shared_4ch_cross"],
                                slots=3, prefill_slice_layers=4, events=old_events)
        def schedule(ev):
            return [(e["prefill"], e["chunk"], e["layer_begin"], e["layer_end"], e["decodes"])
                    for e in ev]
        self.assertEqual(schedule(events), schedule(old_events))
        self.assertEqual(split["decode_steps"], sum(g - 1 for _, _, g in trace))
        self.assertGreater(split["saved_s"], 0)
        serial = model.simulate_with_pos_slope(trace, dict(system, policy="serial"), slots=3)
        self.assertAlmostEqual(split["elapsed_s"] + split["saved_s"], serial["elapsed_s"])
        for m in (1, 17, 33, 67):
            unsliced, ragged = [model.simulate_with_pos_slope(
                [(0, m, 1)], dict(system, slice_k=k), slots=1) for k in (0, 10)]
            self.assertAlmostEqual(unsliced["elapsed_s"], ragged["elapsed_s"])
            self.assertAlmostEqual(unsliced["energy_j"], ragged["energy_j"])
        with self.assertRaisesRegex(ValueError, "KV capacity"):
            model.simulate_with_pos_slope([(0, 4096, 2)], system, slots=1)

    def test_optional_shape_points_and_pair_validation(self):
        p = self.rows["pre_1x4"]
        d = dict(p, mode="decode", b=1, s_kv=64, roi_2l_us=5000,
                 dram_rd_mib=4, pim_burst_mib=890)
        rows = [dict(p, m=16, roi_2l_us=30000, dram_rd_mib=1000),
                dict(p, m=16, roi_2l_us=32000, dram_rd_mib=1020, pos_offset=512), d,
                dict(d, s_kv=512, roi_2l_us=5400), dict(d, mode="serial", roi_2l_us=60000),
                dict(d, mode="cross", roi_2l_us=58000)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.json"
            model.p3.write(path, rows)
            proj = model.Projection(model.build_p4_calibration(*INPUTS, path)[SHARED])
            self.assertAlmostEqual(proj.prefill(7, 256)[0], 31000*14e-6)
            self.assertAlmostEqual(proj.decode(1, 289)[0], 5200*14e-6)
            self.assertAlmostEqual(proj.overlap(0, 4, 1, 0.07, 64, 0, 1, 64)[1], 0.028)
            for bad in (rows[:-1], rows + [d], [dict(p, m=8)], [dict(d, roi_2l_us=-1)]):
                model.p3.write(path, bad)
                with self.assertRaises(ValueError):
                    model.build_p4_calibration(*INPUTS, path)

    def test_measured_2l_adapter(self):
        import p4_deployment_profile as adapter
        cfg, profile = adapter.convert(INPUTS[2])
        self.assertEqual(len(profile["points"]), 3)
        self.assertEqual(profile["source"]["timings_sha256"], model.digest(INPUTS[2]))
        rows = model.deployment.recommend(cfg, profile=profile, slots_required=5,
                                          decode_batch=4, rows=64, kv=129)["candidates"]
        matches = [r for r in rows if r["source"] == "matched-profile"]
        self.assertEqual(len(matches), 3)
        shared = next(r for r in matches if r["placement"] == "shared")
        self.assertAlmostEqual(shared["chunk_ms"], self.rows["pair_1x4_shared_t4_cross"]["roi_2l_us"]/1e3)
        self.assertEqual((shared["batch"], shared["k"]), (4, 0))
        full = model.normalize_config(model.read(model.p3.QWEN7B_CFG_PATH))
        with self.assertRaisesRegex(ValueError, "two-layer"):
            adapter.convert(INPUTS[2], config=full)
        with self.assertRaisesRegex(ValueError, "version 1"):
            model.deployment.recommend(full, profile=profile)
        with self.assertRaisesRegex(ValueError, "analytical projections"):
            adapter.convert(HERE / "p4_qwen7b_azure_eval.json")
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "rows.json"
            model.p3.write(fake, [self.rows["pair_1x4_shared_t4_cross"]])
            with self.assertRaisesRegex(ValueError, "provenance"):
                adapter.convert(fake)

    def test_paired_observations_stay_on_their_grid(self):
        import p4_deployment_profile as adapter
        from unittest.mock import patch
        # Fixture for the grid grouping logic only. Production raw receipts
        # are required by convert for every non-archived input.
        rows = [self.rows[f"pair_1x4_shared_t4_{mode}"] for mode in ("serial", "cross")]
        more = [dict(r, prefill_threads=8, grid="2x4", num_cores=9, tag="eight_"+r["tag"])
                for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            model.p3.write(path, rows + more)
            with patch.dict(adapter.ARCHIVES, {model.digest(path): "fixture"}):
                cfg, profile = adapter.convert(path)
            self.assertEqual([r["grid"] for r in profile["points"]], ["1x4", "2x4"])
            for cores, grids in ((5, {"1x4"}), (9, {"1x4", "2x4"})):
                opts = model.deployment.recommend(cfg, profile=profile, measured_only=True,
                                                 cores=cores, slots_required=5, rows=64, kv=129)
                self.assertEqual({r["grid"] for r in opts["candidates"]}, grids)

    def test_bandwidth_only_scales_memory(self):
        base = model.Projection(self.systems[SHARED])
        faster = model.Projection(self.systems[SHARED], bw_scale=1.45)
        for ref, scenario in ((base.prefill(64, 512), faster.prefill(64, 512)),
                              (base.decode(4, 516), faster.decode(4, 516))):
            self.assertEqual(ref[1:], scenario[1:])
            self.assertLess(scenario[0], ref[0])
            self.assertGreater(scenario[0], ref[0] / 1.45)

    def test_cli_capacity_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "estimate.json"
            model.main(["--out", str(path), "--max-reqs", "2"])
            obj = model.read(path)
            self.assertEqual(obj["kind"], "analytical_projection")
            self.assertEqual(obj["sources"]["opt_sha256"], model.digest(INPUTS[2]))
            caps = obj["capacities_4k_by_system"]
            self.assertEqual(caps[SHARED], {"24": 42, "32": 79, "64": 225})
            self.assertEqual([caps[f"p4_opt_sel{k}_k4_crs"]["24"] for k in ("625", "125", "25")],
                             [24, 17, 3])
            self.assertEqual(len(obj["runs"]), len(self.systems)*24)
            full = next(r for r in obj["runs"] if r["mem_gib"] == 24
                        and r["system"] == "p4_opt_full_k4_crs")
            self.assertTrue(full["oom"])
            self.assertGreater(full["offered_rps"], 0)
            self.assertIsNone(full["elapsed_s"])


if __name__ == "__main__":
    unittest.main()
