"""Independent attention and FFN sharding, capacity and launch contracts."""

import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path[:0] = [str(ROOT / "python"), str(HERE)]
import p6_grid_profile as fixture
from ace_compiler import deployment
from ace_compiler.framework import open_bundle, read, write
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import plan_placement
from ace_compiler.prefill import execution_grid
from ace_compiler.service import Session
from ace_compiler.weights import normalize_config

CFG = normalize_config(fixture.MODEL)
QWEN = normalize_config(read(ROOT / "models/qwen2.5-7b.json"))


def synthetic_profile():
    # Deliberately opposite decisions for two grids with the same attention TP.
    p = dict(grid="2x4", k=0, batch=1, rows=64, kv=17, placement="shared", group_size=1,
             replica_bytes=0, private_l2=True, decode_thread=True)
    return dict(version=1, model_sha256=deployment._key(CFG),
                points=[dict(p, serial_ms=4, cross_ms=5),
                        dict(p, ffn_tensor_parallel=8, serial_ms=3, cross_ms=2)])


class HybridDeploymentTests(unittest.TestCase):
    def test_archived_two_grid_evidence(self):
        self.assertEqual(read(HERE/"p6_grid_config.json"), fixture.MODEL)
        self.assertEqual(read(HERE/"p6_grid_trace.json"), fixture.TRACE)
        profile = read(HERE/"p6_grid_profile.json")
        plan = deployment.recommend(CFG, profile=profile, **fixture.SEARCH)
        self.assertEqual(len(plan["candidates"]), 2)
        self.assertEqual(plan["selected"]["modeled_policy"], "cross")
        # The smaller model favors TP4, despite the 7B Prefill proxy.
        self.assertEqual(plan.get("ffn_tensor_parallel", 4), 4)
        self.assertAlmostEqual(plan["selected"]["chunk_ms"], profile["points"][0]["cross_ms"])
        self.assertEqual(plan, deployment.validate_deployment(CFG, plan))
        altered = copy.deepcopy(profile)
        altered["points"][1]["cross_ms"] *= 0.5
        with self.assertRaisesRegex(ValueError, "epoch timing"):
            deployment.recommend(CFG, profile=altered, **fixture.SEARCH)
        with self.assertRaisesRegex(ValueError, "platform"):
            deployment.recommend(CFG, profile=profile, **dict(fixture.SEARCH, mem_gib=32))

    def test_separate_calibration_bins(self):
        profile = synthetic_profile()
        old = deployment.recommend(CFG, profile=profile, **dict(fixture.SEARCH, hybrid=False))
        self.assertNotIn("ffn_grid", old)
        self.assertEqual(old["selected"]["modeled_policy"], "serial")
        plan = deployment.recommend(CFG, profile=profile, **fixture.SEARCH)
        self.assertEqual([c["sample_count"] for c in plan["candidates"]], [1, 1])
        self.assertEqual(plan["selected"]["modeled_policy"], "cross")
        self.assertEqual((plan["prefill_grid"], plan["ffn_grid"]), ("2x4", "1x8"))
        self.assertEqual(plan["host_bytes"] - old["host_bytes"], 64 * 128 * 4 * 4)
        self.assertEqual(deployment.validate_deployment(CFG, plan), plan)
        plan["ffn_tensor_parallel"] = 4
        with self.assertRaisesRegex(ValueError, "reproduce"):
            deployment.validate_deployment(CFG, plan)
        with self.assertRaisesRegex(ValueError, "launch options differ"):
            deployment.recommend(CFG, profile=profile, launch={"pim_dual_row_buffer": True}, **fixture.SEARCH)
        with self.assertRaisesRegex(ValueError, "paired observations"):
            deployment.recommend(CFG, profile=profile, **dict(fixture.SEARCH, cores=8))

    def test_grid_eligibility(self):
        args = dict(slots_required=2, hybrid=True, replica_budgets=[])
        for cfg, cores in ((QWEN, 7), (dict(CFG, intermediate_size=128), 9)):
            plan = deployment.recommend(cfg, cores=cores, **args)
            self.assertFalse(any("ffn_grid" in c for c in plan["candidates"]))
        plan = deployment.recommend(QWEN, cores=9, **args)
        self.assertEqual(plan["selected"]["source"], "analytical-8p-prefill")
        self.assertEqual(plan["ffn_tensor_parallel"], 8)
        self.assertTrue(any(c["decode_thread"] and c.get("ffn_grid") == "1x8"
                            for c in plan["candidates"]))

    def test_capacity_and_partial_writes(self):
        pl = plan_placement(QWEN, "shared")
        args = dict(decode_batch=4, prefill_threads=8, tensor_parallel=4, fast_runtime=True,
                    ffn_tensor_parallel=8)
        for mem, slots in ((24, 42), (32, 79)):
            for head in (False, True):
                opt = dict(args, pim_lm_head=head)
                n = deployment.grid_slot_capacity(QWEN, pl, mem, 4096, **opt)
                self.assertEqual(n, slots)
                def layout(count):
                    reqs = [deployment._reservation(4096, 128)] * count
                    return deployment._grid_fits(QWEN, pl, mem, reqs, count, **opt)
                self.assertIsNone(layout(n+1))
                data = layout(n)
                self.assertEqual(data["memory_gib"], mem)
                self.assertEqual(data["host_budget_bytes"] + data["window_bytes"], mem << 30)
                self.assertLessEqual(data["host_estimate_bytes"], data["host_budget_bytes"])
                self.assertEqual(data["partial_bytes"], 64*3584*8*4)
                for m in (16, 32, 64):
                    self.assertEqual(execution_grid(data, m, 2)["partial_write_bytes"], m*3584*12*4*2)
        with self.assertRaisesRegex(ValueError, "full FFN tensor"):
            deployment.grid_slot_capacity(QWEN, pl, 32, 4096, **dict(args, prefill_threads=4))

    def test_dynamic_and_ddr_contract(self):
        opts = dict(tpot_slo_ns=900000, ttft_slo_ns=4000000, slice_coarse=2,
                    pim_quantum_divisor=2, pim_host_turn_ns=1200)
        plan = deployment.recommend(CFG, launch=opts, slots_required=2, cores=9, hybrid=True)
        self.assertEqual(deployment.validate_deployment(CFG, plan), plan)
        self.assertTrue(all(c["k"] == 1 for c in plan["candidates"]))
        runtime = deployment.runtime_options(plan, "gem5", timed=True)
        self.assertTrue(opts.items() <= runtime.items())
        with self.assertRaisesRegex(ValueError, "requires replay"):
            deployment.runtime_options(plan, "sde", live=True)
        for invalid in (dict(tpot_slo_ns=-1), dict(slice_coarse=2), dict(ttft_slo_ns=1),
                        dict(pim_rank_stagger=True, pim_dual_row_buffer=True),
                        dict(pim_host_turn_ns=float("nan")), dict(pim_quantum_divisor=1),
                        dict(tpot_slo_ns=15, slice_coarse=3), dict(pim_rank_stagger=1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                deployment.recommend(CFG, launch=invalid, slots_required=2)

    def test_output_head_capacity_and_compatibility(self):
        common = dict(cores=9, slots_required=2, hybrid=True, replica_budgets=[])
        plan = deployment.recommend(QWEN, **common, pim_lm_head=True)
        self.assertTrue(plan["pim_lm_head"])
        self.assertEqual(plan, deployment.validate_deployment(QWEN, plan))
        self.assertEqual({r["placement"] for r in plan["candidates"]}, {"shared"})
        cpu = deployment.recommend(QWEN, **common)
        self.assertEqual(cpu["host_bytes"] - plan["host_bytes"],
                         2*QWEN["vocab_size"]*QWEN["hidden_size"])
        self.assertGreater(plan["window_bytes"], cpu["window_bytes"])
        with self.assertRaisesRegex(ValueError, "lm_head"):
            deployment.recommend(CFG, **common, pim_lm_head=True, profile=synthetic_profile())
        with self.assertRaisesRegex(ValueError, "lm_head"):
            deployment.recommend(CFG, **common, pim_lm_head=True, strict_channel_isolation=True)


def cli(*args, fail=None):
    cmd = [sys.executable, "-B", "-m", "ace_compiler", *map(str, args)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if (not fail and proc.returncode) or (fail and (not proc.returncode or fail not in proc.stderr)):
        raise AssertionError(f"{cmd} unexpected exit {proc.returncode}: {proc.stderr}")


@unittest.skipUnless(os.getenv("ACE_TEST_P6_DEPLOY") == "1", "requires SDE and ACE compiler")
class HybridDeploymentIntegration(unittest.TestCase):
    def test_dynamic_pim_head_replay(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg = HERE/"p6_grid_config.json"
            write(d/"trace", fixture.TRACE)
            cli("recommend", "--config", cfg, "--hybrid", "--pim-lm-head", "--cores", 9,
                "--memory-gib", 2, "--max-seq", 64, "--slots", 2, "--kv", 17, "--rows", 64,
                "--tpot-slo-ns", 4000000, "--ttft-slo-ns", 9000000, "--slice-coarse", 2,
                "--pim-host-turn-ns", 1200, "--pim-quantum-divisor", 2, "--out", d/"deploy")
            cli("build", "--config", cfg, "--deployment", d/"deploy", "--out", d/"bundle")
            opts = ("--bundle", d/"bundle", "--use-deployment")
            cli("run", *opts, "--requests", d/"trace", "--out", d/"bad", fail="requires replay")
            cli("replay", *opts, "--requests", d/"trace", "--tpot-slo-ns", 0, "--out", d/"bad",
                fail="conflicts with the compiled deployment")
            for engine in (("sde", "gem5") if os.getenv("ACE_TEST_P6_DEPLOY_GEM5") == "1" else ("sde",)):
                cli("replay", *opts, "--requests", d/"trace", "--engine", engine, "--out", d/engine)
                report = read(d/engine/"result.json")
                self.assertEqual([r["token_ids"] for r in report["requests"]],
                                 read(HERE/"p6_grid_profile.json")["source"]["work"]["tokens"])
                layout = report["memory"]
                self.assertTrue(layout["pim_lm_head"])
                self.assertEqual(layout["window_bytes"], read(d/"deploy")["window_bytes"])
                self.assertEqual(layout["ffn_grid"], "1x8")
                self.assertEqual(layout["tpot_slo_ns"], 4000000)
                self.assertEqual(report["execution"]["commands"], 33)
                if engine == "gem5":
                    summary = read(d/engine/"gem5-adaptive/gem5/summary.json")
                    self.assertEqual(summary["pim_host_turn_ns"], 1200)
                    self.assertEqual(summary["pim_quantum_divisor"], 2)

    def test_frozen_grid_replay(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bundle = d/"bundle"
            write(d/"trace", fixture.TRACE)
            cfg = HERE/"p6_grid_config.json"
            profile = HERE/"p6_grid_profile.json"
            cli("recommend", "--config", cfg, "--hybrid", "--measured-only",
                "--cores", 9, "--memory-gib", 2, "--max-seq", 64, "--slots", 2,
                "--kv", 17, "--rows", 64, "--profile", profile, "--out", d/"deploy")
            cli("build", "--config", cfg, "--deployment", d/"deploy", "--out", bundle)
            shared = ("replay", "--bundle", bundle, "--use-deployment", "--requests", d/"trace")
            cli(*shared, "--engine", "gem5", "--simulator", cfg, "--out", d/"bad",
                fail="grid simulator changed")
            for engine in (("sde", "gem5") if os.getenv("ACE_TEST_P6_DEPLOY_GEM5") == "1" else ("sde",)):
                cli(*shared, "--engine", engine, "--out", d/engine)
                result = read(d/engine/"result.json")
                self.assertEqual([r["token_ids"] for r in result["requests"]],
                                 read(profile)["source"]["work"]["tokens"])
                self.assertEqual(result["execution"]["paired_steps"], 1)
                if engine == "gem5":
                    self.assertTrue(result["memory"]["stable_argv"])

    def test_cli_replay_and_resident(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bundle = d/"bundle"
            for name, data in (("config", fixture.MODEL), ("profile", synthetic_profile()),
                               ("requests", fixture.REQUESTS), ("trace", fixture.TRACE)):
                write(d/name, data)
            cli("recommend", "--config", d/"config", "--hybrid", "--measured-only",
                "--cores", 9, "--memory-gib", 2, "--max-seq", 64, "--slots", 2,
                "--kv", 17, "--rows", 64, "--profile", d/"profile", "--out", d/"deploy")
            compile_args = ("build", "--config", d/"config", "--deployment", d/"deploy")
            cli(*compile_args, "--ffn-tensor-parallel", 4, "--out", d/"bad", fail="deployment owns")
            cli(*compile_args, "--pim-lm-head", "--out", d/"bad", fail="deployment owns")
            cli(*compile_args, "--out", bundle)
            _, plan, manifest = open_bundle(bundle)
            self.assertEqual(manifest["ffn_tensor_parallel"], 8)
            self.assertEqual(plan["tensor"]["ffn_degree"], 8)
            shared = ("--bundle", bundle, "--use-deployment")
            for flag in (["--pim-dual-row-buffer"], ["--pim-host-turn-ns", 10],
                         ["--pim-rank-stagger"], ["--tpot-slo-ns", 15], ["--slice-coarse", 1]):
                cli("replay", *shared, "--requests", d/"trace", "--engine", "gem5",
                    *flag, "--out", d/"bad", fail="conflicts with the compiled deployment")
            cli("run", *shared, "--requests", d/"requests", "--verify", "--out", d/"run")
            cli("replay", *shared, "--requests", d/"trace", "--out", d/"replay")
            live = deployment.runtime_options(plan["deployment"], "sde", live=True)
            with Session(bundle, d/"serve", engine="sde", **live) as s:
                s.submit(fixture.REQUESTS)
                s.drain()
                s.run()
            names = ["run", "replay", "serve"]
            if os.getenv("ACE_TEST_P6_DEPLOY_GEM5") == "1":
                cli("replay", *shared, "--requests", d/"trace", "--engine", "gem5", "--out", d/"o3")
                names.append("o3")
            expected = read(d/"run"/"result.json")
            self.assertTrue(expected["verified"])
            for name in names:
                result = d/name/"result.json"
                report = read(result)
                self.assertEqual(report["memory"]["ffn_grid"], "1x8")
                self.assertEqual(report["execution"]["paired_steps"], 1)
                self.assertEqual([r["token_ids"] for r in report["requests"]],
                                 [r["token_ids"] for r in expected["requests"]])
                epoch = execution_from_result(bundle, result)["epochs"][1]
                self.assertEqual(epoch["prefill_dispatch"]["ffn_active_grid"], "1x8")


if __name__ == "__main__":
    unittest.main()
