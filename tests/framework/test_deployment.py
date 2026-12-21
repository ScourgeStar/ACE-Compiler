"""End-to-end deployment and capacity regressions. Timings here are test fixtures."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.deployment import (recommend, runtime_options, slot_capacity,
                                     validate_deployment)
from ace_compiler.framework import open_bundle, read, serial_epoch, write
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import plan_placement
from ace_compiler.service import Session
from ace_compiler.weights import normalize_config

SMALL = ROOT / "models/qwen-tiny-cross.json"
TINY = normalize_config(read(SMALL))
QWEN = normalize_config(read(ROOT / "models/qwen2.5-7b.json"))
OPTS = dict(mem_gib=2, cores=3, max_seq=128, slots_required=2, rows=16, kv=4)


def sample_profile():
    # Make the decision observable: serial at mean KV=3, cross at KV=4.
    p = dict(placement="shared", grid="1x2", group_size=1, replica_bytes=0, k=1,
             decode_thread=True, private_l2=True, rows=16, batch=1)
    return dict(version=1, model_sha256=recommend(TINY, **OPTS)["model_sha256"],
                points=[dict(p, kv=3, serial_ms=0.003, cross_ms=0.009),
                        dict(p, kv=4, serial_ms=0.009, cross_ms=0.003)])


class DeploymentTests(unittest.TestCase):
    def test_capacity_and_isolation_are_hard_constraints(self):
        for mem, sh, half in ((24, 42, 31), (32, 79, 68)):
            for strict, n in ((False, sh), (True, half)):
                d = recommend(QWEN, slots_required=n, strict_channel_isolation=strict, mem_gib=mem)
                self.assertEqual(d["estimated_max_slots"], n)
                self.assertEqual(d["capacity_only"], mem == 24)
                self.assertEqual(d["placement"]["policy"], "staggered" if strict else "shared")
                self.assertEqual(n, slot_capacity(QWEN, d["placement"], mem, 4096,
                    tensor_parallel=d["tensor_parallel"], prefill_threads=d["prefill_threads"],
                    decode_batch=d["decode_batch"], prefill_slice_layers=d["prefill_slice_layers"]))
                with self.assertRaisesRegex(ValueError, "no feasible deployment"):
                    recommend(QWEN, slots_required=n+1, strict_channel_isolation=strict, mem_gib=mem)
                if mem == 24:
                    with self.assertRaisesRegex(ValueError, "capacity analysis"):
                        validate_deployment(QWEN, d)

    def test_batch_grid_and_replica_search(self):
        d = recommend(QWEN, slots_required=16, cores=9, decode_batch=2)
        self.assertEqual({r["batch"] for r in d["candidates"]}, {1, 2})
        self.assertTrue({"1x4", "2x4", "2x2", "4x1"} <= {r["grid"] for r in d["candidates"]})
        self.assertTrue({"shared", "selective", "staggered", "full"}
                        <= {r["placement"] for r in d["candidates"]})
        self.assertEqual(d["selected"]["source"], "analytical")
        self.assertTrue(d["slots_sufficient"])
        limited = recommend(QWEN, slots_required=16, tpot_slo_ms=0.001, replica_budgets=[])
        self.assertGreater(limited["selected"]["violation"], 0)
        self.assertFalse(any(r["placement"] == "selective" for r in limited["candidates"]))

    def test_fit_and_replay_boundary(self):
        d = recommend(TINY, profile=sample_profile(), **OPTS)
        self.assertEqual(d["selected"]["source"], "matched-profile")
        self.assertEqual(d["adaptive_policy"]["min_kv_for_cross_dedicated"][0][0], 4)
        self.assertEqual(len(d["adaptive_policy"]["fit"]), 1)
        plan = dict(layers=2, adaptive_policy=d["adaptive_policy"])
        self.assertEqual([serial_epoch(plan, 2, 0, 16, [1], v, decode_thread=True)
                          for v in (3, 4)], [True, False])
        self.assertEqual(validate_deployment(TINY, d), d)
        tampered = copy.deepcopy(d)
        tampered["adaptive_policy"]["min_kv_for_cross_dedicated"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "reproduce"):
            validate_deployment(TINY, tampered)
        with self.assertRaisesRegex(ValueError, "model or version"):
            validate_deployment(QWEN, d)
        for invalid in (dict(decode_batch=0), dict(cores=True), dict(max_seq=0),
                        dict(mem_gib=3), dict(benefits=[-1]*7), dict(ttft_slo_ms=float("nan"))):
            with self.assertRaises(ValueError):
                recommend(TINY, **invalid)

    def test_selective_needs_matching_masks_and_budget(self):
        prof = sample_profile()
        p = prof["points"][-1]
        benefits = [[5, 0, 0, 0, 0, 0, 0], [0]*7]
        b = 2*TINY["hidden_size"]**2
        pl = plan_placement(TINY, "selective", b, benefits)
        p.update(placement="selective", masks=pl["masks"], replica_bytes=b)
        prof["points"] = [p]
        d = recommend(TINY, **OPTS, profile=prof, benefits=benefits, replica_budgets=[b])
        self.assertEqual(d["placement"]["masks"], [1, 0])
        self.assertEqual(d["replica_bytes"], b)
        self.assertEqual(d["selected"]["source"], "matched-profile")
        p["masks"] = [0, 1]
        self.assertEqual(recommend(TINY, **OPTS, profile=prof, benefits=benefits,
                                   replica_budgets=[b])["selected"]["source"], "analytical")

    def test_cache_topology_and_profile_validation(self):
        prof = sample_profile()
        d = recommend(TINY, **OPTS, private_l2=False, profile=prof)
        self.assertFalse(d["adaptive_policy"]["fit"])
        self.assertFalse(runtime_options(d, "gem5")["private_l2"])
        for field, bad in (("rows", 0), ("kv", -1), ("batch", 0), ("cross_ms", 0),
                           ("serial_ms", float("inf"))):
            q = copy.deepcopy(prof)
            q["points"][0][field] = bad
            with self.assertRaises(ValueError):
                recommend(TINY, **OPTS, profile=q)

    def test_cooperative_grid_and_ring_constraints(self):
        single = recommend(QWEN, cores=4, slots_required=1)
        self.assertEqual(single["prefill_grid"], "1x4")
        self.assertFalse(single["decode_thread"])
        full = recommend(QWEN, cores=4, slots_required=66, decode_batch=65)
        self.assertEqual({x["decode_thread"] for x in full["candidates"]}, {False, True})
        self.assertEqual(max(x["batch"] for x in full["candidates"]), 64)
        with self.assertRaisesRegex(ValueError, "GQA group width"):
            recommend(dict(TINY, hidden_size=4096, num_attention_heads=128, num_key_value_heads=1))

    def test_restricted_profile_retains_non_power_of_two_batches(self):
        p = sample_profile()
        p["points"] = [dict(p["points"][1], batch=3, k=2)]
        args = dict(OPTS, slots_required=5, profile=p, measured_only=True)
        d = recommend(TINY, **args)
        self.assertEqual((len(d["candidates"]), d["prefill_slice_layers"], d["decode_batch"]), (1, 2, 3))
        with self.assertRaisesRegex(ValueError, "paired observations"):
            recommend(TINY, **dict(args, kv=7))


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "needs ACE compiler and SDE")
class DeploymentIntegration(unittest.TestCase):
    def test_cli_and_resident_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            def cli(*args, fail=None):
                cmd = [sys.executable, "-B", "-m", "ace_compiler", *map(str, args)]
                result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, cwd=ROOT)
                if fail:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(fail, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)

            write(d/"profile", sample_profile())
            cli("recommend", "--config", SMALL, "--cores", 3, "--memory-gib", 2, "--max-seq", 128,
                "--slots", 2, "--kv", 4, "--rows", 16, "--profile", d/"profile", "--out", d/"deploy")
            cli("build", "--config", SMALL, "--deployment", d/"deploy", "--out", d/"bundle")
            _, plan, _ = open_bundle(d/"bundle")
            self.assertEqual(plan["adaptive_policy"]["min_kv_for_cross_dedicated"][0][0], 4)
            req = [dict(id=1, prompt=[1, 2], max_new_tokens=4),
                   dict(id=2, prompt=list(range(16)), max_new_tokens=2)]
            write(d/"input", req)
            write(d/"trace", [dict(r, arrival_ns=0) for r in req])
            shared = ("--bundle", d/"bundle", "--use-deployment")
            cli("run", *shared, "--requests", d/"input", "--verify", "--out", d/"run")
            cli("replay", *shared, "--requests", d/"trace", "--out", d/"replay")
            cli("run", *shared, "--requests", d/"input", "--slots", 3, "--out", d/"fail",
                fail="conflicts with the compiled deployment")
            write(d/"large", [dict(id=1, prompt=[1]*128, max_new_tokens=2)])
            cli("run", *shared, "--requests", d/"large", "--out", d/"bad", fail="deployment capacity")
            with Session(d/"bundle", d/"serve", engine="sde",
                         **runtime_options(plan["deployment"], "sde", live=True)) as s:
                s.submit(req)
                s.drain()
                s.run()
            names = ["run", "replay", "serve"]
            if os.getenv("ACE_TEST_DEPLOY_GEM5") == "1":
                cli("run", *shared, "--requests", d/"input", "--engine", "gem5", "--verify", "--out", d/"o3")
                names.append("o3")
            expected = read(d/"run/result.json")
            self.assertTrue(expected["verified"])
            for name in names:
                report = read(d/name/"result.json")
                self.assertEqual(report["policy"], "adaptive")
                self.assertEqual(report["execution"]["paired_steps"], 1)
                self.assertEqual([r["token_ids"] for r in report["requests"]],
                                 [r["token_ids"] for r in expected["requests"]])
                graph = execution_from_result(d/"bundle", d/name/"result.json")
                self.assertFalse("dispatch_windows" in graph["epochs"][2])
                self.assertTrue(graph["epochs"][3]["dispatch_verified"])


if __name__ == "__main__":
    unittest.main()
