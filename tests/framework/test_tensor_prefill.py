"""End-to-end tensor Prefill dispatch, numerical contracts and row-order controls."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, fit_replicas, open_bundle, prepare_batch, read, run, write
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import plan_placement
from ace_compiler.prefill import execution_grid, tensor_plan
from ace_compiler.replay import replay
from ace_compiler.service import Session
from ace_compiler.weights import normalize_config


def prompts():
    return [dict(id=i, prompt=[(i*7 + j*11) % 256 for j in range(length)], max_new_tokens=g)
            for i, (length, g) in enumerate([(3, 7), (17, 5), (101, 2)], 1)]


class TensorPlanTests(unittest.TestCase):
    def test_work_and_capacity(self):
        cfg = normalize_config(read(ROOT / "models/qwen2.5-7b.json"))
        plan = tensor_plan(cfg, 4)
        self.assertEqual((plan["query_heads"], plan["kv_heads"]), (7, 1))
        self.assertEqual(plan["k_splits"], {"o": 896, "down": 4736})
        self.assertEqual(plan["partial_bytes"], 4*896*1024)
        policy = plan_placement(cfg, "shared")
        args = (cfg, prompts(), 3, False, 2, 32)
        base = prepare_batch(*args, placement=policy)
        tp = prepare_batch(*args, placement=policy, tensor_parallel=4, prefill_threads=8)
        self.assertEqual(base["projection_bytes"], tp["projection_bytes"])
        self.assertEqual(base["arena_bytes"], tp["arena_bytes"])
        self.assertEqual(tp["host_estimate_bytes"] - base["host_estimate_bytes"],
                         tp["prefill_workspace_bytes"])
        self.assertEqual(execution_grid(tp, 64, 2)["partial_write_bytes"], 4*plan["partial_bytes"])
        self.assertEqual(execution_grid(tp, 17, 1)["local_rows"], 16)
        tail = execution_grid(tp, 3, 1)
        self.assertEqual(tail["active_grid"], "1x4")
        self.assertFalse(tail["prefix_barrier"])
        fit = fit_replicas(*args, tensor_parallel=4, prefill_threads=4, group_size="half")
        self.assertEqual(fit["group_size"], 14)
        self.assertLessEqual(fit["host_estimate_bytes"], fit["host_budget_bytes"])
        for degree, threads in ((1, 8), (4, 2), (2, 3), (2, True), (True, 1), (8, 8)):
            with self.assertRaises(ValueError):
                prepare_batch(*args, tensor_parallel=degree, prefill_threads=threads)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires SDE and ACE")
class TensorPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = d = Path(tmp.name)
        cfg = read(ROOT / "models/qwen-tiny-cross.json")
        cfg.update(hidden_size=256, intermediate_size=512, num_attention_heads=8,
                   num_key_value_heads=4, num_hidden_layers=2)
        write(d / "cfg.json", cfg)
        write(d / "requests.json", prompts())
        write(d / "trace.json", [dict(r, arrival_ns=0) for r in prompts()])
        for tp, placement in ((1, "shared"), (2, "selective"), (4, "shared")):
            opts = dict(replica_budget_bytes=262144, layer_skew=1) if tp == 2 else {}
            build(d / "cfg.json", None, d / f"tp{tp}", placement=placement,
                  fast_runtime=True, tail_tiles=tp == 1, tensor_parallel=tp, **opts)

    def test_four_grids_and_equal_barrier_row_controls(self):
        d = self.root
        captures = {}
        for tp, workers, order, dedicated in [(1, 4, "fused", True), (1, 4, "contiguous", True),
                                               (1, 4, "zigzag", True), (2, 4, "fused", False),
                                               (4, 4, "fused", True), (4, 8, "fused", True)]:
            case = d / f"run-{tp}-{workers}-{order}"
            bundle = d / f"tp{tp}"
            report = run(bundle, d / "requests.json", case, slots=3, decode_batch=2, verify=True,
                         engine="sde", prefill_threads=workers, decode_thread=dedicated,
                         prefill_slice_layers=1, attention_order=order)
            self.assertTrue(report["reference"]["greedy_match"])
            self.assertEqual(report["execution"]["plan_callbacks"], 56)
            self.assertEqual(report["execution"]["publications"], 6)
            self.assertEqual(report["execution"]["peak_decode_batch"], 2)
            captures.setdefault(tp, set()).add(report["output_sha256"])
            if tp > 1:
                self.assertTrue(report["unsplit_reference"]["greedy_match"])
            graph = execution_from_result(bundle, case / "result.json")
            grids = [e["prefill_dispatch"] for e in graph["epochs"] if e["prefill"]]
            self.assertEqual(sum(g["reductions"] for g in grids), 16 if tp > 1 else 0)
            if workers == 8:
                self.assertEqual([grids[j]["active_grid"] for j in (0, 2, 4)], ["1x4", "2x4", "2x4"])
            if order != "fused":
                self.assertEqual(grids[-1]["attention_order"], order)
                self.assertTrue(grids[-1]["attention_join"])
        self.assertTrue(all(len(keys) == 1 for keys in captures.values()))

    def test_cancel_then_reuse_and_replay(self):
        d = self.root
        opts = dict(prefill_threads=8, decode_thread=True, prefill_slice_layers=1, engine="sde")
        with Session(d / "tp4", d / "live", slots=1, capacity=128, **opts) as live:
            live.submit(prompts()[:2])
            live.step()
            live.cancel(1)
            live.drain()
            report = live.run()
        self.assertEqual(report["execution"]["publications"], 2)
        self.assertEqual(report["execution"]["prefill_layers"], 3)
        self.assertEqual(report["requests"][0]["token_ids"], [])
        self.assertEqual(report["execution"]["slots"], [0, 0])
        timed = replay(d / "tp4", d / "trace.json", d / "replay", slots=3, decode_batch=2, **opts)
        self.assertEqual(timed["requests"][1]["token_ids"], report["requests"][1]["token_ids"])
        self.assertGreater(timed["execution"]["paired_steps"], 1)

    def test_reject_incompatible_grid_or_engine(self):
        d = self.root
        for kwargs in (dict(engine="host", prefill_threads=4), dict(prefill_threads=2),
                       dict(prefill_threads=4, attention_order="zigzag")):
            with self.assertRaises(ValueError):
                run(d / "tp4", d / "requests.json", d / "bad", **kwargs)
        self.assertFalse((d / "bad").exists())
        path = d / "tp4/manifest.json"
        manifest = read(path)
        try:
            write(path, dict(manifest, tensor_parallel=2))
            with self.assertRaisesRegex(ValueError, "tensor plan"):
                open_bundle(d / "tp4")
        finally:
            write(path, manifest)

    def test_timing_only_bundle(self):
        d = self.root
        bundle = d / "zero"
        build(d / "cfg.json", None, bundle, placement="selective", replica_budget_bytes=262144,
              tensor_parallel=4, fast_runtime=True, skip_weights=True)
        for kwargs in ({}, dict(fast_zero_weights=True, verify=True)):
            with self.assertRaises(ValueError):
                run(bundle, d / "requests.json", d / "bad-zero", prefill_threads=4, **kwargs)
        r = replay(bundle, d / "trace.json", d / "zero-sde", engine="sde", slots=3,
                   prefill_threads=4, decode_thread=True, fast_zero_weights=True)
        self.assertTrue(r["timing_only"])
        self.assertEqual(r["source"], "zero-timing")
        self.assertTrue(all(not any(o["token_ids"]) for o in r["requests"]))

    def test_28_layer_cadence_and_bf16_rounding(self):
        d = self.root
        cfg = read(ROOT / "models/qwen-tiny-cross.json")
        cfg.update(num_hidden_layers=28, num_key_value_heads=4)
        write(d / "depth.json", cfg)
        write(d / "cadence.json", [dict(id=1, prompt=[3, 9, 1], max_new_tokens=9),
                                   dict(id=2, prompt=list(range(64)), max_new_tokens=2)])
        build(d / "depth.json", None, d / "depth", placement="shared", fast_runtime=True,
              tensor_parallel=4)
        reports = [run(d / "depth", d / "cadence.json", d / f"k{k}", engine="sde", verify=True,
                       prefill_threads=4, decode_thread=True, prefill_slice_layers=k) for k in (0, 4)]
        self.assertEqual([r["execution"]["paired_steps"] for r in reports], [1, 7])
        self.assertEqual(reports[0]["output_sha256"], reports[1]["output_sha256"])
        for r in reports:
            self.assertEqual(r["reference"]["max_abs_kv"], 0)
            self.assertTrue(r["unsplit_reference"]["greedy_match"])

    @unittest.skipUnless(os.getenv("ACE_TEST_TENSOR_7B") == "1", "opt-in 7B layer SDE")
    def test_dense_qwen7b_layer(self):
        d = self.root
        cfg = read(ROOT / "models/qwen2.5-7b.json")
        cfg.update(num_hidden_layers=1, model_name="tp-7b-1l-v256", vocab_size=256)
        write(d / "7b.json", cfg)
        write(d / "7b-in.json", [dict(id=1, prompt=[3, 9, 2], max_new_tokens=2),
                                 dict(id=2, prompt=list(range(64)), max_new_tokens=1)])
        build(d / "7b.json", None, d / "7b", placement="shared", fast_runtime=True, tensor_parallel=4)
        r = run(d / "7b", d / "7b-in.json", d / "7b-out", slots=2, engine="sde",
                verify=True, prefill_threads=4, decode_thread=True)
        self.assertTrue(r["unsplit_reference"]["passed"])
        self.assertEqual(r["execution"]["paired_steps"], 1)
        self.assertEqual(r["execution"]["plan_callbacks"], 14)
        self.assertEqual(r["execution"]["commands"], 15)

    @unittest.skipUnless(os.getenv("ACE_TEST_TENSOR_GEM5") == "1", "opt-in O3 verification")
    def test_o3_nine_cores(self):
        d = self.root
        write(d / "o3.json", [dict(id=1, prompt=[3, 9, 2], max_new_tokens=4),
                              dict(id=2, prompt=list(range(65)), max_new_tokens=2)])
        r = run(d / "tp4", d / "o3.json", d / "o3", slots=2, engine="gem5", verify=True,
                prefill_threads=8, decode_thread=True, prefill_slice_layers=1, num_cores=9,
                private_l2=True, pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True)
        self.assertTrue(r["verified"])
        cores = r["device"]["matrix_ops_per_core"]
        self.assertEqual(cores, [cores[0]]*4 + [cores[0]//2]*4 + [0])
        self.assertGreater(r["device"]["ring_counters"]["pimPrefillOverlapTicks"], 0)
        self.assertEqual(r["execution"]["paired_steps"], 3)


if __name__ == "__main__":
    unittest.main()
