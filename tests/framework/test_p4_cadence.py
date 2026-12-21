"""Verify resumable Prefill, multi-batch Decode, and per-layer accounting."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import (audit_execution, build, open_bundle, prepare_batch,
                                    read, run, write)
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import replay
from ace_compiler.weights import normalize_config


def requests():
    # The last prompt contains both a full 64-row block and a three-row tail.
    return [dict(id=i+1, prompt=[(j*7+i*5) % 256 for j in range(m)],
                 max_new_tokens=g, arrival_epoch=0)
            for i, (m, g) in enumerate([(5, 8), (9, 6), (67, 2)])]


class CadencePlannerTests(unittest.TestCase):
    def test_bounds_and_event_budget(self):
        cfg = normalize_config(read(ROOT / "models/qwen-tiny-cross.json"))

        def layout(k):
            return prepare_batch(cfg, requests(), 3, False, 2, prefill_slice_layers=k)

        self.assertEqual(layout(0)["host_estimate_bytes"], layout(2)["host_estimate_bytes"])
        self.assertGreater(layout(1)["host_estimate_bytes"], layout(0)["host_estimate_bytes"])
        for k in (-1, 3, False, 1.5):
            with self.assertRaisesRegex(ValueError, "prefill_slice_layers"):
                layout(k)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "needs the ACE toolchain")
class CadenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = d = Path(tmp.name)
        cfg = read(ROOT / "models/qwen-tiny-cross.json")
        cfg.update(num_hidden_layers=4, tie_word_embeddings=True, rope_theta=10000.0,
                   max_position_embeddings=256)
        write(d / "cfg.json", cfg)
        write(d / "in.json", requests())
        write(d / "trace.json", [dict(id=r["id"], prompt=r["prompt"], arrival_ns=0,
                                       max_new_tokens=r["max_new_tokens"]) for r in requests()])
        for name, args in (("shared", {}), ("staggered", dict(group_size=2, layer_skew=2))):
            build(d / "cfg.json", None, d / name, placement=name,
                  fast_runtime=True, tail_tiles=True, **args)

    def test_seven_decode_opportunities_on_28_layers(self):
        d = self.root
        cfg = read(ROOT / "models/qwen-tiny-cross.json")
        cfg.update(num_hidden_layers=28, model_name="cadence-28L-tiny")
        write(d / "28l.json", cfg)
        build(d / "28l.json", None, d / "depth28", placement="shared",
              fast_runtime=True, tail_tiles=True)
        write(d / "two.json", [dict(id=1, prompt=[3, 9, 1], max_new_tokens=9),
                               dict(id=2, prompt=list(range(64)), max_new_tokens=2)])
        reports = [run(d / "depth28", d / "two.json", d / f"k{k}", slots=2,
                       decode_batch=2, prefill_threads=4, decode_thread=True, engine="sde",
                       verify=True, prefill_slice_layers=k) for k in (0, 4)]
        self.assertEqual(reports[0]["output_sha256"], reports[1]["output_sha256"])
        self.assertEqual([r["execution"]["paired_steps"] for r in reports], [1, 7])
        for r in reports:
            self.assertEqual(r["execution"]["prefill_layers"], 56)
            self.assertEqual(r["execution"]["publications"], 56)

    def test_serial_parallel_and_layer_resume(self):
        d = self.root
        args = dict(slots=3, decode_batch=2, engine="sde", verify=True)
        base = run(d / "shared", d / "in.json", d / "base", **args)
        sliced = run(d / "shared", d / "in.json", d / "sliced", **args,
                     prefill_slice_layers=1, prefill_threads=4, decode_thread=True)
        self.assertEqual(base["output_sha256"], sliced["output_sha256"])
        g = sliced["execution"]
        self.assertEqual(g["chunks"], 4)
        self.assertEqual(g["prefill_layers"], 16)
        self.assertEqual(g["paired_steps"], 9)
        self.assertEqual(g["decode_batches"][4:8], [[1]] * 4)
        for key in ("publications", "plan_callbacks", "decode_steps", "graph_events"):
            self.assertEqual(base["execution"][key], g[key])
        self.assertGreater(g["paired_steps"], base["execution"]["paired_steps"])
        _, plan, _ = open_bundle(d / "shared")
        bad = copy.deepcopy(g)
        bad["layer_ranges"][5] = [0, 1]
        with self.assertRaisesRegex(ValueError, "layer range"):
            audit_execution(bad, requests(), sliced["requests"], plan, sliced["memory"], 0)
        dag = execution_from_result(d / "shared", d / "sliced/result.json")
        self.assertEqual([n["epoch"] for n in dag["nodes"]
                          if n["request"] == 3 and n["op"] == "P_VISIBLE"], [15] * 4)

    def test_odd_tail_skew_and_cooperative_dispatch(self):
        d = self.root
        args = dict(engine="host", slots=3, decode_batch=2)
        base = run(d / "staggered", d / "in.json", d / "baseline", policy="serial", **args)
        for mode in ("serial", "adaptive", "cross"):
            with self.subTest(mode=mode):
                out = d / mode
                rep = replay(d / "staggered", d / "trace.json", out,
                             prefill_slice_layers=3, policy=mode, **args)
                self.assertEqual([r["token_ids"] for r in rep["requests"]],
                                 [r["token_ids"] for r in base["requests"]])
                g = rep["execution"]
                self.assertEqual(g["layer_ranges"][:8], [[0, 3], [3, 4]] * 4)
                self.assertEqual(g["paired_steps"], 3 if mode == "cross" else 0)
                dag = execution_from_result(d / "staggered", out / "result.json")
                for epoch in dag["epochs"]:
                    order = epoch["layer_order"]
                    self.assertEqual([o["prefill"] for o in order if o["prefill"] is not None],
                                     list(range(epoch["layer_begin"], epoch["layer_end"])))
                    self.assertEqual([o["decode"] for o in order if o["decode"] is not None],
                                     list(range(4)) if epoch["decodes"] else [])

    @unittest.skipUnless(os.getenv("ACE_TEST_CADENCE_GEM5") == "1", "opt-in O3 verification")
    def test_o3_multicore_batch_and_timed_replay(self):
        d = self.root
        args = dict(engine="gem5", slots=3, decode_batch=2, private_l2=True,
                    num_cores=3, prefill_threads=2, decode_thread=True, pim_detail=True,
                    pim_quantum_divisor=8, pim_cacheable_io=True)
        a = run(d / "shared", d / "in.json", d / "o3a", verify=True,
                prefill_slice_layers=1, **args)
        b = replay(d / "staggered", d / "trace.json", d / "o3b",
                   prefill_slice_layers=3, **args)
        self.assertTrue(a["verified"])
        self.assertEqual([r["token_ids"] for r in a["requests"]],
                         [r["token_ids"] for r in b["requests"]])
        self.assertEqual(a["device"]["matrix_ops"], b["device"]["matrix_ops"])
        for result in (a, b):
            self.assertEqual(result["execution"]["prefill_layers"], 16)
            self.assertGreater(result["execution"]["paired_in_flight_ticks"], 0)


if __name__ == "__main__":
    unittest.main()
