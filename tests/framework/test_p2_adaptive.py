#!/usr/bin/env python3
"""P2 regression & end-to-end test suite:
  1. Multi-granularity channel grouping (group_size in {1, 2, 4, 'half'}) & arbitrary layer_skew
  2. Exact gem5 O3 channel routing & NumPy bit-exact verification on 8-layer model
  3. Per-epoch runtime adaptive scheduling (--policy adaptive) across run, replay, and graph audit
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python")]

from ace_compiler.framework import GEM5, build, memory_layout, open_bundle, read, run, write
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import compile_adaptive_policy, plan_placement
from ace_compiler.replay import replay

L8_TINY_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-8L-Tiny-P2",
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "num_hidden_layers": 8,
    "vocab_size": 128,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "hidden_act": "silu",
    "qkv_bias": True,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "num_local_experts": 1,
    "num_experts_per_tok": 1,
}


class P2AdaptiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ace-p2-test-")
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_1_group_size_and_skew_planning(self):
        p1 = plan_placement(L8_TINY_CFG, "staggered", group_size=1)
        self.assertNotIn("group_size", p1)  # Backward-compatible default
        p2 = plan_placement(L8_TINY_CFG, "staggered", group_size=2)
        self.assertEqual(p2["group_size"], 2)
        ph = plan_placement(L8_TINY_CFG, "staggered", group_size="half")
        self.assertEqual(ph["group_size"], 4)
        ps = plan_placement(L8_TINY_CFG, "staggered", group_size=4, layer_skew=2)
        self.assertEqual(ps["layer_skew"], 2)

        # Odd-layer count with group_size=2 -> [0, 0, 1] -> 2 group-0 layers, 1 group-1 layer
        cfg3 = dict(L8_TINY_CFG, num_hidden_layers=3)
        p3 = plan_placement(cfg3, "staggered", group_size=2)
        m3 = memory_layout(cfg3, 2, 16, p3, fast_runtime=True, decode_batch=2)
        self.assertEqual(m3["group_size"], 2)

        ap = compile_adaptive_policy(L8_TINY_CFG, ph)
        self.assertEqual(ap["group_size"], 4)
        self.assertEqual(ap["layer_skew"], 4)
        self.assertTrue(ap["channel_isolated"])

    @unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
    def test_2_group_granularity_gem5_bit_exact(self):
        cfg_path = self.out / "l8_tiny.json"
        write(cfg_path, L8_TINY_CFG)
        reqs_path = self.out / "reqs.json"
        write(reqs_path, [
            dict(id=1, prompt=[1, 2, 3, 4], max_new_tokens=3),
            dict(id=2, prompt=[5, 6, 7], max_new_tokens=3),
            dict(id=3, prompt=[8, 9], max_new_tokens=2),
        ])
        for gs, sk, exp_ch in (
            (1, 1, [3, 12, 3, 12, 3, 12, 3, 12]),
            (2, 2, [3, 3, 12, 12, 3, 3, 12, 12]),
            ("half", None, [3, 3, 3, 3, 12, 12, 12, 12]),
            (4, 0, [3, 3, 3, 3, 12, 12, 12, 12]),
        ):
            tag = f"g{gs}_s{sk}"
            bundle = self.out / f"b_{tag}"
            build(cfg_path, None, bundle, placement="staggered",
                  fast_runtime=True, tail_tiles=True, group_size=gs, layer_skew=sk)
            _, plan, _ = open_bundle(bundle)
            self.assertEqual(plan["layer_channels"], exp_ch)
            self.assertEqual(plan["layer_skew"], 4 if gs == "half" else sk)
            rep = run(bundle, reqs_path, self.out / f"run_{tag}",
                      engine="gem5", slots=3, decode_batch=2, memory_gib=2,
                      pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
                      verify=True, simulator=GEM5)
            self.assertTrue(rep["verified"])
            self.assertTrue(rep["reference"]["greedy_match"])
            g = execution_from_result(bundle, self.out / f"run_{tag}/result.json")
            self.assertEqual(g["count"], rep["execution"]["graph_events"])

    @unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
    def test_3_adaptive_policy_run_and_replay_gem5(self):
        cfg_path = self.out / "l8_tiny.json"
        write(cfg_path, L8_TINY_CFG)
        reqs = [
            dict(id=1, prompt=[1, 2, 3, 4], max_new_tokens=4),
            dict(id=2, prompt=[5, 6, 7], max_new_tokens=3),
            dict(id=3, prompt=[8, 9], max_new_tokens=2),
        ]
        reqs_path = self.out / "reqs.json"
        write(reqs_path, reqs)
        arr_path = self.out / "arr.json"
        write(arr_path, [dict(r, arrival_ns=0) for r in reqs])

        bundle = self.out / "b_adapt"
        build(cfg_path, None, bundle, placement="staggered",
              fast_runtime=True, tail_tiles=True, group_size="half")
        rep_run = run(bundle, reqs_path, self.out / "run_adapt",
                      engine="gem5", policy="adaptive", slots=3, decode_batch=2,
                      memory_gib=2, pim_detail=True, pim_quantum_divisor=8,
                      pim_cacheable_io=True, verify=True, simulator=GEM5)
        self.assertTrue(rep_run["verified"])
        self.assertTrue(rep_run["reference"]["greedy_match"])

        rep_rpl = replay(bundle, arr_path, self.out / "rpl_adapt",
                         engine="gem5", policy="adaptive", slots=3, decode_batch=2,
                         memory_gib=2, pim_detail=True, stable_argv=True,
                         pim_quantum_divisor=8, pim_cacheable_io=True, simulator=GEM5)
        g = execution_from_result(bundle, self.out / "rpl_adapt/result.json")
        self.assertEqual(g["policy"], "adaptive")


if __name__ == "__main__":
    unittest.main(verbosity=2)
