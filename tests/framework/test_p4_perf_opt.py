"""Step 3 & 4 Performance Optimization Tests:
  1. Recalibrated Private-L2 dedicated-Decode adaptive policy (min_kv_for_cross_dedicated)
  2. Joint compiler deployment recommender (recommend_deployment_plan) across grid/placement/cadence/zero-copy
  3. End-to-end SDE verification of 5C 4P+1D TP=4 adaptive policy + Step 3 skewed-slice pool-disjoint overlap
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import build, open_bundle, read, run, write
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import compile_adaptive_policy, plan_placement, recommend_deployment_plan
from ace_compiler.replay import replay
from ace_compiler.weights import normalize_config


class P4AdaptiveAndRecommenderTests(unittest.TestCase):
    def test_dedicated_adaptive_table_and_recommender_7b(self):
        cfg = normalize_config(read(ROOT / "models/qwen2.5-7b.json"))
        sh = plan_placement(cfg, "shared")
        ap = compile_adaptive_policy(cfg, sh)
        # 1C shared-L2 keeps conservative P1 thresholds; dedicated Private-L2 enables cross everywhere
        self.assertEqual(ap["min_kv_for_cross"][2][2], 1000000)
        self.assertEqual(ap["min_kv_for_cross_dedicated"], [[0, 0, 0], [0, 0, 0], [0, 0, 0]])

        ap_ttft = compile_adaptive_policy(cfg, sh, latency_goal="ttft")
        self.assertGreater(ap_ttft["min_kv_for_cross_dedicated"][2][0], 0)
        self.assertEqual(ap_ttft["min_kv_for_cross_dedicated"][2][2], 0)

        # 5-core 32 GiB 7B: recommends 1x4 TP=4, dedicated 1D, zero-copy shared 4-ch, K=4
        rec5 = recommend_deployment_plan(cfg, mem_gib=32, cores=5, max_seq=4096, slots_required=16)
        self.assertEqual((rec5["prefill_grid"], rec5["tensor_parallel"], rec5["prefill_threads"]), ("1x4", 4, 4))
        self.assertTrue(rec5["decode_thread"])
        self.assertEqual(rec5["placement"]["policy"], "shared")
        self.assertEqual(rec5["replica_bytes"], 0)
        self.assertEqual(rec5["prefill_slice_layers"], 4)
        self.assertTrue(rec5["slots_sufficient"])

        # 9-core 32 GiB 7B: recommends 2x4 TP=4 (8P+1D)
        rec9 = recommend_deployment_plan(cfg, mem_gib=32, cores=9, max_seq=4096, slots_required=16)
        self.assertEqual((rec9["prefill_grid"], rec9["tensor_parallel"], rec9["prefill_threads"]), ("2x4", 4, 8))
        self.assertEqual(rec9["replica_bytes"], 0)

        # Strict channel isolation on 32 GiB: recommends half-depth G=14 zero-copy staggered
        rec_iso = recommend_deployment_plan(cfg, mem_gib=32, cores=5, strict_channel_isolation=True)
        self.assertEqual(rec_iso["placement"]["policy"], "staggered")
        self.assertEqual(rec_iso["placement"]["group_size"], 14)
        self.assertEqual(rec_iso["replica_bytes"], 0)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires ACE toolchain + SDE")
class P4RuntimeAdaptiveAndSkewTests(unittest.TestCase):
    def test_dedicated_adaptive_cross_and_8l_skew_slice_sde(self):
        with tempfile.TemporaryDirectory(prefix="ace-p4-opt-") as td:
            d = Path(td)
            cfg = read(ROOT / "models/qwen-tiny-cross.json")
            cfg.update(
                model_name="p4-8l-tp4-opt",
                hidden_size=256,
                intermediate_size=512,
                num_attention_heads=8,
                num_key_value_heads=4,
                head_dim=32,
                num_hidden_layers=8,
            )
            write(d / "cfg.json", cfg)
            reqs = [
                dict(id=1, prompt=[(i * 7 + 3) % 256 for i in range(16)], max_new_tokens=6, arrival_ns=0),
                dict(id=2, prompt=[(i * 11 + 5) % 256 for i in range(64)], max_new_tokens=3, arrival_ns=0),
                dict(id=3, prompt=[(i * 13 + 9) % 256 for i in range(48)], max_new_tokens=3, arrival_ns=0),
            ]
            write(d / "trace.json", reqs)

            # 1) Shared 4ch TP=4: dedicated 4P+1D --policy adaptive must NOT serialize!
            b_sh = d / "b_shared_t4"
            build(d / "cfg.json", None, b_sh, placement="shared", fast_runtime=True,
                  tail_tiles=True, tensor_parallel=4)
            rep_ser = replay(b_sh, d / "trace.json", d / "r_ser", engine="sde", policy="serial",
                             slots=3, decode_batch=2, prefill_threads=4, decode_thread=True,
                             prefill_slice_layers=2)
            rep_adp = replay(b_sh, d / "trace.json", d / "r_adp", engine="sde", policy="adaptive",
                             slots=3, decode_batch=2, prefill_threads=4, decode_thread=True,
                             prefill_slice_layers=2)
            self.assertEqual([r["token_ids"] for r in rep_ser["requests"]],
                             [r["token_ids"] for r in rep_adp["requests"]])
            self.assertEqual(rep_ser["execution"]["paired_steps"], 0)
            self.assertGreater(rep_adp["execution"]["paired_steps"], 0)
            dag = execution_from_result(b_sh, d / "r_adp/result.json")
            self.assertEqual(dag["policy"], "adaptive")

            # 2) Staggered G=4 (half) & G=2 on 8L with K=2 slice: bit-exact under pool-disjoint overlap!
            for tag, gs in (("g2", 2), ("ghalf", 4)):
                b_st = d / f"b_{tag}_t4"
                build(d / "cfg.json", None, b_st, placement="staggered", group_size=gs,
                      layer_skew=gs, fast_runtime=True, tail_tiles=True, tensor_parallel=4)
                r_crs = replay(b_st, d / "trace.json", d / f"r_{tag}_crs", engine="sde",
                               policy="cross", slots=3, decode_batch=2, prefill_threads=4,
                               decode_thread=True, prefill_slice_layers=2)
                self.assertEqual([r["token_ids"] for r in r_crs["requests"]],
                                 [r["token_ids"] for r in rep_ser["requests"]])
                self.assertGreater(r_crs["execution"]["paired_steps"], 0)
                execution_from_result(b_st, d / f"r_{tag}_crs/result.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
