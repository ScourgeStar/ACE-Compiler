#!/usr/bin/env python3
"""P0 regression test suite covering all independent review findings:
  1. Fast-runtime resident serve + memory-plan + fit_replicas unified memory sizing
  2. head_dim=24 VNNI2 panel-boundary safety in AVX-512 prefix attention & CPU GQA
  3. Pure-Prefill (zero PIM commands, max_new_tokens=1) on gem5 O3 with --pim-detail
  4. Depth-64 async ring backpressure when > 64 commands are submitted in one stage
  5. Pure ACE-Prefill x PIM-Decode overlap counter separation (serial==0, cross>0)
  6. Strong CPU Decode baselines: AVX-512 batched single-pass GEMV (cpu) & ACE M=16 (cpu_ace)
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python")]

from ace_compiler.framework import (
    GEM5, build, fit_replicas, prepare_batch, read, require, run, write,
)
from ace_compiler.placement import plan_placement
from ace_compiler.replay import replay
from ace_compiler.service import Session


HD24_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-Tiny-HD24",
    "hidden_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 24,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "vocab_size": 64,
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

BACKPRESSURE_CFG = {
    "model_type": "qwen2",
    "model_name": "Qwen2.5-Tiny-Hkv8-BP",
    "hidden_size": 128,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 16,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "vocab_size": 64,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "hidden_act": "silu",
    "qkv_bias": True,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "num_local_experts": 1,
    "num_experts_per_tok": 1,
}


class P0FixesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ace-p0-test-")
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fast_runtime_memory_plan(self):
        cfg = read(ROOT / "models/qwen-tiny-cross.json")
        reqs = read(ROOT / "examples/framework/batch.json")
        p_sel = plan_placement(cfg, "selective", 0)
        lay_legacy = prepare_batch(cfg, reqs, 3, False, 2, 2, placement=p_sel, fast_runtime=False)
        lay_fast = prepare_batch(cfg, reqs, 3, False, 2, 2, placement=p_sel, fast_runtime=True)
        self.assertGreater(lay_fast["arena_bytes"], lay_legacy["arena_bytes"])
        self.assertGreater(lay_fast["host_estimate_bytes"], lay_legacy["host_estimate_bytes"])
        fit_fast = fit_replicas(cfg, reqs, 3, False, 2, 2, fast_runtime=True)
        self.assertTrue(fit_fast["fast_runtime"])

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires ACE compiler and SDE")
    def test_1_fast_runtime_serve_and_memory_plan(self):
        bundle = self.out / "tiny_fast_bundle"
        build(ROOT / "models/qwen-tiny-cross.json", None, bundle,
              placement="shared", fast_runtime=True, tail_tiles=True)
        for engine in ("host", "sde"):
            srv_out = self.out / f"serve_{engine}"
            with Session(bundle, srv_out, engine=engine, policy="cross",
                         slots=3, capacity=32, decode_batch=2) as sess:
                sess.submit([
                    dict(id=1, prompt=[1, 2, 3], max_new_tokens=3),
                    dict(id=2, prompt=[4, 5], max_new_tokens=3),
                ])
                sess.drain()
                rep = sess.run()
            self.assertEqual(rep["metrics"]["completed"], 2)
            self.assertTrue(rep["memory"]["fast_runtime"])

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires ACE compiler and SDE")
    def test_2_head_dim_24_panel_boundary_sde_and_cpu(self):
        cfg_path = self.out / "hd24.json"
        write(cfg_path, HD24_CFG)
        reqs_path = self.out / "hd24_reqs.json"
        write(reqs_path, [
            dict(id=1, prompt=[1, 2, 3, 4, 5], max_new_tokens=3),
            dict(id=2, prompt=[6, 7, 8], max_new_tokens=3),
        ])
        for placement in ("shared", "cpu"):
            bundle = self.out / f"hd24_{placement}"
            build(cfg_path, None, bundle, placement=placement, fast_runtime=True, tail_tiles=True)
            rep = run(bundle, reqs_path, self.out / f"hd24_run_{placement}",
                      engine="sde", slots=2, decode_batch=2, memory_gib=2, verify=True)
            self.assertTrue(rep["verified"])
            self.assertTrue(rep["reference"]["greedy_match"])
            self.assertLess(rep["reference"]["max_abs_kv"], 1e-2)
            self.assertLess(rep["reference"]["max_abs_logits"], 1e-3)

    @unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
    def test_3_pure_prefill_zero_pim_commands_gem5(self):
        bundle = self.out / "tiny_prefill_only"
        build(ROOT / "models/qwen-tiny-cross.json", None, bundle,
              placement="shared", fast_runtime=True, tail_tiles=True)
        reqs_path = self.out / "prefill_only_reqs.json"
        write(reqs_path, [
            dict(id=1, prompt=[1, 2, 3, 4], max_new_tokens=1),
            dict(id=2, prompt=[5, 6], max_new_tokens=1),
        ])
        rep = run(bundle, reqs_path, self.out / "prefill_only_gem5",
                  engine="gem5", slots=2, decode_batch=2, memory_gib=2,
                  pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
                  verify=True, simulator=GEM5)
        self.assertTrue(rep["verified"])
        self.assertEqual(rep["execution"]["commands"], 0)
        self.assertEqual(rep["execution"]["decode_steps"], 0)
        self.assertEqual(rep["device"]["detail_counters"]["pimBurstBytes"], 0)

    @unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
    def test_4_ring_depth_64_backpressure_gem5(self):
        # 10 concurrent decoders x 8 KV heads = 80 GQA_QK / 80 GQA_PV cmds in one stage (> 64!)
        cfg_path = self.out / "bp.json"
        write(cfg_path, BACKPRESSURE_CFG)
        reqs_path = self.out / "bp_reqs.json"
        reqs = [dict(id=i + 1, prompt=[((i * 5 + 1) % 60) + 1, ((i * 3 + 2) % 60) + 1],
                     max_new_tokens=11 - i) for i in range(10)]
        write(reqs_path, reqs)
        bundle = self.out / "bp_bundle"
        build(cfg_path, None, bundle, placement="shared", fast_runtime=True, tail_tiles=True)
        rep = run(bundle, reqs_path, self.out / "bp_gem5",
                  engine="gem5", slots=10, decode_batch=10, memory_gib=2,
                  pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
                  verify=True, simulator=GEM5)
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["reference"]["greedy_match"])
        # At least one epoch had B=9 or B=10 -> 72..80 GQA commands > 64 depth!
        self.assertGreaterEqual(rep["execution"]["peak_decode_batch"], 9)

    @unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
    def test_5_overlap_separation_and_strong_cpu_baselines_gem5(self):
        cfg = ROOT / "models/qwen-tiny-cross.json"
        batch = ROOT / "examples/framework/batch.json"
        arr = [dict(r, arrival_ns=0) for r in read(batch)]
        arr_path = self.out / "tiny_arr.json"
        write(arr_path, arr)

        # 5A: Shared PIM overlap separation (serial == 0, cross > 0)
        b_shared = self.out / "b_shared"
        build(cfg, None, b_shared, placement="shared", fast_runtime=True, tail_tiles=True)
        rep_s = replay(b_shared, arr_path, self.out / "ovlp_serial", engine="gem5",
                       slots=3, decode_batch=2, policy="serial", memory_gib=2,
                       pim_detail=True, stable_argv=True,
                       pim_quantum_divisor=8, pim_cacheable_io=True, simulator=GEM5)
        rep_c = replay(b_shared, arr_path, self.out / "ovlp_cross", engine="gem5",
                       slots=3, decode_batch=2, policy="cross", memory_gib=2,
                       pim_detail=True, stable_argv=True,
                       pim_quantum_divisor=8, pim_cacheable_io=True, simulator=GEM5)
        rc_s = rep_s["device"]["ring_counters"]
        rc_c = rep_c["device"]["ring_counters"]
        self.assertEqual(rc_s["pimPrefillOverlapTicks"], 0)
        self.assertEqual(rep_s["execution"]["paired_in_flight_ticks"], 0)
        self.assertGreater(rc_c["pimPrefillOverlapTicks"], 0)
        self.assertEqual(rep_c["execution"]["paired_in_flight_ticks"], rc_c["pimPrefillOverlapTicks"])
        self.assertLessEqual(rc_c["pimPrefillOverlapTicks"], rc_c["pimTrueOverlapTicks"])

        # 5B: Strong CPU baselines (AVX-512 batched GEMV + CPU-ACE M=16 systolic Decode)
        for placement in ("cpu", "cpu_ace"):
            b_cpu = self.out / f"b_{placement}"
            build(cfg, None, b_cpu, placement=placement, fast_runtime=True, tail_tiles=True)
            rep = run(b_cpu, batch, self.out / f"run_{placement}",
                      engine="gem5", slots=3, decode_batch=2, memory_gib=2,
                      verify=True, simulator=GEM5)
            self.assertTrue(rep["verified"])
            self.assertTrue(rep["reference"]["greedy_match"])
            if placement == "cpu_ace":
                # Verify hardware MatrixOPs strictly exceed Prefill-only count!
                self.assertGreater(rep["device"]["matrix_ops"], 36864)


if __name__ == "__main__":
    unittest.main(verbosity=2)
