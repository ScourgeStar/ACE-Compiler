"""Unit, SDE 0-ULP, and gem5 O3 tests for decoupled 8P FFN weight-reuse grid (Attn 2x4 + FFN 1x8)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, run, write
from ace_compiler.prefill import (apply_ffn_grid_layout, execution_grid, grid_layout,
                                  hybrid_tensor_plan, tensor_plan)
from ace_compiler.tensor_kernels import validate_tensor_grid

# Small GQA model compatible with tp=4 and ffn_tp=8 (H=128, KV=128, F=256, 4Q/4KV, d_h=32).
HYBRID_CFG = {
    "model_type": "qwen2",
    "model_name": "qwen-hybrid8p-test",
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "vocab_size": 64,
    "max_position_embeddings": 256,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}


class Hybrid8PUnitTests(unittest.TestCase):
    def test_plan_and_grid_layout(self):
        validate_tensor_grid(HYBRID_CFG, 4, 8)
        plan = hybrid_tensor_plan(HYBRID_CFG, 4, 8)
        self.assertEqual(plan["degree"], 4)
        self.assertEqual(plan["ffn_degree"], 8)
        self.assertEqual(plan["local_widths"]["gate"], 32)
        self.assertEqual(plan["k_splits"]["down"], 32)
        self.assertEqual(plan["partial_bytes"], 64 * 128 * 8 * 4)

        layout = grid_layout(HYBRID_CFG, 128, 4, 8)
        apply_ffn_grid_layout(layout, HYBRID_CFG, 4, 8, 8)
        layout["tail_tiles"] = True
        self.assertEqual(layout["prefill_grid"], "2x4")
        self.assertEqual(layout["ffn_grid"], "1x8")
        self.assertEqual(layout["ffn_tensor_parallel"], 8)

        # M=64: Attn 2x4 (8 cores), FFN 1x8 (8 cores)
        eg64 = execution_grid(layout, 64, 2)
        self.assertEqual(eg64["active_threads"], 8)
        self.assertEqual(eg64["ffn_active_threads"], 8)
        # M=16 tail: Attn 1x4 (4 cores), FFN 1x8 (ALL 8 cores!)
        eg16 = execution_grid(layout, 12, 2)
        self.assertEqual(eg16["active_threads"], 4)
        self.assertEqual(eg16["ffn_active_threads"], 8)

    def test_backward_compatible_default_plan_unchanged(self):
        p_default = tensor_plan(HYBRID_CFG, 4)
        p_same = hybrid_tensor_plan(HYBRID_CFG, 4, 4)
        self.assertEqual(p_default, p_same)
        self.assertNotIn("ffn_degree", p_default)
        l_default = grid_layout(HYBRID_CFG, 128, 4, 8)
        l_same = apply_ffn_grid_layout(dict(l_default), HYBRID_CFG, 4, 8, 4)
        self.assertEqual(l_default, l_same)
        self.assertNotIn("ffn_tensor_parallel", l_default)

    def test_invalid_ffn_tp_rejected(self):
        with self.assertRaises(ValueError):
            hybrid_tensor_plan(HYBRID_CFG, 1, 8)
        with self.assertRaises(ValueError):
            validate_tensor_grid(HYBRID_CFG, 4, 2)
        with self.assertRaises(ValueError):
            apply_ffn_grid_layout(grid_layout(HYBRID_CFG, 128, 4, 4), HYBRID_CFG, 4, 4, 8)

    @unittest.skipUnless(os.getenv("ACE_TEST_HYBRID_8P"), "set ACE_TEST_HYBRID_8P=1 to run SDE/gem5 checks")
    def test_sde_and_gem5_zero_ulp_all_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_p = root / "cfg.json"
            req_p = root / "req.json"
            write(cfg_p, HYBRID_CFG)
            # Covers M=64 full chunk + M=32 chunk + M=16 tail chunk (prompt lens 74, 25, 11)
            write(req_p, [
                {"id": 1, "arrival_epoch": 0, "prompt": [i % 64 for i in range(74)], "max_new_tokens": 3},
                {"id": 2, "arrival_epoch": 0, "prompt": [(i + 7) % 64 for i in range(25)], "max_new_tokens": 2},
                {"id": 3, "arrival_epoch": 1, "prompt": [(i + 13) % 64 for i in range(11)], "max_new_tokens": 2},
            ])
            bundle = root / "bundle"
            build(cfg_p, None, bundle, placement="shared", fast_runtime=True, tail_tiles=True,
                  tensor_parallel=4, ffn_tensor_parallel=8)
            res = run(bundle, req_p, root / "sde_out", slots=2, decode_batch=2, policy="cross",
                      engine="sde", verify=True, prefill_threads=8, decode_thread=True)
            self.assertTrue(res["verified"])
            self.assertTrue(res["reference"]["greedy_match"])
            self.assertLessEqual(res["reference"]["max_abs_logits"], 1e-5)
            self.assertEqual(res["reference"]["max_abs_kv"], 0.0)
            if os.getenv("ACE_TEST_HYBRID_8P_GEM5"):
                gres = run(bundle, req_p, root / "gem5_out", slots=2, decode_batch=2, policy="cross",
                           engine="gem5", verify=True, prefill_threads=8, decode_thread=True,
                           num_cores=9, private_l2=True, pim_detail=True, pim_quantum_divisor=8,
                           pim_cacheable_io=True)
                self.assertTrue(gres["verified"])
                self.assertEqual(gres["output_sha256"], res["output_sha256"])
                self.assertLessEqual(gres["reference"]["max_abs_logits"], 1e-5)
                self.assertEqual(gres["reference"]["max_abs_kv"], 0.0)
                self.assertEqual(len(gres["device"]["matrix_ops_per_core"]), 9)
                self.assertGreater(gres["device"]["matrix_ops_per_core"][7], 0)
                self.assertEqual(gres["device"]["matrix_ops_per_core"][8], 0)


if __name__ == "__main__":
    unittest.main()
