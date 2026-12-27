"""Tests for P1 #3 (streaming async Decode + spin-assisted Prefill barrier) & P2 #5 (runtime dynamic K_eff)."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, run, write
from ace_compiler.replay import replay

TEST_8L_CFG = {
    "model_type": "qwen2",
    "model_name": "qwen-8l-p6-test",
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "intermediate_size": 256,
    "num_hidden_layers": 8,
    "vocab_size": 64,
    "max_position_embeddings": 256,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}


class P6AsyncAndDynamicKTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ACE_SDE"), "requires ACE toolchain and SDE")
    def test_streaming_decode_and_spin_barrier_zero_ulp_sde(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_p = root / "cfg.json"
            req_p = root / "req.json"
            write(cfg_p, TEST_8L_CFG)
            write(req_p, [
                {"id": 1, "arrival_epoch": 0, "prompt": [i % 64 for i in range(64)], "max_new_tokens": 5},
                {"id": 2, "arrival_epoch": 0, "prompt": [(i * 3 + 1) % 64 for i in range(48)], "max_new_tokens": 5},
                {"id": 3, "arrival_epoch": 1, "prompt": [(i * 5 + 2) % 64 for i in range(64)], "max_new_tokens": 4},
                {"id": 4, "arrival_epoch": 1, "prompt": [(i * 7 + 3) % 64 for i in range(32)], "max_new_tokens": 4},
            ])
            bundle = root / "bundle_t4"
            build(cfg_p, None, bundle, placement="shared", fast_runtime=True, tail_tiles=True,
                  tensor_parallel=4)
            rep = run(bundle, req_p, root / "sde_run", slots=4, decode_batch=4, policy="cross",
                      engine="sde", verify=True, prefill_threads=4, decode_thread=True,
                      prefill_slice_layers=2)
            self.assertTrue(rep["verified"])
            self.assertTrue(rep["reference"]["greedy_match"])
            self.assertEqual(rep["reference"]["max_abs_kv"], 0.0)
            self.assertLessEqual(rep["reference"]["max_abs_logits"], 1e-5)

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or
                         ((ROOT/"build/ace-framework/tools/ace-opt/ace-opt").is_file()
                          and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC")),
                         "requires ace-opt, MLIR and LLVM")
    def test_runtime_dynamic_k_eff_host_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_p = root / "cfg.json"
            req_p = root / "req.json"
            write(cfg_p, TEST_8L_CFG)
            write(req_p, [
                {"id": 1, "arrival_ns": 0, "prompt": [i % 64 for i in range(64)], "max_new_tokens": 6},
                {"id": 2, "arrival_ns": 0, "prompt": [(i * 3 + 1) % 64 for i in range(64)], "max_new_tokens": 6},
                {"id": 3, "arrival_ns": 0, "prompt": [(i * 5 + 2) % 64 for i in range(64)], "max_new_tokens": 4},
            ])
            bundle = root / "bundle_host"
            build(cfg_p, None, bundle, placement="shared", fast_runtime=True, tail_tiles=True)
            fixed = replay(bundle, req_p, root / "fixed_k2", engine="host", slots=3, decode_batch=2,
                           policy="cross", prefill_threads=1, decode_thread=True, prefill_slice_layers=2)
            dyn = replay(bundle, req_p, root / "dyn_k", engine="host", slots=3, decode_batch=2,
                         policy="cross", prefill_threads=1, decode_thread=True, prefill_slice_layers=2,
                         tpot_slo_ns=500_000_000, ttft_slo_ns=2_000_000_000, slice_coarse=4)
            # Identical tokens across every request regardless of dynamic slice width
            self.assertEqual(
                [(r["id"], r["token_ids"]) for r in fixed["requests"]],
                [(r["id"], r["token_ids"]) for r in dyn["requests"]],
            )
            # Dynamic controller widens first cold Prefill (N_dec == 0) to full L=8 layers!
            dyn_widths = [r[1] - r[0] for r in dyn["execution"]["layer_ranges"] if r[1] > r[0]]
            self.assertIn(8, dyn_widths)
            self.assertLess(dyn["execution"]["epochs"], fixed["execution"]["epochs"])


if __name__ == "__main__":
    unittest.main()
