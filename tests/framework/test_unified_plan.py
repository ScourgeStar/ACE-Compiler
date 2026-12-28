import tempfile
import unittest
from pathlib import Path

from ace_compiler.compile_target import CompileTarget
from ace_compiler.pipeline import _emit
from ace_compiler.unified_plan import build_unified_compiler_plan, pass_options


CFG = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "num_hidden_layers": 28,
    "max_position_embeddings": 32768,
    "qkv_bias": True,
}


class UnifiedPlanTests(unittest.TestCase):
    def setUp(self):
        self.target = CompileTarget(num_layers=28, decode_seq_len=32768)

    def test_full_layer_reuses_auto_projection_selector(self):
        plan = build_unified_compiler_plan(CFG, self.target)
        projections = plan["prefill"]["projections"]
        self.assertEqual(projections["q"]["k_block"], 896)
        self.assertEqual(projections["down"]["k_block"], 1184)
        self.assertTrue(all("anti_alias_pad" in spec for spec in projections.values()))
        self.assertEqual(plan["prefill"]["blocking"]["k_block_source"],
                         "auto_plan.select_projection_plan")
        self.assertIn("k-block=512", pass_options(plan)[0])
        self.assertIn("n-block=0", pass_options(plan)[0])

    def test_tensor_plan_contains_local_m_and_worker_contract(self):
        plan = build_unified_compiler_plan(
            CFG, self.target, tensor_parallel=4, ffn_tensor_parallel=8,
            tensor_auto_mode="auto")
        q16 = plan["prefill"]["tensor_variants"]["by_local_m"]["16"]["q"]
        gate16 = plan["prefill"]["tensor_variants"]["by_local_m"]["16"]["gate"]
        self.assertEqual(q16["local_m"], 16)
        self.assertEqual(q16["active_workers"], 4)
        self.assertEqual(gate16["active_workers"], 8)
        self.assertIn("anti_alias_pad", q16)

    def test_emit_attaches_per_projection_lowering_attributes(self):
        plan = build_unified_compiler_plan(CFG, self.target)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            _emit(CFG, out, compiler_plan=plan)
            text = (out / "model.mlir").read_text()
        self.assertIn("ace.k_block = 896 : i64", text)
        self.assertIn("ace.k_block = 1184 : i64", text)
        self.assertIn("ace.n_block = 0 : i64", text)
        self.assertIn("ace.anti_alias_pad = true", text)


if __name__ == "__main__":
    unittest.main()
