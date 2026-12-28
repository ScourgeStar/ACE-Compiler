from dataclasses import replace
import subprocess
import tempfile
import unittest
from pathlib import Path

from ace_compiler.compile_target import CompileTarget
from ace_compiler.framework import OPT
from ace_compiler.tensor_kernels import compile_tensor_kernels
from ace_compiler.pipeline import _access_profile_flag, _emit, _verify_projection_blocks
from ace_compiler.unified_plan import build_unified_compiler_plan, pass_options, plan_digest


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

    def test_standalone_tensor_build_is_transactional_with_existing_full_plan(self):
        from unittest.mock import patch
        from copy import deepcopy

        for was_auto in (False, True):
            contract = build_unified_compiler_plan(
                CFG, self.target, tensor_parallel=4, ffn_tensor_parallel=8, tensor_auto_mode=was_auto)
            plan = dict(compiler_plan=contract, prefill_channel_mask=3, pim_channel_mask=12, pipeline_mode=1)
            if was_auto:
                plan["tensor_auto_plan"] = contract["prefill"]["tensor_variants"]
            before = deepcopy(plan)

            def interrupt(build, stem, funcs, opt, pending, *args, **kwargs):
                self.assertEqual(pending["compiler_plan"]["sha256"], plan_digest(pending["compiler_plan"]))
                variants = pending["compiler_plan"]["prefill"].get("tensor_variants")
                self.assertEqual(variants, pending.get("tensor_auto_plan"))
                self.assertEqual(variants is None, was_auto)
                raise RuntimeError("interrupt before publishing")

            with self.subTest(was_auto=was_auto), tempfile.TemporaryDirectory() as tmp, patch(
                    "ace_compiler.tensor_kernels._compile_prefill_variant", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupt before publishing"):
                    compile_tensor_kernels(CFG, Path(tmp), OPT, plan, 4, 8, auto_plan=not was_auto)
                self.assertEqual(before, plan)
                self.assertFalse(list(Path(tmp).iterdir()))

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

    def test_plan_digest_distinguishes_manual_and_auto_tensor_variants(self):
        kw = dict(tensor_parallel=4, ffn_tensor_parallel=8)
        manual = build_unified_compiler_plan(CFG, self.target, **kw)
        auto = build_unified_compiler_plan(CFG, self.target, tensor_auto_mode=True, **kw)
        self.assertNotEqual(manual["sha256"], auto["sha256"])
        self.assertEqual(auto["sha256"], plan_digest(auto))
        auto["prefill"]["tensor_variants"]["by_local_m"]["16"]["q"]["k_block"] = 512
        self.assertNotEqual(auto["sha256"], plan_digest(auto))

    @unittest.skipUnless(OPT.is_file(), "requires ace-opt")
    def test_partition_preserves_full_width_blocks_and_static_tails(self):
        for size, expected in ((524288, (896, 896, 1184)), (1048576, (2432, 1792, 2368))):
            with self.subTest(l2=size), tempfile.TemporaryDirectory() as tmp:
                target = replace(self.target, l2_bytes=size)
                plan = build_unified_compiler_plan(
                    CFG, target, tensor_parallel=4, ffn_tensor_parallel=8, tensor_auto_mode=True)
                _emit(CFG, Path(tmp), compiler_plan=plan)
                cmd = [OPT, Path(tmp) / "model.mlir",
                       "--ace-ddr-pim-partition=addressed-head-dim=128 " + target.partition_options(),
                       *pass_options(plan), _access_profile_flag(size)]
                ir = subprocess.check_output(cmd, text=True)
                receipt = _verify_projection_blocks(ir, plan)
                self.assertEqual(tuple(receipt[n]["k_block"] for n in ("q", "v", "down")), expected)
                self.assertTrue(all(not r["n_block"] for r in receipt.values()))
                plan["prefill"]["projections"]["q"]["k_block"] = 512
                with self.assertRaisesRegex(ValueError, "model_q_proj.*k_block"):
                    _verify_projection_blocks(ir, plan)

    @unittest.skipUnless(OPT.is_file(), "requires ace-opt")
    def test_partition_rejects_k_tail_on_fused_v(self):
        plan = build_unified_compiler_plan(CFG, self.target)
        plan["prefill"]["projections"]["v"]["k_block"] = 1024
        with tempfile.TemporaryDirectory() as tmp:
            _emit(CFG, Path(tmp), compiler_plan=plan)
            result = subprocess.run([
                OPT, Path(tmp) / "model.mlir",
                "--ace-ddr-pim-partition=addressed-head-dim=128 " + self.target.partition_options(),
            ], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exact divisor", result.stderr)


if __name__ == "__main__":
    unittest.main()
