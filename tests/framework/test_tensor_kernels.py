"""ACE tensor Prefill codegen checks. Set ACE_TEST_TENSOR_7B=1 for full shapes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.tensor_kernels import _tensor_funcs, compile_tensor_kernels, validate_tensor_grid
from ace_compiler.weights import normalize_config


QWEN = normalize_config(json.loads((ROOT / "models/qwen2.5-7b.json").read_text()))
PLAN = dict(prefill_channel_mask=15, pim_channel_mask=15, pipeline_mode=1)
ACE_OPT = Path(os.getenv("ACE_OPT", ROOT / "build/ace-framework/tools/ace-opt/ace-opt"))


class TensorKernelTests(unittest.TestCase):
    def test_grid_constraints(self):
        for bad in (True, 0, 1, 3, 4.0, 8):
            with self.assertRaises(ValueError):
                validate_tensor_grid(QWEN, bad)
        for changes in (dict(num_key_value_heads=2), dict(num_key_value_heads=8),
                        dict(num_attention_heads=128, num_key_value_heads=128,
                             head_dim=31, hidden_size=3968),
                        dict(intermediate_size=18976), dict(head_dim=120, hidden_size=3360)):
            with self.assertRaises(ValueError):
                validate_tensor_grid(dict(QWEN, **changes), 4)

    def test_7b_single_copy_views(self):
        validate_tensor_grid(QWEN, 4)
        funcs = _tensor_funcs(QWEN, 64, PLAN, 4)
        bodies = {s.split("@tensor_m64_")[1].split("_proj(")[0]: s for s in funcs}
        for name, n in (("q", 896), ("k", 128), ("v", 128), ("gate", 4736), ("up", 4736)):
            self.assertIn(f"%C: memref<64x{n}xf32>", bodies[name])
            self.assertNotIn("strided", bodies[name])
        for name, k in (("o", 3584), ("down", 18944)):
            self.assertIn(f"%A: memref<64x{k//4}xbf16>", bodies[name])
            self.assertIn("%C: memref<64x3584xf32>", bodies[name])
            self.assertIn(f"strided<[{32*k}, 64, 32, 1]>", bodies[name])
            self.assertNotIn("ace.residual", bodies[name])
        self.assertEqual("".join(funcs).count("ace.kv_out"), 1)

    def probe(self, cfg, tp):
        plan = PLAN if cfg["qkv_bias"] else dict(PLAN, prefill_channel_mask=3, pim_channel_mask=12)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            objects = compile_tensor_kernels(cfg, out, ACE_OPT, plan, tp)
            subprocess.run([
                "gcc", "-O2", "-std=c11", "-Werror", "-Wall", "-ffp-contract=off",
                "-DACE_ADDRESSED_PIM", "-ffunction-sections", "-Wl,--gc-sections",
                f"-DTEST_D={cfg['hidden_size']}", f"-DTEST_F={cfg['intermediate_size']}",
                f"-DTEST_KV={cfg['num_key_value_heads'] * cfg['head_dim']}",
                f"-DTEST_TP={tp}", f"-DTEST_BIAS={int(cfg['qkv_bias'])}",
                "-I", ROOT / "include", "-I", out, Path(__file__).with_suffix(".c"),
                ROOT / "runtime/ace_scheduler.c", *objects, "-o", out / "probe"], check=True)
            subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", out / "probe"], check=True)

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "needs the ACE toolchain")
    def test_dense_sde(self):
        for tp in (2, 4):
            with self.subTest(tp=tp):
                self.probe(dict(QWEN, hidden_size=256, intermediate_size=512,
                                head_dim=32, num_attention_heads=8, qkv_bias=tp == 4), tp)

    @unittest.skipUnless(os.getenv("ACE_TEST_TENSOR_7B") == "1", "opt-in 7B SDE")
    def test_7b_sde(self):
        for tp in (2, 4):
            with self.subTest(tp=tp):
                self.probe(QWEN, tp)


if __name__ == "__main__":
    unittest.main()
