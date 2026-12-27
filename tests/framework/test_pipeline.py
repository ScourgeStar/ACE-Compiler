"""Source scripts/env_13950hx.sh and run python3 -B tests/framework/test_pipeline.py."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.pipeline import _parse_plan, _verify_callbacks, compile_kernels
from ace_compiler.placement import compile_adaptive_policy
from ace_compiler.weights import normalize_config


ACE_OPT = Path(os.getenv("ACE_OPT", ROOT / "build/ace-framework/tools/ace-opt/ace-opt"))


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or
                     (ACE_OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC")),
                     "requires ace-opt, MLIR and LLVM")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.models = {}
        configs = {name: json.loads((ROOT / f"models/{name}-tiny-cross.json").read_text())
                   for name in ("llama", "qwen")}
        # Base Qwen2.5 checkpoint dimensions. Compile without allocating weights.
        configs["qwen05"] = dict(model_type="qwen2", hidden_size=896, intermediate_size=4864,
                                 num_attention_heads=14, num_key_value_heads=2, num_hidden_layers=24,
                                 vocab_size=151936, max_position_embeddings=32768, tie_word_embeddings=True)
        configs["qwen7"] = json.loads((ROOT / "models/qwen2.5-7b.json").read_text())
        for model, config in configs.items():
            cfg = normalize_config(config)
            out = Path(tmp.name) / model
            out.mkdir()
            cls.models[model] = cfg, out, compile_kernels(cfg, out, ACE_OPT)

    def test_compiled_artifacts(self):
        for model, (cfg, out, plan) in self.models.items():
            with self.subTest(model=model):
                self.assertEqual({p.name for p in out.iterdir()}, {
                    "model.mlir", "model_kernels.h", "opt.mlir", "llvm.mlir", "model.ll",
                    "model.o", "plan.h", "plan.json"})
                self.assertEqual((out / "model.o").read_bytes()[:4], b"\x7fELF")
                self.assertEqual(json.loads((out / "plan.json").read_text()), plan)
                mlir = (out / "model.mlir").read_text()
                self.assertEqual(mlir.count("ace.bias"), 3 if cfg["qkv_bias"] else 0)
                self.assertEqual(mlir.count("ace.residual"), 2)
                self.assertEqual(mlir.count("ace.kv_out"), 1)
                llvm = (out / "model.ll").read_text()
                self.assertEqual(llvm.count("define void @model_"), 7)
                self.assertEqual(llvm.count("call void @ace_runtime_apply_schedule_plan("), 7)
                self.assertEqual(llvm.count("call void @ace_runtime_record_access_profile("), 7)
                self.assertIn("@llvm.x86.acev1.top2bf16ps.internal", llvm)
                subprocess.run(["cc", "-std=c11", "-Werror", "-I", ROOT / "include", "-I", out,
                                "-fsyntax-only", "-x", "c", "-"], text=True, check=True, input=f"""
                    #include "model_kernels.h"
                    #include "plan.h"
                    _Static_assert(ACE_MODEL_HAS_QKV_BIAS == {int(cfg['qkv_bias'])}, "QKV bias");
                    _Static_assert(ACE_MODEL_HIDDEN_SIZE == {cfg['hidden_size']}, "hidden");
                    _Static_assert(ACE_MODEL_INTER_SIZE == {cfg['intermediate_size']}, "FFN");
                    _Static_assert(ACE_MODEL_KV_DIM == {cfg['num_key_value_heads'] * cfg['head_dim']}, "KV");
                    _Static_assert(ACE_PLAN_LAYERS == ACE_MODEL_NUM_LAYERS, "layers");
                    _Static_assert(ACE_PLAN_CHUNK_M == ACE_MODEL_CHUNK_M, "chunk");
                    _Static_assert(sizeof(ace_program_commands) / sizeof(ace_program_commands[0])
                                   == ACE_PLAN_DECODE_COMMANDS_PER_LAYER, "command table");
                """)

    def test_qwen_projection_abi(self):
        for model, d, kv, f, h, layers, count in (
            ("qwen05", 896, 128, 4864, 64, 24, 35),
            ("qwen7", 3584, 512, 18944, 128, 28, 63),
        ):
            _, out, plan = self.models[model]
            self.assertEqual(plan["layers"], layers)
            self.assertEqual(plan["decode_commands_per_layer"], count)
            self.assertEqual([col for op, _, _, col in plan["decode_program"] if op == 2],
                             [col for col in range(0, kv, h) for _ in range(7)])
            mlir = (out / "model.mlir").read_text()
            llvm = (out / "model.ll").read_text()
            for name, k, n, arity in (("q", d, d, 5), ("k", d, kv, 5), ("v", d, kv, 6),
                                      ("o", d, d, 5), ("gate", d, f, 4), ("up", d, f, 4),
                                      ("down", f, d, 5)):
                with self.subTest(model=model, projection=name):
                    fn = f"@model_{name}_proj("
                    body = mlir.split(fn, 1)[1].split("return", 1)[0]
                    self.assertIn(f"%A: memref<64x{k}xbf16>", body)
                    self.assertIn(f"%C: memref<64x{n}xf32>", body)
                    self.assertIn(f"%W_vnni: memref<{n//32}x{k//2}x2x32xbf16>", body)
                    self.assertIn("ace.tile_m_blocks = 4", body)
                    self.assertIn("ace.tile_n_blocks = 2", body)
                    args = llvm.split("define void " + fn, 1)[1].split(")", 1)[0]
                    self.assertEqual(args.count("ptr "), arity)

    def test_addressed_gqa(self):
        for model, h, f, columns in (("llama", 16, 384, [0, 0, 16, 16, 32, 32, 48, 48]),
                                     ("qwen", 32, 256, [0, 0, 32, 32])):
            with self.subTest(model=model):
                commands = [[1, 128, 128, 0], [1, 128, 64, 0], [1, 128, 64, 0]]
                for col in columns:
                    commands.extend(([2, h, 0, col], [3, 0, h, col]))
                commands.extend(([1, 128, 128, 0], [1, 128, f, 0], [1, 128, f, 0], [1, f, 128, 0]))
                plan = dict(self.models[model][2])
                self.assertEqual(plan.pop("graph")["heads"], len(columns))
                self.assertEqual(plan, dict(
                    prefill_channel_mask=3, pim_channel_mask=12, pipeline_mode=1, epoch_staged_kv=1,
                    adaptive_policy=compile_adaptive_policy(self.models[model][0]),
                    chunk_m=64, layers=2, decode_commands_per_layer=len(commands),
                    decode_program=commands))

    def test_corrupt_mlir(self):
        cfg, out, _ = self.models["llama"]
        mlir = (out / "opt.mlir").read_text()
        for old, new in (("2, 16, 0, 16", "2, 16, 0, 32"),
                         ("ace.decode_program", "ace.missing"),
                         ("pim_channel_mask = 12", "pim_channel_mask = 3")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                _parse_plan(cfg, mlir.replace(old, new, 1))

    def test_corrupt_llvm(self):
        llvm = (self.models["qwen"][1] / "model.ll").read_text()
        for old, new in (("call void @ace_runtime_record_access_profile", "call void @missing"),
                         ("define void @model_k_proj", "define void @model_q_proj"),
                         ("i32 12, i32 1, i32 1, i64 0", "i32 12, i32 1, i32 1, i64 42")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                _verify_callbacks(llvm.replace(old, new, 1))

    def test_failure_preserves_previous_outputs(self):
        cfg, out, _ = self.models["llama"]
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            compile_kernels(dict(cfg, intermediate_size=383), out, ACE_OPT)
        with patch.dict(os.environ, {"ACE_LLC": "/bin/false"}), self.assertRaises(subprocess.CalledProcessError):
            compile_kernels(cfg, out, ACE_OPT)
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
