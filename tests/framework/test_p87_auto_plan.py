"""Unit and live SDE verification for P8.7 odd-stride aPack and per-projection auto-plan."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.auto_plan import choose_n_block, odd_apack_cols, plan_tensor_projections
from ace_compiler.framework import OPT, build, digest, open_bundle, read, write
from ace_compiler.replay import replay
from ace_compiler.stage_profile import parse_mlir_access_profiles
from ace_compiler.tensor_audit import verify_tensor
from ace_compiler.tensor_kernels import compile_tensor_kernels
from ace_compiler.tensor_link import _elf
from ace_compiler.weights import normalize_config

QWEN7B = normalize_config(json.loads((ROOT / "models/qwen2.5-7b.json").read_text()))
PLAN = dict(prefill_channel_mask=15, pim_channel_mask=15, pipeline_mode=1)


class AutoPlanAlgebraTests(unittest.TestCase):
    def test_odd_stride_period_across_row_tiles(self):
        for mb, expected_cols, expected_pad in ((1, 1, False), (2, 3, True), (4, 5, True)):
            cols, pad = odd_apack_cols(mb)
            self.assertEqual((cols, pad), (expected_cols, expected_pad))
            # Arithmetic period only. The 512 KiB, 16-way, 64 B private L2 has 512 sets.
            self.assertEqual(math.gcd(cols, 512), 1)

    def test_repack_vs_partial_c_analytic_boundary(self):
        # Candidate-3B K_b=3008 on 7B M16 Gate (n=2368, k=3584): repack cost >> partial-C -> n_block=0
        nb0, meta0 = choose_n_block(16, 2368, 3584, 3008, 1)
        self.assertEqual(nb0, 0)
        self.assertGreater(meta0["repack_extra_bytes"], meta0["partial_c_saved_bytes"])
        # Candidate-3B K_b=1152 on 7B M64 Gate (n=2368, k=3584): repack cost >> partial-C -> n_block=0
        nb64, meta64 = choose_n_block(64, 2368, 3584, 1152, 5)
        self.assertEqual(nb64, 0)
        self.assertGreater(meta64["repack_extra_bytes"], meta64["partial_c_saved_bytes"])
        # Tiny K_b=128 (k_splits=28) on wide N: partial-C dominates -> outer N=256 strip enabled!
        nb_tiny, meta_tiny = choose_n_block(16, 2368, 3584, 128, 1)
        self.assertEqual(nb_tiny, 256)
        self.assertGreater(meta_tiny["partial_c_saved_bytes"], meta_tiny["repack_extra_bytes"])

    def test_three_ablation_modes_separate_n_and_k_choices(self):
        p_n0 = plan_tensor_projections(QWEN7B, 4, 8, mode="n0_odd")["by_local_m"]["16"]
        p_qkv = plan_tensor_projections(QWEN7B, 4, 8, mode="qkv_single_odd")["by_local_m"]["16"]
        p_all = plan_tensor_projections(QWEN7B, 4, 8, mode="all_single_odd")["by_local_m"]["16"]
        self.assertEqual(p_n0["q"]["k_block"], 3008)
        self.assertEqual(p_n0["gate"]["k_block"], 3008)
        self.assertEqual(p_qkv["q"]["k_block"], 3584)
        self.assertEqual(p_qkv["gate"]["k_block"], 3008)
        self.assertEqual(p_all["q"]["k_block"], 3584)
        self.assertEqual(p_all["gate"]["k_block"], 3584)
        for p in (p_n0, p_qkv, p_all):
            for entry in p.values():
                self.assertEqual(entry["n_block"], 0)
                self.assertEqual(entry["a_pack_cols"], 1)
                self.assertFalse(entry["anti_alias_pad"])


    def test_cli_build_forwards_tensor_auto_plan(self):
        import contextlib, inspect, io
        from unittest.mock import patch
        from ace_compiler import __main__ as cli
        from ace_compiler import framework

        def probe(flag: bool):
            argv = [
                "ace_compiler", "build",
                "--config", "models/qwen2.5-7b.json",
                "--out", "build/auto_probe",
                "--timing-only", "--placement", "shared",
                "--tensor-parallel", "4", "--ffn-tensor-parallel", "8",
                "--tail-tiles", "--fast-runtime",
            ]
            if flag:
                argv.append("--tensor-auto-plan")
            with patch.object(sys, "argv", argv), \
                 patch.object(cli, "build", return_value={}) as mocked_build, \
                 contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            bound = inspect.signature(framework.build).bind(
                *mocked_build.call_args.args, **mocked_build.call_args.kwargs
            )
            bound.apply_defaults()
            return bound.arguments

        off = probe(False)
        on = probe(True)
        self.assertFalse(off["tensor_auto_plan"])
        self.assertTrue(on["tensor_auto_plan"])
        self.assertNotEqual(off, on)

    def test_l2_capacity_parameter_scales_k_block(self):
        p_512k = plan_tensor_projections(QWEN7B, 4, 8, mode="auto", l2_bytes=512 * 1024)
        p_1024k = plan_tensor_projections(QWEN7B, 4, 8, mode="auto", l2_bytes=1024 * 1024)
        # At 512 KiB L2, M16 Gate (K=3584) segments to 3008; at 1 MiB L2 it fits in a single pass (3584)
        self.assertEqual(p_512k["by_local_m"]["16"]["gate"]["k_block"], 3008)
        self.assertEqual(p_1024k["by_local_m"]["16"]["gate"]["k_block"], 3584)
        self.assertGreater(
            p_1024k["by_local_m"]["64"]["gate"]["k_block"],
            p_512k["by_local_m"]["64"]["gate"]["k_block"],
        )


class LiveAutoPlanCodegenTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or
                         (OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC")),
                         "requires ace-opt, MLIR and LLVM")
    def test_mlir_lowers_compact_112kib_apack_and_per_proj_k_splits(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            plan = dict(PLAN)
            compile_tensor_kernels(dict(QWEN7B), out, OPT, plan, 4, 8, auto_plan="qkv_single_odd")
            contract = plan["compiler_plan"]
            self.assertEqual(plan["stage_profile"]["compiler_plan_sha256"], contract["sha256"])
            self.assertEqual(contract["prefill"]["tensor_variants"], plan["tensor_auto_plan"])
            self.assertEqual([contract["target"][key] for key in PLAN], list(PLAN.values()))
            p16 = parse_mlir_access_profiles((out / "tensor_m16.opt.mlir").read_text(),
                                             require_movement=True)
            # Q: single-K (3584) with aPackCols=1 -> 114,688 B (112 KiB, 2x smaller than legacy 224 KiB!)
            self.assertEqual(p16["q"]["k_block"], 3584)
            self.assertEqual(p16["q"]["k_splits"], 1)
            self.assertEqual(p16["q"]["apack_bytes"], 114688)
            self.assertEqual(p16["q"]["apack_repacks"], 1)
            # Gate: split-K (3008) with aPackCols=1 -> 96,256 B (2x smaller than legacy 192,512 B!), n_blocks=1
            self.assertEqual(p16["gate"]["k_block"], 3008)
            self.assertEqual(p16["gate"]["k_splits"], 2)
            self.assertEqual(p16["gate"]["apack_bytes"], 96256)
            self.assertEqual(p16["gate"]["apack_repacks"], 1)
            self.assertFalse(p16["gate"]["use_n_block"])

    def test_mutual_exclusion_with_manual_flags(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                build(ROOT / "models/qwen2.5-7b.json", None, Path(td) / "bad",
                      placement="shared", fast_runtime=True, tail_tiles=True, skip_weights=True,
                      tensor_parallel=4, ffn_tensor_parallel=8,
                      tensor_n_block=256, tensor_auto_plan=True)

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" and os.getenv("ACE_SDE"),
                         "requires x86 ACE toolchain and Intel SDE")
    def test_sde_replay_parity_and_paired_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
            cfg.update(model_name="P87-AutoPlan-GQA", hidden_size=512, intermediate_size=1024,
                       num_attention_heads=8, num_key_value_heads=4, head_dim=64,
                       num_hidden_layers=4, tie_word_embeddings=False)
            write(root / "config.json", cfg)
            reqs = [
                dict(id=1, prompt=[2, 3, 4], arrival_ns=0, max_new_tokens=5),
                dict(id=2, prompt=[i % 64 for i in range(83)], arrival_ns=0, max_new_tokens=2),
            ]
            write(root / "requests.json", reqs)
            ref_tokens = None
            for tag, kw in (("legacy_n0", dict(tensor_n_block=0)),
                            ("auto_qkv", dict(tensor_auto_plan="qkv_single_odd")),
                            ("auto_default", dict(tensor_auto_plan=True))):
                bdir = root / f"bundle_{tag}"
                build(root / "config.json", None, bdir, placement="shared", fast_runtime=True,
                      tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8, **kw)
                rep = replay(bdir, root / "requests.json", root / f"run_{tag}",
                             engine="sde", slots=2, policy="cross", prefill_threads=8,
                             decode_thread=True, prefill_slice_layers=2, pim_phase_aware=True,
                             scheduler_policy="r-grid", tpot_slo_ns=106_000_000)
                ex = rep["execution"]
                self.assertGreater(ex["paired_steps"], 0)
                self.assertGreater(ex["commands"], 0)
                self.assertEqual((ex["chunks"], ex["prefill_layers"], ex["decode_steps"]), (3, 12, 5))
                toks = [r["token_ids"] for r in rep["requests"]]
                self.assertEqual([len(t) for t in toks], [5, 2])
                work = {k: ex[k] for k in ("commands", "publications", "plan_callbacks", "graph_events")}
                if ref_tokens is None:
                    ref_tokens = toks
                    ref_work = work
                    ref_weights = digest(bdir / "weights.bin")
                else:
                    self.assertEqual(ref_weights, digest(bdir / "weights.bin"))
                    self.assertEqual(ref_work, work)
                    self.assertEqual(toks, ref_tokens, f"SDE token mismatch for {tag}")
                if tag == "auto_default":
                    checked = verify_tensor(bdir, root / f"run_{tag}" / "result.json")["execution"]
                    self.assertFalse(checked["counters_checked"])
                    self.assertEqual(checked["graph_events"], ex["graph_events"])
                    self.assertGreater(checked["expected_prefill"]["totals"]["matrix_mov"], 0)
                    self.check_bundle_mutations(bdir, root / "damaged")

    def check_bundle_mutations(self, original, damaged):
        shutil.copytree(original, damaged)
        # A stale linked function must fail even if the manifest hashes were refreshed.
        guest = damaged / "ace-sde"
        blob = guest.read_bytes()
        _, code = _elf(guest, relocatable=False)[0]["tensor_m16_q_proj"]
        offset = blob.index(code)
        guest.write_bytes(blob[:offset] + bytes([blob[offset] ^ 1]) + blob[offset+1:])
        manifest = read(original / "manifest.json")
        manifest["sha256"][guest.name] = digest(guest)
        write(damaged / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "linked function mismatch"):
            verify_tensor(damaged)
        for path in (guest, damaged / "manifest.json"):
            shutil.copyfile(original / path.name, path)
        obj = damaged / "tensor_m16.o"
        obj.write_bytes(obj.read_bytes() + b"!")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            open_bundle(damaged)
        shutil.copyfile(original / obj.name, obj)
        for field, error in (("schedule", "reproduce tensor_auto_plan"),
                             ("target", "stage profile"), ("ir", "inconsistent MLIR movement")):
            plan = read(original / "plan.json")
            if field == "schedule":
                plan["tensor_auto_plan"]["by_local_m"]["16"]["q"]["k_block"] //= 2
            elif field == "target":
                plan["stage_profile"]["l2_capacity_bytes"] *= 2
            else:
                ir = damaged / "tensor_m16.opt.mlir"
                ir.write_bytes(ir.read_bytes().replace(b"ace.anti_alias_pad = false",
                                                       b"ace.anti_alias_pad = true", 1))
                plan["tensor_lowering"]["sha256"][ir.name] = digest(ir)
            write(damaged / "plan.json", plan)
            manifest = read(original / "manifest.json")
            manifest["sha256"]["plan.json"] = digest(damaged / "plan.json")
            write(damaged / "manifest.json", manifest)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                open_bundle(damaged)
        open_bundle(original)


if __name__ == "__main__":
    unittest.main()
