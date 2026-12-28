"""P91 Unified 5-Stage Compiler & Adaptive 3-Mode Selector Regression Suite."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ace_compiler.framework import OPT, build, open_bundle, read, run, write
from ace_compiler.tensor_link import _elf, verify_linked_projections


class FiveStageArgumentTests(unittest.TestCase):
    def test_dense_build_rejects_tensor_only_fusion_options_before_writing(self):
        cfg = Path(__file__).resolve().parents[2] / "models/qwen-tiny-cross.json"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bundle"
            for kw in (dict(tensor_kv_fusion=False), dict(tensor_fuse_siblings=True)):
                with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "tensor parallelism"):
                    build(cfg, None, out, **kw)
                self.assertFalse(out.exists())


@unittest.skipUnless(OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC"),
                     "requires built ace-opt, MLIR and LLVM")
class UnifiedFiveStageTests(unittest.TestCase):
    def _tiny_gqa_cfg(self) -> dict:
        root = Path(__file__).resolve().parents[2]
        cfg = read(root / "models/qwen-tiny-cross.json")
        cfg.update(
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=32,
            num_hidden_layers=2,
            qkv_bias=True,
        )
        return cfg

    def test_stage2_four_rungs_and_post_opt_schedule_plan(self) -> None:
        rungs = {
            "U": dict(tensor_n_block=256, tensor_kv_fusion=False, tensor_fuse_siblings=False, tensor_sw_pipeline=False),
            "T": dict(tensor_auto_plan=True, tensor_kv_fusion=False, tensor_fuse_siblings=False, tensor_sw_pipeline=False),
            "TF": dict(tensor_auto_plan=True, tensor_kv_fusion=True, tensor_fuse_siblings=True, tensor_sw_pipeline=False),
            "TFP": dict(tensor_auto_plan=True, tensor_kv_fusion=True, tensor_fuse_siblings=True, tensor_sw_pipeline=True),
        }
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_p = base / "cfg.json"
            write(cfg_p, self._tiny_gqa_cfg())
            plans = {}
            for name, kw in rungs.items():
                bdir = base / f"b_{name}"
                build(cfg_p, None, bdir, placement="shared", fast_runtime=True,
                      tail_tiles=True, skip_weights=True, tensor_parallel=4,
                      ffn_tensor_parallel=8, **kw)
                _, plan, _ = open_bundle(bdir)
                plans[name] = plan
                linked = verify_linked_projections(bdir, fused=kw["tensor_fuse_siblings"])
                self.assertEqual(linked["functions_per_binary"], 27 if kw["tensor_fuse_siblings"] else 21)
                if name == "TFP":
                    # A damaged linked sibling must be detected even if all seven
                    # base projections still match their source objects.
                    guest = bdir / "ace-sde"
                    data = guest.read_bytes()
                    code = _elf(guest, relocatable=False)[0]["tensor_m16_qkv_proj"][1]
                    offset = data.index(code)
                    damaged = base / "damaged"
                    damaged.write_bytes(data[:offset] + bytes([data[offset] ^ 1]) + data[offset+1:])
                    with self.assertRaisesRegex(ValueError, "linked function mismatch.*qkv"):
                        verify_linked_projections(bdir, [damaged], fused=True)

            self.assertEqual(plans["U"]["compiler_lowering"]["kv_fused"], 0)
            self.assertEqual(plans["U"]["compiler_lowering"]["scheduled_swp"], 0)
            self.assertEqual(plans["T"]["compiler_lowering"]["kv_fused"], 0)
            self.assertEqual(plans["T"]["compiler_lowering"]["scheduled_swp"], 0)
            self.assertGreater(plans["TF"]["compiler_lowering"]["kv_fused"], 0)
            self.assertEqual(plans["TF"]["compiler_lowering"]["scheduled_swp"], 0)
            self.assertGreater(plans["TFP"]["compiler_lowering"]["kv_fused"], 0)
            self.assertGreater(plans["TFP"]["compiler_lowering"]["scheduled_swp"], 0)

            t_b64 = plans["T"]["stage_profile"]["buckets"][2]["stages"]
            tf_b64 = plans["TF"]["stage_profile"]["buckets"][2]["stages"]
            self.assertEqual(t_b64["qkv"]["apack_repacks"], 3)
            self.assertEqual(tf_b64["qkv"]["apack_repacks"], 1)
            self.assertEqual(t_b64["ffn"]["apack_repacks"], 3)
            self.assertEqual(tf_b64["ffn"]["apack_repacks"], 2)

            self.assertNotEqual(plans["U"]["compiler_plan"]["sha256"], plans["T"]["compiler_plan"]["sha256"])
            self.assertEqual(plans["TFP"]["tensor_lowering"]["verified_projections"], 27)
            self.assertFalse(plans["T"]["stage_profile"]["kv_publication_semantics"]["v_proj_bf16_epilogue_fused"])
            self.assertEqual(t_b64["qkv"]["host_fixup"]["pack_write_bytes"], 2 * 64 * 128)
            self.assertEqual(tf_b64["qkv"]["n_blocks"], 1)
            self.assertEqual(tf_b64["ffn"]["n_blocks"], 2)
            self.assertEqual(tf_b64["qkv"]["n_block"], 128)
            self.assertEqual(tf_b64["qkv"]["host_fixup"]["bias_rmw_bytes"], 0)
            for key in ("TF", "TFP"):
                for bucket in plans[key]["stage_profile"]["buckets"]:
                    for stage in bucket["stages"].values():
                        for desc in stage.get("projections", {}).values():
                            self.assertEqual(desc["pipeline"]["enabled"], key == "TFP")
                            self.assertEqual(desc["pipeline"]["distance"], 16 if key == "TFP" else 0)
            usp = plans["TFP"]["unified_schedule_plan"]
            self.assertEqual(usp["source_profile_sha256"], plans["TFP"]["stage_profile"]["profile_sha256"])
            self.assertEqual(usp["modes"], ["serial", "cross_immediate", "cross_gated"])

    def test_alt_l2_target_with_auto_plan_and_cli_flags(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_p = base / "cfg.json"
            write(cfg_p, self._tiny_gqa_cfg())
            bdir = base / "b_cli_1m"
            subprocess.check_call([
                sys.executable, "-m", "ace_compiler", "build",
                "--config", str(cfg_p), "--out", str(bdir),
                "--placement", "shared", "--fast-runtime", "--tail-tiles", "--timing-only",
                "--tensor-parallel", "4", "--ffn-tensor-parallel", "8",
                "--tensor-auto-plan", "--tensor-l2-bytes", "1048576",
                "--tensor-fuse-siblings",
            ], cwd=root)
            _, plan, _ = open_bundle(bdir)
            self.assertEqual(plan["compiler_plan"]["target"]["l2_bytes"], 1048576)
            self.assertTrue(plan["compiler_plan"]["prefill"]["fusion"]["sibling_shared_apack"])

    def test_c_profile_selector_three_modes_and_stage2_coupling(self) -> None:
        root = Path(__file__).resolve().parents[2]
        cfg7b = root / "models/qwen2.5-7b.json"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            b_u = base / "b_u"
            b_tfp = base / "b_tfp"
            build(cfg7b, None, b_u, placement="shared", fast_runtime=True, tail_tiles=True,
                  skip_weights=True, tensor_parallel=4, ffn_tensor_parallel=8,
                  tensor_n_block=256, tensor_kv_fusion=False, tensor_fuse_siblings=False,
                  tensor_sw_pipeline=False, tensor_movement_timing=True)
            build(cfg7b, None, b_tfp, placement="shared", fast_runtime=True, tail_tiles=True,
                  skip_weights=True, tensor_parallel=4, ffn_tensor_parallel=8,
                  tensor_auto_plan=True, tensor_kv_fusion=True, tensor_fuse_siblings=True,
                  tensor_sw_pipeline=True, tensor_movement_timing=True)

            _, plan_u, _ = open_bundle(b_u)
            _, plan_tfp, _ = open_bundle(b_tfp)
            self.assertEqual(plan_u["stage_profile"]["version"], 3)
            self.assertEqual(plan_tfp["stage_profile"]["version"], 3)
            # Verify M=16 active-working-set fix eliminates false partial-C spill on gate_up_proj
            self.assertLess(
                plan_tfp["stage_profile"]["buckets"][0]["stages"]["ffn"]["dram_read_bytes"],
                plan_u["stage_profile"]["buckets"][0]["stages"]["ffn"]["dram_read_bytes"],
            )

            c_src = base / "check_sel.c"
            c_src.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include "ace/Runtime/ace_stage_profile.h"
#include "stage_profile.h"

int main(void) {
    ace_hw_stage_calib_t hw = ace_default_hw_stage_calib();
    /* 1. Tight TPOT SLO (50 ms) -> Serial (mode 0, reason 1) */
    ace_exec_mode_decision_t d_tight = ace_profile_select_execution_mode(
        &ace_compiled_stage_profile, &hw, 64, 448, 4, 28, 2, 2562, 50000.0);
    assert(d_tight.mode == ACE_EXEC_SERIAL && d_tight.fallback_reason == 1u);

    /* 2. Balanced Long-KV Multi-Lane -> Cross-Immediate (mode 1) */
    ace_exec_mode_decision_t d_long = ace_profile_select_execution_mode(
        &ace_compiled_stage_profile, &hw, 64, 960, 4, 28, 2, 8066, 0.0);
    assert(d_long.mode == ACE_EXEC_CROSS_IMMEDIATE);

    /* 3. High-Slack Single-Lane -> Cross-Gated (mode 2) */
    ace_exec_mode_decision_t d_one = ace_profile_select_execution_mode(
        &ace_compiled_stage_profile, &hw, 64, 704, 4, 28, 1, 1247, 0.0);
    assert(d_one.mode == ACE_EXEC_CROSS_GATED);

    /* 4. Print K=2 sliced 2P28D M=16 concurrent decode prediction for Stage-2 -> Stage-4/5 coupling check */
    ace_exec_mode_decision_t d_coup = ace_profile_select_execution_mode(
        &ace_compiled_stage_profile, &hw, 16, 448, 2, 28, 2, 2562, 0.0);
    printf("%.3f\n", d_coup.pred_decode_basic_us);
    return 0;
}
""", encoding="utf-8")
            preds = {}
            for tag, bdir in (("u", b_u), ("tfp", b_tfp)):
                exe = base / f"check_{tag}"
                subprocess.check_call([
                    "gcc", "-O2", "-std=c11", "-I", str(root / "include"), "-I", str(bdir),
                    str(c_src), "-lm", "-o", str(exe)
                ])
                preds[tag] = float(subprocess.check_output([str(exe)], text=True).strip())
            # Stage-2 optimization lowers Prefill DRAM pressure and thus reduces predicted concurrent Decode latency!
            self.assertLess(preds["tfp"], preds["u"])


if __name__ == "__main__":
    unittest.main()
