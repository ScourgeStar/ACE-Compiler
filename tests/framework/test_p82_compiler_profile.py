"""Unit tests for P8.2 Carbon deliverables:
  1. Compiler stage profile extraction (`stage_profile.py`), `M=16` fused flag,
     total-byte-preserving stage permutation (`permute_stage_profile`), and
     C11/C++20 `ace_stage_profile.h` + `ace_runtime_record_access_profile` byte accumulation.
  2. Calibrated `p8_stage_model.py` (`dynamic_v2` C-vs-Python parity: `0.655 ms` 4P28D delta MAE)
     and dual-mode (`oracle_standalone` vs `blind_compiler`) archive evaluation.
  3. Fixed-work multi-epoch `B3` (`8P + 4x28D`) episode replay across all 10 policies,
     verifying exact work conservation and causal sensitivity (`profile` != `profile_permuted`
     and `profile` beats `queue_only` on TPOT violations).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/placement"))

from ace_compiler.stage_profile import (
    STAGE_ORDER,
    build_compiled_stage_profile,
    emit_stage_profile_header,
    parse_mlir_access_profiles,
    permute_stage_profile,
)
import p8_stage_model as sm
import p82_episode_replay as ep


def _qwen7b_cfg() -> dict:
    return json.loads((ROOT / "models/qwen2.5-7b.json").read_text(encoding="utf-8"))


class CompilerStageProfileTests(unittest.TestCase):
    def test_7b_sharded_bytes_m16_flag_and_permutation_conservation(self):
        cfg = _qwen7b_cfg()
        prof = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8)
        self.assertEqual(prof["version"], 1)
        self.assertEqual([b["padded_m"] for b in prof["buckets"]], [16, 32, 64])

        b16, b32, b64 = prof["buckets"]
        # M=16 has 1 row group (4x1 grid) -> fuses QKV+Attn+O inside ACE_TP_QKV!
        self.assertTrue(b16["m16_fused_qkv_attn_o"])
        self.assertEqual(b16["attn_groups"], 1)
        # M=32 and M=64 have 2 row groups (2x4 grid) -> separate ACE_TP_QKV & ACE_TP_ATTN_O
        self.assertFalse(b32["m16_fused_qkv_attn_o"])
        self.assertFalse(b64["m16_fused_qkv_attn_o"])
        self.assertEqual(b64["attn_groups"], 2)
        self.assertEqual(b64["ffn_groups"], 1)

        # Hand-check 7B weight read bytes at M=64:
        # Q+K+V unique weights = 2 * 3584 * (3584 + 1024) = 33,030,144 B -> 2 row groups = 66,060,288 B
        self.assertEqual(b64["stages"]["qkv"]["weight_bytes_unique"], 33_030_144)
        self.assertEqual(b64["stages"]["qkv"]["weight_bytes_sharded_reads"], 66_060_288)
        # O_proj unique weights = 2 * 3584 * 3584 = 25,690,112 B -> 2 row groups = 51,380,224 B
        self.assertEqual(b64["stages"]["o_proj"]["weight_bytes_sharded_reads"], 51_380_224)
        # FFN unique weights = 6 * 3584 * 18944 = 407,371,776 B -> 1 row group = 407,371,776 B
        self.assertEqual(b64["stages"]["ffn"]["weight_bytes_sharded_reads"], 407_371_776)

        # Permuted profile rotates stages while keeping total layer bytes/FLOPs identical
        perm = permute_stage_profile(prof, shift=1)
        self.assertEqual(perm["permuted_shift"], 1)
        for bo, bp in zip(prof["buckets"], perm["buckets"]):
            self.assertEqual(
                sum(bo["stages"][s]["dram_read_bytes"] for s in STAGE_ORDER),
                sum(bp["stages"][s]["dram_read_bytes"] for s in STAGE_ORDER),
            )
            self.assertEqual(
                sum(bo["stages"][s]["flops"] for s in STAGE_ORDER),
                sum(bp["stages"][s]["flops"] for s in STAGE_ORDER),
            )
            self.assertEqual(bp["stages"]["o_proj"]["dram_read_bytes"],
                             bo["stages"]["ffn"]["dram_read_bytes"])

    @unittest.skipUnless((ROOT / "build/ace-framework/tools/ace-opt/ace-opt").is_file(),
                         "requires built ace-opt binary")
    def test_live_ace_opt_mlir_access_profile_parsing(self):
        cfg = _qwen7b_cfg()
        ace_opt = ROOT / "build/ace-framework/tools/ace-opt/ace-opt"
        from ace_compiler.tensor_kernels import _tensor_funcs
        plan_stub = {"prefill_channel_mask": 15, "pim_channel_mask": 15, "pipeline_mode": 1}
        mlir_variants = {}
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for loc_m in (16, 32, 64):
                src = tdir / f"tensor_m{loc_m}.mlir"
                opt = tdir / f"tensor_m{loc_m}.opt.mlir"
                funcs = _tensor_funcs(cfg, loc_m, plan_stub, 4, 8)
                src.write_text("module {\n" + "\n".join(funcs) + "}\n", encoding="utf-8")
                subprocess.run([
                    str(ace_opt), str(src),
                    "--ace-prefill-tile-blocking", "--ace-kv-layout-fusion",
                    "--ace-schedule-prefetch=prefetch-dist=16",
                    "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true",
                    "-o", str(opt),
                ], check=True)
                txt = opt.read_text(encoding="utf-8")
                parsed = parse_mlir_access_profiles(txt)
                self.assertEqual(set(parsed.keys()), {"q", "k", "v", "o", "gate", "up", "down"})
                mlir_variants[loc_m] = txt
        prof = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8,
                                            mlir_variants=mlir_variants)
        self.assertTrue(prof["mlir_verified"])

    @unittest.skipUnless(shutil.which("gcc") and shutil.which("g++"), "requires gcc and g++")
    def test_c11_cpp20_generated_header_and_scheduler_callback_accumulation(self):
        cfg = _qwen7b_cfg()
        prof = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8)
        hdr = emit_stage_profile_header(prof)
        c_test = r"""
#include "ace/Runtime/ace_hetero_runtime.h"
#include "stage_profile.h"
#include <assert.h>
#include <stdio.h>

extern void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                              int64_t rd_bytes, int64_t wr_bytes,
                                              int64_t kv_bytes, int32_t ch_mask,
                                              int32_t preemptible, int32_t overlap_ok);

void ace_pim_submit_async(uint32_t m_eff, uint32_t n_dim, uint32_t k_dim,
                          uint32_t ch_mask, uint32_t rank_mask,
                          uint32_t num_chunks, uint32_t gap_ns) {
    (void)m_eff; (void)n_dim; (void)k_dim; (void)ch_mask;
    (void)rank_mask; (void)num_chunks; (void)gap_ns;
}
void ace_kv_publish_fence(uint64_t token_tag) { (void)token_tag; }

int main(void) {
    ace_scheduler_reset();
    ace_runtime_record_access_profile(2, 1000000LL, 6422528LL, 131072LL, 16384LL, 15, 1, 1);
    ace_runtime_record_access_profile(3, 2000000LL, 50921472LL, 262144LL, 0LL, 15, 0, 1);
    ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    assert(ctx->profile_callbacks == 2ULL);
    assert(ctx->observed_flops == 3000000ULL);
    assert(ctx->observed_rd_bytes == 57344000ULL);
    assert(ctx->observed_wr_bytes == 393216ULL);
    assert(ctx->observed_kv_bytes == 16384ULL);
    assert(ctx->last_chunk_id == 3 && ctx->last_ch_mask == 15u);
    assert(ctx->preemptible_callbacks == 1u && ctx->overlap_ok_callbacks == 2u);

    /* Verify permutation invariance and joint action selection in C */
    const ace_m_bucket_profile_t *b64 = &ace_compiled_stage_profile.buckets[2];
    uint64_t r0 = ace_profile_layer_total_read_bytes(b64, 0u);
    uint64_t r1 = ace_profile_layer_total_read_bytes(b64, 1u);
    assert(r0 == r1 && r0 > 500000000ULL);

    ace_hw_stage_calib_t hw = ace_default_hw_stage_calib();
    ace_joint_action_t a_true = ace_profile_select_joint_action(
        &ace_compiled_stage_profile, &hw, 64u, 960u, 8u, 28u, 2u, 8066ULL,
        0.0, 0.0, 125000.0, 240000.0, 0u);
    ace_joint_action_t a_perm = ace_profile_select_joint_action(
        &ace_compiled_stage_profile, &hw, 64u, 960u, 8u, 28u, 2u, 8066ULL,
        0.0, 0.0, 125000.0, 240000.0, 1u);
    assert(a_true.k_slice_layers == 2u || a_true.k_slice_layers == 4u);
    assert(a_true.tpot_feasible == 1u);
    assert(a_perm.pred_epoch_us != a_true.pred_epoch_us);
    puts("c_stage_profile_ok");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "stage_profile.h").write_text(hdr, encoding="utf-8")
            src_c = tdir / "test_prof.c"
            src_c.write_text(c_test, encoding="utf-8")
            exe = tdir / "test_prof"
            subprocess.run([
                "gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-I", str(ROOT / "include"), "-I", str(tdir),
                str(src_c), str(ROOT / "runtime/ace_scheduler.c"), "-o", str(exe),
            ], check=True)
            out = subprocess.run([str(exe)], text=True, stdout=subprocess.PIPE, check=True).stdout
            self.assertIn("c_stage_profile_ok", out)

            # Also check strict C++20 compilation of generated stage_profile.h
            src_cpp = tdir / "test_prof.cpp"
            src_cpp.write_text(
                '#include "stage_profile.h"\n'
                "int main() { return (int)ace_compiled_stage_profile.buckets[0].m16_fused_qkv_attn_o - 1; }\n",
                encoding="utf-8",
            )
            subprocess.run([
                "g++", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                "-I", str(ROOT / "include"), "-I", str(tdir), str(src_cpp),
            ], check=True)


class CalibratedModelAndEpisodeTests(unittest.TestCase):
    def _find_7b_stage_a(self) -> Path | None:
        for rel in (
            "experiments/placement/p81_fx7b_v2_stage_a.json",
            "experiments/placement/p8_opt_7b_stage_a_final.json",
        ):
            p = ROOT / rel
            if p.is_file():
                return p
        return None

    def test_calibrated_dynamic_v2_and_b3_episode_conservation(self):
        rp = self._find_7b_stage_a()
        if rp is None:
            self.skipTest("7B Stage A archive not present")
        data = json.loads(rp.read_text(encoding="utf-8"))
        dual = ep.evaluate_dual_mode_archive(rp, "dynamic_v2")
        # If this is the P8.1 v2 archive (`fx-7b-v2`), dynamic_v2 4P28D delta MAE is ~0.655 ms!
        if "fx-7b-v2" in str(data.get("fixture", "")):
            self.assertLessEqual(dual["oracle_standalone"]["delta_mae_4p28d_ms"], 0.70)
            self.assertLessEqual(dual["oracle_standalone"]["delta_mae_ms"], 0.55)
        self.assertLess(dual["blind_compiler"]["unseen_2p14d_and_4p28d"]["delta_mae_ms"], 1.5)
        self.assertLess(dual["blind_compiler"]["unseen_2p14d_and_4p28d"]["basic_mae_ms"], 4.0)

        suite = ep.evaluate_b3_suite(rp, "long", tpot_slo_us=106000.0, ttft_slo_us=320000.0)
        pols = suite["policies"]
        self.assertEqual(set(pols.keys()), set(ep.B3_POLICIES))
        for name, trace in suite["full_traces"].items():
            self.assertEqual(trace["work"]["p_layers_total"], 8, name)
            self.assertEqual(trace["work"]["decode_steps_total"], 4, name)
            self.assertEqual(trace["work"]["d_layers_total"], 112, name)

        # queue_only (starts blindly at K=8) and profile_permuted (swaps open Attn <-> held FFN,
        # underestimating K=4 DDR5 contention) both incur TPOT violations, whereas true `profile`
        # accurately predicts K=4 > 111 ms and selects K=2, meeting BOTH TPOT and TTFT with 0 violations!
        self.assertGreater(pols["queue_only"]["tpot_violations"], 0)
        self.assertGreater(pols["profile_permuted"]["tpot_violations"], 0)
        self.assertEqual(pols["profile"]["tpot_violations"], 0)
        self.assertTrue(pols["profile"]["ttft_met"])
        self.assertLess(pols["profile"]["max_itl_us"], pols["queue_only"]["max_itl_us"])
        self.assertLess(pols["profile"]["max_itl_us"], pols["profile_permuted"]["max_itl_us"])
        self.assertNotEqual(pols["profile"]["action_trace"], pols["profile_permuted"]["action_trace"])


if __name__ == "__main__":
    unittest.main()
