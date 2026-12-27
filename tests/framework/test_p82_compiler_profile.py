"""Unit tests for P8.2 & P8.3 Carbon compiler-plan truth and runtime wiring:
  1. Single-truth MLIR `ace.access_profile` -> `stage_profile` -> `stage_profile.h`
     propagation (controlled `+65536` byte perturbation changes `qkv` aggregate and C header).
  2. Strict per-bucket MLIR verification (`{16}` alone gives `verified_local_ms=[16]` and
     `mlir_verified=False`; full `{16,32,64}` gives `mlir_verified=True`).
  3. Three-layer memory separation (`logical`, `l2_working_set`, `dram`) & `n_block=256`
     L2 output-stationary working-set verification (`<= 512 KiB`).
  4. Exact `8/8` C11/C++20 (`ace_stage_profile.h`) vs Python (`p82_episode_replay.py`)
     candidate action & epoch duration prediction parity.
  5. Locked `fx-7b-v2` Stage A calibration & fixed-work multi-epoch `B3` conservation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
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
import p82_episode_replay as ep


def _qwen7b_cfg() -> dict:
    return json.loads((ROOT / "models/qwen2.5-7b.json").read_text(encoding="utf-8"))


class CompilerStageProfileTests(unittest.TestCase):
    def test_7b_sharded_bytes_three_layer_semantics_and_permutation_conservation(self):
        cfg = _qwen7b_cfg()
        prof = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8)
        self.assertEqual(prof["version"], 2)
        self.assertFalse(prof["mlir_verified"])
        self.assertEqual(prof["verified_local_ms"], [])
        self.assertEqual([b["padded_m"] for b in prof["buckets"]], [16, 32, 64])
        self.assertFalse(prof["kv_publication_semantics"]["true_zero_copy_kv"])

        b16, b32, b64 = prof["buckets"]
        self.assertTrue(b16["m16_fused_qkv_attn_o"])
        self.assertEqual(b16["attn_groups"], 1)
        self.assertFalse(b32["m16_fused_qkv_attn_o"])
        self.assertFalse(b64["m16_fused_qkv_attn_o"])
        self.assertEqual(b64["attn_groups"], 2)
        self.assertEqual(b64["ffn_groups"], 1)

        # Verify n_block=256 keeps M=64 FFN L2 active working set <= 512 KiB (263,680 B)
        # while n_block=0 overflows 512 KiB (804,352 B) and causes partial-C DRAM spills!
        prof_n0 = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8, n_block_opt=0)
        ffn_n256 = b64["stages"]["ffn"]
        ffn_n0 = prof_n0["buckets"][2]["stages"]["ffn"]
        self.assertLessEqual(ffn_n256["l2_working_set_bytes"], 512 * 1024)
        self.assertGreater(ffn_n0["l2_working_set_bytes"], 512 * 1024)
        self.assertEqual(ffn_n256["logical_read_bytes"], ffn_n0["logical_read_bytes"])
        self.assertLess(
            ffn_n256["dram_read_bytes"] + ffn_n256["dram_write_bytes"],
            ffn_n0["dram_read_bytes"] + ffn_n0["dram_write_bytes"],
        )

        self.assertEqual(b64["stages"]["qkv"]["weight_bytes_unique"], 33_030_144)
        self.assertEqual(b64["stages"]["qkv"]["weight_bytes_sharded_reads"], 66_060_288)
        self.assertEqual(b64["stages"]["o_proj"]["weight_bytes_sharded_reads"], 51_380_224)
        self.assertEqual(b64["stages"]["ffn"]["weight_bytes_sharded_reads"], 407_371_776)

        for sh in (1, 2, 3):
            perm = permute_stage_profile(prof, shift=sh)
            self.assertEqual(perm["permuted_shift"], sh)
            for bo, bp in zip(prof["buckets"], perm["buckets"]):
                self.assertEqual(
                    sum(bo["stages"][s]["dram_read_bytes"] for s in STAGE_ORDER),
                    sum(bp["stages"][s]["dram_read_bytes"] for s in STAGE_ORDER),
                )
                self.assertEqual(
                    sum(bo["stages"][s]["flops"] for s in STAGE_ORDER),
                    sum(bp["stages"][s]["flops"] for s in STAGE_ORDER),
                )

    @unittest.skipUnless((ROOT / "build/ace-framework/tools/ace-opt/ace-opt").is_file(),
                         "requires built ace-opt binary")
    def test_live_ace_opt_mlir_perturbation_and_partial_verification(self):
        cfg = _qwen7b_cfg()
        variants = ep.load_or_compile_mlir_variants(cfg, tp=4, ffn_tp=8)
        self.assertIsNotNone(variants)
        assert variants is not None

        # Partial `{16: ...}` must NOT claim full MLIR verification!
        partial = build_compiled_stage_profile(
            cfg, tp=4, ffn_tp=8, prefill_threads=8, mlir_variants={16: variants[16]}
        )
        self.assertFalse(partial["mlir_verified"])
        self.assertEqual(partial["verified_local_ms"], [16])
        self.assertTrue(partial["buckets"][0]["bucket_mlir_verified"])
        self.assertFalse(partial["buckets"][2]["bucket_mlir_verified"])

        # Full `{16, 32, 64}` must verify AND propagate controlled +65536 B perturbation to C header!
        modified = {
            m: re.sub(
                r"(\bdram_(?:read|write)_bytes\s*=\s*)(\d+)",
                lambda z: z.group(1) + str(int(z.group(2)) + 65536),
                txt,
            )
            for m, txt in variants.items()
        }
        before = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8, mlir_variants=variants)
        after = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8, mlir_variants=modified)
        self.assertTrue(before["mlir_verified"])
        self.assertEqual(before["verified_local_ms"], [16, 32, 64])

        # M=64 uses 8 QKV workers (2x4) x 3 projections (Q,K,V) x 65,536 B = +1,572,864 B!
        qkv_before = before["buckets"][2]["stages"]["qkv"]["dram_read_bytes"]
        qkv_after = after["buckets"][2]["stages"]["qkv"]["dram_read_bytes"]
        self.assertEqual(qkv_after - qkv_before, 8 * 3 * 65536)

        h1 = emit_stage_profile_header(before)
        h2 = emit_stage_profile_header(after)
        self.assertNotEqual(h1, h2)

    @unittest.skipUnless(shutil.which("gcc") and shutil.which("g++"), "requires gcc and g++")
    def test_c11_cpp20_generated_header_and_exact_8_of_8_c_python_parity(self):
        cfg = _qwen7b_cfg()
        prof = ep.build_default_7b_stage_profile(cfg)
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

    const ace_m_bucket_profile_t *b64 = &ace_compiled_stage_profile.buckets[2];
    uint64_t r0 = ace_profile_layer_total_read_bytes(b64, 0u);
    uint64_t r1 = ace_profile_layer_total_read_bytes(b64, 1u);
    assert(r0 == r1 && r0 > 500000000ULL);
    assert(b64->stages[ACE_STAGE_FFN].l2_working_set_bytes <= 524288ULL);
    assert(b64->stages[ACE_STAGE_FFN].n_block == 256u);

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

    int limits[4] = {100000, 106000, 112000, 125000};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            ace_joint_action_t v = ace_profile_select_joint_action(
                &ace_compiled_stage_profile, &hw, 64u, i ? 960u : 448u, 8u, 28u, 2u,
                i ? 8066ULL : 2562ULL, 0.0, 0.0, (double)limits[j], 320000.0, 0u);
            printf("GRID %d %d %u %u %.3f\n", i, limits[j], v.k_slice_layers, v.use_phase_aware, v.pred_epoch_us);
        }
    }
    puts("c_stage_profile_ok");
    return 0;
}
"""
        folder = ROOT / "experiments/placement"
        rp = folder / "p81_7b_stage_a_v2.json"
        if not rp.is_file():
            rp = folder / "p81_fx7b_v2_stage_a.json"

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

            if rp.is_file():
                for line in out.splitlines():
                    if not line.startswith("GRID "):
                        continue
                    _, i_s, lim_s, k_s, g_s, t_s = line.split()
                    anchor = ("moderate", "long")[int(i_s)]
                    b3 = ep.evaluate_b3_suite(rp, anchor, tpot_slo_us=float(lim_s), ttft_slo_us=320000.0)
                    py_act = list(b3["policies"]["profile"]["action_trace"][0])
                    c_act = [int(k_s), 28, ("basic", "dynamic_v2")[int(g_s)]]
                    self.assertEqual(c_act, py_act, f"C/Python mismatch at {anchor}@{lim_s}")
                    chosen_key = f"k{int(k_s)}_{c_act[2]}"
                    py_pred = b3["full_traces"]["profile"]["epochs"][0]["candidates"][chosen_key]["pred_roi_us"]
                    self.assertAlmostEqual(float(t_s), py_pred, delta=0.05)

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
    def test_calibrated_dynamic_v2_and_b3_episode_conservation(self):
        # Use the same v2 measurement on the integrated and original host branches.
        folder = ROOT / "experiments/placement"
        rp = folder / "p81_7b_stage_a_v2.json"
        if not rp.is_file():
            rp = folder / "p81_fx7b_v2_stage_a.json"
        self.assertTrue(rp.is_file(), "P8.1 v2 Stage A archive required for this regression")
        self.assertEqual(hashlib.sha256(rp.read_bytes()).hexdigest(),
                         "a3ce0d32722336b8330e8324486307e93d304f6609da4411c65c9ef4d3664a90")
        data = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(data["stage"], "A")
        self.assertTrue(data["complete"])
        self.assertEqual(
            data["fixture_sha256"],
            "bafa39f36fb021a1fe9e9a6283d13431aec48026263c7cc8e649d82f1e934baf",
        )
        dual = ep.evaluate_dual_mode_archive(rp, "dynamic_v2")
        self.assertLessEqual(dual["oracle_standalone"]["delta_mae_4p28d_ms"], 0.70)
        self.assertLessEqual(dual["oracle_standalone"]["delta_mae_ms"], 0.55)
        self.assertLess(dual["blind_compiler"]["unseen_2p14d_and_4p28d"]["delta_mae_ms"], 1.5)
        self.assertLess(dual["blind_compiler"]["unseen_2p14d_and_4p28d"]["basic_mae_ms"], 4.0)

        suite = ep.evaluate_b3_suite(rp, "long", tpot_slo_us=106000.0, ttft_slo_us=320000.0)
        pols = suite["policies"]
        self.assertEqual(set(pols.keys()), set(ep.B3_POLICIES))
        self.assertEqual(set(suite["permuted_all_shifts"].keys()), {"shift_1", "shift_2", "shift_3"})
        for name, trace in suite["full_traces"].items():
            self.assertEqual(trace["work"]["p_layers_total"], 8, name)
            self.assertEqual(trace["work"]["decode_steps_total"], 4, name)
            self.assertEqual(trace["work"]["d_layers_total"], 112, name)

        self.assertGreater(pols["queue_only"]["tpot_violations"], 0)
        self.assertGreater(pols["profile_permuted"]["tpot_violations"], 0)
        self.assertEqual(pols["profile"]["tpot_violations"], 0)
        self.assertTrue(pols["profile"]["ttft_met"])
        self.assertLess(pols["profile"]["max_itl_us"], pols["queue_only"]["max_itl_us"])
        self.assertLess(pols["profile"]["max_itl_us"], pols["profile_permuted"]["max_itl_us"])
        self.assertNotEqual(pols["profile"]["action_trace"], pols["profile_permuted"]["action_trace"])


if __name__ == "__main__":
    unittest.main()
