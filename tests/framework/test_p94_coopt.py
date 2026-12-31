"""Unit & replay tests for P94/P95 compiler-microarchitecture co-optimization (P0 + P1-A + P1-B)."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.auto_plan import select_fused_ffn_plan, validate_tensor_grid
from ace_compiler.compile_target import target_for_build
from ace_compiler.framework import prepare_batch
from ace_compiler.p94_coopt import (
    BASE_PLAN,
    DEFAULT_OPT,
    QWEN7B_CFG,
    _build_bucket_mlir,
    _derive_makespan_buckets,
    emit_fused_gate_up_swiglu_func,
    emit_strided_partial_func,
)
from ace_compiler.placement import plan_placement
from ace_compiler.prefill import grid_layout, hybrid_tensor_plan, tensor_plan
from ace_compiler.stage_profile import parse_mlir_access_profiles
from ace_compiler.target_binding import (
    verify_p95_bundle_contract,
    verify_p95_gem5_run,
    verify_p95_launch_args,
)
from ace_compiler.unified_plan import build_unified_compiler_plan


ACE_OPT = Path(os.environ.get("ACE_OPT", str(DEFAULT_OPT)))
HAS_GCC = shutil.which(os.environ.get("ACE_X86_CC", "gcc")) is not None


class TestP94CoOpt(unittest.TestCase):
    def test_qwen7b_tp8_exact_panel32_divisibility_and_paired_gqa_contract(self):
        d = QWEN7B_CFG["hidden_size"]
        kv = QWEN7B_CFG["num_key_value_heads"] * QWEN7B_CFG["head_dim"]
        inter = QWEN7B_CFG["intermediate_size"]
        self.assertEqual(d % (8 * 32), 0)
        self.assertEqual(kv % (8 * 32), 0)
        self.assertEqual(inter % (8 * 32), 0)
        self.assertEqual((inter // 8) % 64, 0)
        self.assertEqual(d % 64, 0)

        # Default grid check MUST still reject tp=8 without paired_gqa_tp8=True
        with self.assertRaises(ValueError):
            validate_tensor_grid(QWEN7B_CFG, 8, 8)
        # Explicit paired_gqa_tp8=True succeeds for Qwen2.5-7B (H_kv=4 -> 2 workers/group)
        validate_tensor_grid(QWEN7B_CFG, 8, 8, paired_gqa_tp8=True)
        # Rejects incompatible KV head count or FFN degree
        bad_kv = dict(QWEN7B_CFG, num_key_value_heads=2)
        with self.assertRaises(ValueError):
            validate_tensor_grid(bad_kv, 8, 8, paired_gqa_tp8=True)
        with self.assertRaises(ValueError):
            validate_tensor_grid(QWEN7B_CFG, 8, 4, paired_gqa_tp8=True)

    def test_emit_fused_gate_up_swiglu_and_c64_stride(self):
        fn_full = emit_fused_gate_up_swiglu_func("g_full", 64, 2368, 3584, BASE_PLAN, k_block=3584)
        self.assertIn("ace.fused_gate_up_swiglu", fn_full)
        self.assertIn("ace.swiglu_bf16_out", fn_full)
        self.assertIn("ace.k_block = 3584 : i64", fn_full)
        self.assertNotIn("ace.out_n_stride", fn_full)

        fn_c64 = emit_fused_gate_up_swiglu_func("g_c64", 64, 64, 3584, BASE_PLAN, out_n_stride=2368)
        self.assertIn("ace.out_n_stride = 2368 : i32", fn_c64)
        self.assertIn("memref<64x64xbf16>", fn_c64)

    def test_emit_strided_down_c64_and_m128_weight_stationary(self):
        fn_dn = emit_strided_partial_func(
            "dn_c64", 128, 64, 3584, 2368, 18944, BASE_PLAN,
            k_block=512, anti_alias_pad=True, weight_stationary_m=True,
        )
        self.assertIn("strided<[3584, 1]>", fn_dn)
        self.assertIn("ace.weight_stationary_m", fn_dn)

        mlir_m128 = _build_bucket_mlir(
            QWEN7B_CFG, 128, tp=8, ftp=8,
            d1_datapath=True, d3_loadbal=True, d4_cache=True,
        )
        self.assertIn("@tensor_m128_gate_up_swiglu_proj", mlir_m128)
        self.assertIn("@tensor_m128_gate_up_swiglu_c64_proj", mlir_m128)
        self.assertIn("@tensor_m128_down_c64_proj", mlir_m128)
        self.assertIn("ace.weight_stationary_m", mlir_m128)

    def test_p1a_cache_policy_reverses_m64_ffn_selection_apriori(self):
        """P1-A 2x2 replay verification: unified compiler reverses M=64 FFN choice with L2 policy."""
        tgt_lru = target_for_build(QWEN7B_CFG, {"policy": "shared"}, l2_streaming_policy="lru")
        tgt_brrip = target_for_build(
            QWEN7B_CFG, {"policy": "shared"}, l2_streaming_policy="streaming_bypass_brrip"
        )
        plan_lru = build_unified_compiler_plan(
            QWEN7B_CFG, tgt_lru, {"policy": "shared"},
            tensor_parallel=8, ffn_tensor_parallel=8, tensor_auto_mode="balanced",
            paired_gqa_tp8=True, fused_gate_up_swiglu=True, frontend_coopt=True,
        )
        plan_brrip = build_unified_compiler_plan(
            QWEN7B_CFG, tgt_brrip, {"policy": "shared"},
            tensor_parallel=8, ffn_tensor_parallel=8, tensor_auto_mode="balanced",
            paired_gqa_tp8=True, fused_gate_up_swiglu=True, frontend_coopt=True,
        )
        f64_lru = plan_lru["prefill"]["tensor_variants"]["fused_ffn_by_local_m"]["64"]
        f64_brrip = plan_brrip["prefill"]["tensor_variants"]["fused_ffn_by_local_m"]["64"]

        # Under plain LRU: Half-K (k_block=1792, 13 stripes, 26 packs, 320 KiB resident) wins!
        self.assertEqual(f64_lru["selected"], "half_k")
        self.assertEqual(f64_lru["k_block"], 1792)
        self.assertEqual(f64_lru["n_block"], 192)
        self.assertEqual(f64_lru["winner_metrics"]["n_stripes"], 13)
        self.assertEqual(f64_lru["winner_metrics"]["apack_calls"], 26)
        self.assertEqual(f64_lru["winner_metrics"]["resident_reuse_bytes"], 327680)

        # Under streaming-bypass BRRIP: Full-K (k_block=3584, 1 stripe, 1 pack, 464 KiB resident) wins!
        self.assertEqual(f64_brrip["selected"], "full_k")
        self.assertEqual(f64_brrip["k_block"], 3584)
        self.assertEqual(f64_brrip["n_block"], 32)
        self.assertEqual(f64_brrip["winner_metrics"]["n_stripes"], 1)
        self.assertEqual(f64_brrip["winner_metrics"]["apack_calls"], 1)
        self.assertEqual(f64_brrip["winner_metrics"]["resident_reuse_bytes"], 475136)

        # Exact committed MatrixMov difference across 8 workers == 1,731,840!
        mov_diff = (
            f64_lru["candidates"]["half_k"]["chip_matrix_mov"]
            - f64_brrip["candidates"]["full_k"]["chip_matrix_mov"]
        )
        self.assertEqual(mov_diff, 1731840)

        # Both M16 and M32 fit under BOTH policies -> always Full-K
        for m in ("16", "32"):
            self.assertEqual(
                plan_lru["prefill"]["tensor_variants"]["fused_ffn_by_local_m"][m]["selected"], "full_k"
            )
            self.assertEqual(
                plan_brrip["prefill"]["tensor_variants"]["fused_ffn_by_local_m"][m]["selected"], "full_k"
            )

        # Replay against the 4 measured M=64 gem5 O3 cells (ms):
        #   LRU:   half_k=14.7146 < full_k=21.2159 -> winner MUST be half_k
        #   BRRIP: full_k=11.1818 < half_k=12.5624 -> winner MUST be full_k
        measured_m64 = {
            "lru": {"half_k": 14.714557, "full_k": 21.2158705},
            "streaming_bypass_brrip": {"half_k": 12.5624115, "full_k": 11.18179},
        }
        self.assertEqual(f64_lru["selected"], min(measured_m64["lru"], key=measured_m64["lru"].get))
        self.assertEqual(
            f64_brrip["selected"],
            min(measured_m64["streaming_bypass_brrip"], key=measured_m64["streaming_bypass_brrip"].get),
        )

    @unittest.skipUnless(ACE_OPT.is_file(), "requires built ace-opt")
    def test_p1a_ace_opt_emits_distinct_2x2_m64_access_profiles(self):
        """Verify ace-opt emits distinct loop-derived access profiles for all 4 cells of M=64 2x2."""
        cells = {}
        for pol, plan_obj in (
            ("lru", build_unified_compiler_plan(
                QWEN7B_CFG, target_for_build(QWEN7B_CFG, {"policy": "shared"}, l2_streaming_policy="lru"),
                {"policy": "shared"}, tensor_parallel=8, ffn_tensor_parallel=8,
                tensor_auto_mode="balanced", paired_gqa_tp8=True, fused_gate_up_swiglu=True)),
            ("brrip", build_unified_compiler_plan(
                QWEN7B_CFG, target_for_build(
                    QWEN7B_CFG, {"policy": "shared"}, l2_streaming_policy="streaming_bypass_brrip"
                ),
                {"policy": "shared"}, tensor_parallel=8, ffn_tensor_parallel=8,
                tensor_auto_mode="balanced", paired_gqa_tp8=True, fused_gate_up_swiglu=True)),
        ):
            for cand, kb in (("half_k", 1792), ("full_k", 3584)):
                mlir_src = _build_bucket_mlir(
                    QWEN7B_CFG, 64, tp=8, ftp=8,
                    d1_datapath=True, d3_loadbal=True, d4_cache=False,
                    unified_plan=plan_obj, ffn_k_block_override=kb,
                )
                with tempfile.TemporaryDirectory() as td:
                    src_p = Path(td) / "m64.mlir"
                    opt_p = Path(td) / "m64.opt.mlir"
                    src_p.write_text(mlir_src, encoding="utf-8")
                    subprocess.run([
                        str(ACE_OPT), str(src_p),
                        "--ace-prefill-tile-blocking=tile-m-blocks=4 tile-n-blocks=2 max-tiles=8 "
                        "k-block=512 n-block=0 on-demand-pack=true tile-transpose-pack=true "
                        "align-apack=true anti-alias-pad=true snake-order=true preseed-bias-residual=true",
                        "--ace-kv-layout-fusion=fuse-kv-epilogue=true fuse-linear-epilogue=true use-tcvtrow=true",
                        "--ace-schedule-prefetch=sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=16 "
                        "k-accum-split=true split-prefetch-loop=true prefetch-locality=3",
                        "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true",
                        "-o", str(opt_p),
                    ], check=True)
                    prof = parse_mlir_access_profiles(opt_p.read_text(encoding="utf-8"), include_fused=True)
                    cells[(pol, cand)] = prof["gate_up_swiglu"]

        self.assertEqual(cells[("lru", "half_k")]["n_stripes"], 13)
        self.assertEqual(cells[("lru", "half_k")]["apack_calls"], 26)
        self.assertEqual(cells[("brrip", "full_k")]["n_stripes"], 1)
        self.assertEqual(cells[("brrip", "full_k")]["apack_calls"], 1)
        # Rank-order reversal in MLIR-emitted DRAM reads and est_ace_ns:
        self.assertLess(cells[("lru", "half_k")]["dram_read_bytes"], cells[("lru", "full_k")]["dram_read_bytes"])
        self.assertLess(cells[("lru", "half_k")]["est_ace_ns"], cells[("lru", "full_k")]["est_ace_ns"])
        self.assertLess(cells[("brrip", "full_k")]["dram_read_bytes"], cells[("brrip", "half_k")]["dram_read_bytes"])
        self.assertLess(cells[("brrip", "full_k")]["est_ace_ns"], cells[("brrip", "half_k")]["est_ace_ns"])

    @unittest.skipUnless(HAS_GCC, "requires gcc for C runtime tests")
    def test_p0_ffn_shared_mode_256_masks_and_p1b_makespan_scheduler(self):
        """Exhaustive 256-mask C check of P0 FFN ownership + P1-B C Makespan scheduler check."""
        c_src = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ace/Runtime/ace_tensor.h"
#include "ace/Runtime/ace_makespan_sched.h"

static uint64_t g_next_telem_per_tid[8];
static unsigned g_tid_now = 0;
static unsigned g_block_visits[296];
static unsigned g_down_calls[8];

uint64_t ace_hw_cur_tick(void) { return 0ULL; }
uint64_t ace_pim_get_rank_telemetry(void) { return g_next_telem_per_tid[g_tid_now & 7u]; }
void ace_rmsnorm_fp32_to_bf16_avx10(const float *x, const float *w, uint16_t *o, int M, int D, float e) {
    (void)x; (void)w; (void)o; (void)M; (void)D; (void)e;
}
void ace_tp_reduce_res_rmsnorm_avx10(const float *p, size_t st, int tp, const float *r, float *o,
                                     const float *g, uint16_t *ob, int rows, int D, float e) {
    (void)p; (void)st; (void)tp; (void)r; (void)o; (void)g; (void)ob; (void)rows; (void)D; (void)e;
}
void ace_rope_qk_inplace_fp32_avx10(float *Q, float *K, int M, int hq, int hkv, int d, int p, float t) {
    (void)Q; (void)K; (void)M; (void)hq; (void)hkv; (void)d; (void)p; (void)t;
}
void ace_pack_fp32_to_pim_vnni2_avx10(const float *s, uint16_t *d, int M, int N, int nb) {
    (void)s; (void)d; (void)M; (void)N; (void)nb;
}
void ace_swiglu_fp32_to_bf16_avx10(const float *g, const float *u, uint16_t *o, int M, int I) {
    (void)g; (void)u; (void)o; (void)M; (void)I;
}
void ace_add_fp32_avx10(float *d, const float *a, const float *b, size_t n) {
    (void)d; (void)a; (void)b; (void)n;
}
void ace_slice_qkv_tensor(const ace_model_config_t *cfg, const ace_tensor_kernels_t *tk,
                          const ace_layer_weights_t *weights, ace_layer_workspace_t *ws,
                          ace_prefill_prefix_t *prefix, int pos_offset, int valid,
                          uint16_t *k_local, uint16_t *v_local, int emit_events) {
    (void)cfg; (void)tk; (void)weights; (void)ws; (void)prefix;
    (void)pos_offset; (void)valid; (void)k_local; (void)v_local; (void)emit_events;
}
void ace_slice_attention(const ace_model_config_t *cfg, ace_layer_workspace_t *ws,
                         const ace_prefill_prefix_t *prefix, int pos_offset,
                         int valid, float *scores, int emit_events) {
    (void)cfg; (void)ws; (void)prefix; (void)pos_offset; (void)valid; (void)scores; (void)emit_events;
}
void ace_rmsnorm_fp32_to_bf16(const float *x, const float *w, uint16_t *o, int M, int D, float e) {
    (void)x; (void)w; (void)o; (void)M; (void)D; (void)e;
}
void ace_rope_inplace_fp32(float *x, int M, int h, int d, int p, float t) {
    (void)x; (void)M; (void)h; (void)d; (void)p; (void)t;
}
void ace_pack_fp32_to_pim_vnni2(const float *s, uint16_t *d, int M, int N, int nb) {
    (void)s; (void)d; (void)M; (void)N; (void)nb;
}
void ace_swiglu_fp32_to_bf16(const float *g, const float *u, uint16_t *o, int M, int I) {
    (void)g; (void)u; (void)o; (void)M; (void)I;
}
int ace_slice_causal_attn_avx10(const float *q, const uint16_t *k, const uint16_t *v, unsigned cap,
                                float *af, uint16_t *ab, int po, const int *rids, int nr,
                                int hq, int hkv, int dh, float sc) {
    (void)q; (void)k; (void)v; (void)cap; (void)af; (void)ab; (void)po; (void)rids;
    (void)nr; (void)hq; (void)hkv; (void)dh; (void)sc;
    return 0;
}

static const uint16_t *g_w_gate_base = NULL;
static void stub_gu_full(const uint16_t *x, uint16_t *o, const uint16_t *wg, const uint16_t *wu) {
    (void)x; (void)o; (void)wu;
    size_t col = (size_t)(wg - g_w_gate_base) / 3584u;
    for (unsigned c = 0; c < 37u; ++c) g_block_visits[col / 64u + c]++;
}
static void stub_gu_c512(const uint16_t *x, uint16_t *o, const uint16_t *wg, const uint16_t *wu) {
    (void)x; (void)o; (void)wu;
    size_t col = (size_t)(wg - g_w_gate_base) / 3584u;
    for (unsigned c = 0; c < 32u; ++c) g_block_visits[col / 64u + c]++;
}
static void stub_gu_c64(const uint16_t *x, uint16_t *o, const uint16_t *wg, const uint16_t *wu) {
    (void)x; (void)o; (void)wu;
    size_t col = (size_t)(wg - g_w_gate_base) / 3584u;
    g_block_visits[col / 64u]++;
}
static void stub_down(const uint16_t *a, const uint16_t *b, float *c, const uint16_t *w) {
    (void)a; (void)b; (void)c; (void)w;
    g_down_calls[g_tid_now]++;
}

#include "ace_tensor.c"

int main(void) {
    /* 1. Exhaustive 256-mask FFN ownership test under both initial_busy in {0, 1} */
    static uint16_t dummy_w[18944 * 32];
    static uint16_t dummy_x[32 * 3584];
    static uint16_t dummy_sw[8 * 32 * 2368];
    static float dummy_part[8 * 32 * 3584];
    g_w_gate_base = dummy_w;

    ace_model_config_t cfg = {3584, 28, 4, 128, 18944, 28, 32, 1, 1e-6f, 1000000.0f};
    ace_layer_weights_t lw = {0};
    lw.w_gate_vnni = dummy_w;
    lw.w_up_vnni = dummy_w;
    lw.w_down_vnni = dummy_w;
    ace_layer_workspace_t ws = {0};
    ws.x_norm_bf16 = dummy_x;
    ws.swiglu_bf16 = dummy_sw;
    ace_tensor_kernels_t kt = {0};
    kt.gate_up_swiglu_fused = stub_gu_full;
    kt.gate_up_swiglu_c512 = stub_gu_c512;
    kt.gate_up_swiglu_c64 = stub_gu_c64;
    kt.down_partial = stub_down;

    for (int init_busy = 0; init_busy <= 1; ++init_busy) {
        for (unsigned mask = 0; mask < 256u; ++mask) {
            volatile unsigned cur[8] = {0}, done[8] = {0}, dnc[8] = {0};
            volatile unsigned s_gu = 0, s_dn = 0;
            memset(g_block_visits, 0, sizeof(g_block_visits));
            memset(g_down_calls, 0, sizeof(g_down_calls));
            for (unsigned t = 0; t < 8u; ++t)
                g_next_telem_per_tid[t] = ((mask >> t) & 1u) ? 0xFFULL : 0ULL;

            ace_tensor_job_t job = {0};
            job.cfg = &cfg;
            job.weights = &lw;
            job.ws = &ws;
            job.kernels = &kt;
            job.ffn_kernels = &kt;
            job.partial = dummy_part;
            job.valid = 32;
            job.tp = 8;
            job.groups = 1;
            job.ffn_tp = 8;
            job.ffn_groups = 1;
            job.tp8_single_read = 1;
            job.dynamic_ffn_steal = 1;
            job.dyn_gu_cursor = cur;
            job.dyn_gu_done = done;
            job.dyn_dn_cursor = dnc;
            job.dyn_stolen_gu = &s_gu;
            job.dyn_stolen_dn = &s_dn;
            job.ffn_start_telemetry = init_busy ? 0xFFULL : 0ULL;

            for (unsigned t = 0; t < 8u; ++t) {
                g_tid_now = t;
                ace_tensor_phase(&job, ACE_TP_FFN, t, NULL, NULL, NULL);
            }
            for (unsigned b = 0; b < 296u; ++b) assert(g_block_visits[b] == 1u);
            for (unsigned t = 0; t < 8u; ++t) assert(g_down_calls[t] == 1u);
            if (init_busy) assert(s_gu == 35u); /* worker 0 executes own 5 + steals remaining 35 in sequential test */
            else assert(s_gu == 0u);
        }
    }

    /* 2. P1-B Joint Makespan Resource Scheduler monotonic QoS allocation test */
    ace_makespan_compiler_catalog_t cat = {
        .rp_qos0 = 0.420, .rd_qos0 = 0.806,
        .rp_qos1 = 0.690, .rd_qos1 = 0.494,
        .qos1_host_turn_ns = 200u,
        .decode_1l_base_us = 1584.0,
        .decode_1l_kv_us_per_tok = 0.0172,
        .decode_cmds_per_layer = 23u,
        .num_buckets = 3u,
        .buckets = {
            {16u, "full_k", 470000000ULL, 3000000ULL, 498848ULL, 7850.0, 0.01626, 8u},
            {32u, "full_k", 478000000ULL, 15000000ULL, 504416ULL, 8250.0, 0.01626, 8u},
            {64u, "full_k", 500000000ULL, 32000000ULL, 2734304ULL, 10450.0, 0.01626, 8u},
        },
    };
    ace_makespan_layer_decision_t d_m13 = ace_makespan_decide_layer(
        &cat, ACE_MS_POLICY_DYNAMIC, 0u, 4u, 13u, 64u, 28u, 1u, 2560ULL, 0ULL, 644ULL);
    ace_makespan_layer_decision_t d_m32 = ace_makespan_decide_layer(
        &cat, ACE_MS_POLICY_DYNAMIC, 0u, 4u, 32u, 128u, 28u, 1u, 2560ULL, 0ULL, 644ULL);
    ace_makespan_layer_decision_t d_m64 = ace_makespan_decide_layer(
        &cat, ACE_MS_POLICY_DYNAMIC, 0u, 4u, 64u, 128u, 28u, 1u, 2560ULL, 0ULL, 644ULL);
    ace_makespan_layer_decision_t d_m64_pref = ace_makespan_decide_layer(
        &cat, ACE_MS_POLICY_DYNAMIC, 0u, 4u, 64u, 128u, 14u, 1u, 2560ULL, 0ULL, 322ULL);
    assert(d_m13.best_k1_layers <= d_m32.best_k1_layers);
    assert(d_m32.best_k1_layers <= d_m64.best_k1_layers);
    assert(d_m64.best_k1_layers <= d_m64_pref.best_k1_layers);
    assert(d_m13.best_k1_layers < 4u); /* MUST NOT stagger all 4 layers on Decode-dominant M=13! */
    assert(d_m64_pref.best_k1_layers >= 3u);

    /* Closed-loop check: once Decode completes (644/644 cmds), scheduler switches to QoS0 */
    ace_makespan_layer_decision_t d_done = ace_makespan_decide_layer(
        &cat, ACE_MS_POLICY_DYNAMIC, 2u, 4u, 64u, 128u, 28u, 1u, 2560ULL, 644ULL, 644ULL);
    assert(d_done.chosen_qos == ACE_QOS_PIM_THROUGHPUT);
    assert(d_done.best_k1_layers == 0u);

    /* 3. Ring-ticket denominator check on W3 frozen rates (23 physical tickets/layer vs 63 logical):
     * At L25 start (layer_idx=1) with 159 completed tickets:
     *   - Logical denominator 28*63 = 1764 underestimates Decode progress and flips to QoS0.
     *   - Physical ticket denominator 28*23 = 644 chooses QoS1 across [96, 253] tickets. */
    ace_makespan_compiler_catalog_t frozen_cat = {
        .rp_qos0 = 0.519971, .rd_qos0 = 0.685952,
        .rp_qos1 = 0.677621, .rd_qos1 = 0.514954,
        .qos1_host_turn_ns = 200u,
        .decode_1l_base_us = 1610.097,
        .decode_1l_kv_us_per_tok = 0.0172,
        .decode_cmds_per_layer = 23u,
        .num_buckets = 3u,
        .buckets = {
            {16u, "full_k", 468666368ULL, 4554752ULL, 498848ULL, 8043.04, 0.0162611834, 8u},
            {32u, "full_k", 474892288ULL, 12779520ULL, 504416ULL, 8273.85, 0.0162611834, 8u},
            {64u, "full_k", 476334080ULL, 18219008ULL, 2734304ULL, 10388.27, 0.0162611834, 8u},
        },
    };
    ace_makespan_layer_decision_t w3_l1_bad_denom = ace_makespan_decide_layer(
        &frozen_cat, ACE_MS_POLICY_DYNAMIC, 1u, 4u, 64u, 128u, 28u, 1u, 2560ULL, 159ULL, 28ULL * 63ULL);
    ace_makespan_layer_decision_t w3_l1_phys_denom = ace_makespan_decide_layer(
        &frozen_cat, ACE_MS_POLICY_DYNAMIC, 1u, 4u, 64u, 128u, 28u, 1u, 2560ULL, 159ULL, 28ULL * 23ULL);
    assert(w3_l1_bad_denom.chosen_qos == ACE_QOS_PIM_THROUGHPUT);
    assert(w3_l1_phys_denom.chosen_qos == ACE_QOS_ACE_PRIORITY);
    return 0;
}
"""
        cc = os.environ.get("ACE_X86_CC", "gcc")
        with tempfile.TemporaryDirectory() as td:
            src_f = Path(td) / "test_p0_p1b.c"
            exe_f = Path(td) / "test_p0_p1b"
            src_f.write_text(c_src, encoding="utf-8")
            subprocess.run([
                cc, "-O2", "-std=c11", "-Wall", "-Werror", "-DACE_ENABLE_AVX10_OPS=1",
                "-ffunction-sections", "-Wl,--gc-sections",
                "-I", str(ROOT / "include"),
                "-I", str(ROOT / "runtime"),
                str(src_f), "-lm", "-o", str(exe_f),
            ], check=True)
            subprocess.run([str(exe_f)], check=True)

    def test_paired_gqa_tp8_standard_entry_binding(self):
        """Standard planning helpers reject TP8 by default, and bind Paired-GQA TP8 when explicit."""
        with self.assertRaises(ValueError):
            tensor_plan(QWEN7B_CFG, 8)
        with self.assertRaises(ValueError):
            hybrid_tensor_plan(QWEN7B_CFG, 8, 8)
        with self.assertRaises(ValueError):
            grid_layout(QWEN7B_CFG, 2048, 8, 8)

        tp8 = tensor_plan(QWEN7B_CFG, 8, paired_gqa_tp8=True)
        self.assertTrue(tp8["paired_gqa_tp8"])
        self.assertEqual(tp8["workers_per_kv_group"], 2)
        self.assertEqual((tp8["query_heads"], tp8["kv_heads"]), (7, 1))
        self.assertEqual(tp8["local_widths"], {"q": 448, "k": 64, "v": 64, "gate": 2368, "up": 2368})
        self.assertEqual(hybrid_tensor_plan(QWEN7B_CFG, 8, 8, paired_gqa_tp8=True), tp8)

        gl = grid_layout(QWEN7B_CFG, 2048, 8, 8, paired_gqa_tp8=True)
        self.assertEqual(gl["prefill_grid"], "1x8")
        self.assertTrue(gl["paired_gqa_tp8"])

        reqs = [{"id": 1, "prompt": [1, 2, 3, 4], "max_new_tokens": 4}]
        pol = plan_placement(QWEN7B_CFG, "shared")
        with self.assertRaises(ValueError):
            prepare_batch(QWEN7B_CFG, reqs, 2, False, 2, 32, placement=pol,
                          tensor_parallel=8, prefill_threads=8)
        batch = prepare_batch(QWEN7B_CFG, reqs, 2, False, 2, 32, placement=pol,
                              tensor_parallel=8, prefill_threads=8, paired_gqa_tp8=True)
        self.assertEqual(batch["prefill_grid"], "1x8")
        self.assertTrue(batch["paired_gqa_tp8"])

    @unittest.skipUnless(ACE_OPT.is_file(), "requires built ace-opt")
    def test_p95_exact_matrix_mov_whole_vs_split_accounting(self):
        """Verify 0-instruction-error whole vs split FFN MatrixMov reconstruction across M=16,32,64."""
        for pol, exp_m64 in (
            ("streaming_bypass_brrip", (2734304, 3325704, 591400)),
            ("lru", (4466144, 4821000, 354856)),
        ):
            plan_obj = build_unified_compiler_plan(
                QWEN7B_CFG,
                target_for_build(QWEN7B_CFG, {"policy": "shared"}, l2_streaming_policy=pol,
                                 ddr_pim_arbitration="doorbell_dynamic_qos"),
                {"policy": "shared"},
                sibling_apack_fusion=True, sw_pipeline=True,
                tensor_parallel=8, ffn_tensor_parallel=8, tensor_auto_mode="balanced",
                paired_gqa_tp8=True, fused_gate_up_swiglu=True, frontend_coopt=True,
            )
            mlir_by_m = {}
            with tempfile.TemporaryDirectory() as td:
                for m in (16, 32, 64):
                    src_p = Path(td) / f"m{m}.mlir"
                    opt_p = Path(td) / f"m{m}.opt.mlir"
                    src_p.write_text(
                        _build_bucket_mlir(QWEN7B_CFG, m, tp=8, ftp=8,
                                           d1_datapath=True, d3_loadbal=True, d4_cache=False,
                                           unified_plan=plan_obj),
                        encoding="utf-8",
                    )
                    subprocess.run([
                        str(ACE_OPT), str(src_p),
                        f"--ace-prefill-tile-blocking=tile-m-blocks={min(4, m // 16)} tile-n-blocks=2 "
                        "max-tiles=8 k-block=512 n-block=0 on-demand-pack=true tile-transpose-pack=true "
                        "align-apack=true anti-alias-pad=true snake-order=true preseed-bias-residual=true",
                        "--ace-kv-layout-fusion=fuse-kv-epilogue=true fuse-linear-epilogue=true use-tcvtrow=true",
                        "--ace-schedule-prefetch=sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=16 "
                        "k-accum-split=true split-prefetch-loop=true prefetch-locality=3",
                        "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true",
                        "-o", str(opt_p),
                    ], check=True)
                    mlir_by_m[m] = parse_mlir_access_profiles(
                        opt_p.read_text(encoding="utf-8"), include_fused=True
                    )
            buckets = {
                b["padded_m"]: b
                for b in _derive_makespan_buckets(
                    QWEN7B_CFG, (16, 32, 64), mlir_by_m,
                    tp=8, ftp=8, d1_datapath=True, d3_loadbal=True,
                )
            }
            self.assertEqual(
                (buckets[16]["committed_matrix_mov_whole_1l"],
                 buckets[16]["committed_matrix_mov_split_1l"],
                 buckets[16]["extra_matrix_mov_per_split_layer"]),
                (498848, 646728, 147880),
            )
            self.assertEqual(
                (buckets[32]["committed_matrix_mov_whole_1l"],
                 buckets[32]["committed_matrix_mov_split_1l"],
                 buckets[32]["extra_matrix_mov_per_split_layer"]),
                (504416, 800136, 295720),
            )
            self.assertEqual(
                (buckets[64]["committed_matrix_mov_whole_1l"],
                 buckets[64]["committed_matrix_mov_split_1l"],
                 buckets[64]["extra_matrix_mov_per_split_layer"]),
                exp_m64,
            )

    def test_target_binding_verifier_accepts_valid_and_rejects_tampered(self):
        """Verify target_binding cross-checks plan, receipt, manifest, CLI flags, and gem5 config.ini."""
        import hashlib
        import json

        for pol, m64_want, rp_type in (
            ("streaming_bypass_brrip", "full_k", "BRRIPRP"),
            ("lru", "half_k", "LRURP"),
        ):
            tgt = target_for_build(
                QWEN7B_CFG, {"policy": "shared"},
                l2_bytes=524288, l2_ways=16,
                l2_streaming_policy=pol,
                ddr_pim_arbitration="doorbell_dynamic_qos",
            )
            plan = build_unified_compiler_plan(
                QWEN7B_CFG, tgt, {"policy": "shared"},
                sibling_apack_fusion=True, sw_pipeline=True,
                tensor_parallel=8, ffn_tensor_parallel=8, tensor_auto_mode="balanced",
                paired_gqa_tp8=True, fused_gate_up_swiglu=True, frontend_coopt=True,
            )
            with tempfile.TemporaryDirectory() as td:
                bdir = Path(td) / "bundle"
                rdir = Path(td) / "eval_runs" / "00_test"
                bdir.mkdir()
                rdir.mkdir(parents=True)
                elf_bytes = b"\x7fELF-mock-p95-" + pol.encode()
                (bdir / "ace-p94-gem5").write_bytes(elf_bytes)
                elf_sha = hashlib.sha256(elf_bytes).hexdigest()
                (bdir / "compiler_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
                (bdir / "unified_compiler_receipt.json").write_text(json.dumps({
                    "compiler_plan_sha256": plan["sha256"],
                    "target_cache_policy": pol,
                    "selected_m64_ffn_kernel": m64_want,
                }), encoding="utf-8")
                (bdir / "p94_manifest.json").write_text(json.dumps({
                    "tp": 8, "ffn_tp": 8,
                    "gem5_sha256": elf_sha,
                    "compiler_plan_sha256": plan["sha256"],
                    "target_cache_policy": pol,
                    "selected_m64_ffn_kernel": m64_want,
                }), encoding="utf-8")

                se_args = [
                    "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
                    "--num-cores", "9", "--private-l2",
                    "--pim-window-base", str(18 << 30), "--pim-window-bytes", str(14 << 30),
                ]
                if pol == "streaming_bypass_brrip":
                    se_args.append("--l2-hint-brrip")
                self.assertTrue(verify_p95_launch_args(bdir, se_args)["launch_args_verified"])
                with self.assertRaises(ValueError):
                    verify_p95_launch_args(bdir, [*se_args, "--pim-rank-stagger"])

                recorded = dict(index=0, name="test", guest="/old/ace-p94-gem5",
                                guest_args=["cross_qos0"], guest_sha256=elf_sha)
                case_path = Path(td) / "eval_cases.json"
                case_path.write_text(json.dumps([recorded]), encoding="utf-8")
                (rdir / "summary.json").write_text(json.dumps({
                    "guest_args": ["cross_qos0"],
                    "addressed_pim": True, "num_cores": 9, "private_l2": True,
                    "placement": "shared_ddr",
                    "pim_window_pa": 18 << 30, "pim_window_bytes": 14 << 30,
                }), encoding="utf-8")
                ini_lines = ["[board.process]", "executable=/old/ace-p94-gem5",
                             "cmd=/old/ace-p94-gem5 cross_qos0",
                             "[board.cache_hierarchy.pim_doorbell]", "type=AcePimDoorbell"]
                for ch in range(4):
                    ini_lines += [
                        f"[board.memory.mem_ctrl{ch}.dram]",
                        "ranks_per_channel=2", "pim_rank_stagger=false", "pim_host_turn_window=0",
                    ]
                for cid in range(9):
                    ini_lines += [
                        f"[board.cache_hierarchy.l2caches{cid}]", "size=524288", "assoc=16",
                        f"[board.cache_hierarchy.l2caches{cid}.replacement_policy]",
                        f"type={rp_type}",
                        f"streaming_paddr_base={18 << 30}",
                        f"streaming_paddr_size={14 << 30}",
                        "hit_priority=false",
                    ]
                (rdir / "config.ini").write_text("\n".join(ini_lines) + "\n", encoding="utf-8")
                (rdir / "guest.bin").write_text(
                    "ACE_TP_JSON " + json.dumps({
                        "tp": 8, "ffn_tp": 8, "tp8_single_read": 1, "raw_mode": "cross_qos0",
                        "target_cache_policy": pol, "selected_m64_ffn": m64_want,
                    }) + "\n",
                    encoding="utf-8",
                )
                res = verify_p95_gem5_run(bdir, rdir)
                self.assertTrue(res["match"])
                self.assertEqual(res["m64"], m64_want)

                for change in (dict(guest_sha256="0" * 64), dict(guest_args=["cross_dyn"]),
                               dict(guest="/other/ace-p94-gem5")):
                    case_path.write_text(json.dumps([dict(recorded, **change)]), encoding="utf-8")
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        verify_p95_gem5_run(bdir, rdir)
                case_path.write_text(json.dumps([recorded]), encoding="utf-8")

                # Tampering with cache replacement policy in config.ini MUST fail!
                bad_rp = "LRURP" if rp_type == "BRRIPRP" else "BRRIPRP"
                (rdir / "config.ini").write_text(
                    (rdir / "config.ini").read_text(encoding="utf-8").replace(
                        f"type={rp_type}", f"type={bad_rp}", 1
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    verify_p95_gem5_run(bdir, rdir)


if __name__ == "__main__":
    unittest.main()
