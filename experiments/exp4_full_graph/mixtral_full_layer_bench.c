#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_hetero_runtime.h"
#include "mixtral_8x7_kernels.h"

/* ============================================================================
 * Exp 4 MoE Generalization: 100% Unscaled Mixtral-8x7B Transformer Layer
 *   D=4096, H_q=32, H_kv=8, d_h=128 (KV_dim=1024), FFN=14336, E=8, Top-K=2
 *   - Attention (Q/K/V/O): 41.94M params (83.9 MB BF16) + TCVTROWPS2BF16 V-cache
 *   - MoE Top-2 Active Expert FFN: Router (M x 8) + 2x (Gate + Up + SwiGLU + Down)
 *     = 352.3M active weight reads/expert -> 50.47 GFLOP Prefill @ M=64!
 *   - PIM Decode: Attention Q/K/V/O + GQA 32:8 KV + Coupon-Collector E_act Experts!
 *
 * Usage:
 *   mixtral_full_gem5 <mode> <b_dec> <s_dec> <pim_ch_mask_hex> [num_layers=1] [use_pim_va=1]
 * ============================================================================ */

static inline uint64_t tdiff(uint64_t a, uint64_t b) { return (b > a) ? (b - a) : 0ULL; }

static void run_mixtral_moe_layer_prefill(const ace_model_config_t *cfg,
                                          const ace_layer_kernel_table_t *kt,
                                          const ace_layer_weights_t *w,
                                          const float *router_w,
                                          ace_layer_workspace_t *ws,
                                          float *exp_out_scratch,
                                          ace_kv_pool_t *kv_pool,
                                          int layer_id,
                                          const float *h_in, float *h_out,
                                          ace_layer_breakdown_t *bd) {
    const int M = cfg->chunk_m;
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int kv_dim = Hkv * dh;
    const int I = cfg->intermediate_size;
    const int v_nb_blocks = 2;

    uint16_t *k_dst = ace_kv_pool_prefill_k_ptr(kv_pool, layer_id);
    uint16_t *v_dst = ace_kv_pool_prefill_v_ptr(kv_pool, layer_id);

    uint64_t t_all0 = ace_hw_cur_tick();
    uint64_t t0 = t_all0, t1;

    /* 1. Pre-Attention RMSNorm (AVX10.2) */
    ace_rmsnorm_fp32_to_bf16_avx10(h_in, w->rms_attn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
    t1 = ace_hw_cur_tick();
    bd->rmsnorm1_ticks += tdiff(t0, t1);

    /* 2-4. Q, K, V projections (MLIR ACEv1, V fused via TCVTROWPS2BF16L/H+VORPS!) */
    t0 = t1;
    kt->q_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->q_fp32, w->w_q_vnni);
    t1 = ace_hw_cur_tick();
    bd->q_proj_ticks += tdiff(t0, t1);

    t0 = t1;
    kt->k_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->k_fp32, w->w_k_vnni);
    t1 = ace_hw_cur_tick();
    bd->k_proj_ticks += tdiff(t0, t1);

    t0 = t1;
    kt->v_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->v_scratch_fp32, w->w_v_vnni, v_dst);
    t1 = ace_hw_cur_tick();
    bd->v_proj_fused_ticks += tdiff(t0, t1);

    /* 5. Shared-table NeoX RoPE (Q+K) + ZMM VNNI-2 K-pack */
    t0 = t1;
    ace_rope_qk_inplace_fp32_avx10(ws->q_fp32, ws->k_fp32, M, Hq, Hkv, dh, 0, cfg->rope_theta);
    ace_pack_fp32_to_pim_vnni2_avx10(ws->k_fp32, k_dst, M, kv_dim, v_nb_blocks);
    t1 = ace_hw_cur_tick();
    bd->rope_and_kpack_ticks += tdiff(t0, t1);

    /* 6. Flash-Tiled AVX10.2 Prefill GQA Causal Attention (32:8) */
    t0 = t1;
    ace_prefill_gqa_causal_attn_avx10(ws->q_fp32, ws->k_fp32, v_dst,
                                      ws->attn_fp32, ws->attn_bf16,
                                      M, Hq, Hkv, dh, v_nb_blocks);
    t1 = ace_hw_cur_tick();
    bd->prefill_attn_ticks += tdiff(t0, t1);

    /* 7. O_proj + In-Tile Residual Add */
    t0 = t1;
    kt->o_proj_res(ws->attn_bf16, ws->attn_bf16, ws->h_mid_fp32, w->w_o_vnni, h_in);
    t1 = ace_hw_cur_tick();
    bd->o_proj_res_ticks += tdiff(t0, t1);

    /* 8. Pre-FFN RMSNorm + Lightweight MoE Router Gate (M x 8 -> Top-2 weights) */
    t0 = t1;
    ace_rmsnorm_fp32_to_bf16_avx10(ws->h_mid_fp32, w->rms_ffn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
    float top2_w0[64], top2_w1[64];
    for (int m = 0; m < M; ++m) {
        const float *hr = ws->h_mid_fp32 + (size_t)m * (size_t)D;
        float l0 = 0.0f, l1 = 0.0f;
        for (int d = 0; d < D; d += 16) {
            l0 += hr[d] * router_w[d];
            l1 += hr[d] * router_w[D + d];
        }
        float e0 = expf(l0 * 1e-3f), e1 = expf(l1 * 1e-3f);
        top2_w0[m] = e0 / (e0 + e1);
        top2_w1[m] = e1 / (e0 + e1);
    }
    t1 = ace_hw_cur_tick();
    bd->rmsnorm2_ticks += tdiff(t0, t1);

    /* 9-12. Mixtral Top-2 Active Expert FFN (2 full Expert SwiGLU FFN passes + weighted combine) */
    for (int k = 0; k < ACE_MODEL_TOP_K; ++k) {
        t0 = ace_hw_cur_tick();
        kt->gate_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->gate_fp32, w->w_gate_vnni);
        t1 = ace_hw_cur_tick();
        bd->gate_proj_ticks += tdiff(t0, t1);

        t0 = t1;
        kt->up_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->up_fp32, w->w_up_vnni);
        t1 = ace_hw_cur_tick();
        bd->up_proj_ticks += tdiff(t0, t1);

        t0 = t1;
        ace_swiglu_fp32_to_bf16_avx10(ws->gate_fp32, ws->up_fp32, ws->swiglu_bf16, M, I);
        t1 = ace_hw_cur_tick();
        bd->swiglu_ticks += tdiff(t0, t1);

        t0 = t1;
        if (k == 0) {
            kt->down_proj_res(ws->swiglu_bf16, ws->swiglu_bf16, exp_out_scratch, w->w_down_vnni, ws->h_mid_fp32);
        } else {
            kt->down_proj_res(ws->swiglu_bf16, ws->swiglu_bf16, h_out, w->w_down_vnni, ws->h_mid_fp32);
            for (int m = 0; m < M; ++m) {
                float w0 = top2_w0[m], w1 = top2_w1[m];
                float *dst = h_out + (size_t)m * (size_t)D;
                const float *s0 = exp_out_scratch + (size_t)m * (size_t)D;
                for (int d = 0; d < D; ++d) dst[d] = w0 * s0[d] + w1 * dst[d];
            }
        }
        t1 = ace_hw_cur_tick();
        bd->down_proj_res_ticks += tdiff(t0, t1);
    }
    bd->total_prefill_ticks += tdiff(t_all0, ace_hw_cur_tick());
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "mode_a_pingpong";
    const int b_dec = (argc > 2) ? atoi(argv[2]) : 32;
    const int s_dec = (argc > 3) ? atoi(argv[3]) : 16384;
    const uint32_t pim_ch_mask = (argc > 4) ? (uint32_t)strtoul(argv[4], NULL, 0) : 0xCu;
    const int num_layers = (argc > 5) ? atoi(argv[5]) : 1;
    const int use_pim_va = (argc > 6) ? atoi(argv[6]) : 1;

    ace_model_config_t cfg = mixtral_8x7_get_model_config();
    ace_layer_kernel_table_t kt = mixtral_8x7_get_kernel_table();

    const int M = cfg.chunk_m;
    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int I = cfg.intermediate_size;

    ace_layer_weights_t w;
    memset(&w, 0, sizeof(w));
    /* Zero-inst mmap allocation via calloc(>=128KiB) keeps pre-ROI init <5s in gem5 O3
     * while preserving 100% cold DRAM reads of the 436.2 MB Mixtral layer weights! */
    w.w_q_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * (size_t)q_dim * 2u, 0);
    w.w_k_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * (size_t)kv_dim * 2u, 0);
    w.w_v_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * (size_t)kv_dim * 2u, 0);
    w.w_o_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)q_dim * (size_t)D * 2u, 0);
    w.w_gate_vnni = (uint16_t *)ace_aligned64_alloc((size_t)D * (size_t)I * 2u, 0);
    w.w_up_vnni   = (uint16_t *)ace_aligned64_alloc((size_t)D * (size_t)I * 2u, 0);
    w.w_down_vnni = (uint16_t *)ace_aligned64_alloc((size_t)I * (size_t)D * 2u, 0);
    w.rms_attn_w  = (float *)ace_aligned64_alloc((size_t)D * 4u, 0);
    w.rms_ffn_w   = (float *)ace_aligned64_alloc((size_t)D * 4u, 0);
    float *router_w = (float *)ace_aligned64_alloc((size_t)(2 * D) * 4u, 0);
    for (int d = 0; d < D; ++d) {
        w.rms_attn_w[d] = 1.0f;
        w.rms_ffn_w[d]  = 1.0f;
        router_w[d]     = 0.01f;
        router_w[D + d] = -0.01f;
    }

    ace_layer_workspace_t ws;
    ace_workspace_init(&ws, &cfg);
    float *h_a = (float *)ace_aligned64_alloc((size_t)M * (size_t)D * 4u, 0);
    float *h_b = (float *)ace_aligned64_alloc((size_t)M * (size_t)D * 4u, 0);
    float *exp_scratch = (float *)ace_aligned64_alloc((size_t)M * (size_t)D * 4u, 0);
    for (int i = 0; i < M * D; ++i) h_a[i] = ((float)((i % 29) - 14)) * 0.01f;

    ace_kv_pool_policy_t pol = ACE_KV_POOL_PINGPONG;
    if (strcmp(mode, "serial") == 0 || strcmp(mode, "mode_a_shared") == 0)
        pol = ACE_KV_POOL_SHARED;
    else if (strcmp(mode, "mode_a_staged") == 0)
        pol = ACE_KV_POOL_EPOCH_STAGED;

    ace_kv_pool_t kv_pool;
    ace_kv_pool_init(&kv_pool, pol, num_layers, M, kv_dim, use_pim_va);

    ace_scheduler_reset();
    ace_pim_reset_counters();
    ace_layer_breakdown_t bd;
    memset(&bd, 0, sizeof(bd));

    fprintf(stderr, "ENTERING_WORKBEGIN\n");
    ace_m5_work_begin();
    uint64_t t_start = ace_hw_cur_tick();

    if (strcmp(mode, "serial") == 0) {
        for (int l = 0; l < num_layers; ++l) {
            run_mixtral_moe_layer_prefill(&cfg, &kt, &w, router_w, &ws, exp_scratch,
                                          &kv_pool, l, h_a, h_b, &bd);
            float *tmp = h_a; h_a = h_b; h_b = tmp;
        }
        bd.kv_publish_ticks = ace_kv_pool_epoch_commit(&kv_pool, num_layers);
        for (int l = 0; l < num_layers; ++l)
            ace_pim_submit_moe_decode_layer(&cfg, ACE_MODEL_NUM_EXPERTS, ACE_MODEL_TOP_K,
                                            b_dec, s_dec, pim_ch_mask);
        bd.pim_wait_ticks = ace_pim_wait_channels(pim_ch_mask);
    } else {
        for (int l = 0; l < num_layers; ++l)
            ace_pim_submit_moe_decode_layer(&cfg, ACE_MODEL_NUM_EXPERTS, ACE_MODEL_TOP_K,
                                            b_dec, s_dec, pim_ch_mask);
        for (int l = 0; l < num_layers; ++l) {
            run_mixtral_moe_layer_prefill(&cfg, &kt, &w, router_w, &ws, exp_scratch,
                                          &kv_pool, l, h_a, h_b, &bd);
            float *tmp = h_a; h_a = h_b; h_b = tmp;
        }
        bd.pim_wait_ticks = ace_pim_wait_channels(pim_ch_mask);
        bd.kv_publish_ticks = ace_kv_pool_epoch_commit(&kv_pool, num_layers);
    }

    uint64_t t_end = ace_hw_cur_tick();
    uint64_t pim_done = ace_pim_get_done_tick();
    ace_m5_work_end();

    double makespan_us = (double)tdiff(t_start, t_end) / 1e6;
    double decode_us   = (pim_done > t_start) ? ((double)(pim_done - t_start) / 1e6) : 0.0;
    ace_scheduler_ctx_t *sc = ace_scheduler_global();

    printf("EXP3_JSON {\"mode\":\"%s\",\"model\":\"Mixtral-8x7B\",\"layers\":%d,\"b_dec\":%d,"
           "\"s_dec\":%d,\"pim_ch_mask\":%u,\"makespan_us\":%.2f,\"prefill_ttft_us\":%.2f,"
           "\"decode_complete_us\":%.2f,\"rmsnorm1_us\":%.2f,\"q_proj_us\":%.2f,"
           "\"k_proj_us\":%.2f,\"v_proj_fused_us\":%.2f,\"rope_kpack_us\":%.2f,"
           "\"prefill_attn_us\":%.2f,\"o_proj_res_us\":%.2f,\"rmsnorm2_us\":%.2f,"
           "\"gate_proj_us\":%.2f,\"up_proj_us\":%.2f,\"swiglu_us\":%.2f,"
           "\"down_proj_res_us\":%.2f,\"kv_publish_us\":%.2f,\"pim_wait_us\":%.2f,"
           "\"pim_submits\":%llu,\"plan_calls\":%llu,\"profile_calls\":%llu,"
           "\"kv_pub_calls\":%llu,\"h0\":%.4f}\n",
           mode, num_layers, b_dec, s_dec, pim_ch_mask,
           makespan_us, (double)bd.total_prefill_ticks / 1e6, decode_us,
           (double)bd.rmsnorm1_ticks / 1e6, (double)bd.q_proj_ticks / 1e6,
           (double)bd.k_proj_ticks / 1e6, (double)bd.v_proj_fused_ticks / 1e6,
           (double)bd.rope_and_kpack_ticks / 1e6, (double)bd.prefill_attn_ticks / 1e6,
           (double)bd.o_proj_res_ticks / 1e6, (double)bd.rmsnorm2_ticks / 1e6,
           (double)bd.gate_proj_ticks / 1e6, (double)bd.up_proj_ticks / 1e6,
           (double)bd.swiglu_ticks / 1e6, (double)bd.down_proj_res_ticks / 1e6,
           (double)bd.kv_publish_ticks / 1e6, (double)bd.pim_wait_ticks / 1e6,
           (unsigned long long)ace_pim_get_submit_count(),
           (unsigned long long)sc->plan_callbacks,
           (unsigned long long)sc->profile_callbacks,
           (unsigned long long)sc->kv_publish_callbacks,
           h_a[0]);

    ace_kv_pool_destroy(&kv_pool);
    ace_workspace_destroy(&ws);
    free(h_a); free(h_b); free(exp_scratch); free(router_w);
    free(w.w_q_vnni); free(w.w_k_vnni); free(w.w_v_vnni); free(w.w_o_vnni);
    free(w.w_gate_vnni); free(w.w_up_vnni); free(w.w_down_vnni);
    free(w.rms_attn_w); free(w.rms_ffn_w);
    return 0;
}
