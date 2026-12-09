#include "ace/Runtime/ace_hetero_runtime.h"

#include <stdlib.h>
#include <string.h>

void ace_workspace_init(ace_layer_workspace_t *ws, const ace_model_config_t *cfg) {
    const size_t M = (size_t)cfg->chunk_m;
    const size_t D = (size_t)cfg->hidden_size;
    const size_t q_dim = (size_t)(cfg->num_q_heads * cfg->head_dim);
    const size_t kv_dim = (size_t)(cfg->num_kv_heads * cfg->head_dim);
    const size_t I = (size_t)cfg->intermediate_size;

    ws->x_norm_bf16    = (uint16_t *)ace_aligned64_alloc(M * D * sizeof(uint16_t), 0);
    ws->q_fp32         = (float    *)ace_aligned64_alloc(M * q_dim * sizeof(float), 0);
    ws->k_fp32         = (float    *)ace_aligned64_alloc(M * kv_dim * sizeof(float), 0);
    ws->v_scratch_fp32 = (float    *)ace_aligned64_alloc(M * kv_dim * sizeof(float), 0);
    ws->attn_fp32      = (float    *)ace_aligned64_alloc(M * q_dim * sizeof(float), 0);
    ws->attn_bf16      = (uint16_t *)ace_aligned64_alloc(M * q_dim * sizeof(uint16_t), 0);
    ws->h_mid_fp32     = (float    *)ace_aligned64_alloc(M * D * sizeof(float), 0);
    ws->gate_fp32      = (float    *)ace_aligned64_alloc(M * I * sizeof(float), 0);
    ws->up_fp32        = (float    *)ace_aligned64_alloc(M * I * sizeof(float), 0);
    ws->swiglu_bf16    = (uint16_t *)ace_aligned64_alloc(M * I * sizeof(uint16_t), 0);
}

void ace_workspace_destroy(ace_layer_workspace_t *ws) {
    free(ws->x_norm_bf16);
    free(ws->q_fp32);
    free(ws->k_fp32);
    free(ws->v_scratch_fp32);
    free(ws->attn_fp32);
    free(ws->attn_bf16);
    free(ws->h_mid_fp32);
    free(ws->gate_fp32);
    free(ws->up_fp32);
    free(ws->swiglu_bf16);
    memset(ws, 0, sizeof(*ws));
}

static inline uint64_t tick_diff(uint64_t a, uint64_t b) { return (b > a) ? (b - a) : 0ULL; }

void ace_run_transformer_layer_prefill(const ace_model_config_t *cfg,
                                       const ace_layer_kernel_table_t *kt,
                                       const ace_layer_weights_t *w,
                                       ace_layer_workspace_t *ws,
                                       ace_kv_pool_t *kv_pool,
                                       int layer_id, int pos_offset,
                                       const float *h_in_fp32, float *h_out_fp32,
                                       ace_layer_breakdown_t *bd) {
    const int M = cfg->chunk_m;
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int kv_dim = Hkv * dh;
    const int I = cfg->intermediate_size;
    const int v_nb_blocks = (M % 64 == 0) ? 2 : 4;

    uint16_t *k_dst = ace_kv_pool_prefill_k_ptr(kv_pool, layer_id);
    uint16_t *v_dst = ace_kv_pool_prefill_v_ptr(kv_pool, layer_id);

    uint64_t t_all0 = ace_hw_cur_tick();
    uint64_t t0, t1;

    /* 1. Pre-Attention RMSNorm (FP32 -> BF16) */
    t0 = ace_hw_cur_tick();
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(h_in_fp32, w->rms_attn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(h_in_fp32, w->rms_attn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->rmsnorm1_ticks += tick_diff(t0, t1);

    /* 2. Q_proj (MLIR-compiled ACEv1 + fused Q bias) */
    t0 = t1;
    if (cfg->has_qkv_bias && kt->q_proj_bias)
        kt->q_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->q_fp32, w->w_q_vnni, w->b_q);
    else
        kt->q_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->q_fp32, w->w_q_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->q_proj_ticks += tick_diff(t0, t1);

    /* 3. K_proj (MLIR-compiled ACEv1 + fused K bias -> FP32 for exact RoPE) */
    t0 = t1;
    if (cfg->has_qkv_bias && kt->k_proj_bias)
        kt->k_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->k_fp32, w->w_k_vnni, w->b_k);
    else
        kt->k_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->k_fp32, w->w_k_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->k_proj_ticks += tick_diff(t0, t1);

    /* 4. V_proj (MLIR-compiled ACEv1 + fused V bias + TCVTROWPS2BF16L/H+VORPS -> PIM V-cache!) */
    t0 = t1;
    if (cfg->has_qkv_bias && kt->v_proj_bias)
        kt->v_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->v_scratch_fp32, w->w_v_vnni, w->b_v, v_dst);
    else
        kt->v_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->v_scratch_fp32, w->w_v_vnni, v_dst);
    t1 = ace_hw_cur_tick();
    if (bd) bd->v_proj_fused_ticks += tick_diff(t0, t1);

    /* 5. Exact NeoX RoPE on Q & K + pack rotated K into PIM-native VNNI-2 K-cache */
    t0 = t1;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rope_qk_inplace_fp32_avx10(ws->q_fp32, ws->k_fp32, M, Hq, Hkv, dh, pos_offset, cfg->rope_theta);
    ace_pack_fp32_to_pim_vnni2_avx10(ws->k_fp32, k_dst, M, kv_dim, v_nb_blocks);
#else
    ace_rope_inplace_fp32(ws->q_fp32, M, Hq, dh, pos_offset, cfg->rope_theta);
    ace_rope_inplace_fp32(ws->k_fp32, M, Hkv, dh, pos_offset, cfg->rope_theta);
    ace_pack_fp32_to_pim_vnni2(ws->k_fp32, k_dst, M, kv_dim, v_nb_blocks);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->rope_and_kpack_ticks += tick_diff(t0, t1);

    /* 6. Prefill GQA Causal Attention (reads fused V_pim directly!) */
    t0 = t1;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_prefill_gqa_causal_attn_avx10(ws->q_fp32, ws->k_fp32, v_dst,
                                      ws->attn_fp32, ws->attn_bf16,
                                      M, Hq, Hkv, dh, v_nb_blocks);
#else
    ace_prefill_gqa_causal_attn(ws->q_fp32, ws->k_fp32, v_dst,
                                ws->attn_fp32, ws->attn_bf16,
                                M, Hq, Hkv, dh, v_nb_blocks);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->prefill_attn_ticks += tick_diff(t0, t1);

    /* 7. O_proj + In-Tile Fused Residual Add (`H_mid = Attn @ W_o + H_in`) */
    t0 = t1;
    kt->o_proj_res(ws->attn_bf16, ws->attn_bf16, ws->h_mid_fp32, w->w_o_vnni, h_in_fp32);
    t1 = ace_hw_cur_tick();
    if (bd) bd->o_proj_res_ticks += tick_diff(t0, t1);

    /* 8. Pre-FFN RMSNorm */
    t0 = t1;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(ws->h_mid_fp32, w->rms_ffn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(ws->h_mid_fp32, w->rms_ffn_w, ws->x_norm_bf16, M, D, cfg->rms_norm_eps);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->rmsnorm2_ticks += tick_diff(t0, t1);

    /* 9. FFN Gate_proj (MLIR-compiled ACEv1) */
    t0 = t1;
    kt->gate_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->gate_fp32, w->w_gate_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->gate_proj_ticks += tick_diff(t0, t1);

    /* 10. FFN Up_proj (MLIR-compiled ACEv1) */
    t0 = t1;
    kt->up_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->up_fp32, w->w_up_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->up_proj_ticks += tick_diff(t0, t1);

    /* 11. SwiGLU (`SiLU(Gate) * Up -> BF16`) */
    t0 = t1;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_swiglu_fp32_to_bf16_avx10(ws->gate_fp32, ws->up_fp32, ws->swiglu_bf16, M, I);
#else
    ace_swiglu_fp32_to_bf16(ws->gate_fp32, ws->up_fp32, ws->swiglu_bf16, M, I);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->swiglu_ticks += tick_diff(t0, t1);

    /* 12. FFN Down_proj + In-Tile Fused Residual Add (`H_out = SwiGLU @ W_down + H_mid`) */
    t0 = t1;
    kt->down_proj_res(ws->swiglu_bf16, ws->swiglu_bf16, h_out_fp32, w->w_down_vnni, ws->h_mid_fp32);
    t1 = ace_hw_cur_tick();
    if (bd) {
        bd->down_proj_res_ticks += tick_diff(t0, t1);
        bd->total_prefill_ticks += tick_diff(t_all0, t1);
    }
}
