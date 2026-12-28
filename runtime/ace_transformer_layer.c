#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_tensor.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACE_EXECUTION_GRAPH
#include "ace/Runtime/ace_graph.h"
#define PREFILL_EVENT(op) do { if (ws->graph && ace_graph_node(ws->graph,ACE_G_P_##op)) abort(); } while (0)
#else
#define PREFILL_EVENT(op) ((void)0)
#endif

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

/* The projections run on padded tiles. Only valid rows enter KV and
 * softmax normalizes over all visible keys, including earlier chunks. */
static void prefix_attention(const ace_model_config_t *c, ace_layer_workspace_t *ws,
                             ace_prefill_prefix_t *p, int valid,
                             const uint16_t *k, const uint16_t *v) {
    const int dh = c->head_dim, hq = c->num_q_heads, hk = c->num_kv_heads;
    const int width = hk * dh, m = c->chunk_m;
    const float scale = 1.0f / sqrtf((float)dh);
    float *scores = malloc((size_t)(p->rows + valid) * sizeof(float));
    if (!scores) abort();
    memset(ws->attn_bf16, 0, (size_t)m * hq * dh * sizeof(uint16_t));
    for (int i = 0; i < valid; ++i) {
        int t = p->rows + i;
        for (int n = 0; n < width; ++n) {
            size_t src = ace_panel32_index(m, i, n);
            size_t dst = ace_panel32_index(p->capacity, t, n);
            p->k[dst] = k[src];
            p->v[dst] = v[src];
        }
    }
#ifdef ACE_ENABLE_AVX10_OPS
    if (ace_slice_causal_attn_avx10(ws->q_fp32, p->k, p->v, (unsigned)p->capacity,
                                    ws->attn_fp32, ws->attn_bf16, p->rows, NULL,
                                    valid, hq, hk, dh, scale)) {
        p->rows += valid;
        free(scores);
        return;
    }
#endif
    for (int i = 0; i < valid; ++i) {
        int t = p->rows + i;
        for (int h = 0; h < hq; ++h) {
            int col = (h / (hq / hk)) * dh;
            int q = (i * hq + h) * dh;
            float peak = -INFINITY;
            for (int j = 0; j <= t; ++j) {
#ifdef ACE_ENABLE_AVX10_OPS
                float dot = ace_dot_fp32_bf16_panel_avx10(ws->q_fp32 + q, p->k,
                                                          (unsigned)p->capacity,
                                                          (unsigned)j, (unsigned)col,
                                                          (unsigned)dh);
#else
                float dot = 0;
                for (int a = 0; a < dh; ++a) {
                    size_t ix = ace_panel32_index(p->capacity, j, col + a);
                    dot += ws->q_fp32[q + a] * ace_bf16_to_fp32(p->k[ix]);
                }
#endif
                scores[j] = dot * scale;
                if (scores[j] > peak) peak = scores[j];
            }
            float denom = 0;
            for (int j = 0; j <= t; ++j) {
                scores[j] = expf(scores[j] - peak);
                denom += scores[j];
            }
            float inv = 1.0f / denom;
#ifdef ACE_ENABLE_AVX10_OPS
            memset(ws->attn_fp32 + q, 0, (size_t)dh * sizeof(float));
            for (int j = 0; j <= t; ++j)
                ace_axpy_bf16_panel_avx10(ws->attn_fp32 + q, scores[j] * inv, p->v,
                                          (unsigned)p->capacity, (unsigned)j,
                                          (unsigned)col, (unsigned)dh);
            for (int a = 0; a < dh; ++a)
                ws->attn_bf16[q + a] = ace_fp32_to_bf16_rne(ws->attn_fp32[q + a]);
#else
            for (int a = 0; a < dh; ++a) {
                float sum = 0;
                for (int j = 0; j <= t; ++j) {
                    size_t ix = ace_panel32_index(p->capacity, j, col + a);
                    sum += (scores[j] * inv) * ace_bf16_to_fp32(p->v[ix]);
                }
                ws->attn_fp32[q + a] = sum;
                ws->attn_bf16[q + a] = ace_fp32_to_bf16_rne(sum);
            }
#endif
        }
    }
    p->rows += valid;
    free(scores);
}

static inline void advance_decode(ace_prefill_prefix_t *p, int projection) {
    if (p && p->advance) {
#if ACE_ASYNC_RING
        ace_ring_prefill_window(0);
#endif
        p->advance(p->state, projection);
#if ACE_ASYNC_RING
        ace_ring_prefill_window(1);
#endif
    }
}

void ace_run_transformer_layer_chunk(const ace_model_config_t *cfg,
                                       const ace_layer_kernel_table_t *kt,
                                       const ace_layer_weights_t *w,
                                       ace_layer_workspace_t *ws,
                                       ace_kv_pool_t *kv_pool,
                                       int layer_id, int pos_offset,
                                       const float *h_in_fp32, float *h_out_fp32,
                                       ace_layer_breakdown_t *bd,
                                       ace_prefill_prefix_t *prefix, int valid) {
    const int M = cfg->chunk_m;
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int kv_dim = Hkv * dh;
    const int I = cfg->intermediate_size;
    const int v_nb_blocks = prefix ? 2 : ((M % 64 == 0) ? 2 : 4);
    if (prefix && ((M != 64 && M != 32 && M != 16) || valid <= 0 || valid > M || !prefix->k ||
                   !prefix->v || prefix->capacity % 2 || pos_offset < 0 ||
                   prefix->rows != pos_offset || prefix->capacity < valid ||
                   prefix->capacity - valid < pos_offset || kv_dim % 32 ||
                   Hkv <= 0 || Hq < Hkv || Hq % Hkv)) abort();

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
    PREFILL_EVENT(RMS);
    advance_decode(prefix, ACE_Q);
    if (cfg->has_qkv_bias && kt->q_proj_bias)
        kt->q_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->q_fp32, w->w_q_vnni, w->b_q);
    else
        kt->q_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->q_fp32, w->w_q_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->q_proj_ticks += tick_diff(t0, t1);

    /* 3. K_proj (MLIR-compiled ACEv1 + fused K bias -> FP32 for exact RoPE) */
    t0 = t1;
    PREFILL_EVENT(Q);
    advance_decode(prefix, ACE_K);
    if (cfg->has_qkv_bias && kt->k_proj_bias)
        kt->k_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->k_fp32, w->w_k_vnni, w->b_k);
    else
        kt->k_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->k_fp32, w->w_k_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->k_proj_ticks += tick_diff(t0, t1);

    /* 4. V_proj (MLIR-compiled ACEv1 + fused V bias + TCVTROWPS2BF16L/H+VORPS -> PIM V-cache!) */
    t0 = t1;
    PREFILL_EVENT(K);
    advance_decode(prefix, ACE_V);
    if (cfg->has_qkv_bias && kt->v_proj_bias)
        kt->v_proj_bias(ws->x_norm_bf16, ws->x_norm_bf16, ws->v_scratch_fp32, w->w_v_vnni, w->b_v, v_dst);
    else
        kt->v_proj_nobias(ws->x_norm_bf16, ws->x_norm_bf16, ws->v_scratch_fp32, w->w_v_vnni, v_dst);
    t1 = ace_hw_cur_tick();
    if (bd) bd->v_proj_fused_ticks += tick_diff(t0, t1);

    /* 5. Exact NeoX RoPE on Q & K + pack rotated K into PIM-native VNNI-2 K-cache */
    PREFILL_EVENT(V);
    t0 = t1;
#ifdef ACE_ENABLE_AVX10_OPS
    /* Retain exact FP64-RNE RoPE trig to match NumPy/Transformers oracle;
     * vectorize K VNNI-2 packing with AVX-512/AVX10.2. */
    ace_rope_inplace_fp32(ws->q_fp32, M, Hq, dh, pos_offset, cfg->rope_theta);
    ace_rope_inplace_fp32(ws->k_fp32, M, Hkv, dh, pos_offset, cfg->rope_theta);
    PREFILL_EVENT(ROPE);
    ace_pack_fp32_to_pim_vnni2_avx10(ws->k_fp32, k_dst, M, kv_dim, v_nb_blocks);
#else
    ace_rope_inplace_fp32(ws->q_fp32, M, Hq, dh, pos_offset, cfg->rope_theta);
    ace_rope_inplace_fp32(ws->k_fp32, M, Hkv, dh, pos_offset, cfg->rope_theta);
    PREFILL_EVENT(ROPE);
    ace_pack_fp32_to_pim_vnni2(ws->k_fp32, k_dst, M, kv_dim, v_nb_blocks);
#endif
    t1 = ace_hw_cur_tick();
    if (bd) bd->rope_and_kpack_ticks += tick_diff(t0, t1);

    /* 6. Prefill GQA Causal Attention (reads fused V_pim directly!) */
    PREFILL_EVENT(KPACK);
    t0 = t1;
    if (prefix) {
        prefix_attention(cfg, ws, prefix, valid, k_dst, v_dst);
    } else {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_prefill_gqa_causal_attn_avx10(ws->q_fp32, ws->k_fp32, v_dst,
                                      ws->attn_fp32, ws->attn_bf16,
                                      M, Hq, Hkv, dh, v_nb_blocks);
#else
    ace_prefill_gqa_causal_attn(ws->q_fp32, ws->k_fp32, v_dst,
                                ws->attn_fp32, ws->attn_bf16,
                                M, Hq, Hkv, dh, v_nb_blocks);
#endif
    }
    t1 = ace_hw_cur_tick();
    if (bd) bd->prefill_attn_ticks += tick_diff(t0, t1);

    /* 7. O_proj + In-Tile Fused Residual Add (`H_mid = Attn @ W_o + H_in`) */
    t0 = t1;
    PREFILL_EVENT(ATTN);
    advance_decode(prefix, ACE_O);
    kt->o_proj_res(ws->attn_bf16, ws->attn_bf16, ws->h_mid_fp32, w->w_o_vnni, h_in_fp32);
    PREFILL_EVENT(O);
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
    PREFILL_EVENT(FFN_NORM);
    advance_decode(prefix, ACE_GATE);
    kt->gate_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->gate_fp32, w->w_gate_vnni);
    t1 = ace_hw_cur_tick();
    if (bd) bd->gate_proj_ticks += tick_diff(t0, t1);

    /* 10. FFN Up_proj (MLIR-compiled ACEv1) */
    t0 = t1;
    PREFILL_EVENT(GATE);
    advance_decode(prefix, ACE_UP);
    kt->up_proj(ws->x_norm_bf16, ws->x_norm_bf16, ws->up_fp32, w->w_up_vnni);
    PREFILL_EVENT(UP);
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
    PREFILL_EVENT(SWIGLU);
    advance_decode(prefix, ACE_DOWN);
    kt->down_proj_res(ws->swiglu_bf16, ws->swiglu_bf16, h_out_fp32, w->w_down_vnni, ws->h_mid_fp32);
    PREFILL_EVENT(DOWN);
    advance_decode(prefix, ACE_FINISH);
    t1 = ace_hw_cur_tick();
    if (bd) {
        bd->down_proj_res_ticks += tick_diff(t0, t1);
        bd->total_prefill_ticks += tick_diff(t_all0, t1);
    }
}

void ace_run_transformer_layer_prefill(const ace_model_config_t *cfg,
                                       const ace_layer_kernel_table_t *kt,
                                       const ace_layer_weights_t *w,
                                       ace_layer_workspace_t *ws,
                                       ace_kv_pool_t *kv_pool,
                                       int layer_id, int pos_offset,
                                       const float *h_in, float *h_out,
                                       ace_layer_breakdown_t *bd) {
    ace_run_transformer_layer_chunk(cfg, kt, w, ws, kv_pool, layer_id, pos_offset,
                                    h_in, h_out, bd, NULL, cfg->chunk_m);
}

void ace_prefill_slice_phase_a(const ace_model_config_t *sub_cfg,
                               const ace_layer_kernel_table_t *sub_kt,
                               const ace_layer_weights_t *w,
                               ace_layer_workspace_t *ws,
                               ace_prefill_prefix_t *prefix,
                               int pos_offset, int r0, int local_valid,
                               const float *h_in_fp32,
                               uint16_t *k_local, uint16_t *v_local,
                               int emit_events) {
    const int M = sub_cfg->chunk_m;
    const int D = sub_cfg->hidden_size;
    const int kv_dim = sub_cfg->num_kv_heads * sub_cfg->head_dim;

    const float *h_in_s = h_in_fp32 + (size_t)r0 * D;
    uint16_t *x_norm_s = ws->x_norm_bf16 + (size_t)r0 * D;

#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(h_in_s, w->rms_attn_w, x_norm_s, M, D, sub_cfg->rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(h_in_s, w->rms_attn_w, x_norm_s, M, D, sub_cfg->rms_norm_eps);
#endif
    if (emit_events) PREFILL_EVENT(RMS);

    ace_layer_workspace_t slice = *ws;
    slice.x_norm_bf16 = x_norm_s;
    slice.q_fp32 += (size_t)r0 * D;
    slice.k_fp32 += (size_t)r0 * kv_dim;
    slice.v_scratch_fp32 += (size_t)r0 * kv_dim;
    ace_slice_qkv(sub_cfg, sub_kt, w, &slice, prefix, pos_offset + r0,
                  local_valid, k_local, v_local, emit_events);
}

static void add_bias_rows_fp32(float *dst, const float *bias, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float *row = dst + (size_t)r * cols;
        for (int j = 0; j < cols; ++j)
            row[j] += bias[j];
    }
}

void ace_slice_qkv_tensor(const ace_model_config_t *sub_cfg, const ace_tensor_kernels_t *tk,
                          const ace_layer_weights_t *w, ace_layer_workspace_t *ws,
                          ace_prefill_prefix_t *prefix, int pos_offset, int local_valid,
                          uint16_t *k_local, uint16_t *v_local, int emit_events) {
    const ace_layer_kernel_table_t *sub_kt = &tk->projections;
    const int M = sub_cfg->chunk_m;
    const int Hq = sub_cfg->num_q_heads;
    const int Hkv = sub_cfg->num_kv_heads;
    const int dh = sub_cfg->head_dim;
    const int q_dim = Hq * dh;
    const int kv_dim = Hkv * dh;
    uint16_t *x_norm_s = ws->x_norm_bf16;
    float *q_s = ws->q_fp32;
    float *k_s = ws->k_fp32;
    float *v_scr_s = ws->v_scratch_fp32;

    if (sub_cfg->has_qkv_bias && tk->qkv_fused_bias) {
        tk->qkv_fused_bias(x_norm_s,
                           q_s, w->w_q_vnni, w->b_q,
                           k_s, w->w_k_vnni, w->b_k,
                           v_scr_s, w->w_v_vnni, w->b_v, v_local);
        if (emit_events) { PREFILL_EVENT(Q); PREFILL_EVENT(K); PREFILL_EVENT(V); }
    } else if (!sub_cfg->has_qkv_bias && tk->qkv_fused_nobias) {
        tk->qkv_fused_nobias(x_norm_s,
                             q_s, w->w_q_vnni,
                             k_s, w->w_k_vnni,
                             v_scr_s, w->w_v_vnni, v_local);
        if (emit_events) { PREFILL_EVENT(Q); PREFILL_EVENT(K); PREFILL_EVENT(V); }
    } else {
        if (sub_cfg->has_qkv_bias && sub_kt->q_proj_bias)
            sub_kt->q_proj_bias(x_norm_s, x_norm_s, q_s, w->w_q_vnni, w->b_q);
        else
            sub_kt->q_proj_nobias(x_norm_s, x_norm_s, q_s, w->w_q_vnni);
        if (emit_events) PREFILL_EVENT(Q);

        if (sub_cfg->has_qkv_bias && sub_kt->k_proj_bias)
            sub_kt->k_proj_bias(x_norm_s, x_norm_s, k_s, w->w_k_vnni, w->b_k);
        else
            sub_kt->k_proj_nobias(x_norm_s, x_norm_s, k_s, w->w_k_vnni);
        if (emit_events) PREFILL_EVENT(K);

        if (sub_cfg->has_qkv_bias && sub_kt->v_proj_bias)
            sub_kt->v_proj_bias(x_norm_s, x_norm_s, v_scr_s, w->w_v_vnni, w->b_v, v_local);
        else
            sub_kt->v_proj_nobias(x_norm_s, x_norm_s, v_scr_s, w->w_v_vnni, v_local);
        if (emit_events) PREFILL_EVENT(V);
    }

    if (tk->unfused_qkv_bias && sub_cfg->has_qkv_bias) {
        add_bias_rows_fp32(q_s, w->b_q, M, q_dim);
        add_bias_rows_fp32(k_s, w->b_k, M, kv_dim);
        add_bias_rows_fp32(v_scr_s, w->b_v, M, kv_dim);
    }
    if (tk->unfused_v_epilogue) {
#ifdef ACE_ENABLE_AVX10_OPS
        ace_pack_fp32_to_pim_vnni2_avx10(v_scr_s, v_local, M, kv_dim, 2);
#else
        ace_pack_fp32_to_pim_vnni2(v_scr_s, v_local, M, kv_dim, 2);
#endif
    }

    ace_rope_inplace_fp32(q_s, M, Hq, dh, pos_offset, sub_cfg->rope_theta);
    ace_rope_inplace_fp32(k_s, M, Hkv, dh, pos_offset, sub_cfg->rope_theta);
    if (emit_events) PREFILL_EVENT(ROPE);

#ifdef ACE_ENABLE_AVX10_OPS
    ace_pack_fp32_to_pim_vnni2_avx10(k_s, k_local, M, kv_dim, 2);
#else
    ace_pack_fp32_to_pim_vnni2(k_s, k_local, M, kv_dim, 2);
#endif
    if (emit_events) PREFILL_EVENT(KPACK);

    for (int i = 0; i < local_valid; ++i) {
        int t = pos_offset + i;
        for (int n = 0; n < kv_dim; ++n) {
            size_t src = ace_panel32_index(M, i, n);
            size_t dst = ace_panel32_index(prefix->capacity, t, n);
            prefix->k[dst] = k_local[src];
            prefix->v[dst] = v_local[src];
        }
    }
}

void ace_slice_qkv(const ace_model_config_t *sub_cfg, const ace_layer_kernel_table_t *sub_kt,
                   const ace_layer_weights_t *w, ace_layer_workspace_t *ws,
                   ace_prefill_prefix_t *prefix, int pos_offset, int local_valid,
                   uint16_t *k_local, uint16_t *v_local, int emit_events) {
    ace_tensor_kernels_t wrap = {.projections = *sub_kt};
    ace_slice_qkv_tensor(sub_cfg, &wrap, w, ws, prefix, pos_offset, local_valid,
                         k_local, v_local, emit_events);
    return;
#if 0

    ace_rope_inplace_fp32(q_s, M, Hq, dh, pos_offset, sub_cfg->rope_theta);
    ace_rope_inplace_fp32(k_s, M, Hkv, dh, pos_offset, sub_cfg->rope_theta);
    if (emit_events) PREFILL_EVENT(ROPE);

#ifdef ACE_ENABLE_AVX10_OPS
    ace_pack_fp32_to_pim_vnni2_avx10(k_s, k_local, M, kv_dim, 2);
#else
    ace_pack_fp32_to_pim_vnni2(k_s, k_local, M, kv_dim, 2);
#endif
    if (emit_events) PREFILL_EVENT(KPACK);

    /* Publish disjoint row-pairs directly into prefix->k and prefix->v before barrier. */
    for (int i = 0; i < local_valid; ++i) {
        int t = pos_offset + i;
        for (int n = 0; n < kv_dim; ++n) {
            size_t src = ace_panel32_index(M, i, n);
            size_t dst = ace_panel32_index(prefix->capacity, t, n);
            prefix->k[dst] = k_local[src];
            prefix->v[dst] = v_local[src];
        }
    }
#endif
}

static void attention_row(const ace_model_config_t *sub_cfg, ace_layer_workspace_t *ws,
                          const ace_prefill_prefix_t *prefix, int pos_offset, int i,
                          float scale, float *scores) {
    const int Hq = sub_cfg->num_q_heads;
    const int Hkv = sub_cfg->num_kv_heads;
    const int dh = sub_cfg->head_dim;
    const float *q_s = ws->q_fp32;
    float *attn_f_s = ws->attn_fp32;
    uint16_t *attn_b_s = ws->attn_bf16;
    int t = pos_offset + i;
    for (int h = 0; h < Hq; ++h) {
        int col = (h / (Hq / Hkv)) * dh;
        int q = (i * Hq + h) * dh;
        float peak = -INFINITY;
        for (int j = 0; j <= t; ++j) {
#ifdef ACE_ENABLE_AVX10_OPS
            float dot = ace_dot_fp32_bf16_panel_avx10(q_s + q, prefix->k,
                                                      (unsigned)prefix->capacity,
                                                      (unsigned)j, (unsigned)col,
                                                      (unsigned)dh);
#else
            float dot = 0.0f;
            for (int a = 0; a < dh; ++a) {
                size_t ix = ace_panel32_index(prefix->capacity, j, col + a);
                dot += q_s[q + a] * ace_bf16_to_fp32(prefix->k[ix]);
            }
#endif
            scores[j] = dot * scale;
            if (scores[j] > peak) peak = scores[j];
        }
        float denom = 0.0f;
        for (int j = 0; j <= t; ++j) {
            scores[j] = expf(scores[j] - peak);
            denom += scores[j];
        }
        float inv = 1.0f / denom;
#ifdef ACE_ENABLE_AVX10_OPS
        memset(attn_f_s + q, 0, (size_t)dh * sizeof(float));
        for (int j = 0; j <= t; ++j)
            ace_axpy_bf16_panel_avx10(attn_f_s + q, scores[j] * inv, prefix->v,
                                      (unsigned)prefix->capacity, (unsigned)j,
                                      (unsigned)col, (unsigned)dh);
        for (int a = 0; a < dh; ++a)
            attn_b_s[q + a] = ace_fp32_to_bf16_rne(attn_f_s[q + a]);
#else
        for (int a = 0; a < dh; ++a) {
            float sum = 0.0f;
            for (int j = 0; j <= t; ++j) {
                size_t ix = ace_panel32_index(prefix->capacity, j, col + a);
                sum += (scores[j] * inv) * ace_bf16_to_fp32(prefix->v[ix]);
            }
            attn_f_s[q + a] = sum;
            attn_b_s[q + a] = ace_fp32_to_bf16_rne(sum);
        }
#endif
    }
}

void ace_slice_attention(const ace_model_config_t *sub_cfg, ace_layer_workspace_t *ws,
                         const ace_prefill_prefix_t *prefix, int pos_offset,
                         int local_valid, float *scores, int emit_events) {
    const int M = sub_cfg->chunk_m;
    const int width = sub_cfg->num_q_heads * sub_cfg->head_dim;
    const float scale = 1.0f / sqrtf((float)sub_cfg->head_dim);
    memset(ws->attn_bf16, 0, (size_t)M * width * sizeof(uint16_t));
#ifdef ACE_ENABLE_AVX10_OPS
    if (ace_slice_causal_attn_avx10(ws->q_fp32, prefix->k, prefix->v,
                                    (unsigned)prefix->capacity, ws->attn_fp32,
                                    ws->attn_bf16, pos_offset, NULL, local_valid,
                                    sub_cfg->num_q_heads, sub_cfg->num_kv_heads,
                                    sub_cfg->head_dim, scale)) {
        if (emit_events) PREFILL_EVENT(ATTN);
        return;
    }
#endif
    for (int i = 0; i < local_valid; ++i)
        attention_row(sub_cfg, ws, prefix, pos_offset, i, scale, scores);
    if (emit_events) PREFILL_EVENT(ATTN);
}

void ace_msplit_attention(const ace_model_config_t *sub_cfg, ace_layer_workspace_t *ws,
                          const ace_prefill_prefix_t *prefix, int pos_offset, int valid,
                          int workers, int tid, float *scores, int zigzag) {
    const int M = sub_cfg->chunk_m;
    const int width = sub_cfg->num_q_heads * sub_cfg->head_dim;
    if (tid < 0 || tid >= workers || valid < 0 || valid > M * workers ||
        pos_offset < 0 || pos_offset > prefix->capacity - valid) abort();
    const int begin = tid * M, end = begin + M;
    const float scale = 1.0f / sqrtf((float)sub_cfg->head_dim);
    /* Each padding row belongs to its original contiguous owner. Never
     * clear a valid row here: paired rows can belong to another worker. */
    const int pad = valid > begin ? valid : begin;
    if (pad < end) {
        size_t offset = (size_t)pad * width;
        size_t count = (size_t)(end - pad) * width;
        memset(ws->attn_bf16 + offset, 0, count * sizeof(uint16_t));
        memset(ws->attn_fp32 + offset, 0, count * sizeof(float));
    }
#ifdef ACE_ENABLE_AVX10_OPS
    int row_ids[64];
    int n_rows = 0;
    if (zigzag) {
        for (int i = tid; i < (valid + 1) / 2 && n_rows + 2 <= 64; i += workers) {
            int other = valid - 1 - i;
            row_ids[n_rows++] = i;
            if (other != i) row_ids[n_rows++] = other;
        }
    } else {
        for (int i = begin; i < end && i < valid && n_rows < 64; ++i)
            row_ids[n_rows++] = i;
    }
    if (ace_slice_causal_attn_avx10(ws->q_fp32, prefix->k, prefix->v,
                                    (unsigned)prefix->capacity, ws->attn_fp32,
                                    ws->attn_bf16, pos_offset, row_ids, n_rows,
                                    sub_cfg->num_q_heads, sub_cfg->num_kv_heads,
                                    sub_cfg->head_dim, scale)) {
        if (tid == 0) PREFILL_EVENT(ATTN);
        return;
    }
#endif
    if (zigzag) {
        for (int i = tid; i < (valid + 1) / 2; i += workers) {
            int other = valid - 1 - i;
            attention_row(sub_cfg, ws, prefix, pos_offset, i, scale, scores);
            if (other != i)
                attention_row(sub_cfg, ws, prefix, pos_offset, other, scale, scores);
        }
    } else {
        for (int i = begin; i < end && i < valid; ++i)
            attention_row(sub_cfg, ws, prefix, pos_offset, i, scale, scores);
    }
    if (tid == 0) PREFILL_EVENT(ATTN);
}

void ace_prefill_slice_phase_b(const ace_model_config_t *sub_cfg,
                               const ace_layer_kernel_table_t *sub_kt,
                               const ace_layer_weights_t *w,
                               ace_layer_workspace_t *ws,
                               ace_prefill_prefix_t *prefix,
                               int pos_offset, int r0, int local_valid,
                               const float *h_in_fp32, float *h_out_fp32,
                               float *scores, int emit_events) {
    size_t base = (size_t)r0 * sub_cfg->hidden_size;
    ace_layer_workspace_t slice = *ws;
    slice.q_fp32 += base;
    slice.attn_fp32 += base;
    slice.attn_bf16 += base;
    ace_slice_attention(sub_cfg, &slice, prefix, pos_offset + r0,
                        local_valid, scores, emit_events);
    ace_msplit_finish(sub_cfg, sub_kt, w, ws, prefix, pos_offset, r0, local_valid,
                      h_in_fp32, h_out_fp32, scores, emit_events);
}

void ace_msplit_finish(const ace_model_config_t *sub_cfg,
                       const ace_layer_kernel_table_t *sub_kt,
                       const ace_layer_weights_t *w, ace_layer_workspace_t *ws,
                       ace_prefill_prefix_t *prefix, int pos_offset, int r0,
                       int local_valid, const float *h_in_fp32, float *h_out_fp32,
                       float *scores, int emit_events) {
    (void)prefix;
    (void)pos_offset;
    (void)local_valid;
    (void)scores;
    const int M = sub_cfg->chunk_m;
    const int D = sub_cfg->hidden_size;
    const int I = sub_cfg->intermediate_size;
    const float *h_in_s = h_in_fp32 + (size_t)r0 * D;
    float *h_out_s = h_out_fp32 + (size_t)r0 * D;
    uint16_t *attn_b_s = ws->attn_bf16 + (size_t)r0 * D;
    float *h_mid_s = ws->h_mid_fp32 + (size_t)r0 * D;
    uint16_t *x_norm_s = ws->x_norm_bf16 + (size_t)r0 * D;
    float *gate_s = ws->gate_fp32 + (size_t)r0 * I;
    float *up_s = ws->up_fp32 + (size_t)r0 * I;
    uint16_t *swiglu_s = ws->swiglu_bf16 + (size_t)r0 * I;

    sub_kt->o_proj_res(attn_b_s, attn_b_s, h_mid_s, w->w_o_vnni, h_in_s);
    if (emit_events) PREFILL_EVENT(O);

#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(h_mid_s, w->rms_ffn_w, x_norm_s, M, D, sub_cfg->rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(h_mid_s, w->rms_ffn_w, x_norm_s, M, D, sub_cfg->rms_norm_eps);
#endif
    if (emit_events) PREFILL_EVENT(FFN_NORM);

    sub_kt->gate_proj(x_norm_s, x_norm_s, gate_s, w->w_gate_vnni);
    if (emit_events) PREFILL_EVENT(GATE);

    sub_kt->up_proj(x_norm_s, x_norm_s, up_s, w->w_up_vnni);
    if (emit_events) PREFILL_EVENT(UP);

#ifdef ACE_ENABLE_AVX10_OPS
    ace_swiglu_fp32_to_bf16_avx10(gate_s, up_s, swiglu_s, M, I);
#else
    ace_swiglu_fp32_to_bf16(gate_s, up_s, swiglu_s, M, I);
#endif
    if (emit_events) PREFILL_EVENT(SWIGLU);

    sub_kt->down_proj_res(swiglu_s, swiglu_s, h_out_s, w->w_down_vnni, h_mid_s);
    if (emit_events) PREFILL_EVENT(DOWN);
}
