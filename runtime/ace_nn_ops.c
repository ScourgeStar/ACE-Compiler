#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Offline VNNI-2 weight packing matching ACEPrefillTileBlockingPass:
 *   B_kn[K, N] -> W_vnni[nPanels][K/2][nbBlocks][32]
 *   where lane 2*c + 0 = B[2*kp, n], lane 2*c + 1 = B[2*kp+1, n]
 */
void ace_pack_weight_rm_to_vnni2(const uint16_t *B_kn, uint16_t *W_vnni,
                                 int K, int N, int nb_blocks) {
    const int nTile = nb_blocks * 16;
    const int nPanels = N / nTile;
    const int kPairs = K / 2;
    for (int np = 0; np < nPanels; ++np) {
        for (int kp = 0; kp < kPairs; ++kp) {
            for (int nb = 0; nb < nb_blocks; ++nb) {
                size_t dst_off = (((size_t)np * (size_t)kPairs + (size_t)kp) *
                                  (size_t)nb_blocks + (size_t)nb) * 32u;
                for (int c = 0; c < 16; ++c) {
                    int n = np * nTile + nb * 16 + c;
                    W_vnni[dst_off + (size_t)c * 2u + 0u] = B_kn[(size_t)(2 * kp) * (size_t)N + (size_t)n];
                    W_vnni[dst_off + (size_t)c * 2u + 1u] = B_kn[(size_t)(2 * kp + 1) * (size_t)N + (size_t)n];
                }
            }
        }
    }
}

void ace_rmsnorm_fp32_to_bf16(const float *x, const float *weight,
                              uint16_t *out_bf16, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *row = x + (size_t)m * (size_t)D;
        uint16_t *dst = out_bf16 + (size_t)m * (size_t)D;
        float sum_sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            sum_sq += row[d] * row[d];
        }
        float inv_rms = 1.0f / sqrtf(sum_sq / (float)D + eps);
        for (int d = 0; d < D; ++d) {
            float v = row[d] * inv_rms * weight[d];
            dst[d] = ace_fp32_to_bf16_rne(v);
        }
    }
}

/* Exact NeoX half-split Rotary Positional Embedding (Qwen2.5 / Llama) */
void ace_rope_inplace_fp32(float *x, int M, int num_heads, int head_dim,
                           int pos_offset, float rope_theta) {
    const int half = head_dim / 2;
    float *inv_freq = (float *)malloc((size_t)half * sizeof(float));
    for (int i = 0; i < half; ++i) {
#ifdef ACE_INFERENCE_ROPE_RNE
        inv_freq[i] = (float)pow((double)rope_theta, -2.0 * i / head_dim);
#else
        inv_freq[i] = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
#endif
    }
    const int stride = num_heads * head_dim;
    for (int m = 0; m < M; ++m) {
        float pos = (float)(pos_offset + m);
        float *tok = x + (size_t)m * (size_t)stride;
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv_freq[i];
#ifdef ACE_INFERENCE_ROPE_RNE
            /* Round the double-precision functions to FP32. A one-ulp
             * difference in sinf/cosf can flip a later BF16 rounding. */
            float cs = (float)cos((double)angle);
            float sn = (float)sin((double)angle);
#else
            float cs = cosf(angle);
            float sn = sinf(angle);
#endif
            for (int h = 0; h < num_heads; ++h) {
                float *hd = tok + (size_t)h * (size_t)head_dim;
                float x0 = hd[i];
                float x1 = hd[i + half];
                hd[i]        = x0 * cs - x1 * sn;
                hd[i + half] = x1 * cs + x0 * sn;
            }
        }
    }
    free(inv_freq);
}

/* Prefill GQA Causal Attention reading V DIRECTLY from fused TCVTROWPS2BF16 VNNI-2 PIM cache! */
void ace_prefill_gqa_causal_attn(const float *Q, const float *K_rot,
                                 const uint16_t *V_pim_vnni,
                                 float *Attn_fp32, uint16_t *Attn_bf16,
                                 int M, int H_q, int H_kv, int d_h, int v_nb_blocks) {
    const int q_dim = H_q * d_h;
    const int kv_dim = H_kv * d_h;
    const int group = H_q / H_kv;
    const float scale = 1.0f / sqrtf((float)d_h);

    /* Unpack V slice [M, kv_dim] once per layer in L1/L2 for contiguous dot accumulation,
     * directly exercising and validating the TCVTROWPS2BF16 VNNI-2 PIM layout produced by v_proj! */
    float *V_f32 = (float *)malloc((size_t)M * (size_t)kv_dim * sizeof(float));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < kv_dim; ++n) {
            uint16_t b = ace_read_pim_vnni2_elem(V_pim_vnni, M, kv_dim, v_nb_blocks, m, n);
            V_f32[(size_t)m * (size_t)kv_dim + (size_t)n] = ace_bf16_to_fp32(b);
        }
    }

    float *scores = (float *)malloc((size_t)M * sizeof(float));
    for (int hq = 0; hq < H_q; ++hq) {
        const int hkv = hq / group;
        for (int i = 0; i < M; ++i) {
            const float *qi = Q + (size_t)i * (size_t)q_dim + (size_t)hq * (size_t)d_h;
            float max_s = -1e30f;
            for (int j = 0; j <= i; ++j) {
                const float *kj = K_rot + (size_t)j * (size_t)kv_dim + (size_t)hkv * (size_t)d_h;
                float dot = 0.0f;
                for (int d = 0; d < d_h; ++d) dot += qi[d] * kj[d];
                scores[j] = dot * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }
            float sum_exp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                scores[j] = expf(scores[j] - max_s);
                sum_exp += scores[j];
            }
            float inv_sum = 1.0f / sum_exp;
            float *out_row = Attn_fp32 + (size_t)i * (size_t)q_dim + (size_t)hq * (size_t)d_h;
            uint16_t *out_bf = Attn_bf16 + (size_t)i * (size_t)q_dim + (size_t)hq * (size_t)d_h;
            for (int d = 0; d < d_h; ++d) out_row[d] = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float p = scores[j] * inv_sum;
                const float *vj = V_f32 + (size_t)j * (size_t)kv_dim + (size_t)hkv * (size_t)d_h;
                for (int d = 0; d < d_h; ++d) out_row[d] += p * vj[d];
            }
            for (int d = 0; d < d_h; ++d) {
                out_bf[d] = ace_fp32_to_bf16_rne(out_row[d]);
            }
        }
    }
    free(scores);
    free(V_f32);
}

void ace_swiglu_fp32_to_bf16(const float *gate, const float *up,
                             uint16_t *out_bf16, int M, int inter) {
    const size_t total = (size_t)M * (size_t)inter;
    for (size_t i = 0; i < total; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out_bf16[i] = ace_fp32_to_bf16_rne(silu * up[i]);
    }
}

/* Software PIM Decode functional reference (1 token at `seq_pos`), consuming the EXACT
 * VNNI-2 PIM-native K & V caches produced by Prefill and appending the new token's K/V! */
static void gemv_bf16_rm(const uint16_t *x_bf16, const uint16_t *W_kn,
                         const float *bias, float *y, int K, int N) {
    for (int n = 0; n < N; ++n) {
        float acc = bias ? bias[n] : 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += ace_bf16_to_fp32(x_bf16[k]) *
                   ace_bf16_to_fp32(W_kn[(size_t)k * (size_t)N + (size_t)n]);
        }
        y[n] = acc;
    }
}

void ace_sw_decode_layer_pim_ref(const ace_model_config_t *cfg,
                                 const ace_layer_weights_t *w,
                                 const float *h_in, float *h_out,
                                 uint16_t *k_cache_vnni, uint16_t *v_cache_vnni,
                                 int cache_m_stride, int seq_pos) {
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int q_dim = Hq * dh;
    const int kv_dim = Hkv * dh;
    const int I = cfg->intermediate_size;
    const int group = Hq / Hkv;
    const int nb_blocks = 2; /* 4x2 tile nb=2 */

    uint16_t *x_norm = (uint16_t *)malloc((size_t)D * sizeof(uint16_t));
    float *q = (float *)malloc((size_t)q_dim * sizeof(float));
    float *k_new = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *v_new = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *attn_out = (float *)malloc((size_t)q_dim * sizeof(float));
    uint16_t *attn_bf16 = (uint16_t *)malloc((size_t)q_dim * sizeof(uint16_t));
    float *h_mid = (float *)malloc((size_t)D * sizeof(float));
    float *gate = (float *)malloc((size_t)I * sizeof(float));
    float *up = (float *)malloc((size_t)I * sizeof(float));
    uint16_t *swi_bf16 = (uint16_t *)malloc((size_t)I * sizeof(uint16_t));

    ace_rmsnorm_fp32_to_bf16(h_in, w->rms_attn_w, x_norm, 1, D, cfg->rms_norm_eps);
    gemv_bf16_rm(x_norm, w->w_q_rm, cfg->has_qkv_bias ? w->b_q : NULL, q, D, q_dim);
    gemv_bf16_rm(x_norm, w->w_k_rm, cfg->has_qkv_bias ? w->b_k : NULL, k_new, D, kv_dim);
    gemv_bf16_rm(x_norm, w->w_v_rm, cfg->has_qkv_bias ? w->b_v : NULL, v_new, D, kv_dim);

    ace_rope_inplace_fp32(q, 1, Hq, dh, seq_pos, cfg->rope_theta);
    ace_rope_inplace_fp32(k_new, 1, Hkv, dh, seq_pos, cfg->rope_theta);

    /* Append new token's K/V directly in VNNI-2 PIM layout at slot `seq_pos` */
    const int nTile = nb_blocks * 16;
    const int mb = seq_pos / 16, mr = seq_pos % 16, p = mr / 2, odd = mr & 1;
    for (int n = 0; n < kv_dim; ++n) {
        int np = n / nTile, c_loc = n % nTile, nb = c_loc / 16, nc = c_loc % 16;
        size_t idx = (size_t)np * (size_t)cache_m_stride * (size_t)nTile +
                     ((size_t)(mb * 8 + p) * (size_t)nb_blocks + (size_t)nb) * 32u +
                     (size_t)nc * 2u + (size_t)odd;
        k_cache_vnni[idx] = ace_fp32_to_bf16_rne(k_new[n]);
        v_cache_vnni[idx] = ace_fp32_to_bf16_rne(v_new[n]);
    }

    /* PIM GQA Attention across 0..seq_pos reading directly from VNNI-2 K/V caches */
    const float scale = 1.0f / sqrtf((float)dh);
    float *scores = (float *)malloc((size_t)(seq_pos + 1) * sizeof(float));
    for (int hq = 0; hq < Hq; ++hq) {
        int hkv = hq / group;
        const float *qh = q + (size_t)hq * (size_t)dh;
        float max_s = -1e30f;
        for (int t = 0; t <= seq_pos; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < dh; ++d) {
                uint16_t kb = ace_read_pim_vnni2_elem(k_cache_vnni, cache_m_stride, kv_dim, nb_blocks, t, hkv * dh + d);
                dot += qh[d] * ace_bf16_to_fp32(kb);
            }
            scores[t] = dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        float sum_e = 0.0f;
        for (int t = 0; t <= seq_pos; ++t) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
        float *oh = attn_out + (size_t)hq * (size_t)dh;
        for (int d = 0; d < dh; ++d) oh[d] = 0.0f;
        for (int t = 0; t <= seq_pos; ++t) {
            float wt = scores[t] / sum_e;
            for (int d = 0; d < dh; ++d) {
                uint16_t vb = ace_read_pim_vnni2_elem(v_cache_vnni, cache_m_stride, kv_dim, nb_blocks, t, hkv * dh + d);
                oh[d] += wt * ace_bf16_to_fp32(vb);
            }
        }
        for (int d = 0; d < dh; ++d) attn_bf16[hq * dh + d] = ace_fp32_to_bf16_rne(oh[d]);
    }
    free(scores);

    /* O_proj + Residual */
    gemv_bf16_rm(attn_bf16, w->w_o_rm, NULL, h_mid, q_dim, D);
    for (int d = 0; d < D; ++d) h_mid[d] += h_in[d];

    /* RMSNorm 2 + SwiGLU FFN + Residual */
    ace_rmsnorm_fp32_to_bf16(h_mid, w->rms_ffn_w, x_norm, 1, D, cfg->rms_norm_eps);
    gemv_bf16_rm(x_norm, w->w_gate_rm, NULL, gate, D, I);
    gemv_bf16_rm(x_norm, w->w_up_rm, NULL, up, D, I);
    ace_swiglu_fp32_to_bf16(gate, up, swi_bf16, 1, I);
    gemv_bf16_rm(swi_bf16, w->w_down_rm, NULL, h_out, I, D);
    for (int d = 0; d < D; ++d) h_out[d] += h_mid[d];

    free(x_norm); free(q); free(k_new); free(v_new);
    free(attn_out); free(attn_bf16); free(h_mid);
    free(gate); free(up); free(swi_bf16);
}

void ace_runtime_swiglu_microtile_bf16(const float *gate_tile, const float *up_tile,
                                       uint16_t *out_bf16, int32_t m_base,
                                       int32_t n_base, int32_t n_stride,
                                       int32_t m_rows, int32_t n_cols) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_runtime_swiglu_microtile_bf16_avx10(gate_tile, up_tile, out_bf16,
                                            m_base, n_base, n_stride, m_rows, n_cols);
#else
    for (int32_t r = 0; r < m_rows; ++r) {
        const float *gr = gate_tile + (size_t)r * (size_t)n_cols;
        const float *ur = up_tile   + (size_t)r * (size_t)n_cols;
        uint16_t *dr    = out_bf16  + (size_t)(m_base + r) * (size_t)n_stride + (size_t)n_base;
        for (int32_t c = 0; c < n_cols; ++c) {
            float g = gr[c];
            float silu = g / (1.0f + expf(-g));
            dr[c] = ace_fp32_to_bf16_rne(silu * ur[c]);
        }
    }
#endif
}
