#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Phase 2 / Step 1: Data-Driven AVX-512 / AVX10.2 Vectorized Non-GEMM Kernels
 *
 * Targets the 26.0% scalar Non-GEMM bottleneck identified by the unscaled
 * Qwen2.5-7B 12-stage Amdahl breakdown (FULL_GRAPH_BREAKDOWN_REPORT.md):
 *   1. SwiGLU (13.59% -> ~1%): 16-wide Cody-Waite degree-6 expf + VDIVPS + VCVTNEPS2BF16
 *   2. Prefill GQA Causal Attention (9.72% -> ~1.2%):
 *      - 2-inst VNNI-2 V-cache unpack (VPSLLD 16 + VPANDD 0xFFFF0000)
 *      - L1D-resident transposed K_t shared across all 7 GQA query heads
 *      - 4x16 register-tiled Q*K^T (causal block skipping), 16-wide ZMM Softmax
 *      - 8-ZMM register-resident P*V with fused in-register VCVTNEPS2BF16 store
 *   3. RMSNorm 1+2 (2.20% -> ~0.25%): 4-acc ZMM sum-of-squares + VCVTNEPS2BF16
 *   4. RoPE (Q+K) + K VNNI-2 Pack (0.48% -> ~0.12%):
 *      - Single shared cos/sin table for Q and K + 16-wide ZMM rotation
 *      - 16-wide ZMM RNE + VPORD direct 64B VNNI-2 cache-line store
 *
 * Compiled with: gcc -O3 -std=c11 -mavx512f -mavx512bf16 -mno-avx512vl \
 *                    -mno-avx512dq -mno-avx512bw -fno-tree-vectorize
 * ============================================================================ */

/* Exact 16-wide FP32 exp(x) via Cody-Waite range reduction + degree-6 polynomial.
 * Relative error < 1.2e-7 across [-87.33, +88.37] (< 1 ULP in FP32, exact in BF16). */
static inline __m512 ace_exp_ps_zmm(__m512 x) {
    const __m512 v_lo    = _mm512_set1_ps(-87.33654475f);
    const __m512 v_hi    = _mm512_set1_ps(88.37626266f);
    const __m512 v_log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 v_magic = _mm512_set1_ps(12582912.0f); /* 1.5 * 2^23 (0x4b400000) */
    const __m512 v_ln2hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2lo = _mm512_set1_ps(1.428606765330187045e-6f);

    const __m512 c7 = _mm512_set1_ps(1.98412698e-4f);
    const __m512 c6 = _mm512_set1_ps(1.38888889e-3f);
    const __m512 c5 = _mm512_set1_ps(8.33333377e-3f);
    const __m512 c4 = _mm512_set1_ps(4.16666679e-2f);
    const __m512 c3 = _mm512_set1_ps(1.66666672e-1f);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c1 = _mm512_set1_ps(1.0f);

    x = _mm512_max_ps(_mm512_min_ps(x, v_hi), v_lo);
    __m512 z = _mm512_fmadd_ps(x, v_log2e, v_magic);
    __m512 n = _mm512_sub_ps(z, v_magic);

    __m512 r = _mm512_fnmadd_ps(n, v_ln2hi, x);
    r = _mm512_fnmadd_ps(n, v_ln2lo, r);

    __m512 p = _mm512_fmadd_ps(c7, r, c6);
    p = _mm512_fmadd_ps(p, r, c5);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c1);
    p = _mm512_fmadd_ps(p, r, c1);

    /* Low 9 bits of IEEE-754 representation of z = (1.5*2^23 + n) equal n (mod 512).
     * Shifting left by 23 and adding (127 << 23) constructs exact IEEE-754 2^n! */
    __m512i zi = _mm512_castps_si512(z);
    __m512i pow2 = _mm512_add_epi32(_mm512_slli_epi32(zi, 23),
                                    _mm512_set1_epi32(127 << 23));
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2));
}

static inline void ace_store_cvtneps2bf16(uint16_t *dst, __m512 v) {
    /* Emit exact EVEX.512 VCVTNEPS2BF16 zmm -> ymm0..15 + VEX VMOVDQU store so
     * GCC 15 can build with -mavx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq. */
    __m256i bf16;
    __asm__("vcvtneps2bf16 %1, %0" : "=x"(bf16) : "v"(v));
    _mm256_storeu_si256((__m256i *)dst, bf16);
}

static inline float ace_hsum_zmm(__m512 v) {
    float buf[16] __attribute__((aligned(64)));
    _mm512_store_ps(buf, v);
    float s0 = buf[0] + buf[1] + buf[2] + buf[3];
    float s1 = buf[4] + buf[5] + buf[6] + buf[7];
    float s2 = buf[8] + buf[9] + buf[10] + buf[11];
    float s3 = buf[12] + buf[13] + buf[14] + buf[15];
    return (s0 + s1) + (s2 + s3);
}

/* 1. AVX-512 / AVX10.2 Vectorized SwiGLU: out_bf16[i] = bf16(g / (1 + exp(-g)) * u) */
void ace_swiglu_fp32_to_bf16_avx10(const float *gate, const float *up,
                                   uint16_t *out_bf16, int M, int inter) {
    const size_t total = (size_t)M * (size_t)inter;
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one  = _mm512_set1_ps(1.0f);

    size_t i = 0;
    for (; i + 32u <= total; i += 32u) {
        if (i + 160u < total) {
            _mm_prefetch((const char *)(gate + i + 128u), _MM_HINT_T0);
            _mm_prefetch((const char *)(up   + i + 128u), _MM_HINT_T0);
        }
        __m512 g0 = _mm512_loadu_ps(gate + i);
        __m512 u0 = _mm512_loadu_ps(up + i);
        __m512 g1 = _mm512_loadu_ps(gate + i + 16u);
        __m512 u1 = _mm512_loadu_ps(up + i + 16u);

        __m512 e0 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g0));
        __m512 e1 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g1));

        __m512 r0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(v_one, e0)), u0);
        __m512 r1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(v_one, e1)), u1);

        ace_store_cvtneps2bf16(out_bf16 + i, r0);
        ace_store_cvtneps2bf16(out_bf16 + i + 16u, r1);
    }
    for (; i + 16u <= total; i += 16u) {
        __m512 g0 = _mm512_loadu_ps(gate + i);
        __m512 u0 = _mm512_loadu_ps(up + i);
        __m512 e0 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g0));
        __m512 r0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(v_one, e0)), u0);
        ace_store_cvtneps2bf16(out_bf16 + i, r0);
    }
    for (; i < total; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out_bf16[i] = ace_fp32_to_bf16_rne(silu * up[i]);
    }
}

/* 2. AVX-512 / AVX10.2 Vectorized RMSNorm (FP32 -> BF16 via VCVTNEPS2BF16) */
void ace_rmsnorm_fp32_to_bf16_avx10(const float *x, const float *weight,
                                    uint16_t *out_bf16, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *row = x + (size_t)m * (size_t)D;
        uint16_t *dst = out_bf16 + (size_t)m * (size_t)D;

        float sum_sq = 0.0f;
        float sq_buf[16] __attribute__((aligned(64)));
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            __m512 v0 = _mm512_loadu_ps(row + d);
            _mm512_store_ps(sq_buf, _mm512_mul_ps(v0, v0));
            for (int k = 0; k < 16; ++k) sum_sq += sq_buf[k];
        }
        for (; d < D; ++d) {
            sum_sq += row[d] * row[d];
        }

        float inv_rms = 1.0f / sqrtf(sum_sq / (float)D + eps);
        __m512 vinv = _mm512_set1_ps(inv_rms);

        d = 0;
        for (; d + 32 <= D; d += 32) {
            __m512 r0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(row + d), vinv),
                                      _mm512_loadu_ps(weight + d));
            __m512 r1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(row + d + 16), vinv),
                                      _mm512_loadu_ps(weight + d + 16));
            ace_store_cvtneps2bf16(dst + d, r0);
            ace_store_cvtneps2bf16(dst + d + 16, r1);
        }
        for (; d + 16 <= D; d += 16) {
            __m512 r0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(row + d), vinv),
                                      _mm512_loadu_ps(weight + d));
            ace_store_cvtneps2bf16(dst + d, r0);
        }
        for (; d < D; ++d) {
            dst[d] = ace_fp32_to_bf16_rne(row[d] * inv_rms * weight[d]);
        }
    }
}

/* 3. AVX-512 Shared-Table NeoX RoPE for BOTH Q & K (eliminates 2x trig recomputation) */
void ace_rope_qk_inplace_fp32_avx10(float *Q, float *K, int M,
                                    int H_q, int H_kv, int head_dim,
                                    int pos_offset, float rope_theta) {
    const int half = head_dim / 2;
    const int q_stride = H_q * head_dim;
    const int k_stride = H_kv * head_dim;

    float inv_freq[128] __attribute__((aligned(64)));
    float cos_row[128] __attribute__((aligned(64)));
    float sin_row[128] __attribute__((aligned(64)));
    if (half > 128) {
        ace_rope_inplace_fp32(Q, M, H_q, head_dim, pos_offset, rope_theta);
        ace_rope_inplace_fp32(K, M, H_kv, head_dim, pos_offset, rope_theta);
        return;
    }

    for (int i = 0; i < half; ++i) {
        inv_freq[i] = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
    }

    for (int m = 0; m < M; ++m) {
        float pos = (float)(pos_offset + m);
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv_freq[i];
            cos_row[i] = cosf(angle);
            sin_row[i] = sinf(angle);
        }

        float *q_tok = Q + (size_t)m * (size_t)q_stride;
        for (int h = 0; h < H_q; ++h) {
            float *hd = q_tok + (size_t)h * (size_t)head_dim;
            int i = 0;
            for (; i + 16 <= half; i += 16) {
                __m512 x0 = _mm512_loadu_ps(hd + i);
                __m512 x1 = _mm512_loadu_ps(hd + i + half);
                __m512 cs = _mm512_load_ps(cos_row + i);
                __m512 sn = _mm512_load_ps(sin_row + i);
                __m512 y0 = _mm512_fnmadd_ps(x1, sn, _mm512_mul_ps(x0, cs));
                __m512 y1 = _mm512_fmadd_ps(x0, sn, _mm512_mul_ps(x1, cs));
                _mm512_storeu_ps(hd + i, y0);
                _mm512_storeu_ps(hd + i + half, y1);
            }
            for (; i < half; ++i) {
                float x0 = hd[i], x1 = hd[i + half];
                hd[i]        = x0 * cos_row[i] - x1 * sin_row[i];
                hd[i + half] = x1 * cos_row[i] + x0 * sin_row[i];
            }
        }

        float *k_tok = K + (size_t)m * (size_t)k_stride;
        for (int h = 0; h < H_kv; ++h) {
            float *hd = k_tok + (size_t)h * (size_t)head_dim;
            int i = 0;
            for (; i + 16 <= half; i += 16) {
                __m512 x0 = _mm512_loadu_ps(hd + i);
                __m512 x1 = _mm512_loadu_ps(hd + i + half);
                __m512 cs = _mm512_load_ps(cos_row + i);
                __m512 sn = _mm512_load_ps(sin_row + i);
                __m512 y0 = _mm512_fnmadd_ps(x1, sn, _mm512_mul_ps(x0, cs));
                __m512 y1 = _mm512_fmadd_ps(x0, sn, _mm512_mul_ps(x1, cs));
                _mm512_storeu_ps(hd + i, y0);
                _mm512_storeu_ps(hd + i + half, y1);
            }
            for (; i < half; ++i) {
                float x0 = hd[i], x1 = hd[i + half];
                hd[i]        = x0 * cos_row[i] - x1 * sin_row[i];
                hd[i + half] = x1 * cos_row[i] + x0 * sin_row[i];
            }
        }
    }
}

/* 4. AVX-512 Vectorized FP32 -> PIM VNNI-2 K-Cache Pack (matches TCVTROWPS2BF16L/H+VORPS!) */
void ace_pack_fp32_to_pim_vnni2_avx10(const float *src_fp32, uint16_t *dst_vnni,
                                      int M, int N, int nb_blocks) {
    if ((M & 1) != 0) {
        ace_pack_fp32_to_pim_vnni2(src_fp32, dst_vnni, M, N, nb_blocks);
        return;
    }
    const int nTile = nb_blocks * 16;
    const int nPanels = N / nTile;
    const __m512i v_round = _mm512_set1_epi32(0x7fff);
    const __m512i v_one   = _mm512_set1_epi32(1);
    const __m512i v_hi16  = _mm512_set1_epi32((int)0xffff0000u);

    for (int np = 0; np < nPanels; ++np) {
        uint16_t *bank = dst_vnni + (size_t)np * (size_t)M * (size_t)nTile;
        for (int m = 0; m < M; m += 2) {
            const int mb = m / 16;
            const int p  = (m % 16) / 2;
            const float *r0 = src_fp32 + (size_t)m * (size_t)N + (size_t)np * (size_t)nTile;
            const float *r1 = r0 + (size_t)N;
            for (int nb = 0; nb < nb_blocks; ++nb) {
                size_t zmm_base = ((size_t)(mb * 8 + p) * (size_t)nb_blocks + (size_t)nb) * 32u;
                __m512i u0 = _mm512_castps_si512(_mm512_loadu_ps(r0 + nb * 16));
                __m512i u1 = _mm512_castps_si512(_mm512_loadu_ps(r1 + nb * 16));

                /* Exact RNE BF16 rounding in 32-bit lanes + VNNI-2 interleave in 1 VPORD */
                __m512i b0 = _mm512_and_si512(_mm512_srli_epi32(u0, 16), v_one);
                __m512i b1 = _mm512_and_si512(_mm512_srli_epi32(u1, 16), v_one);
                u0 = _mm512_add_epi32(_mm512_add_epi32(u0, v_round), b0);
                u1 = _mm512_add_epi32(_mm512_add_epi32(u1, v_round), b1);

                __m512i even_lo = _mm512_srli_epi32(u0, 16);
                __m512i odd_hi  = _mm512_and_si512(u1, v_hi16);
                __m512i vnni    = _mm512_or_si512(even_lo, odd_hi);
                _mm512_storeu_si512((__m512i *)(bank + zmm_base), vnni);
            }
        }
    }
}

/* 5. AVX-512 / AVX10.2 Flash-Tiled Prefill GQA Causal Attention:
 *    - 2-inst ZMM V-cache unpack directly from TCVTROWPS2BF16 VNNI-2 PIM cache
 *    - L1D-resident transposed K_t[d_h][M_pad] reused across all H_q/H_kv query heads
 *    - 4x16 register-tiled Q*K^T (causal block skipping) + 16-wide ZMM fast-exp Softmax
 *    - 8-ZMM register-resident P*V with fused in-register VCVTNEPS2BF16 output store */
void ace_prefill_gqa_causal_attn_avx10(const float *Q, const float *K_rot,
                                       const uint16_t *V_pim_vnni,
                                       float *Attn_fp32, uint16_t *Attn_bf16,
                                       int M, int H_q, int H_kv, int d_h, int v_nb_blocks) {
    if ((M & 1) != 0 || (d_h & 15) != 0 || M > 256) {
        ace_prefill_gqa_causal_attn(Q, K_rot, V_pim_vnni, Attn_fp32, Attn_bf16,
                                    M, H_q, H_kv, d_h, v_nb_blocks);
        return;
    }

    const int q_dim  = H_q * d_h;
    const int kv_dim = H_kv * d_h;
    const int group  = H_q / H_kv;
    const float scale = 1.0f / sqrtf((float)d_h);
    const __m512 v_scale = _mm512_set1_ps(scale);
    const __m512i v_hi16 = _mm512_set1_epi32((int)0xffff0000u);
    const int M_pad = (M + 15) & ~15;

    /* 5.1 Vectorized 2-inst V-cache unpack into head-contiguous V_h[H_kv][M][d_h] */
    float *V_h = (float *)ace_aligned64_alloc((size_t)H_kv * (size_t)M * (size_t)d_h * sizeof(float), 0);
    const int nTile = v_nb_blocks * 16;
    const int nPanels = kv_dim / nTile;
    for (int np = 0; np < nPanels; ++np) {
        const uint16_t *bank = V_pim_vnni + (size_t)np * (size_t)M * (size_t)nTile;
        for (int m = 0; m < M; m += 2) {
            const int mb = m / 16;
            const int p  = (m % 16) / 2;
            for (int nb = 0; nb < v_nb_blocks; ++nb) {
                const int col = np * nTile + nb * 16;
                const int hkv = col / d_h;
                const int doff = col % d_h;
                size_t zmm_base = ((size_t)(mb * 8 + p) * (size_t)v_nb_blocks + (size_t)nb) * 32u;
                __m512i packed = _mm512_loadu_si512((const __m512i *)(bank + zmm_base));
                __m512 v_even = _mm512_castsi512_ps(_mm512_slli_epi32(packed, 16));
                __m512 v_odd  = _mm512_castsi512_ps(_mm512_and_si512(packed, v_hi16));
                float *vh_base = V_h + (size_t)hkv * (size_t)M * (size_t)d_h;
                _mm512_storeu_ps(vh_base + (size_t)m * (size_t)d_h + (size_t)doff, v_even);
                _mm512_storeu_ps(vh_base + (size_t)(m + 1) * (size_t)d_h + (size_t)doff, v_odd);
            }
        }
    }

    float *Kt = (float *)ace_aligned64_alloc((size_t)d_h * (size_t)M_pad * sizeof(float), 0);
    float scores_blk[4][256] __attribute__((aligned(64)));

    /* 5.2 Outer loop over KV heads so Kt[d_h][M_pad] & V_h[hkv] stay hot in L1D across `group` Q heads! */
    for (int hkv = 0; hkv < H_kv; ++hkv) {
        for (int d = 0; d < d_h; ++d) {
            float *kt_row = Kt + (size_t)d * (size_t)M_pad;
            for (int j = 0; j < M; ++j) {
                kt_row[j] = K_rot[(size_t)j * (size_t)kv_dim + (size_t)hkv * (size_t)d_h + (size_t)d];
            }
            for (int j = M; j < M_pad; ++j) kt_row[j] = 0.0f;
        }
        const float *vh = V_h + (size_t)hkv * (size_t)M * (size_t)d_h;

        for (int g = 0; g < group; ++g) {
            const int hq = hkv * group + g;
            for (int i0 = 0; i0 < M; i0 += 4) {
                const int rows = (i0 + 4 <= M) ? 4 : (M - i0);
                const int max_i = i0 + rows - 1;
                const int max_jb = ((max_i + 16) & ~15);

                const float *q0 = Q + (size_t)(i0 + 0) * (size_t)q_dim + (size_t)hq * (size_t)d_h;
                const float *q1 = (rows > 1) ? (q0 + q_dim) : q0;
                const float *q2 = (rows > 2) ? (q1 + q_dim) : q0;
                const float *q3 = (rows > 3) ? (q2 + q_dim) : q0;

                /* 5.2a 4x16 register-tiled Q*K^T (skip strictly upper-triangular blocks!) */
                for (int jb = 0; jb < max_jb; jb += 16) {
                    __m512 s0 = _mm512_setzero_ps();
                    __m512 s1 = _mm512_setzero_ps();
                    __m512 s2 = _mm512_setzero_ps();
                    __m512 s3 = _mm512_setzero_ps();
                    const float *kt_col = Kt + jb;
                    for (int d = 0; d < d_h; ++d) {
                        __m512 kv = _mm512_load_ps(kt_col);
                        kt_col += M_pad;
                        s0 = _mm512_fmadd_ps(_mm512_set1_ps(q0[d]), kv, s0);
                        s1 = _mm512_fmadd_ps(_mm512_set1_ps(q1[d]), kv, s1);
                        s2 = _mm512_fmadd_ps(_mm512_set1_ps(q2[d]), kv, s2);
                        s3 = _mm512_fmadd_ps(_mm512_set1_ps(q3[d]), kv, s3);
                    }
                    _mm512_store_ps(scores_blk[0] + jb, _mm512_mul_ps(s0, v_scale));
                    _mm512_store_ps(scores_blk[1] + jb, _mm512_mul_ps(s1, v_scale));
                    _mm512_store_ps(scores_blk[2] + jb, _mm512_mul_ps(s2, v_scale));
                    _mm512_store_ps(scores_blk[3] + jb, _mm512_mul_ps(s3, v_scale));
                }

                /* 5.2b Per-row 16-wide ZMM Causal Softmax + 8-ZMM P*V + Fused VCVTNEPS2BF16 */
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    float *sr = scores_blk[r];
                    const int j_blk_end = (i + 16) & ~15;

                    float max_s = sr[0];
                    for (int j = 1; j <= i; ++j) {
                        if (sr[j] > max_s) max_s = sr[j];
                    }
                    for (int j = i + 1; j < j_blk_end; ++j) {
                        sr[j] = -1e30f;
                    }

                    __m512 vmax = _mm512_set1_ps(max_s);
                    for (int jb = 0; jb < j_blk_end; jb += 16) {
                        __m512 sv = _mm512_load_ps(sr + jb);
                        __m512 ev = ace_exp_ps_zmm(_mm512_sub_ps(sv, vmax));
                        _mm512_store_ps(sr + jb, ev);
                    }
                    for (int j = i + 1; j < j_blk_end; ++j) {
                        sr[j] = 0.0f;
                    }
                    float sum_exp = 0.0f;
                    for (int j = 0; j <= i; ++j) sum_exp += sr[j];
                    float inv_sum = 1.0f / sum_exp;
                    __m512 vinv = _mm512_set1_ps(inv_sum);
                    for (int jb = 0; jb < j_blk_end; jb += 16) {
                        _mm512_store_ps(sr + jb, _mm512_mul_ps(_mm512_load_ps(sr + jb), vinv));
                    }

                    float *out_row = Attn_fp32 + (size_t)i * (size_t)q_dim + (size_t)hq * (size_t)d_h;
                    uint16_t *out_bf = Attn_bf16 + (size_t)i * (size_t)q_dim + (size_t)hq * (size_t)d_h;

                    if (d_h == 128) {
                        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
                        __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
                        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps();
                        __m512 o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
                        const float *vj = vh;
                        for (int j = 0; j <= i; ++j) {
                            __m512 vp = _mm512_set1_ps(sr[j]);
                            o0 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 0),   o0);
                            o1 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 16),  o1);
                            o2 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 32),  o2);
                            o3 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 48),  o3);
                            o4 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 64),  o4);
                            o5 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 80),  o5);
                            o6 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 96),  o6);
                            o7 = _mm512_fmadd_ps(vp, _mm512_load_ps(vj + 112), o7);
                            vj += 128;
                        }
                        _mm512_storeu_ps(out_row + 0,   o0);
                        _mm512_storeu_ps(out_row + 16,  o1);
                        _mm512_storeu_ps(out_row + 32,  o2);
                        _mm512_storeu_ps(out_row + 48,  o3);
                        _mm512_storeu_ps(out_row + 64,  o4);
                        _mm512_storeu_ps(out_row + 80,  o5);
                        _mm512_storeu_ps(out_row + 96,  o6);
                        _mm512_storeu_ps(out_row + 112, o7);

                        ace_store_cvtneps2bf16(out_bf + 0,   o0);
                        ace_store_cvtneps2bf16(out_bf + 16,  o1);
                        ace_store_cvtneps2bf16(out_bf + 32,  o2);
                        ace_store_cvtneps2bf16(out_bf + 48,  o3);
                        ace_store_cvtneps2bf16(out_bf + 64,  o4);
                        ace_store_cvtneps2bf16(out_bf + 80,  o5);
                        ace_store_cvtneps2bf16(out_bf + 96,  o6);
                        ace_store_cvtneps2bf16(out_bf + 112, o7);
                    } else {
                        for (int db = 0; db < d_h; db += 16) {
                            __m512 o = _mm512_setzero_ps();
                            for (int j = 0; j <= i; ++j) {
                                o = _mm512_fmadd_ps(_mm512_set1_ps(sr[j]),
                                                    _mm512_loadu_ps(vh + (size_t)j * (size_t)d_h + db),
                                                    o);
                            }
                            _mm512_storeu_ps(out_row + db, o);
                            ace_store_cvtneps2bf16(out_bf + db, o);
                        }
                    }
                }
            }
        }
    }

    free(Kt);
    free(V_h);
}

/* 5. AVX-512F BF16 lm_head matvec + argmax (32 BF16 MACs per 6 instructions, zero AVX512BW) */
uint32_t ace_lm_head_bf16_avx10(const uint16_t *x_bf16, const uint16_t *lm_head,
                                float *logits_out, unsigned vocab, unsigned D,
                                int *nonfinite_out) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    unsigned best = 0;
    float peak = -INFINITY;
    if (nonfinite_out) *nonfinite_out = 0;

    for (unsigned t = 0; t < vocab; ++t) {
        const uint16_t *w = lm_head + (size_t)t * (size_t)D;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        unsigned j = 0;
        for (; j + 32u <= D; j += 32u) {
            __m512i rx = _mm512_loadu_si512((const void *)(x_bf16 + j));
            __m512i rw = _mm512_loadu_si512((const void *)(w + j));
            __m512 xe = _mm512_castsi512_ps(_mm512_slli_epi32(rx, 16));
            __m512 we = _mm512_castsi512_ps(_mm512_slli_epi32(rw, 16));
            __m512 xo = _mm512_castsi512_ps(_mm512_and_si512(rx, v_hi));
            __m512 wo = _mm512_castsi512_ps(_mm512_and_si512(rw, v_hi));
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(xe, we));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(xo, wo));
        }
        float acc = ace_hsum_zmm(_mm512_add_ps(a0, a1));
        for (; j < D; ++j)
            acc += ace_bf16_to_fp32(x_bf16[j]) * ace_bf16_to_fp32(w[j]);
        if (!isfinite(acc)) {
            if (nonfinite_out) *nonfinite_out = 1;
            return 0;
        }
        if (logits_out) logits_out[t] = acc;
        if (acc > peak) { peak = acc; best = t; }
    }
    return best;
}

/* 6. AVX-512F panel32 VNNI-2 dot product: sum_{a=0..dh-1} q_fp32[a] * k_panel(row, col+a)
 *    Vectorizes 16-wide VNNI-2 unpack + multiply while keeping exact left-to-right FP32 order. */
float ace_dot_fp32_bf16_panel_avx10(const float *q_fp32, const uint16_t *k_panel,
                                    unsigned capacity, unsigned row, unsigned col,
                                    unsigned dh) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const unsigned odd = row & 1u;
    const size_t row_off = (size_t)(row / 2u) * 64u;
    float sum = 0.0f;
    float prod[16] __attribute__((aligned(64)));
    unsigned a = 0;
    for (; a + 16u <= dh; a += 16u) {
        const unsigned c = col + a;
        const size_t base = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c % 32u) * 2u;
        __m512i raw = _mm512_loadu_si512((const void *)(k_panel + base));
        __asm__("" : "+v"(raw));
        __m512 kv = odd ? _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi))
                        : _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
        _mm512_store_ps(prod, _mm512_mul_ps(_mm512_loadu_ps(q_fp32 + a), kv));
        for (int i = 0; i < 16; ++i) sum += prod[i];
    }
    for (; a < dh; ++a) {
        const unsigned c = col + a;
        const size_t ix = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c % 32u) * 2u + odd;
        sum += q_fp32[a] * ace_bf16_to_fp32(k_panel[ix]);
    }
    return sum;
}

/* 7. AVX-512F panel32 VNNI-2 AXPY: acc_fp32[a] += weight * v_panel(row, col+a) */
void ace_axpy_bf16_panel_avx10(float *acc_fp32, float weight, const uint16_t *v_panel,
                               unsigned capacity, unsigned row, unsigned col,
                               unsigned dh) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512 vw = _mm512_set1_ps(weight);
    const unsigned odd = row & 1u;
    const size_t row_off = (size_t)(row / 2u) * 64u;
    unsigned a = 0;
    for (; a + 16u <= dh; a += 16u) {
        const unsigned c = col + a;
        const size_t base = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c % 32u) * 2u;
        __m512i raw = _mm512_loadu_si512((const void *)(v_panel + base));
        __asm__("" : "+v"(raw));
        __m512 vv = odd ? _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi))
                        : _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
        __m512 cur = _mm512_loadu_ps(acc_fp32 + a);
        _mm512_storeu_ps(acc_fp32 + a, _mm512_add_ps(cur, _mm512_mul_ps(vw, vv)));
    }
    for (; a < dh; ++a) {
        const unsigned c = col + a;
        const size_t ix = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c % 32u) * 2u + odd;
        acc_fp32[a] += weight * ace_bf16_to_fp32(v_panel[ix]);
    }
}
