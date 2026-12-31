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

/* Vector approximation. A small FP32 error can change BF16 midpoint rounding. */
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

/* Keep the rare scalar repair out of the AVX register allocation and use
 * SSE scalar conversions supported by the O3 guest. */
__attribute__((noinline, target("no-avx")))
static void repair_swiglu(uint16_t *out, const float *gate, const float *up,
                          const uint64_t *flags) {
    for (int j = 0; j < 16; ++j) {
        if (!(flags[j/2] & (UINT64_C(1) << (31 + 32*(j%2))))) continue;
        float silu = gate[j] / (1.0f + (float)exp(-(double)gate[j]));
        out[j] = ace_fp32_to_bf16_rne(silu * up[j]);
    }
}

static inline __m512i swiglu_flag_vec(__m512 g, __m512 value) {
    /* The O3 decoder supports packed integer arithmetic, without AVX-512
     * compare masks. Translate [0x7ff8,0x8008] into [0,16] modulo 65536.
     * Negative lane flags mark a midpoint or a gate <= -88 (0xc2b00000). */
    __m512i shifted = _mm512_add_epi32(_mm512_castps_si512(value), _mm512_set1_epi32(0x8008));
    __m512i low = _mm512_and_si512(shifted, _mm512_set1_epi32(0xffff));
    __m512i near = _mm512_sub_epi32(low, _mm512_set1_epi32(17));
    __m512i bits = _mm512_castps_si512(g);
    __m512i large = _mm512_and_si512(bits, _mm512_sub_epi32(_mm512_set1_epi32(0xc2afffff), bits));
    return _mm512_or_si512(near, large);
}

static inline void check_repair_swiglu(uint16_t *out, const float *gate, const float *up,
                                       __m512i flag_v) {
    _Alignas(64) uint64_t flags[8];
    _mm512_store_si512(flags, flag_v);
    __asm__ volatile("" : "+m"(flags)); /* avoid unsupported VEXTRACTI128 */
    uint64_t any = (flags[0] | flags[1]) | (flags[2] | flags[3]) |
                   (flags[4] | flags[5]) | (flags[6] | flags[7]);
    if (any & UINT64_C(0x8000000080000000))
        repair_swiglu(out, gate, up, flags);
}

/* Re-evaluate only lanes near a BF16 midpoint, or outside the polynomial
 * interval. This keeps the scalar rounding contract at ambiguous boundaries. */
static inline void store_swiglu(uint16_t *out, const float *gate, const float *up,
                               __m512 g, __m512 value) {
    ace_store_cvtneps2bf16(out, value);
    check_repair_swiglu(out, gate, up, swiglu_flag_vec(g, value));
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
        ace_store_cvtneps2bf16(out_bf16 + i + 16, r1);
        __m512i f0 = swiglu_flag_vec(g0, r0);
        __m512i f1 = swiglu_flag_vec(g1, r1);
        _Alignas(64) uint64_t comb[8];
        _mm512_store_si512(comb, _mm512_or_si512(f0, f1));
        __asm__ volatile("" : "+m"(comb));
        uint64_t any = (comb[0] | comb[1]) | (comb[2] | comb[3]) |
                       (comb[4] | comb[5]) | (comb[6] | comb[7]);
        if (__builtin_expect((any & UINT64_C(0x8000000080000000)) != 0, 0)) {
            check_repair_swiglu(out_bf16 + i, gate + i, up + i, f0);
            check_repair_swiglu(out_bf16 + i + 16, gate + i + 16, up + i + 16, f1);
        }
    }
    for (; i + 16u <= total; i += 16u) {
        __m512 g0 = _mm512_loadu_ps(gate + i);
        __m512 u0 = _mm512_loadu_ps(up + i);
        __m512 e0 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g0));
        __m512 r0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(v_one, e0)), u0);
        store_swiglu(out_bf16 + i, gate + i, up + i, g0, r0);
    }
    for (; i < total; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out_bf16[i] = ace_fp32_to_bf16_rne(silu * up[i]);
    }
}

/* Fused L1-hot micro-tile SwiGLU(Gate[m_rows, n_cols], Up[m_rows, n_cols]) -> BF16 strided store.
 * Called directly per 32x32 / 16x64 micro-tile by Simultaneous 8-TMM ACE codegen, eliminating
 * the entire 1.16 MiB/core FP32 Gate/Up workspace & DDR5 spill while preserving 100% RNE exactness. */
void ace_runtime_swiglu_microtile_bf16_avx10(const float *gate_tile, const float *up_tile,
                                             uint16_t *out_bf16, int32_t m_base,
                                             int32_t n_base, int32_t n_stride,
                                             int32_t m_rows, int32_t n_cols) {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one  = _mm512_set1_ps(1.0f);
    for (int32_t r = 0; r < m_rows; ++r) {
        const float *g_row = gate_tile + (size_t)r * (size_t)n_cols;
        const float *u_row = up_tile   + (size_t)r * (size_t)n_cols;
        uint16_t *dst_row  = out_bf16  + (size_t)(m_base + r) * (size_t)n_stride + (size_t)n_base;
        int32_t c = 0;
        for (; c + 32 <= n_cols; c += 32) {
            __m512 g0 = _mm512_loadu_ps(g_row + c);
            __m512 u0 = _mm512_loadu_ps(u_row + c);
            __m512 g1 = _mm512_loadu_ps(g_row + c + 16);
            __m512 u1 = _mm512_loadu_ps(u_row + c + 16);
            __m512 e0 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g0));
            __m512 e1 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g1));
            __m512 r0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(v_one, e0)), u0);
            __m512 r1 = _mm512_mul_ps(_mm512_div_ps(g1, _mm512_add_ps(v_one, e1)), u1);
            ace_store_cvtneps2bf16(dst_row + c, r0);
            ace_store_cvtneps2bf16(dst_row + c + 16, r1);
            __m512i f0 = swiglu_flag_vec(g0, r0);
            __m512i f1 = swiglu_flag_vec(g1, r1);
            _Alignas(64) uint64_t comb[8];
            _mm512_store_si512(comb, _mm512_or_si512(f0, f1));
            __asm__ volatile("" : "+m"(comb));
            uint64_t any = (comb[0] | comb[1]) | (comb[2] | comb[3]) |
                           (comb[4] | comb[5]) | (comb[6] | comb[7]);
            if (__builtin_expect((any & UINT64_C(0x8000000080000000)) != 0, 0)) {
                check_repair_swiglu(dst_row + c, g_row + c, u_row + c, f0);
                check_repair_swiglu(dst_row + c + 16, g_row + c + 16, u_row + c + 16, f1);
            }
        }
        for (; c + 16 <= n_cols; c += 16) {
            __m512 g0 = _mm512_loadu_ps(g_row + c);
            __m512 u0 = _mm512_loadu_ps(u_row + c);
            __m512 e0 = ace_exp_ps_zmm(_mm512_sub_ps(v_zero, g0));
            __m512 r0 = _mm512_mul_ps(_mm512_div_ps(g0, _mm512_add_ps(v_one, e0)), u0);
            store_swiglu(dst_row + c, g_row + c, u_row + c, g0, r0);
        }
        for (; c < n_cols; ++c) {
            float g = g_row[c];
            float silu = g / (1.0f + expf(-g));
            dst_row[c] = ace_fp32_to_bf16_rne(silu * u_row[c]);
        }
    }
}

/* 1b. AVX-512F Fused TP Partial Reduction + Residual + Optional RMSNorm (exact rank order!) */
void ace_tp_reduce_res_rmsnorm_avx10(const float *partial, size_t stride, int tp,
                                     const float *residual, float *output,
                                     const float *gamma, uint16_t *out_bf16,
                                     int rows, int D, float eps) {
    float sq_buf[16] __attribute__((aligned(64)));
    for (int m = 0; m < rows; ++m) {
        const size_t row_off = (size_t)m * (size_t)D;
        const float *p0 = partial + row_off;
        const float *p1 = p0 + stride;
        const float *p2 = (tp >= 3) ? (p1 + stride) : NULL;
        const float *p3 = (tp >= 4) ? (p2 + stride) : NULL;
        const float *res_row = residual + row_off;
        float *out_row = output + row_off;
        float sum_sq = 0.0f;
        int d = 0;
        if (tp == 8) {
            const float *p4 = p3 + stride;
            const float *p5 = p4 + stride;
            const float *p6 = p5 + stride;
            const float *p7 = p6 + stride;
            for (; d + 16 <= D; d += 16) {
                __m512 s = _mm512_add_ps(_mm512_loadu_ps(p0 + d), _mm512_loadu_ps(p1 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p2 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p3 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p4 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p5 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p6 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p7 + d));
                __m512 v = _mm512_add_ps(s, _mm512_loadu_ps(res_row + d));
                _mm512_storeu_ps(out_row + d, v);
                if (out_bf16) {
                    _mm512_store_ps(sq_buf, _mm512_mul_ps(v, v));
                    for (int k = 0; k < 16; ++k) sum_sq += sq_buf[k];
                }
            }
        } else if (tp == 4) {
            for (; d + 16 <= D; d += 16) {
                __m512 s = _mm512_add_ps(_mm512_loadu_ps(p0 + d), _mm512_loadu_ps(p1 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p2 + d));
                s = _mm512_add_ps(s, _mm512_loadu_ps(p3 + d));
                __m512 v = _mm512_add_ps(s, _mm512_loadu_ps(res_row + d));
                _mm512_storeu_ps(out_row + d, v);
                if (out_bf16) {
                    _mm512_store_ps(sq_buf, _mm512_mul_ps(v, v));
                    for (int k = 0; k < 16; ++k) sum_sq += sq_buf[k];
                }
            }
        } else if (tp == 2) {
            for (; d + 16 <= D; d += 16) {
                __m512 s = _mm512_add_ps(_mm512_loadu_ps(p0 + d), _mm512_loadu_ps(p1 + d));
                __m512 v = _mm512_add_ps(s, _mm512_loadu_ps(res_row + d));
                _mm512_storeu_ps(out_row + d, v);
                if (out_bf16) {
                    _mm512_store_ps(sq_buf, _mm512_mul_ps(v, v));
                    for (int k = 0; k < 16; ++k) sum_sq += sq_buf[k];
                }
            }
        } else {
            for (; d + 16 <= D; d += 16) {
                __m512 s = _mm512_loadu_ps(p0 + d);
                for (int r = 1; r < tp; ++r)
                    s = _mm512_add_ps(s, _mm512_loadu_ps(p0 + (size_t)r * stride + d));
                __m512 v = _mm512_add_ps(s, _mm512_loadu_ps(res_row + d));
                _mm512_storeu_ps(out_row + d, v);
                if (out_bf16) {
                    _mm512_store_ps(sq_buf, _mm512_mul_ps(v, v));
                    for (int k = 0; k < 16; ++k) sum_sq += sq_buf[k];
                }
            }
        }
        for (; d < D; ++d) {
            float s = p0[d];
            for (int r = 1; r < tp; ++r) s += p0[(size_t)r * stride + d];
            float v = s + res_row[d];
            out_row[d] = v;
            if (out_bf16) sum_sq += v * v;
        }
        if (out_bf16) {
            uint16_t *dst = out_bf16 + row_off;
            float inv_rms = 1.0f / sqrtf(sum_sq / (float)D + eps);
            __m512 vinv = _mm512_set1_ps(inv_rms);
            d = 0;
            for (; d + 32 <= D; d += 32) {
                __m512 r0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(out_row + d), vinv),
                                          _mm512_loadu_ps(gamma + d));
                __m512 r1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(out_row + d + 16), vinv),
                                          _mm512_loadu_ps(gamma + d + 16));
                ace_store_cvtneps2bf16(dst + d, r0);
                ace_store_cvtneps2bf16(dst + d + 16, r1);
            }
            for (; d + 16 <= D; d += 16) {
                __m512 r0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(out_row + d), vinv),
                                          _mm512_loadu_ps(gamma + d));
                ace_store_cvtneps2bf16(dst + d, r0);
            }
            for (; d < D; ++d)
                dst[d] = ace_fp32_to_bf16_rne(out_row[d] * inv_rms * gamma[d]);
        }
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
                __asm__("" : "+v"(u0), "+v"(u1));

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
                __asm__("" : "+v"(packed));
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
            __asm__("" : "+v"(rx), "+v"(rw));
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
 *    Vectorizes 16-wide VNNI-2 unpack + multiply strictly within each 32-column panel
 *    (safe for arbitrary head_dim such as 24, 48, 96, 128) with exact left-to-right order. */
float ace_dot_fp32_bf16_panel_avx10(const float *q_fp32, const uint16_t *k_panel,
                                    unsigned capacity, unsigned row, unsigned col,
                                    unsigned dh) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const unsigned odd = row & 1u;
    const size_t row_off = (size_t)(row / 2u) * 64u;
    float sum = 0.0f;
    float prod[16] __attribute__((aligned(64)));
    unsigned a = 0;
    while (a < dh) {
        const unsigned c = col + a;
        const unsigned rem_panel = 32u - (c & 31u);
        if (a + 16u <= dh && rem_panel >= 16u) {
            const size_t base = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c & 31u) * 2u;
            __m512i raw = _mm512_loadu_si512((const void *)(k_panel + base));
            __asm__("" : "+v"(raw));
            __m512 kv = odd ? _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi))
                            : _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
            _mm512_store_ps(prod, _mm512_mul_ps(_mm512_loadu_ps(q_fp32 + a), kv));
            for (int i = 0; i < 16; ++i) sum += prod[i];
            a += 16u;
        } else {
            unsigned step = dh - a;
            if (step > rem_panel) step = rem_panel;
            for (unsigned t = 0; t < step; ++t) {
                const unsigned cc = c + t;
                const size_t ix = (size_t)(cc / 32u) * (size_t)capacity * 32u + row_off + (size_t)(cc & 31u) * 2u + odd;
                sum += q_fp32[a + t] * ace_bf16_to_fp32(k_panel[ix]);
            }
            a += step;
        }
    }
    return sum;
}

/* 7. AVX-512F panel32 VNNI-2 AXPY: acc_fp32[a] += weight * v_panel(row, col+a)
 *    Strictly respects 32-column panel boundaries for arbitrary head_dim. */
void ace_axpy_bf16_panel_avx10(float *acc_fp32, float weight, const uint16_t *v_panel,
                               unsigned capacity, unsigned row, unsigned col,
                               unsigned dh) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512 vw = _mm512_set1_ps(weight);
    const unsigned odd = row & 1u;
    const size_t row_off = (size_t)(row / 2u) * 64u;
    unsigned a = 0;
    while (a < dh) {
        const unsigned c = col + a;
        const unsigned rem_panel = 32u - (c & 31u);
        if (a + 16u <= dh && rem_panel >= 16u) {
            const size_t base = (size_t)(c / 32u) * (size_t)capacity * 32u + row_off + (size_t)(c & 31u) * 2u;
            __m512i raw = _mm512_loadu_si512((const void *)(v_panel + base));
            __asm__("" : "+v"(raw));
            __m512 vv = odd ? _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi))
                            : _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
            __m512 cur = _mm512_loadu_ps(acc_fp32 + a);
            _mm512_storeu_ps(acc_fp32 + a, _mm512_add_ps(cur, _mm512_mul_ps(vw, vv)));
            a += 16u;
        } else {
            unsigned step = dh - a;
            if (step > rem_panel) step = rem_panel;
            for (unsigned t = 0; t < step; ++t) {
                const unsigned cc = c + t;
                const size_t ix = (size_t)(cc / 32u) * (size_t)capacity * 32u + row_off + (size_t)(cc & 31u) * 2u + odd;
                acc_fp32[a + t] += weight * ace_bf16_to_fp32(v_panel[ix]);
            }
            a += step;
        }
    }
}

/* 8. Strong CPU Decode Baseline: 512-bit AVX-512F single-pass batched VNNI2 panel GEMV.
 *    Streams each 32-column weight panel ONCE per micro-batch of up to 4 Decode vectors,
 *    preserving exact increasing-K non-FMA FP32 accumulation order (0 ULP vs PIM/scalar). */
void ace_cpu_batched_panel_gemv_avx10(uint32_t m_eff, const uint16_t *x,
                                      const uint16_t *weights, unsigned stride,
                                      unsigned k, unsigned n, float *y) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    for (uint32_t m0 = 0; m0 < m_eff; m0 += 4u) {
        const uint32_t mb = (m_eff - m0 < 4u) ? (m_eff - m0) : 4u;
        const uint16_t *xm[4];
        float *ym[4];
        for (uint32_t r = 0; r < mb; ++r) {
            xm[r] = x + (size_t)(m0 + r) * (size_t)k;
            ym[r] = y + (size_t)(m0 + r) * (size_t)n;
        }
        for (unsigned j = 0; j < n; j += 32u) {
            const uint16_t *pair = weights + (size_t)j * (size_t)stride;
            __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();

            for (unsigned i = 0; i + 1u < k; i += 2u, pair += 64u) {
                __m512i r0 = _mm512_loadu_si512((const void *)pair);
                __m512i r1 = _mm512_loadu_si512((const void *)(pair + 32u));
                __asm__("" : "+v"(r0), "+v"(r1));

                __m512 w0e = _mm512_castsi512_ps(_mm512_slli_epi32(r0, 16));
                __m512 w0o = _mm512_castsi512_ps(_mm512_and_si512(r0, v_hi));
                __m512 w1e = _mm512_castsi512_ps(_mm512_slli_epi32(r1, 16));
                __m512 w1o = _mm512_castsi512_ps(_mm512_and_si512(r1, v_hi));

                __m512 xe0 = _mm512_set1_ps(ace_bf16_to_fp32(xm[0][i]));
                __m512 xo0 = _mm512_set1_ps(ace_bf16_to_fp32(xm[0][i + 1u]));
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(xe0, w0e));
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(xo0, w0o));
                b0 = _mm512_add_ps(b0, _mm512_mul_ps(xe0, w1e));
                b0 = _mm512_add_ps(b0, _mm512_mul_ps(xo0, w1o));

                if (mb > 1u) {
                    __m512 xe1 = _mm512_set1_ps(ace_bf16_to_fp32(xm[1][i]));
                    __m512 xo1 = _mm512_set1_ps(ace_bf16_to_fp32(xm[1][i + 1u]));
                    a1 = _mm512_add_ps(a1, _mm512_mul_ps(xe1, w0e));
                    a1 = _mm512_add_ps(a1, _mm512_mul_ps(xo1, w0o));
                    b1 = _mm512_add_ps(b1, _mm512_mul_ps(xe1, w1e));
                    b1 = _mm512_add_ps(b1, _mm512_mul_ps(xo1, w1o));
                }
                if (mb > 2u) {
                    __m512 xe2 = _mm512_set1_ps(ace_bf16_to_fp32(xm[2][i]));
                    __m512 xo2 = _mm512_set1_ps(ace_bf16_to_fp32(xm[2][i + 1u]));
                    a2 = _mm512_add_ps(a2, _mm512_mul_ps(xe2, w0e));
                    a2 = _mm512_add_ps(a2, _mm512_mul_ps(xo2, w0o));
                    b2 = _mm512_add_ps(b2, _mm512_mul_ps(xe2, w1e));
                    b2 = _mm512_add_ps(b2, _mm512_mul_ps(xo2, w1o));
                }
                if (mb > 3u) {
                    __m512 xe3 = _mm512_set1_ps(ace_bf16_to_fp32(xm[3][i]));
                    __m512 xo3 = _mm512_set1_ps(ace_bf16_to_fp32(xm[3][i + 1u]));
                    a3 = _mm512_add_ps(a3, _mm512_mul_ps(xe3, w0e));
                    a3 = _mm512_add_ps(a3, _mm512_mul_ps(xo3, w0o));
                    b3 = _mm512_add_ps(b3, _mm512_mul_ps(xe3, w1e));
                    b3 = _mm512_add_ps(b3, _mm512_mul_ps(xo3, w1o));
                }
            }
            if (k & 1u) {
                __m512i r0 = _mm512_loadu_si512((const void *)pair);
                __m512i r1 = _mm512_loadu_si512((const void *)(pair + 32u));
                __asm__("" : "+v"(r0), "+v"(r1));
                __m512 w0e = _mm512_castsi512_ps(_mm512_slli_epi32(r0, 16));
                __m512 w1e = _mm512_castsi512_ps(_mm512_slli_epi32(r1, 16));

                __m512 xe0 = _mm512_set1_ps(ace_bf16_to_fp32(xm[0][k - 1u]));
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(xe0, w0e));
                b0 = _mm512_add_ps(b0, _mm512_mul_ps(xe0, w1e));
                if (mb > 1u) {
                    __m512 xe1 = _mm512_set1_ps(ace_bf16_to_fp32(xm[1][k - 1u]));
                    a1 = _mm512_add_ps(a1, _mm512_mul_ps(xe1, w0e));
                    b1 = _mm512_add_ps(b1, _mm512_mul_ps(xe1, w1e));
                }
                if (mb > 2u) {
                    __m512 xe2 = _mm512_set1_ps(ace_bf16_to_fp32(xm[2][k - 1u]));
                    a2 = _mm512_add_ps(a2, _mm512_mul_ps(xe2, w0e));
                    b2 = _mm512_add_ps(b2, _mm512_mul_ps(xe2, w1e));
                }
                if (mb > 3u) {
                    __m512 xe3 = _mm512_set1_ps(ace_bf16_to_fp32(xm[3][k - 1u]));
                    a3 = _mm512_add_ps(a3, _mm512_mul_ps(xe3, w0e));
                    b3 = _mm512_add_ps(b3, _mm512_mul_ps(xe3, w1e));
                }
            }
            _mm512_storeu_ps(ym[0] + j, a0);
            _mm512_storeu_ps(ym[0] + j + 16u, b0);
            if (mb > 1u) {
                _mm512_storeu_ps(ym[1] + j, a1);
                _mm512_storeu_ps(ym[1] + j + 16u, b1);
            }
            if (mb > 2u) {
                _mm512_storeu_ps(ym[2] + j, a2);
                _mm512_storeu_ps(ym[2] + j + 16u, b2);
            }
            if (mb > 3u) {
                _mm512_storeu_ps(ym[3] + j, a3);
                _mm512_storeu_ps(ym[3] + j + 16u, b3);
            }
        }
    }
}

/* Helper: panel-safe 16-wide VNNI2 row unpack into FP32 scratch buffer */
static inline void ace_unpack_panel32_row_fp32(const uint16_t *panel, unsigned stride,
                                               unsigned row, unsigned col, unsigned dh,
                                               float *dst) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const unsigned odd = row & 1u;
    const size_t row_off = (size_t)(row / 2u) * 64u;
    unsigned a = 0;
    while (a < dh) {
        const unsigned c = col + a;
        const unsigned rem = 32u - (c & 31u);
        if (a + 16u <= dh && rem >= 16u) {
            const size_t base = (size_t)(c / 32u) * (size_t)stride * 32u + row_off + (size_t)(c & 31u) * 2u;
            __m512i raw = _mm512_loadu_si512((const void *)(panel + base));
            __asm__("" : "+v"(raw));
            __m512 kv = odd ? _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi))
                            : _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
            _mm512_storeu_ps(dst + a, kv);
            a += 16u;
        } else {
            unsigned step = dh - a;
            if (step > rem) step = rem;
            for (unsigned t = 0; t < step; ++t) {
                const unsigned cc = c + t;
                const size_t ix = (size_t)(cc / 32u) * (size_t)stride * 32u + row_off + (size_t)(cc & 31u) * 2u + odd;
                dst[a + t] = ace_bf16_to_fp32(panel[ix]);
            }
            a += step;
        }
    }
}

/* 9. Strong CPU Decode Baseline: GQA-reused AVX-512F QK (reads each K row ONCE for all g heads) */
void ace_cpu_batched_gqa_qk_avx10(uint32_t g, const uint16_t *q_bf16,
                                  const uint16_t *k_panel, unsigned stride,
                                  unsigned dh, unsigned rows, unsigned col,
                                  float *y_out) {
    float q_buf[256] __attribute__((aligned(64)));
    float k_row[256] __attribute__((aligned(64)));
    float prod[16] __attribute__((aligned(64)));
    if (dh > 256u) {
        for (uint32_t r = 0; r < g; ++r) {
            const uint16_t *qr = q_bf16 + (size_t)r * dh;
            float *yr = y_out + (size_t)r * rows;
            for (unsigned t = 0; t < rows; ++t) {
                float sum = 0.0f;
                for (unsigned a = 0; a < dh; ++a) {
                    const unsigned cc = col + a;
                    const size_t ix = (size_t)(cc / 32u) * (size_t)stride * 32u +
                                      (size_t)(t / 2u) * 64u + (size_t)(cc & 31u) * 2u + (t & 1u);
                    sum += ace_bf16_to_fp32(qr[a]) * ace_bf16_to_fp32(k_panel[ix]);
                }
                yr[t] = sum;
            }
        }
        return;
    }
    /* Stream each cached K row once, evaluate all g query heads against it */
    for (unsigned t = 0; t < rows; ++t) {
        ace_unpack_panel32_row_fp32(k_panel, stride, t, col, dh, k_row);
        for (uint32_t r = 0; r < g; ++r) {
            const uint16_t *qr = q_bf16 + (size_t)r * dh;
            for (unsigned a = 0; a < dh; ++a) q_buf[a] = ace_bf16_to_fp32(qr[a]);
            float sum = 0.0f;
            unsigned a = 0;
            for (; a + 16u <= dh; a += 16u) {
                _mm512_store_ps(prod, _mm512_mul_ps(_mm512_loadu_ps(q_buf + a), _mm512_loadu_ps(k_row + a)));
                for (int i = 0; i < 16; ++i) sum += prod[i];
            }
            for (; a < dh; ++a) sum += q_buf[a] * k_row[a];
            y_out[(size_t)r * rows + t] = sum;
        }
    }
}

/* 10. Strong CPU Decode Baseline: GQA-reused AVX-512F PV (reads each V row ONCE for all g heads) */
void ace_cpu_batched_gqa_pv_avx10(uint32_t g, const uint16_t *prob_bf16,
                                  const uint16_t *v_panel, unsigned stride,
                                  unsigned rows, unsigned dh, unsigned col,
                                  float *y_out) {
    float v_row[256] __attribute__((aligned(64)));
    memset(y_out, 0, (size_t)g * (size_t)dh * sizeof(float));
    if (dh > 256u) {
        for (unsigned t = 0; t < rows; ++t) {
            for (unsigned a = 0; a < dh; ++a) {
                const unsigned cc = col + a;
                const size_t ix = (size_t)(cc / 32u) * (size_t)stride * 32u +
                                  (size_t)(t / 2u) * 64u + (size_t)(cc & 31u) * 2u + (t & 1u);
                float vv = ace_bf16_to_fp32(v_panel[ix]);
                for (uint32_t r = 0; r < g; ++r)
                    y_out[(size_t)r * dh + a] += ace_bf16_to_fp32(prob_bf16[(size_t)r * rows + t]) * vv;
            }
        }
        return;
    }
    for (unsigned t = 0; t < rows; ++t) {
        ace_unpack_panel32_row_fp32(v_panel, stride, t, col, dh, v_row);
        for (uint32_t r = 0; r < g; ++r) {
            const float p = ace_bf16_to_fp32(prob_bf16[(size_t)r * rows + t]);
            const __m512 vp = _mm512_set1_ps(p);
            float *acc = y_out + (size_t)r * dh;
            unsigned a = 0;
            for (; a + 16u <= dh; a += 16u) {
                __m512 cur = _mm512_loadu_ps(acc + a);
                __m512 vv = _mm512_loadu_ps(v_row + a);
                _mm512_storeu_ps(acc + a, _mm512_add_ps(cur, _mm512_mul_ps(vp, vv)));
            }
            for (; a < dh; ++a) acc[a] += p * v_row[a];
        }
    }
}

/* Helper: dual-row VNNI-2 panel32 unpack (reads each 64B line ONCE for rows 2p & 2p+1).
 * Precondition: (col & 15) == 0 && (dh & 15) == 0, dst_even/dst_odd 64B aligned. */
static inline void ace_unpack_panel32_pair_fp32(const uint16_t *panel, unsigned stride,
                                                unsigned row_even, unsigned col, unsigned dh,
                                                float *dst_even, float *dst_odd) {
    const __m512i v_hi = _mm512_set1_epi32((int)0xFFFF0000u);
    const size_t row_off = (size_t)(row_even / 2u) * 64u;
    for (unsigned a = 0; a < dh; a += 16u) {
        const unsigned c = col + a;
        const size_t base = (size_t)(c / 32u) * (size_t)stride * 32u + row_off + (size_t)(c & 31u) * 2u;
        __m512i raw = _mm512_loadu_si512((const void *)(panel + base));
        __asm__("" : "+v"(raw));
        __m512 ve = _mm512_castsi512_ps(_mm512_slli_epi32(raw, 16));
        __m512 vo = _mm512_castsi512_ps(_mm512_and_si512(raw, v_hi));
        _mm512_store_ps(dst_even + a, ve);
        if (dst_odd) _mm512_store_ps(dst_odd + a, vo);
    }
}

static float decode_exp_sum_avx10(float *scores, unsigned rows, float peak);

__attribute__((noinline, target("no-avx")))
static float prefill_hmax16_and_tail_scalar(const float *pbuf, const float *sc,
                                            unsigned j, unsigned rows) {
    float peak = -INFINITY;
    for (int k = 0; k < 16; ++k)
        if (pbuf[k] > peak) peak = pbuf[k];
    for (; j < rows; ++j)
        if (sc[j] > peak) peak = sc[j];
    return peak;
}

/* Keep rows < 16 scalar softmax out of AVX codegen so GCC never emits VEX
 * vcmpless + vblendvps (unsupported by gem5 Patch-0008 O3 decoder). */
__attribute__((noinline, target("no-avx")))
static void prefill_softmax_short_scalar(float *sc, unsigned rows) {
    float peak = -INFINITY;
    for (unsigned j = 0; j < rows; ++j)
        if (sc[j] > peak) peak = sc[j];
    float denom = 0.0f;
    for (unsigned j = 0; j < rows; ++j) {
        sc[j] = expf(sc[j] - peak);
        denom += sc[j];
    }
    const float inv = 1.0f / denom;
    for (unsigned j = 0; j < rows; ++j)
        sc[j] = sc[j] * inv;
}

static inline void ace_prefetch_panel32_block(const uint16_t *panel, unsigned stride,
                                              unsigned row_even, unsigned col, unsigned dh) {
    const size_t row_off = (size_t)(row_even / 2u) * 64u;
    for (unsigned a = 0; a < dh; a += 32u) {
        const unsigned c = col + a;
        const size_t base = (size_t)(c / 32u) * (size_t)stride * 32u + row_off;
        _mm_prefetch((const char *)(panel + base), _MM_HINT_T0);
        _mm_prefetch((const char *)(panel + base + 256u), _MM_HINT_T0);
    }
}

/* 11. Exact 0-ULP Block-Tiled AVX-512F Prefill GQA Causal Attention over panel32 KV cache.
 *     - Zero malloc (96 KiB stack scratch), lock-free across 4P/8P workers.
 *     - 16K-float score buffer doubles query batch size B on long contexts (S>=1024),
 *       halving K/V panel32 unpacks and kt transposes.
 *     - Non-FMA left-to-right Q*K^T (4x16 register tiled, 2x a-unrolled, cache-blocked kt),
 *       0-ULP 16-wide AVX-512F Softmax (reusing verified decode_exp_sum_avx10), and
 *       register-resident non-FMA P*V (dh==128 & dh==32) with fused VCVTNEPS2BF16 store.
 *     - Returns 1 if handled, 0 if caller should fall back to attention_row(). */
int ace_slice_causal_attn_avx10(const float *q_s, const uint16_t *k_panel,
                                const uint16_t *v_panel, unsigned capacity,
                                float *attn_f_s, uint16_t *attn_b_s,
                                int pos_offset, const int *row_ids, int n_rows,
                                int Hq, int Hkv, int dh, float scale) {
    if (n_rows <= 0) return 1;
    if (dh <= 0 || dh > 256 || (dh & 15) != 0 || Hkv <= 0 || Hq < Hkv || (Hq % Hkv) != 0)
        return 0;
    int max_row = 0;
    for (int r = 0; r < n_rows; ++r) {
        int ri = row_ids ? row_ids[r] : r;
        if (ri > max_row) max_row = ri;
    }
    const int global_t_len = pos_offset + max_row + 1;
    if (((global_t_len + 15) & ~15) > 16384) return 0;

    const int group = Hq / Hkv;
    const int total_q = n_rows * group;
    const __m512 v_scale = _mm512_set1_ps(scale);

    float sbuf[16384] __attribute__((aligned(64)));
    float kvbuf[16 * 256] __attribute__((aligned(64)));
    float kt[256 * 16] __attribute__((aligned(64)));
    float pbuf[16] __attribute__((aligned(64)));

    const float *q_ptr[16];
    size_t q_off[16];
    int q_t[16];

    for (int kvh = 0; kvh < Hkv; ++kvh) {
        const unsigned col = (unsigned)(kvh * dh);
        int q_base = 0;
        while (q_base < total_q) {
            int B = 0;
            int batch_max_t = 0;
            int s_stride = 16;
            while (q_base + B < total_q && B < 16) {
                int idx = q_base + B;
                int r = idx / group;
                int g = idx % group;
                int ri = row_ids ? row_ids[r] : r;
                int t = pos_offset + ri;
                int next_max = t > batch_max_t ? t : batch_max_t;
                int next_stride = (next_max + 1 + 15) & ~15;
                if (B > 0 && (B + 1) * next_stride > 16384) break;
                batch_max_t = next_max;
                s_stride = next_stride;
                int h = kvh * group + g;
                size_t off = (size_t)(ri * Hq + h) * (size_t)dh;
                q_ptr[B] = q_s + off;
                q_off[B] = off;
                q_t[B] = t;
                ++B;
            }
            q_base += B;
            const int batch_t_len = batch_max_t + 1;

            /* Phase 1: 4x16 register-tiled non-FMA Q * K^T in exact a=0..dh-1 order */
            for (int jb = 0; jb < batch_t_len; jb += 16) {
                if (jb + 16 < batch_t_len)
                    ace_prefetch_panel32_block(k_panel, capacity, (unsigned)(jb + 16), col, (unsigned)dh);
                const int k_cnt = (batch_t_len - jb < 16) ? (batch_t_len - jb) : 16;
                for (int k = 0; k < k_cnt; k += 2) {
                    ace_unpack_panel32_pair_fp32(
                        k_panel, capacity, (unsigned)(jb + k), col, (unsigned)dh,
                        kvbuf + (size_t)k * (size_t)dh,
                        (k + 1 < k_cnt) ? (kvbuf + (size_t)(k + 1) * (size_t)dh) : NULL);
                }
                for (int k = k_cnt; k < 16; ++k)
                    memset(kvbuf + (size_t)k * (size_t)dh, 0, (size_t)dh * sizeof(float));
                /* Cache-blocked 8x16 transpose eliminates 512B L1D conflict stride */
                for (int a0 = 0; a0 < dh; a0 += 8) {
                    for (int k = 0; k < 16; ++k) {
                        const float *src = kvbuf + (size_t)k * (size_t)dh + (size_t)a0;
                        kt[(size_t)(a0 + 0) * 16u + (size_t)k] = src[0];
                        kt[(size_t)(a0 + 1) * 16u + (size_t)k] = src[1];
                        kt[(size_t)(a0 + 2) * 16u + (size_t)k] = src[2];
                        kt[(size_t)(a0 + 3) * 16u + (size_t)k] = src[3];
                        kt[(size_t)(a0 + 4) * 16u + (size_t)k] = src[4];
                        kt[(size_t)(a0 + 5) * 16u + (size_t)k] = src[5];
                        kt[(size_t)(a0 + 6) * 16u + (size_t)k] = src[6];
                        kt[(size_t)(a0 + 7) * 16u + (size_t)k] = src[7];
                    }
                }
                int b = 0;
                for (; b + 4 <= B; b += 4) {
                    if (q_t[b] < jb && q_t[b + 1] < jb && q_t[b + 2] < jb && q_t[b + 3] < jb)
                        continue;
                    const float *q0 = q_ptr[b], *q1 = q_ptr[b + 1];
                    const float *q2 = q_ptr[b + 2], *q3 = q_ptr[b + 3];
                    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                    const float *kp = kt;
                    for (int a = 0; a < dh; a += 2, kp += 32) {
                        __m512 kv0 = _mm512_load_ps(kp);
                        __m512 kv1 = _mm512_load_ps(kp + 16);
                        s0 = _mm512_add_ps(s0, _mm512_mul_ps(_mm512_set1_ps(q0[a]), kv0));
                        s1 = _mm512_add_ps(s1, _mm512_mul_ps(_mm512_set1_ps(q1[a]), kv0));
                        s2 = _mm512_add_ps(s2, _mm512_mul_ps(_mm512_set1_ps(q2[a]), kv0));
                        s3 = _mm512_add_ps(s3, _mm512_mul_ps(_mm512_set1_ps(q3[a]), kv0));
                        s0 = _mm512_add_ps(s0, _mm512_mul_ps(_mm512_set1_ps(q0[a + 1]), kv1));
                        s1 = _mm512_add_ps(s1, _mm512_mul_ps(_mm512_set1_ps(q1[a + 1]), kv1));
                        s2 = _mm512_add_ps(s2, _mm512_mul_ps(_mm512_set1_ps(q2[a + 1]), kv1));
                        s3 = _mm512_add_ps(s3, _mm512_mul_ps(_mm512_set1_ps(q3[a + 1]), kv1));
                    }
                    _mm512_store_ps(sbuf + (size_t)(b + 0) * (size_t)s_stride + jb, _mm512_mul_ps(s0, v_scale));
                    _mm512_store_ps(sbuf + (size_t)(b + 1) * (size_t)s_stride + jb, _mm512_mul_ps(s1, v_scale));
                    _mm512_store_ps(sbuf + (size_t)(b + 2) * (size_t)s_stride + jb, _mm512_mul_ps(s2, v_scale));
                    _mm512_store_ps(sbuf + (size_t)(b + 3) * (size_t)s_stride + jb, _mm512_mul_ps(s3, v_scale));
                }
                for (; b < B; ++b) {
                    if (q_t[b] < jb) continue;
                    const float *q0 = q_ptr[b];
                    __m512 s0 = _mm512_setzero_ps();
                    const float *kp = kt;
                    for (int a = 0; a < dh; a += 2, kp += 32) {
                        __m512 kv0 = _mm512_load_ps(kp);
                        __m512 kv1 = _mm512_load_ps(kp + 16);
                        s0 = _mm512_add_ps(s0, _mm512_mul_ps(_mm512_set1_ps(q0[a]), kv0));
                        s0 = _mm512_add_ps(s0, _mm512_mul_ps(_mm512_set1_ps(q0[a + 1]), kv1));
                    }
                    _mm512_store_ps(sbuf + (size_t)b * (size_t)s_stride + jb, _mm512_mul_ps(s0, v_scale));
                }
            }

            /* Phase 2: Exact 0-ULP 16-wide AVX-512F causal Softmax (0 ULP vs scalar) */
            for (int b = 0; b < B; ++b) {
                float *sc = sbuf + (size_t)b * (size_t)s_stride;
                const unsigned rows = (unsigned)(q_t[b] + 1);
                if (rows < 16u) {
                    prefill_softmax_short_scalar(sc, rows);
                    continue;
                }
                __m512 v_peak = _mm512_set1_ps(-INFINITY);
                unsigned j = 0;
                for (; j + 16u <= rows; j += 16u)
                    v_peak = _mm512_max_ps(v_peak, _mm512_load_ps(sc + j));
                _mm512_store_ps(pbuf, v_peak);
                __asm__ volatile("" : "+m"(pbuf));
                const float peak = prefill_hmax16_and_tail_scalar(pbuf, sc, j, rows);
                const float denom = decode_exp_sum_avx10(sc, rows, peak);
                const float inv = 1.0f / denom;
                const __m512 v_inv = _mm512_set1_ps(inv);
                j = 0;
                for (; j + 16u <= rows; j += 16u)
                    _mm512_store_ps(sc + j, _mm512_mul_ps(_mm512_load_ps(sc + j), v_inv));
                for (; j < rows; ++j)
                    sc[j] = sc[j] * inv;
            }

            /* Phase 3: Tiled V-unpack + register-resident non-FMA P*V + VCVTNEPS2BF16 */
            for (int jb = 0; jb < batch_t_len; jb += 16) {
                if (jb + 16 < batch_t_len)
                    ace_prefetch_panel32_block(v_panel, capacity, (unsigned)(jb + 16), col, (unsigned)dh);
                const int k_cnt = (batch_t_len - jb < 16) ? (batch_t_len - jb) : 16;
                for (int k = 0; k < k_cnt; k += 2) {
                    ace_unpack_panel32_pair_fp32(
                        v_panel, capacity, (unsigned)(jb + k), col, (unsigned)dh,
                        kvbuf + (size_t)k * (size_t)dh,
                        (k + 1 < k_cnt) ? (kvbuf + (size_t)(k + 1) * (size_t)dh) : NULL);
                }
                for (int b = 0; b < B; ++b) {
                    const int t = q_t[b];
                    if (jb > t) continue;
                    const int k_end = (t - jb + 1 < 16) ? (t - jb + 1) : 16;
                    const int is_first = (jb == 0);
                    const int is_last = (jb + k_end > t);
                    const float *sc = sbuf + (size_t)b * (size_t)s_stride + jb;
                    float *out_f = attn_f_s + q_off[b];
                    uint16_t *out_b = attn_b_s + q_off[b];
                    if (dh == 128) {
                        __m512 o0 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 0);
                        __m512 o1 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 16);
                        __m512 o2 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 32);
                        __m512 o3 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 48);
                        __m512 o4 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 64);
                        __m512 o5 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 80);
                        __m512 o6 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 96);
                        __m512 o7 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 112);
                        const float *vk = kvbuf;
                        for (int k = 0; k < k_end; ++k, vk += 128) {
                            __m512 vp = _mm512_set1_ps(sc[k]);
                            o0 = _mm512_add_ps(o0, _mm512_mul_ps(vp, _mm512_load_ps(vk + 0)));
                            o1 = _mm512_add_ps(o1, _mm512_mul_ps(vp, _mm512_load_ps(vk + 16)));
                            o2 = _mm512_add_ps(o2, _mm512_mul_ps(vp, _mm512_load_ps(vk + 32)));
                            o3 = _mm512_add_ps(o3, _mm512_mul_ps(vp, _mm512_load_ps(vk + 48)));
                            o4 = _mm512_add_ps(o4, _mm512_mul_ps(vp, _mm512_load_ps(vk + 64)));
                            o5 = _mm512_add_ps(o5, _mm512_mul_ps(vp, _mm512_load_ps(vk + 80)));
                            o6 = _mm512_add_ps(o6, _mm512_mul_ps(vp, _mm512_load_ps(vk + 96)));
                            o7 = _mm512_add_ps(o7, _mm512_mul_ps(vp, _mm512_load_ps(vk + 112)));
                        }
                        _mm512_storeu_ps(out_f + 0, o0);
                        _mm512_storeu_ps(out_f + 16, o1);
                        _mm512_storeu_ps(out_f + 32, o2);
                        _mm512_storeu_ps(out_f + 48, o3);
                        _mm512_storeu_ps(out_f + 64, o4);
                        _mm512_storeu_ps(out_f + 80, o5);
                        _mm512_storeu_ps(out_f + 96, o6);
                        _mm512_storeu_ps(out_f + 112, o7);
                        if (is_last) {
                            ace_store_cvtneps2bf16(out_b + 0, o0);
                            ace_store_cvtneps2bf16(out_b + 16, o1);
                            ace_store_cvtneps2bf16(out_b + 32, o2);
                            ace_store_cvtneps2bf16(out_b + 48, o3);
                            ace_store_cvtneps2bf16(out_b + 64, o4);
                            ace_store_cvtneps2bf16(out_b + 80, o5);
                            ace_store_cvtneps2bf16(out_b + 96, o6);
                            ace_store_cvtneps2bf16(out_b + 112, o7);
                        }
                    } else if (dh == 32) {
                        __m512 o0 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 0);
                        __m512 o1 = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + 16);
                        const float *vk = kvbuf;
                        for (int k = 0; k < k_end; ++k, vk += 32) {
                            __m512 vp = _mm512_set1_ps(sc[k]);
                            o0 = _mm512_add_ps(o0, _mm512_mul_ps(vp, _mm512_load_ps(vk + 0)));
                            o1 = _mm512_add_ps(o1, _mm512_mul_ps(vp, _mm512_load_ps(vk + 16)));
                        }
                        _mm512_storeu_ps(out_f + 0, o0);
                        _mm512_storeu_ps(out_f + 16, o1);
                        if (is_last) {
                            ace_store_cvtneps2bf16(out_b + 0, o0);
                            ace_store_cvtneps2bf16(out_b + 16, o1);
                        }
                    } else {
                        for (int db = 0; db < dh; db += 16) {
                            __m512 o = is_first ? _mm512_setzero_ps() : _mm512_loadu_ps(out_f + db);
                            for (int k = 0; k < k_end; ++k) {
                                __m512 vp = _mm512_set1_ps(sc[k]);
                                o = _mm512_add_ps(o, _mm512_mul_ps(vp, _mm512_load_ps(kvbuf + (size_t)k * (size_t)dh + db)));
                            }
                            _mm512_storeu_ps(out_f + db, o);
                            if (is_last) ace_store_cvtneps2bf16(out_b + db, o);
                        }
                    }
                }
            }
        }
    }
    return 1;
}

/* 12. Exact 0-ULP AVX-512F Decode post-op helpers (P1 #3 async Decode pipeline) */
void ace_add_fp32_avx10(float *dst, const float *a, const float *b, size_t n) {
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        __m512 r0 = _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 r1 = _mm512_add_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u));
        _mm512_storeu_ps(dst + i, r0);
        _mm512_storeu_ps(dst + i + 16u, r1);
    }
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}

void ace_fp32_to_bf16_avx10(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        ace_store_cvtneps2bf16(dst + i, _mm512_loadu_ps(src + i));
        ace_store_cvtneps2bf16(dst + i + 16u, _mm512_loadu_ps(src + i + 16u));
    }
    for (; i + 16u <= n; i += 16u) {
        ace_store_cvtneps2bf16(dst + i, _mm512_loadu_ps(src + i));
    }
    for (; i < n; ++i) dst[i] = ace_fp32_to_bf16_rne(src[i]);
}

__attribute__((noinline, target("no-avx")))
static void decode_softmax_exact_scalar(const float *sc, float *scores_scratch,
                                        uint16_t *prob_out, unsigned rows, float scale) {
    float peak = -INFINITY, sum = 0.0f;
    for (unsigned t = 0; t < rows; ++t) {
        float v = sc[t] * scale;
        scores_scratch[t] = v;
        if (v > peak) peak = v;
    }
    for (unsigned t = 0; t < rows; ++t) {
        scores_scratch[t] = expf(scores_scratch[t] - peak);
        sum += scores_scratch[t];
    }
    float inv = 1.0f / sum;
    for (unsigned t = 0; t < rows; ++t)
        prob_out[t] = ace_fp32_to_bf16_rne(scores_scratch[t] * inv);
}

__attribute__((noinline, target("no-avx")))
static float hmax16_and_tail_scalar(const float *pbuf, const float *sc,
                                    float *scores_scratch, unsigned t,
                                    unsigned rows, float scale) {
    float peak = -INFINITY;
    for (int k = 0; k < 16; ++k)
        if (pbuf[k] > peak) peak = pbuf[k];
    for (; t < rows; ++t) {
        float v = sc[t] * scale;
        scores_scratch[t] = v;
        if (v > peak) peak = v;
    }
    return peak;
}

/* P7: Exhaustively verified 0-ULP 16-wide compensated double-float FMA expf(x)
 * for x <= 0 using ONLY gem5 Patch-0008 EVEX.512 FP32 + INT32 instructions
 * (zero k-masks, zero FP64 EVEX). Verified 0 / 1,120,927,745 diffs vs glibc expf
 * across all negative FP32 inputs in [-104, 0] with ~1.55% single-lane repairs. */
__attribute__((noinline, target("no-avx")))
static float repair_exp_lane_and_sum(float *scores, const float *orig_diff,
                                     const uint64_t *flags, unsigned base,
                                     unsigned count, float sum) {
    for (unsigned k = 0; k < count; ++k) {
        if (flags && (flags[k / 2u] & (UINT64_C(1) << (31u + 32u * (k & 1u)))))
            scores[base + k] = expf(orig_diff[k]);
        sum += scores[base + k];
    }
    return sum;
}

__attribute__((noinline, target("no-avx")))
static float decode_exp_tail_scalar(float *scores, unsigned t, unsigned rows,
                                    float peak, float sum) {
    for (; t < rows; ++t) {
        scores[t] = expf(scores[t] - peak);
        sum += scores[t];
    }
    return sum;
}

static float decode_exp_sum_avx10(float *scores, unsigned rows, float peak) {
    const __m512 v_peak   = _mm512_set1_ps(peak);
    const __m512 v_lo     = _mm512_set1_ps(-104.0f);
    const __m512 v_log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 v_magic  = _mm512_set1_ps(12582912.0f);
    const __m512 v_ln2hi  = _mm512_set1_ps(0x1.62e400p-1f);
    const __m512 v_ln2mid = _mm512_set1_ps(0x1.7f7c00p-20f);
    const __m512 v_ln2lo  = _mm512_set1_ps(0x1.1cf780p-36f);
    const __m512 c9       = _mm512_set1_ps(2.75573192e-6f);
    const __m512 c8       = _mm512_set1_ps(2.48015873e-5f);
    const __m512 c7       = _mm512_set1_ps(1.98412698e-4f);
    const __m512 c6       = _mm512_set1_ps(1.38888889e-3f);
    const __m512 c5       = _mm512_set1_ps(8.33333377e-3f);
    const __m512 c4       = _mm512_set1_ps(4.16666679e-2f);
    const __m512 c3_hi    = _mm512_set1_ps(0x1.555556p-3f);
    const __m512 c3_lo    = _mm512_set1_ps(-0x1.555556p-28f);
    const __m512 c_half   = _mm512_set1_ps(0.5f);
    const __m512 c1       = _mm512_set1_ps(1.0f);

    const __m512i v_one      = _mm512_set1_epi32(1);
    const __m512i v_exp_mask = _mm512_set1_epi32(0x7f800000);
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i v_sh24_tol = _mm512_set1_epi32((24 << 23) + 0x00100000);
    const __m512i v_sub_lim  = _mm512_set1_epi32((int)0xc2adffffu);
    const __m512i v_127      = _mm512_set1_epi32(127);

    float diff_buf[16] __attribute__((aligned(64)));
    uint64_t fbuf[8] __attribute__((aligned(64)));
    float sum = 0.0f;
    unsigned t = 0;
    for (; t + 16u <= rows; t += 16u) {
        __m512 orig_x = _mm512_sub_ps(_mm512_loadu_ps(scores + t), v_peak);
        __m512 x = _mm512_max_ps(orig_x, v_lo);
        __m512 z = _mm512_fmadd_ps(x, v_log2e, v_magic);
        __m512 n = _mm512_sub_ps(z, v_magic);

        __m512 r1   = _mm512_fnmadd_ps(n, v_ln2hi, x);
        __m512 tmid = _mm512_mul_ps(n, v_ln2mid);
        __m512 r_hi = _mm512_sub_ps(r1, tmid);
        __m512 r_e  = _mm512_sub_ps(_mm512_sub_ps(r1, r_hi), tmid);
        __m512 r_lo = _mm512_fnmadd_ps(n, v_ln2lo, r_e);

        __m512 r2_hi = _mm512_mul_ps(r_hi, r_hi);
        __m512 r2_lo = _mm512_fmsub_ps(r_hi, r_hi, r2_hi);
        __m512 r3    = _mm512_mul_ps(r2_hi, r_hi);
        __m512 r4    = _mm512_mul_ps(r2_hi, r2_hi);

        __m512 p = _mm512_fmadd_ps(c9, r_hi, c8);
        p = _mm512_fmadd_ps(p, r_hi, c7);
        p = _mm512_fmadd_ps(p, r_hi, c6);
        p = _mm512_fmadd_ps(p, r_hi, c5);
        p = _mm512_fmadd_ps(p, r_hi, c4);
        __m512 q_tail = _mm512_fmadd_ps(r4, p, _mm512_mul_ps(r3, c3_lo));
        q_tail = _mm512_fmadd_ps(_mm512_mul_ps(r2_lo, r_hi), c3_hi, q_tail);
        __m512 q = _mm512_fmadd_ps(r3, c3_hi, q_tail);

        __m512 h2_hi = _mm512_mul_ps(c_half, r2_hi);
        __m512 h2_lo = _mm512_mul_ps(c_half, r2_lo);
        __m512 s1 = _mm512_add_ps(c1, r_hi);
        __m512 e1 = _mm512_sub_ps(r_hi, _mm512_sub_ps(s1, c1));
        __m512 s2 = _mm512_add_ps(s1, h2_hi);
        __m512 e2 = _mm512_sub_ps(h2_hi, _mm512_sub_ps(s2, s1));

        __m512 rem  = _mm512_add_ps(_mm512_add_ps(e1, e2), h2_lo);
        rem         = _mm512_fmadd_ps(r_lo, s2, _mm512_add_ps(rem, q));
        __m512 mant = _mm512_add_ps(s2, rem);
        __m512 res  = _mm512_sub_ps(rem, _mm512_sub_ps(mant, s2));

        __m512i zi = _mm512_castps_si512(z);
        __m512i ni = _mm512_srai_epi32(_mm512_slli_epi32(zi, 22), 22);
        __m512 p2  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ni, v_127), 23));
        __m512 y   = _mm512_mul_ps(mant, p2);
        _mm512_storeu_ps(scores + t, y);

        /* Check near-tie residual OR subnormal/underflow (orig_x <= -87.0f) */
        __m512i mb = _mm512_castps_si512(mant);
        __m512i exp_m = _mm512_and_si512(_mm512_sub_epi32(mb, v_one), v_exp_mask);
        __m512i thresh = _mm512_sub_epi32(exp_m, v_sh24_tol);
        __m512i abs_res = _mm512_and_si512(_mm512_castps_si512(res), v_abs_mask);
        __m512i near_tie = _mm512_sub_epi32(thresh, abs_res);
        __m512i xb = _mm512_castps_si512(orig_x);
        __m512i sub_flag = _mm512_and_si512(xb, _mm512_sub_epi32(v_sub_lim, xb));
        __m512i flags = _mm512_or_si512(near_tie, sub_flag);
        _mm512_store_si512(fbuf, flags);
        __asm__ volatile("" : "+m"(fbuf));
        uint64_t any = (fbuf[0] | fbuf[1]) | (fbuf[2] | fbuf[3]) |
                       (fbuf[4] | fbuf[5]) | (fbuf[6] | fbuf[7]);
        if (__builtin_expect((any & UINT64_C(0x8000000080000000)) != 0, 0)) {
            _mm512_store_ps(diff_buf, orig_x);
            __asm__ volatile("" : "+m"(diff_buf));
            sum = repair_exp_lane_and_sum(scores, diff_buf, fbuf, t, 16u, sum);
        } else {
            /* Exact left-to-right FP32 summation order */
            for (unsigned k = 0; k < 16u; ++k) sum += scores[t + k];
        }
    }
    if (t < rows) sum = decode_exp_tail_scalar(scores, t, rows, peak, sum);
    return sum;
}

void ace_decode_softmax_bf16_avx10(const float *sc, float *scores_scratch,
                                   uint16_t *prob_out, unsigned rows, float scale) {
    if (rows < 16u) {
        decode_softmax_exact_scalar(sc, scores_scratch, prob_out, rows, scale);
        return;
    }
    const __m512 v_scale = _mm512_set1_ps(scale);
    __m512 v_peak = _mm512_set1_ps(-INFINITY);
    unsigned t = 0;
    for (; t + 16u <= rows; t += 16u) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(sc + t), v_scale);
        _mm512_storeu_ps(scores_scratch + t, v);
        v_peak = _mm512_max_ps(v_peak, v);
    }
    float pbuf[16] __attribute__((aligned(64)));
    _mm512_store_ps(pbuf, v_peak);
    __asm__ volatile("" : "+m"(pbuf));
    float peak = hmax16_and_tail_scalar(pbuf, sc, scores_scratch, t, rows, scale);

    const float inv = 1.0f / decode_exp_sum_avx10(scores_scratch, rows, peak);
    const __m512 v_inv = _mm512_set1_ps(inv);
    t = 0;
    for (; t + 16u <= rows; t += 16u) {
        __m512 p = _mm512_mul_ps(_mm512_loadu_ps(scores_scratch + t), v_inv);
        /* VCVTNEPS2BF16 flushes FP32 subnormals. Reproduce the scalar
         * integer RNE conversion if a positive probability is subnormal. */
        __m512i bits = _mm512_castps_si512(p);
        __m512i tiny = _mm512_sub_epi32(bits, _mm512_set1_epi32(0x00800000));
        _Alignas(64) uint64_t flags[8];
        _mm512_store_si512(flags, tiny);
        __asm__ volatile("" : "+m"(flags));
        uint64_t any = (flags[0] | flags[1]) | (flags[2] | flags[3]) |
                       (flags[4] | flags[5]) | (flags[6] | flags[7]);
        if (__builtin_expect((any & UINT64_C(0x8000000080000000)) != 0, 0)) {
            _mm512_store_ps(pbuf, p);
            __asm__ volatile("" : "+m"(pbuf));
            for (unsigned i = 0; i < 16; ++i)
                prob_out[t + i] = ace_fp32_to_bf16_rne(pbuf[i]);
        } else {
            ace_store_cvtneps2bf16(prob_out + t, p);
        }
    }
    for (; t < rows; ++t)
        prob_out[t] = ace_fp32_to_bf16_rne(scores_scratch[t] * inv);
}

/* 13. P7: Maskless 16-wide AVX-512F FP32 Argmax with exact first-index tie
 * breaking and bitwise !isfinite verification (zero k-masks, zero vblendvps). */
__attribute__((noinline, target("no-avx")))
static float argmax_hmax16_scalar(const float *pbuf) {
    float m = pbuf[0];
    for (int k = 1; k < 16; ++k)
        if (pbuf[k] > m) m = pbuf[k];
    return m;
}

__attribute__((noinline, target("no-avx")))
static void argmax_scan_range_scalar(const float *logits, unsigned begin, unsigned end,
                                     float *best_val, uint32_t *best_tok, int check_nf,
                                     int *nf_out) {
    float b = *best_val;
    uint32_t tok = *best_tok;
    for (unsigned i = begin; i < end; ++i) {
        float v = logits[i];
        if (check_nf && !isfinite(v)) {
            if (nf_out) *nf_out = 1;
            return;
        }
        if (v > b) {
            b = v;
            tok = i;
        }
    }
    *best_val = b;
    *best_tok = tok;
}

uint32_t ace_argmax_fp32_avx10(const float *logits, unsigned vocab, int *nonfinite_out) {
    if (nonfinite_out) *nonfinite_out = 0;
    if (!vocab) return 0u;
    float best = -INFINITY;
    uint32_t best_tok = 0u;
    int nf = 0;
    if (vocab < 64u) {
        argmax_scan_range_scalar(logits, 0u, vocab, &best, &best_tok, 1, &nf);
        if (nf) {
            if (nonfinite_out) *nonfinite_out = 1;
            return 0u;
        }
        return best_tok;
    }

    const __m512i v_exp = _mm512_set1_epi32(0x7f800000);
    const __m512i v_lim = _mm512_set1_epi32(0x7f7fffff);
    __m512i v_nf = _mm512_setzero_si512();
    float pbuf[16] __attribute__((aligned(64)));
    unsigned v = 0u;

    /* 256-float (1 KiB L1-hot) blocks, 4x unrolled 16-wide ZMM loads */
    for (; v + 256u <= vocab; v += 256u) {
        __m512 m0 = _mm512_loadu_ps(logits + v);
        __m512 m1 = _mm512_loadu_ps(logits + v + 16u);
        __m512 m2 = _mm512_loadu_ps(logits + v + 32u);
        __m512 m3 = _mm512_loadu_ps(logits + v + 48u);
        v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(m0), v_exp)));
        v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(m1), v_exp)));
        v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(m2), v_exp)));
        v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(m3), v_exp)));
        for (unsigned k = 64u; k < 256u; k += 64u) {
            __m512 a0 = _mm512_loadu_ps(logits + v + k);
            __m512 a1 = _mm512_loadu_ps(logits + v + k + 16u);
            __m512 a2 = _mm512_loadu_ps(logits + v + k + 32u);
            __m512 a3 = _mm512_loadu_ps(logits + v + k + 48u);
            v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(a0), v_exp)));
            v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(a1), v_exp)));
            v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(a2), v_exp)));
            v_nf = _mm512_or_si512(v_nf, _mm512_sub_epi32(v_lim, _mm512_and_si512(_mm512_castps_si512(a3), v_exp)));
            m0 = _mm512_max_ps(m0, a0);
            m1 = _mm512_max_ps(m1, a1);
            m2 = _mm512_max_ps(m2, a2);
            m3 = _mm512_max_ps(m3, a3);
        }
        __m512 bmax = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
        _mm512_store_ps(pbuf, bmax);
        __asm__ volatile("" : "+m"(pbuf));
        if (__builtin_expect(argmax_hmax16_scalar(pbuf) > best, 0))
            argmax_scan_range_scalar(logits, v, v + 256u, &best, &best_tok, 0, NULL);
    }

    _Alignas(64) uint64_t fbuf[8];
    _mm512_store_si512(fbuf, v_nf);
    __asm__ volatile("" : "+m"(fbuf));
    uint64_t any_nf = (fbuf[0] | fbuf[1]) | (fbuf[2] | fbuf[3]) |
                      (fbuf[4] | fbuf[5]) | (fbuf[6] | fbuf[7]);
    if (__builtin_expect((any_nf & UINT64_C(0x8000000080000000)) != 0, 0)) {
        if (nonfinite_out) *nonfinite_out = 1;
        return 0u;
    }
    if (v < vocab) {
        argmax_scan_range_scalar(logits, v, vocab, &best, &best_tok, 1, &nf);
        if (nf) {
            if (nonfinite_out) *nonfinite_out = 1;
            return 0u;
        }
    }
    return best_tok;
}
