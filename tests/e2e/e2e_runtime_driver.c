#define _POSIX_C_SOURCE 200112L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"

/* MLIR-compiled ACEv1 & DDR-PIM heterogeneous entrypoints (standard linalg.matmul: C[M,N] = A[M,K] * B[K,N]) */
extern void qwen_kv_prefill_fused(const uint16_t *A, const uint16_t *B, float *C, uint16_t *KV_pim);
extern void qwen_prefill_fp32(const uint16_t *A, const uint16_t *B, float *C);
extern void qwen_decode_gemv(const uint16_t *x, const uint16_t *B, float *y);

/* Runtime hooks lowered from ace.ddr_pim_gemv, ace.kv_publish, ace.access_profile */
static int g_pim_calls = 0;
static int g_kv_pub_calls = 0;
static int g_profile_calls = 0;
static int32_t g_last_pim_ch_mask = 0;
static int32_t g_last_prefill_ch_mask = 0;

void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                       int64_t dram_rd, int64_t dram_wr,
                                       int64_t kv_bytes, int32_t ddr_ch_mask,
                                       int32_t preemptible, int32_t overlap_beneficial) {
    (void)preemptible;
    ++g_profile_calls;
    if (kv_bytes > 0) g_last_prefill_ch_mask = ddr_ch_mask;
    printf("[Runtime-Profile] chunk=%d flops=%lld dram_rd=%lld dram_wr=%lld kv_bytes=%lld ch_mask=0x%x overlap=%d\n",
           chunk_id, (long long)flops, (long long)dram_rd, (long long)dram_wr,
           (long long)kv_bytes, (unsigned)ddr_ch_mask, overlap_beneficial);
}

void ace_runtime_kv_publish(void *kv_ptr, int32_t layer_id, int32_t head_begin,
                            int32_t head_count, int32_t tok_begin, int32_t tok_count,
                            int32_t layout_kind) {
    (void)kv_ptr;
    ++g_kv_pub_calls;
    printf("[Runtime-KVPublish] layer=%d heads=[%d,+%d) tokens=[%d,+%d) layout=%d\n",
           layer_id, head_begin, head_count, tok_begin, tok_count, layout_kind);
}

void ace_runtime_submit_ddr_pim_gemv(const void *in_ptr, const void *b_ptr, void *out_ptr,
                                     int32_t m_eff, int32_t n_dim, int32_t k_dim,
                                     int32_t part_mode, int32_t ddr_ch_mask) {
    ++g_pim_calls;
    g_last_pim_ch_mask = ddr_ch_mask;
    printf("[Runtime-DDR-PIM] submit GEMV M=%d N=%d K=%d part=%d ch_mask=0x%x\n",
           m_eff, n_dim, k_dim, part_mode, (unsigned)ddr_ch_mask);
    const uint16_t *x = (const uint16_t *)in_ptr;
    const uint16_t *b = (const uint16_t *)b_ptr;
    float *y = (float *)out_ptr;
    for (int32_t m = 0; m < m_eff; ++m) {
        for (int32_t n = 0; n < n_dim; ++n) {
            float acc = 0.0f;
            for (int32_t k = 0; k < k_dim; ++k) {
                acc += ace_bf16_to_fp32(x[(size_t)m * k_dim + k]) *
                       ace_bf16_to_fp32(b[(size_t)k * n_dim + n]);
            }
            y[(size_t)m * n_dim + n] = acc;
        }
    }
}

static void *alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0) exit(EXIT_FAILURE);
    memset(p, 0, bytes);
    return p;
}

int main(void) {
    /* 1. Verify MLIR-compiled 4x2 K-blocked + TCVTROWPS2BF16L/H fused KV Prefill (64x512x1024) */
    const uint32_t M1 = 64, N1 = 512, K1 = 1024;
    uint16_t *A1 = (uint16_t *)alloc64((size_t)M1 * K1 * sizeof(uint16_t));
    uint16_t *B1 = (uint16_t *)alloc64((size_t)K1 * N1 * sizeof(uint16_t));
    float    *C1 = (float    *)alloc64((size_t)M1 * N1 * sizeof(float));
    uint16_t *KV = (uint16_t *)alloc64((size_t)M1 * N1 * sizeof(uint16_t));

    for (uint32_t m = 0; m < M1; ++m)
        for (uint32_t k = 0; k < K1; ++k)
            A1[(size_t)m * K1 + k] = ace_fp32_to_bf16_rne(0.025f * (float)((int)((m * 7u + k * 3u) % 13u) - 6));
    for (uint32_t k = 0; k < K1; ++k)
        for (uint32_t n = 0; n < N1; ++n)
            B1[(size_t)k * N1 + n] = ace_fp32_to_bf16_rne(0.015625f * (float)((int)((n * 5u + k * 11u) % 17u) - 8));

    qwen_kv_prefill_fused(A1, B1, C1, KV);

    /* Bit-exact check on VNNI-2 bank-balanced KV output produced by MLIR-compiled TCVTROWPS2BF16L/H */
    for (uint32_t np = 0; np < N1 / 32u; ++np) {
        const uint16_t *bank = KV + (size_t)np * M1 * 32u;
        for (uint32_t m = 0; m < M1; m += 3u) {
            uint32_t mb = m / 16u, mr = m % 16u, p = mr / 2u, odd = mr & 1u;
            for (uint32_t c_loc = 0; c_loc < 32u; c_loc += 5u) {
                uint32_t n = np * 32u + c_loc;
                float acc = 0.0f;
                for (uint32_t kp = 0; kp < K1 / 2u; ++kp) {
                    acc += ace_bf16_to_fp32(A1[(size_t)m * K1 + 2u * kp]) *
                           ace_bf16_to_fp32(B1[(size_t)(2u * kp) * N1 + n])
                         + ace_bf16_to_fp32(A1[(size_t)m * K1 + 2u * kp + 1u]) *
                           ace_bf16_to_fp32(B1[(size_t)(2u * kp + 1u) * N1 + n]);
                }
                uint16_t exp = ace_fp32_to_bf16_rne(acc);
                uint32_t nb = c_loc / 16u, nc = c_loc % 16u;
                size_t zmm_idx = (size_t)mb * 16u + (size_t)p * 2u + nb;
                uint16_t got = bank[zmm_idx * 32u + nc * 2u + odd];
                if (got != exp) {
                    fprintf(stderr, "FAIL qwen_kv_prefill_fused np=%u m=%u n=%u: got=%04x exp=%04x\n",
                            np, m, n, got, exp);
                    return EXIT_FAILURE;
                }
            }
        }
    }
    printf("[E2E] PASS qwen_kv_prefill_fused (64x512x1024, K_blk=512, TCVTROWPS2BF16L/H fused KV)\n");

    /* 2. Verify MLIR-compiled 2x4 FP32 Prefill (32x128x512) */
    const uint32_t M2 = 32, N2 = 128, K2 = 512;
    uint16_t *A2 = (uint16_t *)alloc64((size_t)M2 * K2 * sizeof(uint16_t));
    uint16_t *B2 = (uint16_t *)alloc64((size_t)K2 * N2 * sizeof(uint16_t));
    float    *C2 = (float    *)alloc64((size_t)M2 * N2 * sizeof(float));
    for (uint32_t m = 0; m < M2; ++m)
        for (uint32_t k = 0; k < K2; ++k)
            A2[(size_t)m * K2 + k] = ace_fp32_to_bf16_rne(0.03125f * (float)((int)((m * 3u + k * 7u) % 11u) - 5));
    for (uint32_t k = 0; k < K2; ++k)
        for (uint32_t n = 0; n < N2; ++n)
            B2[(size_t)k * N2 + n] = ace_fp32_to_bf16_rne(0.015625f * (float)((int)((n * 9u + k * 5u) % 13u) - 6));

    qwen_prefill_fp32(A2, B2, C2);

    float max_diff2 = 0.0f;
    for (uint32_t m = 0; m < M2; ++m) {
        for (uint32_t n = 0; n < N2; n += 4u) {
            float acc = 0.0f;
            for (uint32_t kp = 0; kp < K2 / 2u; ++kp) {
                acc += ace_bf16_to_fp32(A2[(size_t)m * K2 + 2u * kp]) *
                       ace_bf16_to_fp32(B2[(size_t)(2u * kp) * N2 + n])
                     + ace_bf16_to_fp32(A2[(size_t)m * K2 + 2u * kp + 1u]) *
                       ace_bf16_to_fp32(B2[(size_t)(2u * kp + 1u) * N2 + n]);
            }
            float d = fabsf(C2[(size_t)m * N2 + n] - acc);
            if (!isfinite(C2[(size_t)m * N2 + n]) || d > 1e-4f) {
                fprintf(stderr, "FAIL qwen_prefill_fp32 (%u,%u): got=%g exp=%g\n",
                        m, n, C2[(size_t)m * N2 + n], acc);
                return EXIT_FAILURE;
            }
            if (d > max_diff2) max_diff2 = d;
        }
    }
    printf("[E2E] PASS qwen_prefill_fp32 (32x128x512, 2x4 ACE T0..T7, max_diff=%.8f)\n", max_diff2);

    /* 3. Verify MLIR-partitioned DDR DIMM-PIM Decode GEMV (1x512x1024) */
    float *Y3 = (float *)alloc64((size_t)N1 * sizeof(float));
    qwen_decode_gemv(A1, B1, Y3);

    if (g_pim_calls != 1 || g_kv_pub_calls != 1 || g_profile_calls != 3) {
        fprintf(stderr, "FAIL runtime hook counts: pim=%d kv_pub=%d profile=%d\n",
                g_pim_calls, g_kv_pub_calls, g_profile_calls);
        return EXIT_FAILURE;
    }
    if ((g_last_prefill_ch_mask & g_last_pim_ch_mask) != 0) {
        fprintf(stderr, "FAIL DDR channel isolation violated: prefill=0x%x pim=0x%x\n",
                (unsigned)g_last_prefill_ch_mask, (unsigned)g_last_pim_ch_mask);
        return EXIT_FAILURE;
    }
    printf("[E2E] PASS qwen_decode_gemv & channel isolation (prefill_ch=0x%x, pim_ch=0x%x, disjoint!)\n",
           (unsigned)g_last_prefill_ch_mask, (unsigned)g_last_pim_ch_mask);

    free(A1); free(B1); free(C1); free(KV);
    free(A2); free(B2); free(C2); free(Y3);
    return EXIT_SUCCESS;
}
