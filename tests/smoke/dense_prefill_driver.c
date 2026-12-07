#define _POSIX_C_SOURCE 200112L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"

extern void ace_dense_prefill_4x2_bf16(
    const uint16_t *a_packed,
    const uint16_t *w_packed,
    float *c_out,
    int64_t k_pairs,
    int64_t ldc_elems);

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", bytes);
        exit(EXIT_FAILURE);
    }
    memset(ptr, 0, bytes);
    return ptr;
}

int main(void) {
    const uint32_t M = 64;
    const uint32_t N = 32;
    const uint32_t K = 128;
    const uint32_t K_PAIRS = K / 2;
    const uint32_t M_BLOCKS = M / 16; /* 4 */
    const uint32_t N_BLOCKS = N / 16; /* 2 */

    /* Packed 64B-aligned VNNI K-pair layouts for 4x2 ACE Prefill microkernel */
    uint16_t *a_packed = (uint16_t *)alloc_aligned64((size_t)K_PAIRS * M_BLOCKS * 32u * sizeof(uint16_t));
    uint16_t *w_packed = (uint16_t *)alloc_aligned64((size_t)K_PAIRS * N_BLOCKS * 32u * sizeof(uint16_t));
    uint16_t *a_dense  = (uint16_t *)alloc_aligned64((size_t)M * K * sizeof(uint16_t));
    uint16_t *w_dense  = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
    float *c_ace = (float *)alloc_aligned64((size_t)M * N * sizeof(float));
    float *c_ref = (float *)alloc_aligned64((size_t)M * N * sizeof(float));

    for (uint32_t m = 0; m < M; ++m) {
        uint32_t mb = m / 16u;
        uint32_t mr = m % 16u;
        for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
            for (uint32_t p = 0; p < 2u; ++p) {
                uint32_t k = kp * 2u + p;
                int sample = (int)((m * 7u + k * 3u) % 13u) - 6;
                uint16_t bits = ace_fp32_to_bf16_rne(0.05f * (float)sample);
                a_dense[m * K + k] = bits;
                a_packed[(kp * M_BLOCKS + mb) * 32u + mr * 2u + p] = bits;
            }
        }
    }

    for (uint32_t n = 0; n < N; ++n) {
        uint32_t nb = n / 16u;
        uint32_t nr = n % 16u;
        for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
            for (uint32_t p = 0; p < 2u; ++p) {
                uint32_t k = kp * 2u + p;
                int sample = (int)((n * 5u + k * 11u) % 17u) - 8;
                uint16_t bits = ace_fp32_to_bf16_rne(0.03125f * (float)sample);
                w_dense[n * K + k] = bits;
                w_packed[(kp * N_BLOCKS + nb) * 32u + nr * 2u + p] = bits;
            }
        }
    }

    /* Guard against missing tile stores */
    for (uint32_t i = 0; i < M * N; ++i) {
        c_ace[i] = NAN;
    }

    /* Populate compiler-emitted chunk profile & KV handoff metadata (ABI smoke check) */
    ace_chunk_profile_t prof = {
        .request_id = 0,
        .layer_id = 0,
        .chunk_id = 0,
        .token_count = M,
        .flops = 2ULL * M * N * K,
        .dram_read_bytes = (uint64_t)(M * K + N * K) * sizeof(uint16_t),
        .dram_write_bytes = (uint64_t)(M * N) * sizeof(float),
        .kv_publish_bytes = (uint64_t)(M * N) * sizeof(uint16_t),
        .est_cpu_cycles = 0,
        .weight_base_va = (uint64_t)(uintptr_t)w_packed,
        .kv_base_va = (uint64_t)(uintptr_t)c_ace,
        .preemptible_boundary = 1,
        .reserved = 0
    };

    ace_dense_prefill_4x2_bf16(a_packed, w_packed, c_ace, (int64_t)K_PAIRS, (int64_t)N);

    /* Reference matches TOP2BF16PS pair-product addition before FP32 tile accumulation */
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
                const uint16_t *a = a_dense + m * K + kp * 2u;
                const uint16_t *w = w_dense + n * K + kp * 2u;
                float pair = ace_bf16_to_fp32(a[0]) * ace_bf16_to_fp32(w[0])
                           + ace_bf16_to_fp32(a[1]) * ace_bf16_to_fp32(w[1]);
                acc += pair;
            }
            c_ref[m * N + n] = acc;
        }
    }

    const float abs_tol = 1e-5f;
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < M * N; ++i) {
        float actual = c_ace[i];
        float expected = c_ref[i];
        float diff = fabsf(actual - expected);
        if (!isfinite(actual) || !isfinite(expected) || diff > abs_tol) {
            fprintf(stderr,
                    "[ACE-Prefill-Smoke] mismatch at (%u, %u): got %.9g expected %.9g diff=%.9g\n",
                    i / N, i % N, actual, expected, diff);
            return EXIT_FAILURE;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    printf("[ACE-Prefill-Smoke] 4x2-tile dense BF16 GEMM M=%u N=%u K=%u flops=%llu max_abs_diff=%.8f\n",
           M, N, K, (unsigned long long)prof.flops, max_diff);

    free(a_packed);
    free(w_packed);
    free(a_dense);
    free(w_dense);
    free(c_ace);
    free(c_ref);
    return EXIT_SUCCESS;
}
