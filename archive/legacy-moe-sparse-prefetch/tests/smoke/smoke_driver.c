#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_bsr.h"

extern void ace_bsr_1x4_bf16_kernel(
    const uint16_t *a_pairs,
    const uint32_t *block_ptr,
    const uint16_t *k_pair_idx,
    const uint16_t *w_values,
    float *c_out,
    int64_t ldc_elems);

static void *alloc_aligned64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (bytes + 63u) & ~63u) != 0) {
        abort();
    }
    memset(p, 0, (bytes + 63u) & ~63u);
    return p;
}

int main(void) {
    const uint32_t M = 16, N = 64, K = 128;
    const uint32_t N_BLOCKS = N / 16; /* 4 */
    const uint32_t K_PAIRS = K / 2;   /* 64 */

    /* Allocate A packed as [K_PAIRS][16 lanes][2 bf16] (each k_pair = 64B) */
    uint16_t *a_pairs = (uint16_t *)alloc_aligned64(K_PAIRS * 32 * sizeof(uint16_t));
    /* Dense W [N][K] with 50% structured 16x2 sub-block sparsity */
    uint16_t *w_dense = (uint16_t *)alloc_aligned64(N * K * sizeof(uint16_t));

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
            for (uint32_t p = 0; p < 2; ++p) {
                int sample = (int)((m * 7u + kp * 3u + p) % 13u) - 6;
                float val = 0.05f * (float)sample;
                a_pairs[kp * 32u + m * 2u + p] = ace_fp32_to_bf16_rne(val);
            }
        }
    }

    uint32_t *block_ptr = (uint32_t *)alloc_aligned64((N_BLOCKS + 1) * sizeof(uint32_t));
    uint16_t *k_pair_idx = (uint16_t *)alloc_aligned64(N_BLOCKS * K_PAIRS * sizeof(uint16_t));
    uint16_t *w_values = (uint16_t *)alloc_aligned64(N_BLOCKS * K_PAIRS * 32 * sizeof(uint16_t));

    uint32_t nnzb = 0;
    block_ptr[0] = 0;
    for (uint32_t nb = 0; nb < N_BLOCKS; ++nb) {
        for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
            /* Deterministic 50% structured 16x2 sub-block sparsity */
            int keep = ((nb + kp) % 2u == 0u);
            if (keep) {
                k_pair_idx[nnzb] = (uint16_t)kp;
                for (uint32_t lane = 0; lane < 16; ++lane) {
                    for (uint32_t p = 0; p < 2; ++p) {
                        uint32_t n = nb * 16u + lane;
                        uint32_t k = kp * 2u + p;
                        int sample = (int)((n * 5u + k * 11u) % 17u) - 8;
                        float wv = 0.03125f * (float)sample;
                        uint16_t bits = ace_fp32_to_bf16_rne(wv);
                        w_dense[n * K + k] = bits;
                        w_values[nnzb * 32u + lane * 2u + p] = bits;
                    }
                }
                nnzb++;
            }
        }
        block_ptr[nb + 1] = nnzb;
    }

    float *c_ace = (float *)alloc_aligned64(M * N * sizeof(float));
    float *c_ref = (float *)alloc_aligned64(M * N * sizeof(float));

    /* A missing output store must fail even when the expected value is zero. */
    for (uint32_t i = 0; i < M * N; ++i) {
        c_ace[i] = NAN;
    }

    ace_bsr_1x4_bf16_kernel(a_pairs, block_ptr, k_pair_idx, w_values, c_ace, N);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
                const uint16_t *a = a_pairs + kp * 32u + m * 2u;
                const uint16_t *w = w_dense + n * K + kp * 2u;
                /* TOP2BF16PS adds the two products before updating the tile. */
                float pair = ace_bf16_to_fp32(a[0]) * ace_bf16_to_fp32(w[0])
                           + ace_bf16_to_fp32(a[1]) * ace_bf16_to_fp32(w[1]);
                acc += pair;
            }
            c_ref[m * N + n] = acc;
        }
    }

    const float abs_tolerance = 1e-5f;
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < M * N; ++i) {
        float actual = c_ace[i];
        float expected = c_ref[i];
        float diff = fabsf(actual - expected);
        if (!isfinite(actual) || !isfinite(expected) || diff > abs_tolerance) {
            fprintf(stderr,
                    "[ACE-Smoke] mismatch at row %u, column %u: got %.9g, expected %.9g "
                    "(absolute difference %.9g, tolerance %.9g)\n",
                    i / N, i % N, actual, expected, diff, abs_tolerance);
            return EXIT_FAILURE;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    printf("[ACE-Smoke] M=%u N=%u K=%u nnz_64B_blocks=%u/%u (sparsity=%.1f%%) max_abs_diff=%.8f\n",
           M, N, K, nnzb, N_BLOCKS * K_PAIRS,
           100.0 * (1.0 - (double)nnzb / (double)(N_BLOCKS * K_PAIRS)),
           max_diff);

    return EXIT_SUCCESS;
}
