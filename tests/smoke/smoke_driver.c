#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_bsr.h"
#include "ace/Runtime/ace_sg_prefetch_abi.h"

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
                float val = 0.05f * (float)(((m * 7u + kp * 3u + p) % 13u) - 6);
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
                        float wv = 0.03125f * (float)(((n * 5u + k * 11u) % 17u) - 8);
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

    ace_sg_desc_t desc = {
        .magic = ACE_SG_DESC_MAGIC,
        .data_base_va = (uint64_t)(uintptr_t)a_pairs,
        .index_base_va = (uint64_t)(uintptr_t)k_pair_idx,
        .num_indices = nnzb,
        .elem_stride_bytes = 64,
        .stream_id = 0,
        .index_bytes = 2,
        .l1d_mshr_watermark = 10,
        .lead_distance = 16,
        .target_hint = ACE_SG_HINT_L1D_ADAPTIVE,
    };
    ace_sg_prefetch_arm(&desc);

    ace_bsr_1x4_bf16_kernel(a_pairs, block_ptr, k_pair_idx, w_values, c_ace, N);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t kp = 0; kp < K_PAIRS; ++kp) {
                for (uint32_t p = 0; p < 2; ++p) {
                    float av = ace_bf16_to_fp32(a_pairs[kp * 32u + m * 2u + p]);
                    float wv = ace_bf16_to_fp32(w_dense[n * K + kp * 2u + p]);
                    acc += av * wv;
                }
            }
            c_ref[m * N + n] = acc;
        }
    }

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < M * N; ++i) {
        float d = fabsf(c_ace[i] - c_ref[i]);
        if (d > max_diff) max_diff = d;
    }

    printf("[ACE-Smoke] M=%u N=%u K=%u nnz_64B_blocks=%u/%u (sparsity=%.1f%%) max_abs_diff=%.8f\n",
           M, N, K, nnzb, N_BLOCKS * K_PAIRS,
           100.0 * (1.0 - (double)nnzb / (double)(N_BLOCKS * K_PAIRS)),
           max_diff);

    return (max_diff <= 1e-5f) ? 0 : 1;
}
