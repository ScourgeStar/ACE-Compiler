#ifndef ACE_RUNTIME_BSR_H
#define ACE_RUNTIME_BSR_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ACE-BSR (64-Byte Cache-Line Sub-Block Compressed Sparse Row) Format
 *
 * Hardware insight:
 *   Under x86 ACE v1.15 Palette 2, `TOP2BF16PS tmm, zmm_a, zmm_b` consumes two
 *   512-bit ZMM registers. Each ZMM holds 16 lanes x 2 BF16 elements = 32 BF16
 *   elements = 64 Bytes = EXACTLY ONE 64B CACHE LINE.
 *
 * For weight matrix W[N, K] partitioned into column-blocks of 16 output channels
 * (n_blk = 0 .. N/16 - 1) and reduction-pair slices of 2 elements (k_pair = 0 .. K/2 - 1):
 *   - Each non-zero sub-block `b` stores 16x2 BF16 values packed in VNNI pair order:
 *     values_bf16[b * 32 + lane * 2 + p], lane in [0, 15], p in [0, 1].
 *   - `block_ptr[n_blk] .. block_ptr[n_blk + 1]` indexes the non-zero k-pairs for
 *     output tile column block `n_blk`.
 *   - `k_pair_idx[b]` (uint16_t) records which k_pair slice of activation A to pair
 *     with sub-block `b`, enabling direct indexed ZMM loads + SG-Prefetcher walking.
 */
typedef struct ace_bsr_matrix_bf16 {
    uint32_t rows_n;          /* Output dimension N (multiple of 16) */
    uint32_t cols_k;          /* Reduction dimension K (multiple of 2) */
    uint32_t num_n_blocks;    /* N / 16 */
    uint32_t nnz_blocks;      /* Total number of 64-Byte non-zero 16x2 sub-blocks */
    uint32_t *block_ptr;      /* [num_n_blocks + 1], 64B-aligned */
    uint16_t *k_pair_idx;     /* [nnz_blocks], k_pair index in [0, K/2 - 1], 64B-aligned */
    uint16_t *values_bf16;    /* [nnz_blocks * 32], 64B-aligned (each 32xbf16 = 64B line) */
} ace_bsr_matrix_bf16_t;

static inline float ace_bf16_to_fp32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

static inline uint16_t ace_fp32_to_bf16_rne(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t rounding_bias = 0x00007FFFu + ((v.u >> 16) & 1u);
    return (uint16_t)((v.u + rounding_bias) >> 16);
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_BSR_H */
