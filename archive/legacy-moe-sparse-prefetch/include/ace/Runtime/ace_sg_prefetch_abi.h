#ifndef ACE_RUNTIME_SG_PREFETCH_ABI_H
#define ACE_RUNTIME_SG_PREFETCH_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compiler <-> gem5 Microarchitecture Co-Design ABI for `AceSGPrefetcher`
 *
 * Resolves two bottlenecks observed in prior Mixtral/Llama gem5 O3 experiments:
 *   1) Software `PREFETCHT0` over indirect indices adds front-end instruction & AGU pressure.
 *   2) Stock L2 Stride prefetcher mispredicts sparse/routed streams and saturates the
 *      16 L1D MSHRs (+8.96% slowdown in dense MoE baseline).
 *
 * Descriptor semantics (`64 Bytes`, single cache line):
 *   - `data_base_va`: Base virtual address of packed activation/weight 64B sub-blocks.
 *   - `index_base_va`: Base virtual address of `uint16_t` or `uint32_t` index array
 *     (`k_pair_idx` for ACE-BSR sparse GEMM, or `token_gather_idx` for MoE dispatch).
 *   - `num_indices`: Number of indirect sub-block accesses in the current tile loop.
 *   - `elem_stride_bytes`: Byte stride per index unit (default 64B = 1 ZMM cache line,
 *     or `M_tile * 64B` for multi-row activation panels).
 *   - `index_bytes`: 2 (`uint16_t`) or 4 (`uint32_t`).
 *   - `lead_distance`: Lookahead distance Delta = ceil(T_DRAM / (II * N_sub)).
 *   - `l1d_mshr_watermark`: When L1D in-flight MSHRs >= watermark (e.g., 10 of 16),
 *     `AceSGPrefetcher` throttles L1D injection and fills L2 only (`PF_L2_ONLY`).
 */
#define ACE_SG_DESC_MAGIC 0x4143455347504631ULL /* "ACESGPF1" */

enum ace_sg_target_hint {
    ACE_SG_HINT_L1D_ADAPTIVE = 0, /* L1D when MSHR < watermark, else L2 */
    ACE_SG_HINT_L2_STREAMING = 1, /* L2 only (large expert weight panels) */
    ACE_SG_HINT_DISABLE      = 2
};

typedef struct __attribute__((aligned(64))) ace_sg_desc {
    uint64_t magic;              /* ACE_SG_DESC_MAGIC */
    uint64_t data_base_va;       /* Base VA of target 64B-aligned sub-blocks */
    uint64_t index_base_va;      /* Base VA of uint16/uint32 indirect index array */
    uint32_t num_indices;        /* Length of active index slice */
    uint32_t elem_stride_bytes;  /* Typically 64 (single ZMM) or M_blk * 64 */
    uint16_t stream_id;          /* Hardware stream slot (0..3) */
    uint8_t  index_bytes;        /* 2 = uint16_t, 4 = uint32_t */
    uint8_t  l1d_mshr_watermark; /* Default: 10 (out of 16 L1D MSHRs) */
    uint16_t lead_distance;      /* Lookahead entries ahead of demand pointer */
    uint16_t target_hint;        /* enum ace_sg_target_hint */
    uint64_t reserved[3];        /* Pad to exact 64B cache line */
} ace_sg_desc_t;

/*
 * Lightweight user-space doorbell:
 * On Intel SDE / real hosts without `AceSGPrefetcher`, touching `desc->magic` via
 * `PREFETCHWT1` / volatile read is a architectural no-op with zero side effects.
 * In gem5 (`AceSGPrefetcher`), snooping a write/clflushopt or dedicated doorbell page
 * arms stream `desc->stream_id`.
 */
static inline void ace_sg_prefetch_arm(const ace_sg_desc_t *desc) {
    __asm__ __volatile__("" : : "r"(desc) : "memory");
    __builtin_prefetch((const void *)desc, 0, 1);
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_SG_PREFETCH_ABI_H */
