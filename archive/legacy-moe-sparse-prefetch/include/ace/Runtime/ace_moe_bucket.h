#ifndef ACE_RUNTIME_MOE_BUCKET_H
#define ACE_RUNTIME_MOE_BUCKET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Dynamic M-Bucket Dispatch Policy for MoE Routed Token Counts (`M_e`)
 *
 * Maps arbitrary routed token count M_e for expert `e` onto architectural
 * TMM0..T7 configurations without recompiling per token count:
 *   - Bucket 1 (`M_e in [1, 16]`):   1M x 4N tiles (T0..T3 Gate, T4..T7 Up) -> 8 tiles
 *   - Bucket 2 (`M_e in [17, 32]`):  2M x 2N tiles (T0..T3 Gate, T4..T7 Up) -> 8 tiles
 *   - Bucket 4 (`M_e >= 33`):        4M x 2N tiles (T0..T7) + tail epilogue
 */
typedef enum ace_moe_tile_shape {
    ACE_TILE_1Mx4N_FUSED_GATE_UP = 0,
    ACE_TILE_2Mx2N_FUSED_GATE_UP = 1,
    ACE_TILE_4Mx2N_STREAMING     = 2
} ace_moe_tile_shape_t;

static inline ace_moe_tile_shape_t ace_select_moe_tile_shape(uint32_t m_tokens) {
    if (m_tokens <= 16u) return ACE_TILE_1Mx4N_FUSED_GATE_UP;
    if (m_tokens <= 32u) return ACE_TILE_2Mx2N_FUSED_GATE_UP;
    return ACE_TILE_4Mx2N_STREAMING;
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_MOE_BUCKET_H */
