#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <stdlib.h>
#include <string.h>

#define ACE_PIM_KV_VA 0x50000000ULL

void ace_kv_pool_init(ace_kv_pool_t *pool, ace_kv_pool_policy_t policy,
                      int num_layers, int chunk_m, int kv_dim, int use_pim_va) {
    memset(pool, 0, sizeof(*pool));
    pool->policy = policy;
    pool->num_layers = num_layers;
    pool->elems_per_layer_kv = (size_t)chunk_m * (size_t)kv_dim;
    size_t half_bytes = (size_t)num_layers * pool->elems_per_layer_kv * sizeof(uint16_t);
    size_t padded_half = (half_bytes + 4095u) & ~(size_t)4095u;

    /* Pool 0 always resides in Host Prefill DDR channels */
    pool->pool0_k = (uint16_t *)ace_aligned64_alloc(padded_half, 0);
    pool->pool0_v = (uint16_t *)ace_aligned64_alloc(padded_half, 0);

    /* Pool 1 maps to PIM physical channel window (VA=0x50000000 -> PA=Pool1) in gem5 */
#ifdef ACE_GEM5_DOORBELL
    if (use_pim_va && policy != ACE_KV_POOL_SHARED) {
        pool->pool1_k = (uint16_t *)(uintptr_t)ACE_PIM_KV_VA;
        pool->pool1_v = (uint16_t *)(uintptr_t)(ACE_PIM_KV_VA + padded_half);
        pool->owns_pool1 = 0;
    } else {
        pool->pool1_k = (uint16_t *)ace_aligned64_alloc(padded_half, 0);
        pool->pool1_v = (uint16_t *)ace_aligned64_alloc(padded_half, 0);
        pool->owns_pool1 = 1;
    }
#else
    (void)use_pim_va;
    pool->pool1_k = (uint16_t *)ace_aligned64_alloc(padded_half, 0);
    pool->pool1_v = (uint16_t *)ace_aligned64_alloc(padded_half, 0);
    pool->owns_pool1 = 1;
#endif
    pool->active_prefill_pool = 0;
}

void ace_kv_pool_destroy(ace_kv_pool_t *pool) {
    free(pool->pool0_k);
    free(pool->pool0_v);
    if (pool->owns_pool1) {
        free(pool->pool1_k);
        free(pool->pool1_v);
    }
    memset(pool, 0, sizeof(*pool));
}

uint16_t *ace_kv_pool_prefill_k_ptr(ace_kv_pool_t *pool, int layer_id) {
    size_t off = (size_t)layer_id * pool->elems_per_layer_kv;
    if (pool->policy == ACE_KV_POOL_PINGPONG && pool->active_prefill_pool == 1)
        return pool->pool1_k + off;
    return pool->pool0_k + off;
}

uint16_t *ace_kv_pool_prefill_v_ptr(ace_kv_pool_t *pool, int layer_id) {
    size_t off = (size_t)layer_id * pool->elems_per_layer_kv;
    if (pool->policy == ACE_KV_POOL_PINGPONG && pool->active_prefill_pool == 1)
        return pool->pool1_v + off;
    return pool->pool0_v + off;
}

uint16_t *ace_kv_pool_decode_k_ptr(ace_kv_pool_t *pool, int layer_id) {
    size_t off = (size_t)layer_id * pool->elems_per_layer_kv;
    if (pool->policy == ACE_KV_POOL_SHARED)
        return pool->pool0_k + off;
    if (pool->policy == ACE_KV_POOL_PINGPONG && pool->active_prefill_pool == 1)
        return pool->pool0_k + off;
    return pool->pool1_k + off;
}

uint16_t *ace_kv_pool_decode_v_ptr(ace_kv_pool_t *pool, int layer_id) {
    size_t off = (size_t)layer_id * pool->elems_per_layer_kv;
    if (pool->policy == ACE_KV_POOL_SHARED)
        return pool->pool0_v + off;
    if (pool->policy == ACE_KV_POOL_PINGPONG && pool->active_prefill_pool == 1)
        return pool->pool0_v + off;
    return pool->pool1_v + off;
}

uint64_t ace_kv_pool_epoch_commit(ace_kv_pool_t *pool, int num_layers) {
    uint64_t t0 = ace_hw_cur_tick();
    size_t bytes = (size_t)num_layers * pool->elems_per_layer_kv * sizeof(uint16_t);
    if (pool->policy == ACE_KV_POOL_EPOCH_STAGED) {
        /* Copy compact PIM-native K+V from Pool 0 staging to idle Pool 1 after barrier */
        memcpy(pool->pool1_k, pool->pool0_k, bytes);
        memcpy(pool->pool1_v, pool->pool0_v, bytes);
        ace_kv_publish_fence((uint64_t)num_layers);
        pool->total_publish_bytes += 2u * bytes;
    } else if (pool->policy == ACE_KV_POOL_PINGPONG) {
        /* Zero-copy Ping-Pong Channel Role Rotation: fused KV stays in-place for next epoch! */
        ace_kv_publish_fence((uint64_t)num_layers | (1ULL << 63));
        pool->active_prefill_pool ^= 1;
    } else {
        ace_kv_publish_fence((uint64_t)num_layers);
    }
    uint64_t t1 = ace_hw_cur_tick();
    uint64_t dt = (t1 > t0) ? (t1 - t0) : 0ULL;
    pool->total_publish_ticks += dt;
    return dt;
}

/* Exact VNNI-2 PIM bank-balanced layout matching ACEKVLayoutEpilogueFusionPass:
 *   panel = n / nTile (nTile = nb_blocks * 16), bank_base = panel * M * nTile
 *   mb = m / 16, mr = m % 16, p = mr / 2, odd = mr & 1
 *   nb = (n % nTile) / 16, nc = (n % nTile) % 16
 *   zmm_idx = (mb * 8 + p) * nb_blocks + nb
 *   elem = bank_base + zmm_idx * 32 + nc * 2 + odd
 */
void ace_pack_fp32_to_pim_vnni2(const float *src_fp32, uint16_t *dst_vnni,
                                int M, int N, int nb_blocks) {
    const int nTile = nb_blocks * 16;
    const int nPanels = N / nTile;
    for (int np = 0; np < nPanels; ++np) {
        uint16_t *bank = dst_vnni + (size_t)np * (size_t)M * (size_t)nTile;
        for (int m = 0; m < M; ++m) {
            const int mb = m / 16;
            const int mr = m % 16;
            const int p = mr / 2;
            const int odd = mr & 1;
            const float *src_row = src_fp32 + (size_t)m * (size_t)N + (size_t)np * (size_t)nTile;
            for (int nb = 0; nb < nb_blocks; ++nb) {
                size_t zmm_base = ((size_t)(mb * 8 + p) * (size_t)nb_blocks + (size_t)nb) * 32u;
                for (int nc = 0; nc < 16; ++nc) {
                    bank[zmm_base + (size_t)nc * 2u + (size_t)odd] =
                        ace_fp32_to_bf16_rne(src_row[nb * 16 + nc]);
                }
            }
        }
    }
}

uint16_t ace_read_pim_vnni2_elem(const uint16_t *kv_vnni, int M, int N,
                                 int nb_blocks, int m, int n) {
    (void)N;
    const int nTile = nb_blocks * 16;
    const int np = n / nTile;
    const int c_loc = n % nTile;
    const int mb = m / 16;
    const int mr = m % 16;
    const int p = mr / 2;
    const int odd = mr & 1;
    const int nb = c_loc / 16;
    const int nc = c_loc % 16;
    size_t bank_base = (size_t)np * (size_t)M * (size_t)nTile;
    size_t zmm_idx = (size_t)(mb * 8 + p) * (size_t)nb_blocks + (size_t)nb;
    return kv_vnni[bank_base + zmm_idx * 32u + (size_t)nc * 2u + (size_t)odd];
}
