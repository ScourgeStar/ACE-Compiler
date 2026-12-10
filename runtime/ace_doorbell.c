#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ACE_DOORBELL_VA 0x80000000ULL
#define REG_MN          0x00
#define REG_KELEM       0x08
#define REG_CHRANK      0x10
#define REG_CHUNKS_GAP  0x18
#define REG_SUBMIT      0x20
#define REG_STATUS      0x28
#define REG_CUR_TICK    0x30
#define REG_PIM_DONE    0x38
#define REG_KV_FENCE    0x40
#define REG_NUM_CH      0x48

static uint64_t g_pim_submit_cnt = 0;

void *ace_aligned64_alloc(size_t bytes, uint8_t fill_pat) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64u;
    if (fill_pat == 0u && sz >= 131072u) {
        /* Large zeroed tensors use calloc -> mmap(MAP_ANONYMOUS): 4KiB-aligned (>=64B)
         * and eliminates tens of millions of pre-ROI memset instructions in gem5 O3! */
        void *p = calloc(1u, sz);
        if (!p) {
            fprintf(stderr, "ace_aligned64_alloc calloc failed (%zu bytes)\n", sz);
            exit(1);
        }
        return p;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) {
        fprintf(stderr, "ace_aligned64_alloc failed (%zu bytes)\n", bytes);
        exit(1);
    }
    memset(p, fill_pat, sz);
    return p;
}

#ifdef ACE_GEM5_DOORBELL
void ace_m5_work_begin(void) {
    uint64_t workid = 0, threadid = 0;
    __asm__ __volatile__(".word 0x040f; .word 0x005a"
                         :
                         : "D"(workid), "S"(threadid)
                         : "memory");
}

void ace_m5_work_end(void) {
    uint64_t workid = 0, threadid = 0;
    __asm__ __volatile__(".word 0x040f; .word 0x005b"
                         :
                         : "D"(workid), "S"(threadid)
                         : "memory");
}

static inline void mmio_write64(uint64_t off, uint64_t val) {
    volatile uint64_t *reg = (volatile uint64_t *)(uintptr_t)(ACE_DOORBELL_VA + off);
    __asm__ __volatile__("sfence" ::: "memory");
    *reg = val;
    __asm__ __volatile__("mfence" ::: "memory");
}

static inline uint64_t mmio_read64(uint64_t off) {
    volatile uint64_t *reg = (volatile uint64_t *)(uintptr_t)(ACE_DOORBELL_VA + off);
    __asm__ __volatile__("lfence" ::: "memory");
    uint64_t v = *reg;
    __asm__ __volatile__("lfence" ::: "memory");
    return v;
}
#else
static uint64_t g_fake_tick = 1000000ULL;
void ace_m5_work_begin(void) {}
void ace_m5_work_end(void) {}
static inline void mmio_write64(uint64_t off, uint64_t val) {
    (void)off; (void)val;
    g_fake_tick += 20000ULL;
}
static inline uint64_t mmio_read64(uint64_t off) {
    if (off == REG_STATUS) return 0ULL;
    if (off == REG_NUM_CH) return 4ULL;
    g_fake_tick += 20000ULL;
    return g_fake_tick;
}
#endif

uint64_t ace_hw_cur_tick(void) { return mmio_read64(REG_CUR_TICK); }
uint64_t ace_pim_get_done_tick(void) { return mmio_read64(REG_PIM_DONE); }
uint64_t ace_pim_get_submit_count(void) { return g_pim_submit_cnt; }
void     ace_pim_reset_counters(void) { g_pim_submit_cnt = 0; }

void ace_pim_submit_async(uint32_t m_eff, uint32_t n_dim, uint32_t k_dim,
                          uint32_t ch_mask, uint32_t rank_mask,
                          uint32_t num_chunks, uint32_t gap_ns) {
    mmio_write64(REG_MN, ((uint64_t)n_dim << 32) | (uint64_t)m_eff);
    mmio_write64(REG_KELEM, ((uint64_t)2ULL << 32) | (uint64_t)k_dim);
    mmio_write64(REG_CHRANK, ((uint64_t)rank_mask << 32) | (uint64_t)ch_mask);
    mmio_write64(REG_CHUNKS_GAP, ((uint64_t)gap_ns << 32) | (uint64_t)num_chunks);
    mmio_write64(REG_SUBMIT, ++g_pim_submit_cnt);
}

uint64_t ace_pim_wait_channels(uint32_t ch_mask) {
    uint64_t t0 = ace_hw_cur_tick();
    while ((mmio_read64(REG_STATUS) & (uint64_t)ch_mask) != 0ULL) {
        for (volatile int k = 0; k < 128; ++k) {
            __asm__ __volatile__("pause");
        }
    }
    uint64_t t1 = ace_hw_cur_tick();
    return (t1 > t0) ? (t1 - t0) : 0ULL;
}

void ace_kv_publish_fence(uint64_t token_tag) {
    __asm__ __volatile__("sfence" ::: "memory");
    mmio_write64(REG_KV_FENCE, token_tag);
}

void ace_pim_submit_full_decode_layer(const ace_model_config_t *cfg,
                                      int b_dec, int s_dec, uint32_t ch_mask) {
    if (b_dec <= 0 || ch_mask == 0) return;
    const uint32_t d = (uint32_t)cfg->hidden_size;
    const uint32_t q_dim = (uint32_t)(cfg->num_q_heads * cfg->head_dim);
    const uint32_t kv_dim = (uint32_t)(cfg->num_kv_heads * cfg->head_dim);
    const uint32_t inter = (uint32_t)cfg->intermediate_size;
    const uint32_t gqa_ratio = (uint32_t)(cfg->num_q_heads / cfg->num_kv_heads);

    /* 1) Attention linear projections (Q + K + V + O) */
    ace_pim_submit_async((uint32_t)b_dec, q_dim + 2u * kv_dim + d, d, ch_mask, 0x3u, 16u, 200u);
    /* 2) Per-request GQA KV-Cache Attention (K + V = 2 * B_dec * S_dec x kv_dim, M_eff = Hq/Hkv) */
    uint32_t kv_rows = (uint32_t)(b_dec * 2 * s_dec);
    uint32_t att_chunks = (kv_rows >= 8192u) ? 32u : 16u;
    ace_pim_submit_async(gqa_ratio, kv_rows, kv_dim, ch_mask, 0x3u, att_chunks, 200u);
    /* 3) SwiGLU FFN Gate + Up projections (2 * I x D) */
    ace_pim_submit_async((uint32_t)b_dec, 2u * inter, d, ch_mask, 0x3u, 32u, 200u);
    /* 4) SwiGLU FFN Down projection (D x I) */
    ace_pim_submit_async((uint32_t)b_dec, d, inter, ch_mask, 0x3u, 16u, 200u);
}

void ace_pim_submit_moe_decode_layer(const ace_model_config_t *cfg,
                                     int num_experts, int top_k,
                                     int b_dec, int s_dec, uint32_t ch_mask) {
    if (b_dec <= 0 || ch_mask == 0) return;
    const uint32_t d = (uint32_t)cfg->hidden_size;
    const uint32_t q_dim = (uint32_t)(cfg->num_q_heads * cfg->head_dim);
    const uint32_t kv_dim = (uint32_t)(cfg->num_kv_heads * cfg->head_dim);
    const uint32_t inter = (uint32_t)cfg->intermediate_size;
    const uint32_t gqa_ratio = (uint32_t)(cfg->num_q_heads / cfg->num_kv_heads);

    /* 1) Attention linear projections (Q + K + V + O) */
    ace_pim_submit_async((uint32_t)b_dec, q_dim + 2u * kv_dim + d, d, ch_mask, 0x3u, 16u, 200u);
    /* 2) Per-request GQA KV-Cache Attention (2 * B_dec * S_dec x kv_dim, M_eff = Hq/Hkv) */
    uint32_t kv_rows = (uint32_t)(b_dec * 2 * s_dec);
    uint32_t att_chunks = (kv_rows >= 8192u) ? 32u : 16u;
    ace_pim_submit_async(gqa_ratio, kv_rows, kv_dim, ch_mask, 0x3u, att_chunks, 200u);

    /* 3) MoE Top-K Expert FFN: expected unique activated experts E_act across batch B_dec
     *    E_act = round(E * (1 - ((E - K)/E)^B_dec)), each serving ceil(B_dec * K / E_act) tokens! */
    double p_miss = 1.0;
    double single_miss = (double)(num_experts - top_k) / (double)num_experts;
    for (int i = 0; i < b_dec; ++i) p_miss *= single_miss;
    int e_act = (int)((double)num_experts * (1.0 - p_miss) + 0.5);
    if (e_act < top_k) e_act = top_k;
    if (e_act > num_experts) e_act = num_experts;
    uint32_t b_per_exp = (uint32_t)((b_dec * top_k + e_act - 1) / e_act);

    /* Submit aggregated active-expert Gate+Up (E_act * 2*I x D) and Down (E_act * D x I) */
    ace_pim_submit_async(b_per_exp, (uint32_t)e_act * 2u * inter, d, ch_mask, 0x3u, 64u, 200u);
    ace_pim_submit_async(b_per_exp, (uint32_t)e_act * d, inter, ch_mask, 0x3u, 32u, 200u);
}
