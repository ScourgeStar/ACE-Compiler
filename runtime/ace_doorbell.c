#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("pause")
#elif defined(__aarch64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define ACE_CPU_PAUSE() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif
#if defined(__x86_64__)
#define ACE_STORE_FENCE() __asm__ __volatile__("sfence" ::: "memory")
#else
#define ACE_STORE_FENCE() __atomic_thread_fence(__ATOMIC_RELEASE)
#endif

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
#define REG_RANK_TELEM  0x98
#define REG_RING_DONE   0xB0
#define REG_PIM_QOS     0xF0

static uint64_t g_pim_submit_cnt = 0;

void *ace_aligned64_alloc(size_t bytes, uint8_t fill_pat) {
    if (bytes > SIZE_MAX - 63u) {
        fprintf(stderr, "ace_aligned64_alloc size overflow (%zu bytes)\n", bytes);
        exit(1);
    }
    /* calloc may return a pointer after an allocator header, even when
     * its backing mapping starts on a page boundary. */
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64u;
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
static uint64_t g_fake_qos = 0ULL;
static int g_test_telem_init = 0;
static uint64_t g_test_telem_val = 0ULL;
void ace_m5_work_begin(void) {}
void ace_m5_work_end(void) {}
static inline void mmio_write64(uint64_t off, uint64_t val) {
    if (off == REG_PIM_QOS) g_fake_qos = val;
    g_fake_tick += 20000ULL;
}
static inline uint64_t mmio_read64(uint64_t off) {
    if (off == REG_STATUS) return 0ULL;
    if (off == REG_PIM_QOS) return g_fake_qos;
    if (off == REG_RING_DONE) return g_pim_submit_cnt;
    if (off == REG_RANK_TELEM) {
        if (!g_test_telem_init) {
            const char *ev = getenv("ACE_TEST_RANK_TELEMETRY");
            g_test_telem_val = ev ? strtoull(ev, NULL, 0) : 0ULL;
            g_test_telem_init = 1;
        }
        return g_test_telem_val;
    }
    if (off == REG_NUM_CH) return 4ULL;
    g_fake_tick += 20000ULL;
    return g_fake_tick;
}
#endif

uint64_t ace_hw_cur_tick(void) { return mmio_read64(REG_CUR_TICK); }
uint64_t ace_pim_get_done_tick(void) { return mmio_read64(REG_PIM_DONE); }
uint64_t ace_pim_get_rank_telemetry(void) { return mmio_read64(REG_RANK_TELEM); }
uint64_t ace_pim_get_ring_completed(void) { return mmio_read64(REG_RING_DONE); }
void     ace_pim_set_qos_mode(uint32_t rank_stagger, uint32_t host_turn_ns) {
    uint64_t v = ((uint64_t)host_turn_ns << 32) | (uint64_t)(rank_stagger ? 1u : 0u);
    mmio_write64(REG_PIM_QOS, v);
}
uint64_t ace_pim_get_qos_mode(void) { return mmio_read64(REG_PIM_QOS); }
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
            ACE_CPU_PAUSE();
        }
    }
    uint64_t t1 = ace_hw_cur_tick();
    return (t1 > t0) ? (t1 - t0) : 0ULL;
}

void ace_kv_publish_fence(uint64_t token_tag) {
    ACE_STORE_FENCE();
    mmio_write64(REG_KV_FENCE, token_tag);
}
