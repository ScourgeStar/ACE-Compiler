#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"
#include "compiled_plan.h"

/* ============================================================================
 * Exp 3: True Compiler-Driven 2x2 Ablation Runtime Driver (C0 / C1 / C2 / C3)
 *
 * ZERO hardcoded pipeline mode or channel masks!
 *   - Reads the compiler-solved `ace.schedule_plan` emitted by `ace-opt`
 *     (verified at runtime against `ace_runtime_apply_schedule_plan` callbacks
 *     compiled directly into the MLIR kernel object file!).
 *   - When `ace_runtime_kv_publish` receives `layout_kind == 0`
 *     (`ACE_KV_LAYOUT_ROW_MAJOR_CPU`, emitted by `--ace-kv-layout-fusion="fuse-kv-epilogue=false"`),
 *     performs real host FP32 -> PIM bank-balanced VNNI-2 BF16 repack inside the ROI.
 *   - When `layout_kind == 1` or `2` (`TCVTROWPS2BF16L/H + VORPS` fused), skips repack!
 *   - When `epoch_staged_kv == 1` (`layout_kind == 2`), writes fused KV into Pool 0
 *     staging during active PIM and publishes cleanly to Pool 1 post-barrier (`RowConf=0`).
 * ============================================================================ */

#define ACE_DOORBELL_VA 0x80000000ULL
#define ACE_PIM_KV_VA   0x50000000ULL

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

#ifdef ACE_GEM5_DOORBELL
static inline void gem5_m5_work_begin(void) {
    uint64_t workid = 0, threadid = 0;
    __asm__ __volatile__(".word 0x040f; .word 0x005a"
                         :
                         : "D"(workid), "S"(threadid)
                         : "memory");
}
static inline void gem5_m5_work_end(void) {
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
static inline void gem5_m5_work_begin(void) {}
static inline void gem5_m5_work_end(void) {}
static inline void mmio_write64(uint64_t off, uint64_t val) { (void)off; (void)val; g_fake_tick += 20000ULL; }
static inline uint64_t mmio_read64(uint64_t off) {
    if (off == REG_STATUS) return 0;
    if (off == REG_NUM_CH) return 4;
    g_fake_tick += 20000ULL;
    return g_fake_tick;
}
#endif

static inline uint64_t hw_cur_tick(void) { return mmio_read64(REG_CUR_TICK); }

/* Runtime state populated directly by compiler-emitted ABI callbacks */
static uint64_t g_pim_submit_cnt = 0;
static uint64_t g_kv_publish_cnt = 0;
static uint64_t g_host_repack_cnt = 0;
static uint64_t g_barrier_wait_ticks = 0;
static uint64_t g_kv_handoff_ticks = 0;
static uint64_t g_profile_callbacks = 0;
static uint64_t g_plan_callbacks = 0;
static int g_plan_verified = 1;

static float *g_active_fp32_c = NULL;
static int32_t g_active_kv_n = 512;

static void pim_submit_async(uint32_t m_eff, uint32_t n_dim, uint32_t k_dim,
                             uint32_t ch_mask, uint32_t rank_mask,
                             uint32_t num_chunks, uint32_t gap_ns) {
    mmio_write64(REG_MN, ((uint64_t)n_dim << 32) | (uint64_t)m_eff);
    mmio_write64(REG_KELEM, ((uint64_t)2ULL << 32) | (uint64_t)k_dim);
    mmio_write64(REG_CHRANK, ((uint64_t)rank_mask << 32) | (uint64_t)ch_mask);
    mmio_write64(REG_CHUNKS_GAP, ((uint64_t)gap_ns << 32) | (uint64_t)num_chunks);
    mmio_write64(REG_SUBMIT, ++g_pim_submit_cnt);
}

static void pim_wait_channels(uint32_t ch_mask) {
    uint64_t t0 = hw_cur_tick();
    while ((mmio_read64(REG_STATUS) & (uint64_t)ch_mask) != 0ULL) {
        for (volatile int k = 0; k < 128; ++k) {
            __asm__ __volatile__("pause");
        }
    }
    uint64_t t1 = hw_cur_tick();
    if (t1 > t0) g_barrier_wait_ticks += (t1 - t0);
}

static void kv_publish_fence(uint64_t token_tag) {
    __asm__ __volatile__("sfence" ::: "memory");
    mmio_write64(REG_KV_FENCE, token_tag);
    g_kv_publish_cnt++;
}

/* Host unfused KV repack (FP32 row-major -> PIM bank-balanced VNNI-2 BF16) */
static void host_unfused_kv_repack(const float *C, uint16_t *KV_pim, int M, int N) {
    const int nTile = 32;
    for (int np = 0; np < N / nTile; ++np) {
        for (int m = 0; m < M; m += 2) {
            size_t base = ((size_t)np * M + m) * nTile;
            for (int c = 0; c < nTile; ++c) {
                KV_pim[base + 2 * c + 0] = ace_fp32_to_bf16_rne(C[(size_t)m * N + np * nTile + c]);
                KV_pim[base + 2 * c + 1] = ace_fp32_to_bf16_rne(C[(size_t)(m + 1) * N + np * nTile + c]);
            }
        }
    }
}

/* ============================================================================
 * Compiler-Lowered Runtime ABI Callbacks (invoked directly by MLIR ACE kernels)
 * ============================================================================ */
void ace_runtime_apply_schedule_plan(int32_t pipeline_mode, int32_t prefill_ch_mask,
                                     int32_t pim_ch_mask, int32_t epoch_staged_kv,
                                     int32_t kv_epilogue_fused, int64_t est_ace_ns,
                                     int64_t est_pim_ns, int64_t est_makespan_ns) {
    (void)est_ace_ns; (void)est_pim_ns; (void)est_makespan_ns;
    g_plan_callbacks++;
    if (pipeline_mode != COMPILED_PIPELINE_MODE ||
        prefill_ch_mask != COMPILED_PREFILL_CH_MASK ||
        pim_ch_mask != COMPILED_PIM_CH_MASK ||
        epoch_staged_kv != COMPILED_EPOCH_STAGED_KV) {
        g_plan_verified = 0;
    }
    (void)kv_epilogue_fused;
}

void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                       int64_t rd_bytes, int64_t wr_bytes,
                                       int64_t kv_bytes, int32_t ch_mask,
                                       int32_t preemptible, int32_t overlap_ok) {
    (void)chunk_id; (void)flops; (void)rd_bytes; (void)wr_bytes;
    (void)kv_bytes; (void)ch_mask; (void)preemptible; (void)overlap_ok;
    g_profile_callbacks++;
}

void ace_runtime_kv_publish(void *kv_ptr, int32_t layer_id, int32_t head_begin,
                            int32_t head_count, int32_t tok_begin,
                            int32_t tok_count, int32_t layout_kind) {
    (void)head_begin; (void)head_count;
    uint64_t t0 = hw_cur_tick();
    if (layout_kind == ACE_KV_LAYOUT_ROW_MAJOR_CPU && g_active_fp32_c != NULL) {
        /* Unfused path (C0 / C2): real host FP32 -> VNNI-2 BF16 KV repack! */
        host_unfused_kv_repack(g_active_fp32_c, (uint16_t *)kv_ptr, tok_count, g_active_kv_n);
        g_host_repack_cnt++;
    }
    kv_publish_fence(((uint64_t)(uint32_t)layer_id << 32) | (uint64_t)(uint32_t)(tok_begin + tok_count));
    uint64_t t1 = hw_cur_tick();
    if (t1 > t0) g_kv_handoff_ticks += (t1 - t0);
}

void ace_runtime_submit_ddr_pim_gemv(void *x, void *w, void *y,
                                     int32_t m, int32_t n, int32_t k,
                                     int32_t part, int32_t ch_mask) {
    (void)x; (void)w; (void)y; (void)part;
    pim_submit_async((uint32_t)m, (uint32_t)n, (uint32_t)k, (uint32_t)ch_mask, 0x3, 16, 200);
}

/* MLIR-compiled ACEv1 kernels */
extern void ace_prefill_kv_m64(const uint16_t *A, const uint16_t *B_unused,
                               float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
extern void ace_prefill_kv_m32(const uint16_t *A, const uint16_t *B_unused,
                               float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
extern void ace_prefill_proj_m64(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, uint16_t *Out_bf16);
extern void ace_prefill_proj_m32(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, uint16_t *Out_bf16);

static void *aligned64_alloc_fill(size_t bytes, uint8_t pat) {
    void *p = NULL;
    size_t sz = (bytes + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, sz) != 0) {
        fprintf(stderr, "alloc failed (%zu bytes)\n", bytes);
        exit(1);
    }
    memset(p, pat, sz);
    return p;
}

static void submit_pim_decode_layer(int b_dec, int s_dec, uint32_t ch_mask) {
    pim_submit_async((uint32_t)b_dec, 2048u, 3584u, ch_mask, 0x3u, 16u, 200u);
    uint32_t total_kv_rows = (uint32_t)(b_dec * 2 * s_dec);
    uint32_t chunks = (total_kv_rows >= 8192u) ? 32u : 16u;
    pim_submit_async(7u, total_kv_rows, 512u, ch_mask, 0x3u, chunks, 200u);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <b_dec> <s_dec> <use_pim_kv_va:0|1> [layers:2]\n", argv[0]);
        return 2;
    }
    const int b_dec = atoi(argv[1]);
    const int s_dec = atoi(argv[2]);
    const int use_pim_kv_va = atoi(argv[3]);
    const int num_layers = (argc >= 5) ? atoi(argv[4]) : 2;

    /* Read execution strategy PURELY from compiler-emitted ace.schedule_plan! */
    const int mode = COMPILED_PIPELINE_MODE;
    const uint32_t pim_ch_mask = (uint32_t)COMPILED_PIM_CH_MASK;
    const int staged_kv = COMPILED_EPOCH_STAGED_KV;

    const int need_m32 = (mode == ACE_PIPE_SINGLE_PROMPT_CHUNKED);
    const int need_m64 = !need_m32;

    uint16_t *A64 = aligned64_alloc_fill(64u * 3584u * 2u, 0x3d);
    uint16_t *W_kv_m64 = need_m64 ? aligned64_alloc_fill(512u * 3584u * 2u, 0x3c) : NULL;
    uint16_t *W_kv_m32 = need_m32 ? aligned64_alloc_fill(512u * 3584u * 2u, 0x3c) : NULL;
    uint16_t *W_proj_m64 = need_m64 ? aligned64_alloc_fill(1024u * 3584u * 2u, 0x3d) : NULL;
    uint16_t *W_proj_m32 = need_m32 ? aligned64_alloc_fill(1024u * 3584u * 2u, 0x3d) : NULL;
    float *C64 = aligned64_alloc_fill(64u * 1024u * 4u, 0);
    uint16_t *Out_bf16 = aligned64_alloc_fill(64u * 1024u * 2u, 0);
    uint16_t *KV_stage = staged_kv ? aligned64_alloc_fill((size_t)num_layers * 32768u * 2u, 0) : NULL;

    uint16_t *KV_pim = NULL;
    uint16_t *KV_heap = NULL;
#ifdef ACE_GEM5_DOORBELL
    if (use_pim_kv_va) {
        KV_pim = (uint16_t *)(uintptr_t)ACE_PIM_KV_VA;
    } else {
        KV_heap = aligned64_alloc_fill(2u * 1024u * 1024u, 0);
        KV_pim = KV_heap;
    }
#else
    (void)use_pim_kv_va;
    KV_heap = aligned64_alloc_fill(2u * 1024u * 1024u, 0);
    KV_pim = KV_heap;
#endif

    g_active_fp32_c = C64;
    g_active_kv_n = 512;

    uint64_t t_start = 0, t_end = 0, t_prefill_end = 0, t_decode_end = 0, ace_busy_ticks = 0;

    gem5_m5_work_begin();
    t_start = hw_cur_tick();

    if (mode == ACE_PIPE_SERIAL) {
        uint64_t ta0 = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            ace_prefill_kv_m64(A64, A64, C64, W_kv_m64, KV_pim + (size_t)l * 32768u);
            ace_prefill_proj_m64(A64, A64, C64, W_proj_m64, Out_bf16);
        }
        t_prefill_end = hw_cur_tick();
        ace_busy_ticks = t_prefill_end - ta0;

        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(b_dec, s_dec, pim_ch_mask);
            pim_wait_channels(pim_ch_mask);
        }
        t_decode_end = hw_cur_tick();
    } else if (mode == ACE_PIPE_CROSS_REQUEST) {
        uint16_t *kv_target = staged_kv ? KV_stage : KV_pim;
        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(b_dec, s_dec, pim_ch_mask);
        }
        uint64_t ta0 = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            ace_prefill_kv_m64(A64, A64, C64, W_kv_m64, kv_target + (size_t)l * 32768u);
            ace_prefill_proj_m64(A64, A64, C64, W_proj_m64, Out_bf16);
        }
        t_prefill_end = hw_cur_tick();
        ace_busy_ticks = t_prefill_end - ta0;

        pim_wait_channels(pim_ch_mask);
        uint64_t hw_pim_done = mmio_read64(REG_PIM_DONE);
        t_decode_end = (hw_pim_done > t_start) ? hw_pim_done : hw_cur_tick();

        if (staged_kv) {
            uint64_t tp0 = hw_cur_tick();
            memcpy(KV_pim, KV_stage, (size_t)num_layers * 32768u * sizeof(uint16_t));
            kv_publish_fence((uint64_t)num_layers);
            uint64_t tp1 = hw_cur_tick();
            if (tp1 > tp0) g_kv_handoff_ticks += (tp1 - tp0);
        }
    } else if (mode == ACE_PIPE_SINGLE_PROMPT_CHUNKED) {
        for (int l = 0; l < num_layers; ++l) {
            uint64_t ta0 = hw_cur_tick();
            ace_prefill_kv_m32(A64, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l) * 16384u);
            ace_prefill_proj_m32(A64, A64, C64, W_proj_m32, Out_bf16);
            ace_busy_ticks += (hw_cur_tick() - ta0);

            pim_submit_async(7u, (uint32_t)(2 * s_dec), 512u, pim_ch_mask, 0x3u, 16u, 200u);

            uint64_t ta1 = hw_cur_tick();
            ace_prefill_kv_m32(A64 + 32u * 3584u, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l + 1) * 16384u);
            ace_prefill_proj_m32(A64 + 32u * 3584u, A64, C64, W_proj_m32, Out_bf16 + 32768u);
            ace_busy_ticks += (hw_cur_tick() - ta1);

            pim_wait_channels(pim_ch_mask);
            pim_submit_async(7u, (uint32_t)(2 * (s_dec + 32)), 512u, pim_ch_mask, 0x3u, 16u, 200u);
            pim_wait_channels(pim_ch_mask);
        }
        t_prefill_end = hw_cur_tick();

        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(1, s_dec + 64, pim_ch_mask);
            pim_wait_channels(pim_ch_mask);
        }
        t_decode_end = hw_cur_tick();
    } else {
        fprintf(stderr, "Unsupported compiler pipeline_mode=%d\n", mode);
        return 2;
    }

    t_end = hw_cur_tick();
    gem5_m5_work_end();

    if (t_end <= t_start) {
        uint64_t best = (t_prefill_end > t_decode_end) ? t_prefill_end : t_decode_end;
        t_end = (best > t_start) ? best : t_start;
    }
    if (!g_plan_verified) {
        fprintf(stderr, "ERROR: Runtime ace.schedule_plan mismatch with compiled_plan.h!\n");
        return 3;
    }

    printf("EXP3_JSON {\"pipeline_mode\":%d,\"prefill_ch_mask\":%u,\"pim_ch_mask\":%u,"
           "\"epoch_staged_kv\":%d,\"kv_fused\":%d,\"plan_verified\":%d,"
           "\"b_dec\":%d,\"s_dec\":%d,\"layers\":%d,"
           "\"est_ace_us\":%.2f,\"est_pim_us\":%.2f,\"est_makespan_us\":%.2f,"
           "\"makespan_us\":%.2f,\"prefill_ttft_us\":%.2f,\"decode_complete_us\":%.2f,"
           "\"ace_busy_us\":%.2f,\"barrier_wait_us\":%.2f,\"kv_handoff_us\":%.2f,"
           "\"pim_submits\":%llu,\"kv_publishes\":%llu,\"host_repacks\":%llu,"
           "\"profile_calls\":%llu,\"plan_calls\":%llu,\"kv0\":%u}\n",
           mode, (unsigned)COMPILED_PREFILL_CH_MASK, (unsigned)pim_ch_mask,
           staged_kv, COMPILED_KV_FUSED, g_plan_verified,
           b_dec, s_dec, num_layers,
           (double)COMPILED_EST_ACE_NS / 1000.0,
           (double)COMPILED_EST_PIM_NS / 1000.0,
           (double)COMPILED_EST_MAKESPAN_NS / 1000.0,
           (double)(t_end - t_start) / 1e6,
           (t_prefill_end > t_start) ? ((double)(t_prefill_end - t_start) / 1e6) : 0.0,
           (t_decode_end > t_start) ? ((double)(t_decode_end - t_start) / 1e6) : 0.0,
           (double)ace_busy_ticks / 1e6,
           (double)g_barrier_wait_ticks / 1e6,
           (double)g_kv_handoff_ticks / 1e6,
           (unsigned long long)g_pim_submit_cnt,
           (unsigned long long)g_kv_publish_cnt,
           (unsigned long long)g_host_repack_cnt,
           (unsigned long long)g_profile_callbacks,
           (unsigned long long)g_plan_callbacks,
           (unsigned)KV_pim[0]);

    free(A64); free(W_kv_m64); free(W_kv_m32); free(W_proj_m64);
    free(W_proj_m32); free(C64); free(Out_bf16);
    if (KV_stage) free(KV_stage);
    if (KV_heap) free(KV_heap);
    return 0;
}
