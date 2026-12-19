#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Exp 2 Heterogeneous Pipeline Runtime Driver (Modes A / B / C / Serial / CPU)
 *
 * Drives MLIR-compiled ACEv1 Prefill kernels alongside
 * native gem5 DDR DIMM-PIM Decode engines via uncacheable MMIO Doorbell BAR
 * (PA=VA=0x80000000) and physically isolated PIM KV window (VA=0x50000000).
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

static uint64_t g_pim_submit_cnt = 0;
static uint64_t g_kv_publish_cnt = 0;
static uint64_t g_barrier_wait_ticks = 0;

static void pim_submit_async(uint32_t m_eff, uint32_t n_dim, uint32_t k_dim,
                             uint32_t ch_mask, uint32_t rank_mask,
                             uint32_t num_chunks, uint32_t gap_ns) {
    mmio_write64(REG_MN, ((uint64_t)n_dim << 32) | (uint64_t)m_eff);
    mmio_write64(REG_KELEM, ((uint64_t)2ULL << 32) | (uint64_t)k_dim); // BF16=2B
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

// The m32 KV kernel in exp2_qwen_kernels.mlir uses four 16-column tiles.
// The m64 kernel uses two. A panel contains row pairs, then columns, then
// the even/odd BF16 lane. Only the m32 control has a host repack path.
enum { KV_M32_PANEL = 4 * 16, KV_M64_PANEL = 2 * 16 };
static const float *g_unfused_m32_src;
static void host_unfused_kv_repack(const float *C, uint16_t *KV_pim);

// Runtime hooks emitted by ACE-Compiler LowerACEToLLVM
void ace_runtime_kv_publish(void *kv_ptr, int32_t layer_id, int32_t head_begin,
                            int32_t head_count, int32_t tok_begin,
                            int32_t tok_count, int32_t layout_kind) {
    (void)head_begin;
    // Layout 0 means the final FP32 sum is ready in C. Layout 1 has
    // already written BF16 directly to kv_ptr and C contains partial sums.
    if (layout_kind != (g_unfused_m32_src ? 0 : 1)) {
        fprintf(stderr, "Exp2 guest mode and compiled KV fusion setting disagree\n");
        exit(2);
    }
    if (g_unfused_m32_src) {
        if (tok_count != 32 || head_count != 4) {
            fprintf(stderr, "Expected the 32x512 KV control\n");
            exit(2);
        }
        host_unfused_kv_repack(g_unfused_m32_src, kv_ptr);
    }
    kv_publish_fence(((uint64_t)(uint32_t)layer_id << 32) | (uint64_t)(uint32_t)(tok_begin + tok_count));
}

void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                       int64_t rd_bytes, int64_t wr_bytes,
                                       int64_t kv_bytes, int32_t ch_mask,
                                       int32_t preemptible, int32_t overlap_ok) {
    (void)chunk_id; (void)flops; (void)rd_bytes; (void)wr_bytes;
    (void)kv_bytes; (void)ch_mask; (void)preemptible; (void)overlap_ok;
}

void ace_runtime_submit_ddr_pim_gemv(void *x, void *w, void *y,
                                     int32_t m, int32_t n, int32_t k,
                                     int32_t part, int32_t ch_mask) {
    (void)x; (void)w; (void)y; (void)part;
    pim_submit_async((uint32_t)m, (uint32_t)n, (uint32_t)k, (uint32_t)ch_mask, 0x3, 16, 200);
}

// MLIR-compiled V4_full_fused ACEv1 kernels
extern void ace_prefill_kv_m64(const uint16_t *A, const uint16_t *B_unused,
                               float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
extern void ace_prefill_kv_m32(const uint16_t *A, const uint16_t *B_unused,
                               float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
extern void ace_prefill_proj_m64(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, uint16_t *Out_bf16);
extern void ace_prefill_proj_m32(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, uint16_t *Out_bf16);
extern void ace_decode_cpu_m16(const uint16_t *A, const uint16_t *B_unused,
                               float *C, const uint16_t *W_vnni);

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t exp = (bits >> 23) & 0xffu;
    if (exp == 0) return (uint16_t)((bits >> 16) & 0x8000u);
    if (exp == 0xffu) return (uint16_t)((bits >> 16) | ((bits & 0x7fffffu) ? 0x40u : 0u));
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7fffu + lsb) >> 16);
}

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

static void *aligned64_alloc(size_t bytes) {
    return aligned64_alloc_fill(bytes, 0);
}

// Host unfused KV repack cost (simulating row-major FP32 -> PIM bank-balanced VNNI-2 BF16)
static void host_unfused_kv_repack(const float *C, uint16_t *KV_pim) {
    const int M = 32, N = 512, nTile = KV_M32_PANEL;
    for (int np = 0; np < N / nTile; ++np) {
        for (int m = 0; m < M; m += 2) {
            size_t base = ((size_t)np * M + m) * nTile;
            for (int c = 0; c < nTile; ++c) {
                KV_pim[base + 2 * c + 0] = fp32_to_bf16_rne(C[(size_t)m * N + np * nTile + c]);
                KV_pim[base + 2 * c + 1] = fp32_to_bf16_rne(C[(size_t)(m + 1) * N + np * nTile + c]);
            }
        }
    }
}

#ifndef ACE_GEM5_DOORBELL
// Exact BF16 inputs vary by token, column, K block and lane. For the
// 32x512 kernel W is laid out as [8 panels][1792 pairs][4 tiles][32].
static void init_mode_c_pattern(uint16_t *A, uint16_t *W) {
    for (int m = 0; m < 64; ++m)
        for (int k = 0; k < 3584; ++k) {
            int a = ((k & 1) ? 64 - m : m + 1) + k / 512;
            A[m * 3584 + k] = fp32_to_bf16_rne(a / 1024.0f);
        }
    for (int panel = 0; panel < 8; ++panel)
        for (int pair = 0; pair < 1792; ++pair)
            for (int col = 0; col < 64; ++col) {
                size_t off = ((panel * 1792 + pair) * 64 + col) * 2;
                W[off] = fp32_to_bf16_rne((col + 1) / 1024.0f);
                W[off + 1] = fp32_to_bf16_rne((panel + 1) / 1024.0f);
            }
}

static int check_mode_c_kv(const uint16_t *kv, int layers, int patterned) {
    size_t bad = 0;
    for (int l = 0; l < layers; ++l)
        for (int m = 0; m < 64; ++m)
            for (int n = 0; n < 512; ++n) {
                // Independent reference for the m32 layout. Each of seven
                // K blocks repeats 256 pairs. The integer sum fits in 24
                // bits, so the FP32 pairwise dot product is exact.
                int sum = 0;
                for (int b = 0; b < 7; ++b)
                    sum += 256 * ((m + 1 + b) * (n % 64 + 1) +
                                  (64 - m + b) * (n / 64 + 1));
                // Constant input: BF16 0x3d3d * 0x3c3c over all 3584 terms.
                uint16_t ref = patterned ? fp32_to_bf16_rne(sum / 1048576.0f) : 0x3ff3;
                size_t idx = (l * 2 + m / 32) * 16384 + (n / 64) * 2048 +
                             (m % 32 / 2) * 128 + 2 * (n % 64) + m % 2;
                if (kv[idx] != ref && bad++ == 0)
                    fprintf(stderr, "KV mismatch layer=%d m=%d n=%d got=%u ref=%u\n",
                            l, m, n, kv[idx], ref);
            }
    printf("EXP2_KV_CHECK pattern=%s mismatches=%zu/%zu publishes=%llu\n",
           patterned ? "nonuniform" : "constant", bad, (size_t)layers * 32768,
           (unsigned long long)g_kv_publish_cnt);
    return bad == 0 && g_kv_publish_cnt == (uint64_t)layers * 2;
}
#endif

// Submit 1 Qwen2.5-7B layer of DDR DIMM-PIM Decode (Linear GEMV + B_dec x GQA KV Attention)
static void submit_pim_decode_layer(int b_dec, int s_dec, uint32_t ch_mask) {
    // 1) Shared linear projections (Q/K/V/O representative: N=2048, K=3584, M=b_dec)
    pim_submit_async((uint32_t)b_dec, 2048u, 3584u, ch_mask, 0x3u, 16u, 200u);
    // 2) Per-request GQA KV-Cache Attention (28:4 -> M_eff=7, K+V = 2 * s_dec x 512)
    //    Combining B_dec independent KV streams into 1 contiguous PIM attention dispatch per layer
    //    preserves exact total bytes & MACs with realistic per-chunk scheduling.
    uint32_t total_kv_rows = (uint32_t)(b_dec * 2 * s_dec);
    uint32_t chunks = (total_kv_rows >= 8192u) ? 32u : 16u;
    pim_submit_async(7u, total_kv_rows, 512u, ch_mask, 0x3u, chunks, 200u);
}

// CPU-only Decode layer baseline (ACE M=16 padded linear + CPU GQA KV streaming dot-product)
static volatile float g_cpu_sink = 0.0f;
static void run_cpu_only_decode_layer(int b_dec, int s_dec,
                                      const uint16_t *A16, const uint16_t *W_kv_m16,
                                      float *C16, const uint16_t *KV_buf) {
    // 4x (512x3584) = 2048x3584 linear projection via real ACE 1x8 kernel
    for (int p = 0; p < 4; ++p) {
        ace_decode_cpu_m16(A16, A16, C16, W_kv_m16);
    }
    // CPU GQA KV Attention streaming (reads 2 * s_dec * 512 BF16 = 2*s_dec KiB per request)
    // Scale loop strides by 64B cachelines to capture exact external DDR read bandwidth ceiling!
    const size_t kv_words = (size_t)2 * (size_t)s_dec * 512u;
    const size_t mask = (16u * 1024u * 1024u) - 1u; // 32 MiB KV window (16M uint16)
    float acc = 0.0f;
    for (int r = 0; r < b_dec; ++r) {
        for (size_t i = 0; i < kv_words; i += 32) { // 1 access per 64B cache line
            uint16_t v = KV_buf[(i + (size_t)r * 65536u) & mask];
            acc += (float)(v & 0xffu);
        }
    }
    g_cpu_sink += acc;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <mode:serial|mode_a|mode_a_staged|mode_b|mode_c|mode_c_unfused|cpu_only> "
                        "<b_dec> <s_dec> <pim_ch_mask_hex> [use_pim_kv_va:0|1] [layers:2] [--nonuniform (SDE Mode C)]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    int b_dec = atoi(argv[2]);
    int s_dec = atoi(argv[3]);
    uint32_t pim_ch_mask = (uint32_t)strtoul(argv[4], NULL, 0);
    int use_pim_kv_va = (argc >= 6) ? atoi(argv[5]) : 1;
    int num_layers = (argc >= 7) ? atoi(argv[6]) : 2;

    // Allocate & initialize ONLY the tensors actually touched by this mode (4-5x faster gem5 pre-ROI warmup!)
    const int is_unfused = strcmp(mode, "mode_c_unfused") == 0;
    const int mode_c = is_unfused || strcmp(mode, "mode_c") == 0;
    const int need_m32 = strcmp(mode, "mode_b") == 0 || mode_c;
    if (num_layers < 1 || (mode_c && b_dec != 1)) {
        fprintf(stderr, "Expected positive layer count and batch 1 for Mode C\n");
        return 2;
    }
    const size_t kv_bytes = (size_t)num_layers * 32768u * sizeof(uint16_t);
    const int need_m64 = !need_m32;
    const int need_cpu_dec = (strcmp(mode, "cpu_only") == 0);
    const int need_kv_stage = (strcmp(mode, "mode_a_staged") == 0);

    uint16_t *A64 = aligned64_alloc_fill(64u * 3584u * 2u, 0x3d);
    uint16_t *W_kv_m64 = need_m64 ? aligned64_alloc_fill(512u * 3584u * 2u, 0x3c) : NULL;
    uint16_t *W_kv_m32 = need_m32 ? aligned64_alloc_fill(512u * 3584u * 2u, 0x3c) : NULL;
    uint16_t *W_proj_m64 = need_m64 ? aligned64_alloc_fill(1024u * 3584u * 2u, 0x3d) : NULL;
    uint16_t *W_proj_m32 = need_m32 ? aligned64_alloc_fill(1024u * 3584u * 2u, 0x3d) : NULL;
    uint16_t *W_dec_m16 = need_cpu_dec ? aligned64_alloc_fill(512u * 3584u * 2u, 0x3c) : NULL;
    float *C64 = aligned64_alloc(64u * 1024u * 4u);
    if (is_unfused) g_unfused_m32_src = C64;
#ifndef ACE_GEM5_DOORBELL
    const int patterned = argc == 8 && strcmp(argv[7], "--nonuniform") == 0;
    if (argc > 7 && (!mode_c || !patterned)) return 2;
    if (patterned) init_mode_c_pattern(A64, W_kv_m32);
#endif
    uint16_t *Out_bf16 = aligned64_alloc(64u * 1024u * 2u);
    uint16_t *KV_stage = need_kv_stage ? aligned64_alloc(kv_bytes) : NULL;

    // KV target: either mapped PIM-channel physical pool (0x50000000 -> PA 1GiB -> Channels 0xC!)
    // or regular heap (for SDE verification / shared_ddr).
    uint16_t *KV_pim = NULL;
    uint16_t *KV_heap = NULL;
#ifdef ACE_GEM5_DOORBELL
    if (use_pim_kv_va) {
        if (kv_bytes > 64u * 1024u * 1024u) {
            fprintf(stderr, "KV slices exceed the mapped 64 MiB window\n");
            return 2;
        }
        KV_pim = (uint16_t *)(uintptr_t)ACE_PIM_KV_VA;
    } else {
        size_t kv_alloc = need_cpu_dec ? (32u * 1024u * 1024u) : (2u * 1024u * 1024u);
        KV_heap = aligned64_alloc(kv_alloc > kv_bytes ? kv_alloc : kv_bytes);
        KV_pim = KV_heap;
    }
#else
    (void)use_pim_kv_va;
    size_t kv_alloc = 32u * 1024u * 1024u;
    KV_heap = aligned64_alloc(kv_alloc > kv_bytes ? kv_alloc : kv_bytes);
    KV_pim = KV_heap;
#endif

    uint64_t t_start = 0, t_end = 0;
    uint64_t t_prefill_end = 0, t_decode_end = 0;
    uint64_t ace_busy_ticks = 0;

    gem5_m5_work_begin();
    t_start = hw_cur_tick();

    if (strcmp(mode, "serial") == 0) {
        // Strictly serial heterogeneous baseline: ACE Prefill (all ch) -> wait -> PIM Decode (all ch) -> wait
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
    } else if (strcmp(mode, "cpu_only") == 0) {
        // Pure CPU ACE baseline (no PIM): Prefill + Decode both on CPU ACE & external DDR
        uint64_t ta0 = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            ace_prefill_kv_m64(A64, A64, C64, W_kv_m64, KV_pim + (size_t)l * 32768u);
            ace_prefill_proj_m64(A64, A64, C64, W_proj_m64, Out_bf16);
        }
        t_prefill_end = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            run_cpu_only_decode_layer(b_dec, s_dec, A64, W_dec_m16, C64, KV_pim);
        }
        t_decode_end = hw_cur_tick();
        ace_busy_ticks = t_decode_end - ta0;
    } else if (strcmp(mode, "mode_a") == 0) {
        // Mode A (Cross-Request Pipelining):
        //   Ready Decode batch submits ALL layers asynchronously into per-rank PIM FIFO queue
        //   CONCURRENTLY while CPU ACE executes arriving Request B Prefill (64 tokens x L layers)!
        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(b_dec, s_dec, pim_ch_mask);
        }
        uint64_t ta0 = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            ace_prefill_kv_m64(A64, A64, C64, W_kv_m64, KV_pim + (size_t)l * 32768u);
            ace_prefill_proj_m64(A64, A64, C64, W_proj_m64, Out_bf16);
        }
        t_prefill_end = hw_cur_tick();
        ace_busy_ticks = t_prefill_end - ta0;

        pim_wait_channels(pim_ch_mask);
        uint64_t hw_pim_done = mmio_read64(REG_PIM_DONE);
        t_decode_end = (hw_pim_done > t_start) ? hw_pim_done : hw_cur_tick();
    } else if (strcmp(mode, "mode_a_staged") == 0) {
        // Mode A + Compiler Epoch-Staged KV Publishing (Eliminates Cross-Pool Dirty-Line Backpressure):
        //   Writes fused PIM-native KV (TCVTROWPS2BF16L/H+VORPS) into Pool 0 staging during active PIM
        //   on Pool 1 -> ZERO cross-pool dirty evictions into busy PIM ranks (RowConf=0, HostBlk=0).
        //   Once PIM finishes and Pool 1 is idle, publishes the compact 64 KiB/layer PIM-native KV slice
        //   cleanly into Pool 1 (cost ~3-5 us vs +832 to +1,518 us of cross-pool writeback stall!).
        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(b_dec, s_dec, pim_ch_mask);
        }
        uint64_t ta0 = hw_cur_tick();
        for (int l = 0; l < num_layers; ++l) {
            ace_prefill_kv_m64(A64, A64, C64, W_kv_m64, KV_stage + (size_t)l * 32768u);
            ace_prefill_proj_m64(A64, A64, C64, W_proj_m64, Out_bf16);
        }
        t_prefill_end = hw_cur_tick();
        ace_busy_ticks = t_prefill_end - ta0;

        pim_wait_channels(pim_ch_mask);
        uint64_t hw_pim_done = mmio_read64(REG_PIM_DONE);
        t_decode_end = (hw_pim_done > t_start) ? hw_pim_done : hw_cur_tick();

        memcpy(KV_pim, KV_stage, (size_t)num_layers * 32768u * sizeof(uint16_t));
        kv_publish_fence((uint64_t)num_layers);
    } else if (strcmp(mode, "mode_b") == 0) {
        // Mode B (Sub-Batch Layer-Interleaved Pipelining, NeuPIMs-style):
        //   Split Prefill (64 -> 2x32) & Decode (B_dec -> 2 sub-batches) per layer with 2L barriers!
        int b1 = (b_dec + 1) / 2;
        int b2 = b_dec - b1;
        if (b2 == 0) b2 = 1; // at b_dec=1, only 1 half-step has Decode work
        for (int l = 0; l < num_layers; ++l) {
            // Half-step 1: Sub-batch 1 PIM Decode || Sub-batch 2 ACE Prefill (M=32)
            submit_pim_decode_layer(b1, s_dec, pim_ch_mask);
            uint64_t ta0 = hw_cur_tick();
            ace_prefill_kv_m32(A64, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l) * 16384u);
            ace_prefill_proj_m32(A64, A64, C64, W_proj_m32, Out_bf16);
            ace_busy_ticks += (hw_cur_tick() - ta0);
            pim_wait_channels(pim_ch_mask);

            // Half-step 2: Sub-batch 2 PIM Decode || Sub-batch 1 ACE Prefill (M=32)
            if (b_dec >= 2) {
                submit_pim_decode_layer(b2, s_dec, pim_ch_mask);
            }
            uint64_t ta1 = hw_cur_tick();
            ace_prefill_kv_m32(A64 + 32u * 3584u, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l + 1) * 16384u);
            ace_prefill_proj_m32(A64 + 32u * 3584u, A64, C64, W_proj_m32, Out_bf16 + 32768u);
            ace_busy_ticks += (hw_cur_tick() - ta1);
            if (b_dec >= 2) {
                pim_wait_channels(pim_ch_mask);
            }
        }
        t_prefill_end = hw_cur_tick();
        t_decode_end = t_prefill_end;
    } else if (mode_c) {
        // Single-request layout control. Prefix attention and Decode are
        // timing commands. Decode starts only after both chunks of all layers.
        for (int l = 0; l < num_layers; ++l) {
            // Chunk 0 Prefill on ACE (32 tokens) -> publish KV_0
            uint64_t ta0 = hw_cur_tick();
            ace_prefill_kv_m32(A64, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l) * 16384u);
            ace_prefill_proj_m32(A64, A64, C64, W_proj_m32, Out_bf16);
            ace_busy_ticks += (hw_cur_tick() - ta0);

            // Launch Chunk 0 long-prefix Attention (M_eff=7 over s_dec prefix KV) on PIM
            // CONCURRENTLY with Chunk 1 QKV/Proj on ACE (zero causal violation: Chunk 1 QKV
            // depends only on Chunk 1 tokens!)
            pim_submit_async(7u, (uint32_t)(2 * s_dec), 512u, pim_ch_mask, 0x3u, 16u, 200u);

            uint64_t ta1 = hw_cur_tick();
            ace_prefill_kv_m32(A64 + 32u * 3584u, A64, C64, W_kv_m32, KV_pim + (size_t)(2 * l + 1) * 16384u);
            ace_prefill_proj_m32(A64 + 32u * 3584u, A64, C64, W_proj_m32, Out_bf16 + 32768u);
            ace_busy_ticks += (hw_cur_tick() - ta1);

            pim_wait_channels(pim_ch_mask);
            // Chunk 1 prefix Attention over (s_dec + 32)
            pim_submit_async(7u, (uint32_t)(2 * (s_dec + 32)), 512u, pim_ch_mask, 0x3u, 16u, 200u);
            pim_wait_channels(pim_ch_mask);
        }
        t_prefill_end = hw_cur_tick();

        // Decode Token 1 immediately after final chunk publishes KV (ZERO repack in fused Mode C!)
        for (int l = 0; l < num_layers; ++l) {
            submit_pim_decode_layer(1, s_dec + 64, pim_ch_mask);
            pim_wait_channels(pim_ch_mask);
        }
        t_decode_end = hw_cur_tick();
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 2;
    }

    t_end = hw_cur_tick();
    gem5_m5_work_end();
#ifndef ACE_GEM5_DOORBELL
    if (mode_c && !check_mode_c_kv(KV_pim, num_layers, patterned)) return 1;
#endif

    if (t_end <= t_start) {
        uint64_t best = (t_prefill_end > t_decode_end) ? t_prefill_end : t_decode_end;
        t_end = (best > t_start) ? best : t_start;
    }
    double makespan_us = (double)(t_end - t_start) / 1e6;
    double ttft_us = (t_prefill_end > t_start) ? ((double)(t_prefill_end - t_start) / 1e6) : 0.0;
    double decode_us = (t_decode_end > t_start) ? ((double)(t_decode_end - t_start) / 1e6) : 0.0;
    double ace_us = (double)ace_busy_ticks / 1e6;
    double wait_us = (double)g_barrier_wait_ticks / 1e6;

    printf("EXP2_JSON {\"mode\":\"%s\",\"b_dec\":%d,\"s_dec\":%d,\"layers\":%d,"
           "\"pim_ch_mask\":%u,\"makespan_us\":%.2f,\"prefill_ttft_us\":%.2f,"
           "\"decode_complete_us\":%.2f,\"ace_busy_us\":%.2f,\"barrier_wait_us\":%.2f,"
           "\"pim_submits\":%llu,\"kv_publishes\":%llu,\"kv0\":%u,"
           "\"kv_fused\":%d,\"kv_panel_cols\":%d}\n",
           mode, b_dec, s_dec, num_layers, pim_ch_mask,
           makespan_us, ttft_us, decode_us, ace_us, wait_us,
           (unsigned long long)g_pim_submit_cnt,
           (unsigned long long)g_kv_publish_cnt,
           (unsigned)KV_pim[0], !is_unfused, need_m32 ? KV_M32_PANEL : KV_M64_PANEL);

    free(A64); free(W_kv_m64); free(W_kv_m32); free(W_proj_m64);
    free(W_proj_m32); free(W_dec_m16); free(C64); free(Out_bf16);
    if (KV_stage) free(KV_stage);
    if (KV_heap) free(KV_heap);
    return 0;
}
