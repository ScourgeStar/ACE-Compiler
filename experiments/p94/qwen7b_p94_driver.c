/* P94 Compiler-Microarchitecture Co-Optimization Qwen2.5-7B Driver & SDE Verifier.
 *
 * Modes:
 *   1) Intel SDE Non-Zero Numerical Exactness Verifier:
 *        ace-p94-sde verify M POS_OFFSET
 *      Initializes a full Qwen2.5-7B layer (D=3584, KV=512, I=18944, 28Q/4KV, dh=128)
 *      with deterministic non-zero BF16 weights (packed to Panel32 VNNI-2), QKV biases,
 *      RMSNorm gammas, and hidden states; runs the 8-thread P94 ACE pipeline and compares
 *      all M*3584 outputs + published KV cache against an independent scalar FP32 oracle.
 *
 *   2) gem5 O3 Timing & Full-8-Core Co-Execution Makespan Fixture (15-arg P8/P94 CLI):
 *        ace-p94-gem5 MODE M B S_KV POS_OFFSET P_THREADS D_THREAD fused 1 WIN PHASE P_BEG P_CNT D_CNT KV_CSV
 *      Supports M in [1..128], full 8-core TP8 single-read Attention + Folded-Zigzag,
 *      40-chunk dynamic FFN tail work-stealing with 0x98 PIM rank telemetry,
 *      and M=128 weight-panel stationary multi-tile L2 reuse.
 */
#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_tensor.h"
#include "ace/Runtime/ace_phase.h"
#include "metadata.h"
#include "plan.h"
#include "p94_kernels.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACE_GEM5_DOORBELL
#define ACE_BARRIER_SPIN_LIMIT 8192u
#else
#define ACE_BARRIER_SPIN_LIMIT 16u
#endif

static unsigned parse_u32(const char *s, unsigned limit) {
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || !*s || *end || *s == '-' || v > limit) {
        fprintf(stderr, "Invalid argument: %s\n", s);
        exit(2);
    }
    return (unsigned)v;
}

static void *alloc_lazy64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (!sz) sz = 64u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) abort();
#ifndef ACE_GEM5_DOORBELL
    memset(p, 0, sz);
#endif
    return p;
}

static inline uint64_t tdiff(uint64_t a, uint64_t b) { return (b > a) ? (b - a) : 0ULL; }

static unsigned padded_m(unsigned rows) {
    if (rows <= 16u) return 16u;
    if (rows <= 32u) return 32u;
    if (rows <= 64u) return 64u;
    return 128u;
}

typedef struct {
    uint64_t norm_ticks;
    uint64_t qkv_ticks;
    uint64_t attn_o_ticks;
    uint64_t reduce_o_ticks;
    uint64_t ffn_ticks;
    uint64_t reduce_down_ticks;
    uint64_t barrier_wait_ticks;
    uint64_t total_prefill_ticks;
    uint64_t decode_ticks;
} phase_prof_t;

typedef struct {
    ace_model_config_t cfg;
    const ace_tensor_kernels_t *tp16, *tp32, *tp64, *tp128;
    float *partial;
    ace_pim_device_t dev;
    ace_layer_weights_t *layers;
    ace_layer_workspace_t pre_ws, *dec_ws;
    ace_decode_progress_t *steps;
    ace_prefill_prefix_t *prefix;
    ace_pim_cache_t *cache;
    float *pre[2], *dec[2], *scores;
    uint16_t *prob, *ring_x_batch;
    size_t ring_x_cap;
    float **ring_y_attn;
    unsigned ring_y_cap;
    uint32_t d, kv, f, l, stride, b_dec, s_kv, pos_offset, chunk_m, dec_batches;
    unsigned p_begin, p_end, d_end, input_kv[64];
    int phase_mode;
    _Alignas(64) ace_phase_ctrl_t pim_phase_ctrl;
    int pim_gate_active;
    uint64_t gate_wait_ticks;
    uint64_t roi_t0_tick;

    /* P94 lock-free pair barriers & dynamic FFN chunk cursors */
    _Alignas(64) volatile unsigned tp8_sync[4];
    _Alignas(64) volatile unsigned dyn_gu_cursor[8];
    _Alignas(64) volatile unsigned dyn_gu_done[8];
    _Alignas(64) volatile unsigned dyn_dn_cursor[8];
    _Alignas(64) volatile unsigned dyn_stolen_gu;
    _Alignas(64) volatile unsigned dyn_stolen_dn;
    unsigned split_ffn_layers;  /* counted at dispatch, independent of successful steals */

    unsigned p_threads;
    int d_thread;
    pthread_t pre_th[7];
    unsigned pre_workers;
    pthread_mutex_t pre_mu;
    pthread_cond_t pre_cv, pre_done_cv;
    uint64_t pre_gen_seq;
    _Alignas(64) _Atomic uint64_t pre_state_a;
    _Alignas(64) _Atomic unsigned pre_done_a;
    _Alignas(64) _Atomic unsigned pre_workers_sleeping;
    _Alignas(64) _Atomic int pre_main_sleeping;
    _Alignas(64) _Atomic unsigned pre_ready_a;
    _Alignas(64) _Atomic unsigned dec_ready_a;
    unsigned pre_active;

    ace_tensor_job_t tensor;
    uint16_t *k_local[8], *v_local[8];
    float *scores_local[8];

    pthread_t dec_th;
    int dec_alive;
    pthread_mutex_t dec_mu;
    pthread_cond_t dec_cv, dec_done_cv;
    uint64_t dec_gen;
    int dec_quit, dec_done;
    unsigned dec_l0, dec_l1, dec_reps;
    ace_decode_batch_t dec_batch;

    phase_prof_t prof;
} ctx_t;

typedef struct { ctx_t *c; unsigned tid; } warg_t;
static warg_t g_wargs[7];

static __attribute__((noinline)) void ace_prefault_stack_512k(void) {
    volatile unsigned char frame[512u * 1024u];
    for (size_t off = 0; off < sizeof(frame); off += 4096u)
        frame[off] = (unsigned char)(off >> 12);
}

static ace_model_config_t qwen7b_config(void) {
    return (ace_model_config_t){
        .num_layers = 28,
        .hidden_size = 3584,
        .intermediate_size = 18944,
        .num_q_heads = 28,
        .num_kv_heads = 4,
        .head_dim = 128,
        .chunk_m = 64,
        .rms_norm_eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .has_qkv_bias = 1,
    };
}

static void init_matrix(ctx_t *c, uint16_t **rm, uint16_t **vnni,
                        unsigned k, unsigned n) {
    size_t bytes = (size_t)k * n * 2u;
    *rm = (uint16_t *)ace_addressed_alloc(&c->dev, bytes);
#if defined(ACE_GEM5_DOORBELL)
    uintptr_t off = (unsigned char *)*rm - c->dev.base;
    *vnni = (uint16_t *)(uintptr_t)(0x3000000000ULL + off);
#else
    *vnni = *rm;
#endif
}

static void *pre_worker(void *arg) {
    warg_t *w = (warg_t *)arg;
    ctx_t *c = w->c;
    unsigned tid = w->tid;
    ace_tls_subworker = 1;
    ace_prefault_stack_512k();
    atomic_fetch_add_explicit(&c->pre_ready_a, 1u, memory_order_release);
    uint64_t seen = 0;
    for (;;) {
        uint64_t st = atomic_load_explicit(&c->pre_state_a, memory_order_acquire);
        if ((st >> 16) == seen) {
            for (unsigned sp = 0; sp < ACE_BARRIER_SPIN_LIMIT; ++sp) {
                st = atomic_load_explicit(&c->pre_state_a, memory_order_acquire);
                if ((st >> 16) != seen) break;
                __asm__ __volatile__("pause");
            }
            if ((st >> 16) == seen) {
                pthread_mutex_lock(&c->pre_mu);
                atomic_fetch_add_explicit(&c->pre_workers_sleeping, 1u, memory_order_seq_cst);
                while (((st = atomic_load_explicit(&c->pre_state_a, memory_order_seq_cst)) >> 16) == seen)
                    pthread_cond_wait(&c->pre_cv, &c->pre_mu);
                atomic_fetch_sub_explicit(&c->pre_workers_sleeping, 1u, memory_order_relaxed);
                pthread_mutex_unlock(&c->pre_mu);
            }
        }
        seen = st >> 16;
        int phase = (int)(signed char)((st >> 8) & 0xFFu);
        unsigned act = (unsigned)(st & 0xFFu);
        if (phase < 0) break;
        if (tid <= act) {
            ace_tensor_phase(&c->tensor, phase, tid,
                             c->k_local[tid], c->v_local[tid], c->scores_local[tid]);
        }
        unsigned done = atomic_fetch_add_explicit(&c->pre_done_a, 1u, memory_order_seq_cst) + 1u;
        if (done == c->pre_workers &&
            atomic_load_explicit(&c->pre_main_sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&c->pre_mu);
            pthread_cond_signal(&c->pre_done_cv);
            pthread_mutex_unlock(&c->pre_mu);
        }
    }
    return NULL;
}

static uint64_t dispatch_timed(ctx_t *c, unsigned threads, int phase) {
    uint64_t t0 = ace_hw_cur_tick();
    /* All eight workers must use the same full-vs-tail ownership protocol.
     * Publish one immutable snapshot through pre_state_a below. */
    if (phase == ACE_TP_FFN && c->tensor.dynamic_ffn_steal) {
        c->tensor.ffn_start_telemetry = ace_pim_get_rank_telemetry();
        c->split_ffn_layers += c->tensor.ffn_start_telemetry != 0;
    }
    unsigned act = threads - 1u;
    unsigned all_w = c->pre_workers;
    c->pre_active = act;
    atomic_store_explicit(&c->pre_done_a, 0u, memory_order_relaxed);
    uint64_t st = ((++c->pre_gen_seq) << 16) |
                  ((uint64_t)(unsigned char)phase << 8) |
                  (uint64_t)(act & 0xFFu);
    atomic_store_explicit(&c->pre_state_a, st, memory_order_seq_cst);
    if (atomic_load_explicit(&c->pre_workers_sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&c->pre_mu);
        pthread_cond_broadcast(&c->pre_cv);
        pthread_mutex_unlock(&c->pre_mu);
    }
    ace_tensor_phase(&c->tensor, phase, 0u,
                     c->k_local[0], c->v_local[0], c->scores_local[0]);
    uint64_t tw0 = ace_hw_cur_tick();
    if (all_w > 0u && atomic_load_explicit(&c->pre_done_a, memory_order_acquire) < all_w) {
        int done = 0;
        for (unsigned sp = 0; sp < ACE_BARRIER_SPIN_LIMIT; ++sp) {
            if (atomic_load_explicit(&c->pre_done_a, memory_order_acquire) >= all_w) {
                done = 1;
                break;
            }
            __asm__ __volatile__("pause");
        }
        if (!done) {
            pthread_mutex_lock(&c->pre_mu);
            atomic_store_explicit(&c->pre_main_sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&c->pre_done_a, memory_order_seq_cst) < all_w)
                pthread_cond_wait(&c->pre_done_cv, &c->pre_mu);
            atomic_store_explicit(&c->pre_main_sleeping, 0, memory_order_relaxed);
            pthread_mutex_unlock(&c->pre_mu);
        }
    }
    uint64_t t1 = ace_hw_cur_tick();
    c->prof.barrier_wait_ticks += tdiff(tw0, t1);
    return tdiff(t0, t1);
}

static const ace_tensor_kernels_t *select_kernels(const ctx_t *c, unsigned local_m) {
    if (local_m == 16u) return c->tp16;
    if (local_m == 32u) return c->tp32;
    if (local_m == 64u) return c->tp64;
    return c->tp128;
}

static void run_prefill_layer(ctx_t *c, unsigned pl) {
    ace_model_config_t pcfg = c->cfg;
    pcfg.chunk_m = (int)padded_m(c->chunk_m);
    ace_prefill_prefix_t *pfx = c->prefix + pl;
    pfx->rows = (int)c->pos_offset;
    uint64_t tall0 = ace_hw_cur_tick();

    unsigned tp = ACE_P94_TP;
    unsigned ffn_tp = ACE_P94_FFN_TP;
    unsigned groups = ACE_P94_TP8_SINGLE_READ ? 1u : (c->p_threads / tp);
    unsigned ffn_groups = c->p_threads / ffn_tp;
    if (groups > (unsigned)pcfg.chunk_m / 16u) groups = (unsigned)pcfg.chunk_m / 16u;
    if (ffn_groups > (unsigned)pcfg.chunk_m / 16u) ffn_groups = (unsigned)pcfg.chunk_m / 16u;

    unsigned eff_p = groups * tp;
    unsigned ffn_eff_p = ffn_groups * ffn_tp;
    unsigned norm_eff_p = ffn_eff_p > eff_p ? ffn_eff_p : eff_p;
    unsigned local_m = (unsigned)pcfg.chunk_m / groups;
    unsigned ffn_local_m = (unsigned)pcfg.chunk_m / ffn_groups;

    for (int g = 0; g < 4; ++g) c->tp8_sync[g] = 0u;
    for (int s = 0; s < 8; ++s) {
        c->dyn_gu_cursor[s] = 0u;
        c->dyn_gu_done[s] = 0u;
        c->dyn_dn_cursor[s] = 0u;
    }

    c->tensor = (ace_tensor_job_t){
        .cfg = &pcfg,
        .weights = c->layers + pl,
        .ws = &c->pre_ws,
        .prefix = pfx,
        .kernels = select_kernels(c, local_m),
        .h_in = c->pre[pl % 2],
        .h_out = c->pre[1 - pl % 2],
        .partial = c->partial,
        .pos_offset = (int)c->pos_offset,
        .valid = (int)c->chunk_m,
        .tp = (int)tp,
        .groups = (int)groups,
        .ffn_kernels = select_kernels(c, ffn_local_m),
        .ffn_tp = (int)ffn_tp,
        .ffn_groups = (int)ffn_groups,
        .pim_phase_gate = c->pim_gate_active ? &c->pim_phase_ctrl.gate : NULL,
        .pim_phase_ctrl = c->pim_gate_active ? &c->pim_phase_ctrl : NULL,
        .tp8_single_read = ACE_P94_TP8_SINGLE_READ,
        .dynamic_ffn_steal = ACE_P94_DYNAMIC_FFN_STEAL,
        .tp8_sync = c->tp8_sync,
        .dyn_gu_cursor = c->dyn_gu_cursor,
        .dyn_gu_done = c->dyn_gu_done,
        .dyn_dn_cursor = c->dyn_dn_cursor,
        .dyn_stolen_gu = &c->dyn_stolen_gu,
        .dyn_stolen_dn = &c->dyn_stolen_dn,
    };

#if defined(ACE_GEM5_DOORBELL)
    if (c->pim_gate_active)
        ace_phase_ctrl_on_prefill_layer_start(&c->pim_phase_ctrl, tall0);
#endif
    uint64_t d_norm = dispatch_timed(c, norm_eff_p, ACE_TP_NORM);
    uint64_t d_qkv  = dispatch_timed(c, eff_p, ACE_TP_QKV);
    uint64_t t_qkv_end = tall0 + d_norm + d_qkv;
    uint64_t d_attn = 0ULL;
    if (groups > 1u || ACE_P94_TP8_SINGLE_READ)
        d_attn = dispatch_timed(c, eff_p, ACE_TP_ATTN_O);
    uint64_t t_attn_end = t_qkv_end + d_attn;
    c->prof.norm_ticks   += d_norm;
    c->prof.qkv_ticks    += d_qkv;
    c->prof.attn_o_ticks += d_attn;
#if defined(ACE_GEM5_DOORBELL)
    if (c->pim_gate_active)
        ace_phase_ctrl_record_prefill_stages(&c->pim_phase_ctrl, t_qkv_end, t_attn_end);
#endif
    if (c->pim_gate_active && pl + 1u == c->p_end)
        ace_phase_ctrl_free_final(&c->pim_phase_ctrl);
    c->prof.reduce_o_ticks    += dispatch_timed(c, norm_eff_p, ACE_TP_REDUCE_O);
    c->prof.ffn_ticks         += dispatch_timed(c, ffn_eff_p, ACE_TP_FFN);
    c->prof.reduce_down_ticks += dispatch_timed(c, norm_eff_p, ACE_TP_REDUCE_DOWN);
    uint64_t tall1 = ace_hw_cur_tick();
#if defined(ACE_GEM5_DOORBELL)
    if (c->pim_gate_active)
        ace_phase_ctrl_on_prefill_layer_done(&c->pim_phase_ctrl, tdiff(tall0, tall1), tall1);
#endif
    pfx->rows += (int)c->chunk_m;
    c->prof.total_prefill_ticks += tdiff(tall0, tall1);
}

static void run_decode_range(ctx_t *c, ace_decode_batch_t *batch,
                             unsigned l0, unsigned l1, unsigned reps) {
    batch->count = c->b_dec;
    for (unsigned rep = 0; rep < reps; ++rep) {
        for (unsigned l = l0; l < l1; ++l) {
            for (unsigned j = 0; j < c->b_dec; ++j) {
                unsigned slot = rep * c->b_dec + j;
                size_t off = (size_t)slot * c->d;
                c->steps[j] = (ace_decode_progress_t){
                    .cfg = &c->cfg, .weights = c->layers + l, .ws = c->dec_ws + j,
                    .dev = &c->dev, .kv = c->cache + (size_t)slot * c->l + l,
                    .owner = ((uint64_t)(slot + 1u) << 32) | l,
                    .pos = c->input_kv[j],
                    .input = c->dec[(l - l0) % 2] + off,
                    .output = c->dec[1u - ((l - l0) % 2)] + off,
                    .scores = c->scores, .prob = c->prob,
                    .program = ace_program_commands,
                    .program_size = ACE_PLAN_DECODE_COMMANDS_PER_LAYER
                };
            }
#if defined(ACE_GEM5_DOORBELL)
            int track_ctrl = (batch->pim_phase_ctrl != NULL && !batch->pim_phase_ctrl->rel_cold_free);
            uint64_t d_lt0 = track_ctrl ? ace_hw_cur_tick() : 0ULL;
            uint64_t d_w0  = batch->pim_gate_wait_ticks;
#endif
            for (int op = ACE_Q; op <= ACE_FINISH; ++op)
                ace_advance_decode_batch(batch, op);
#if defined(ACE_GEM5_DOORBELL)
            if (track_ctrl) {
                uint64_t d_lt1 = ace_hw_cur_tick();
                uint64_t w_used = (batch->pim_gate_wait_ticks > d_w0)
                                      ? (batch->pim_gate_wait_ticks - d_w0) : 0ULL;
                ace_phase_ctrl_on_decode_layer_done(batch->pim_phase_ctrl, d_lt0, d_lt1, w_used);
            }
#endif
        }
    }
}

static void *dec_worker(void *arg) {
    ctx_t *c = (ctx_t *)arg;
    ace_tls_subworker = 1;
    ace_prefault_stack_512k();
    atomic_store_explicit(&c->dec_ready_a, 1u, memory_order_release);
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->dec_mu);
        while (c->dec_gen == seen && !c->dec_quit) pthread_cond_wait(&c->dec_cv, &c->dec_mu);
        int q = c->dec_quit;
        seen = c->dec_gen;
        pthread_mutex_unlock(&c->dec_mu);
        if (q) break;
        uint64_t t0 = ace_hw_cur_tick();
        c->dec_batch.pim_gate_wait_ticks = 0;
        run_decode_range(c, &c->dec_batch, c->dec_l0, c->dec_l1, c->dec_reps);
        c->gate_wait_ticks += c->dec_batch.pim_gate_wait_ticks;
        uint64_t t1 = ace_hw_cur_tick();
        c->prof.decode_ticks += tdiff(t0, t1);
        pthread_mutex_lock(&c->dec_mu);
        c->dec_done = 1;
        pthread_cond_signal(&c->dec_done_cv);
        pthread_mutex_unlock(&c->dec_mu);
    }
    return NULL;
}

static void dec_start(ctx_t *c, const ace_decode_batch_t *b,
                      unsigned l0, unsigned l1, unsigned reps) {
    pthread_mutex_lock(&c->dec_mu);
    c->dec_batch = *b;
    c->dec_l0 = l0;
    c->dec_l1 = l1;
    c->dec_reps = reps;
    c->dec_done = 0;
    ++c->dec_gen;
    pthread_cond_signal(&c->dec_cv);
    pthread_mutex_unlock(&c->dec_mu);
}

static void dec_wait(ctx_t *c) {
    pthread_mutex_lock(&c->dec_mu);
    while (!c->dec_done) pthread_cond_wait(&c->dec_done_cv, &c->dec_mu);
    pthread_mutex_unlock(&c->dec_mu);
}

/* ============================================================================
 * Built-In Non-Zero Intel SDE Numerical Exactness Verifier (`MODE = verify`)
 * ============================================================================ */
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint16_t rand_bf16_small(uint64_t *s, float scale) {
    int32_t iv = (int32_t)(xorshift64(s) & 0xFFu) - 128;
    return ace_fp32_to_bf16_rne((float)iv * (scale / 128.0f));
}

#ifndef ACE_P94_D2_FRONTEND
#define ACE_P94_D2_FRONTEND 0
#endif

static void ref_gemm_bf16_panel32(const uint16_t *A_rm, const uint16_t *W_panel,
                                  const float *bias, float *C_fp32,
                                  int M, int N, int K, int k_shards,
                                  int k_blk, int k_accum_split) {
    float *a_fp32 = (float *)ace_aligned64_alloc((size_t)M * (size_t)K * sizeof(float), 0);
    for (size_t i = 0; i < (size_t)M * (size_t)K; ++i)
        a_fp32[i] = ace_bf16_to_fp32(A_rm[i]);
    const int sk = (k_shards > 1 && (K % k_shards) == 0) ? (K / k_shards) : K;
    const int ns = K / sk;
    const int eb = (k_blk > 0 && k_blk < sk) ? k_blk : sk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(4)
#endif
    for (int np = 0; np < N; np += 32) {
        for (int n = np; n < np + 32 && n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                const float *ar = a_fp32 + (size_t)m * (size_t)K;
                float total = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const int k0 = s * sk;
                    const int k1 = k0 + sk;
                    float shard_acc = (s == 0 && bias) ? bias[n] : 0.0f;
                    for (int b0 = k0; b0 < k1; b0 += eb) {
                        const int b1 = (b0 + eb < k1) ? (b0 + eb) : k1;
                        if (k_accum_split) {
                            float ev = shard_acc, od = 0.0f;
                            for (int kp = 0; b0 + 2 * kp < b1; ++kp) {
                                int k = b0 + 2 * kp;
                                size_t wx0 = ace_panel32_index((unsigned)K, (unsigned)k, (unsigned)n);
                                size_t wx1 = ace_panel32_index((unsigned)K, (unsigned)(k + 1), (unsigned)n);
                                float term = ar[k] * ace_bf16_to_fp32(W_panel[wx0]) +
                                             ar[k + 1] * ace_bf16_to_fp32(W_panel[wx1]);
                                if ((kp & 1) == 0) ev += term;
                                else               od += term;
                            }
                            shard_acc = ev + od;
                        } else {
                            for (int k = b0; k < b1; k += 2) {
                                size_t wx0 = ace_panel32_index((unsigned)K, (unsigned)k, (unsigned)n);
                                size_t wx1 = ace_panel32_index((unsigned)K, (unsigned)(k + 1), (unsigned)n);
                                shard_acc += (ar[k] * ace_bf16_to_fp32(W_panel[wx0]) +
                                              ar[k + 1] * ace_bf16_to_fp32(W_panel[wx1]));
                            }
                        }
                    }
                    total += shard_acc;
                }
                C_fp32[(size_t)m * (size_t)N + (size_t)n] = total;
            }
        }
    }
    free(a_fp32);
}

static int run_sde_verify_ex(unsigned valid_m, unsigned pos_off, int mode, const char *bin_path) {
    ctx_t c = {0};
    c.cfg = qwen7b_config();
    c.tp16 = &ace_tensor_m16;
    c.tp32 = &ace_tensor_m32;
    c.tp64 = &ace_tensor_m64;
    c.tp128 = &ace_tensor_m128;
    c.chunk_m = valid_m;
    c.pos_offset = pos_off;
    c.p_threads = 8u;
    c.d = 3584u;
    c.kv = 512u;
    c.f = 18944u;
    c.l = 1u;
    c.p_begin = 0u;
    c.p_end = 1u;
    unsigned m_pad = padded_m(valid_m);
    if (m_pad > ACE_P94_MAX_M) {
        fprintf(stderr, "verify: M=%u exceeds compiled ACE_P94_MAX_M=%d\n", valid_m, ACE_P94_MAX_M);
        return 2;
    }
    c.stride = (pos_off + m_pad + 32u) & ~1u;

    uint64_t rng = 0x94C0097BEEF12345ULL ^ ((uint64_t)valid_m << 16) ^ pos_off;
    c.layers = (ace_layer_weights_t *)calloc(1, sizeof(*c.layers));
    ace_layer_weights_t *w = &c.layers[0];
    w->rms_attn_w = (float *)ace_aligned64_alloc(c.d * 4u, 0);
    w->rms_ffn_w  = (float *)ace_aligned64_alloc(c.d * 4u, 0);
    w->b_q = (float *)ace_aligned64_alloc(c.d * 4u, 0);
    w->b_k = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
    w->b_v = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
    for (unsigned j = 0; j < c.d; ++j) {
        w->rms_attn_w[j] = 0.75f + 0.5f * ((float)(xorshift64(&rng) & 0xFFu) / 255.0f);
        w->rms_ffn_w[j]  = 0.75f + 0.5f * ((float)(xorshift64(&rng) & 0xFFu) / 255.0f);
        w->b_q[j] = ((float)((int)(xorshift64(&rng) & 0x7Fu) - 64)) * 0.002f;
    }
    for (unsigned j = 0; j < c.kv; ++j) {
        w->b_k[j] = ((float)((int)(xorshift64(&rng) & 0x7Fu) - 64)) * 0.002f;
        w->b_v[j] = ((float)((int)(xorshift64(&rng) & 0x7Fu) - 64)) * 0.002f;
    }

    size_t sz_dd = (size_t)c.d * c.d * 2u;
    size_t sz_dk = (size_t)c.d * c.kv * 2u;
    size_t sz_df = (size_t)c.d * c.f * 2u;
    w->w_q_vnni    = (uint16_t *)ace_aligned64_alloc(sz_dd, 0);
    w->w_k_vnni    = (uint16_t *)ace_aligned64_alloc(sz_dk, 0);
    w->w_v_vnni    = (uint16_t *)ace_aligned64_alloc(sz_dk, 0);
    w->w_o_vnni    = (uint16_t *)ace_aligned64_alloc(sz_dd, 0);
    w->w_gate_vnni = (uint16_t *)ace_aligned64_alloc(sz_df, 0);
    w->w_up_vnni   = (uint16_t *)ace_aligned64_alloc(sz_df, 0);
    w->w_down_vnni = (uint16_t *)ace_aligned64_alloc(sz_df, 0);
    for (size_t i = 0; i < (size_t)c.d * c.d; ++i) {
        w->w_q_vnni[i] = rand_bf16_small(&rng, 0.04f);
        w->w_o_vnni[i] = rand_bf16_small(&rng, 0.04f);
    }
    for (size_t i = 0; i < (size_t)c.d * c.kv; ++i) {
        w->w_k_vnni[i] = rand_bf16_small(&rng, 0.04f);
        w->w_v_vnni[i] = rand_bf16_small(&rng, 0.04f);
    }
    for (size_t i = 0; i < (size_t)c.d * c.f; ++i) {
        w->w_gate_vnni[i] = rand_bf16_small(&rng, 0.03f);
        w->w_up_vnni[i]   = rand_bf16_small(&rng, 0.03f);
        w->w_down_vnni[i] = rand_bf16_small(&rng, 0.02f);
    }

    c.pre_ws.x_norm_bf16    = (uint16_t *)ace_aligned64_alloc((size_t)m_pad * c.d * 2u, 0);
    c.pre_ws.q_fp32         = (float    *)ace_aligned64_alloc((size_t)m_pad * c.d * 4u, 0);
    c.pre_ws.k_fp32         = (float    *)ace_aligned64_alloc((size_t)m_pad * c.kv * 4u, 0);
    c.pre_ws.v_scratch_fp32 = (float    *)ace_aligned64_alloc((size_t)m_pad * c.kv * 4u, 0);
    c.pre_ws.attn_fp32      = (float    *)ace_aligned64_alloc((size_t)m_pad * c.d * 4u, 0);
    c.pre_ws.attn_bf16      = (uint16_t *)ace_aligned64_alloc((size_t)m_pad * c.d * 2u, 0);
    c.pre_ws.h_mid_fp32     = (float    *)ace_aligned64_alloc((size_t)m_pad * c.d * 4u, 0);
    c.pre_ws.gate_fp32      = (float    *)ace_aligned64_alloc((size_t)m_pad * c.f * 4u, 0);
    c.pre_ws.up_fp32        = (float    *)ace_aligned64_alloc((size_t)m_pad * c.f * 4u, 0);
    c.pre_ws.swiglu_bf16    = (uint16_t *)ace_aligned64_alloc((size_t)m_pad * c.f * 2u, 0);
    c.partial = (float *)ace_aligned64_alloc(8ULL * m_pad * c.d * 4u, 0);

    c.pre[0] = (float *)ace_aligned64_alloc((size_t)m_pad * c.d * 4u, 0);
    c.pre[1] = (float *)ace_aligned64_alloc((size_t)m_pad * c.d * 4u, 0);
    for (size_t i = 0; i < (size_t)m_pad * c.d; ++i)
        c.pre[0][i] = ((float)((int)(xorshift64(&rng) & 0xFFu) - 128)) / 64.0f;

    size_t kv_bytes = (size_t)c.stride * c.kv * 2u;
    c.prefix = (ace_prefill_prefix_t *)calloc(1, sizeof(*c.prefix));
    c.prefix[0] = (ace_prefill_prefix_t){
        .k = (uint16_t *)ace_aligned64_alloc(kv_bytes, 0),
        .v = (uint16_t *)ace_aligned64_alloc(kv_bytes, 0),
        .capacity = (int)c.stride,
        .rows = (int)pos_off,
    };
    uint16_t *ref_k = (uint16_t *)ace_aligned64_alloc(kv_bytes, 0);
    uint16_t *ref_v = (uint16_t *)ace_aligned64_alloc(kv_bytes, 0);
    for (size_t i = 0; i < (size_t)c.stride * c.kv; ++i) {
        uint16_t kv0 = rand_bf16_small(&rng, 0.25f);
        uint16_t vv0 = rand_bf16_small(&rng, 0.25f);
        c.prefix[0].k[i] = ref_k[i] = kv0;
        c.prefix[0].v[i] = ref_v[i] = vv0;
    }

    if (mode != 2) {
        for (unsigned t = 0; t < 8u; ++t) {
            c.k_local[t] = (uint16_t *)ace_aligned64_alloc((size_t)m_pad * c.kv * 2u, 0);
            c.v_local[t] = (uint16_t *)ace_aligned64_alloc((size_t)m_pad * c.kv * 2u, 0);
            c.scores_local[t] = (float *)ace_aligned64_alloc((size_t)c.stride * 4u, 0);
        }
        pthread_mutex_init(&c.pre_mu, NULL);
        pthread_cond_init(&c.pre_cv, NULL);
        pthread_cond_init(&c.pre_done_cv, NULL);
        c.pre_workers = 7u;
        for (unsigned i = 0; i < c.pre_workers; ++i) {
            g_wargs[i] = (warg_t){&c, i + 1u};
            if (pthread_create(&c.pre_th[i], NULL, pre_worker, &g_wargs[i]) != 0) abort();
            while (atomic_load_explicit(&c.pre_ready_a, memory_order_acquire) < i + 1u)
                __asm__ __volatile__("pause");
        }

        /* 1) Execute 8-core P94 ACE pipeline */
        run_prefill_layer(&c, 0u);

        uint64_t quit_st = ((++c.pre_gen_seq) << 16) | ((uint64_t)(unsigned char)(-1) << 8);
        atomic_store_explicit(&c.pre_state_a, quit_st, memory_order_seq_cst);
        pthread_mutex_lock(&c.pre_mu);
        pthread_cond_broadcast(&c.pre_cv);
        pthread_mutex_unlock(&c.pre_mu);
        for (unsigned i = 0; i < c.pre_workers; ++i) pthread_join(c.pre_th[i], NULL);

        if (mode == 1) {
            FILE *fp = fopen(bin_path, "wb");
            if (!fp) abort();
            uint32_t hdr[2] = {c.dyn_stolen_gu, c.dyn_stolen_dn};
            if (fwrite(hdr, sizeof(uint32_t), 2, fp) != 2 ||
                fwrite(c.pre[1], sizeof(float), (size_t)m_pad * c.d, fp) != (size_t)m_pad * c.d ||
                fwrite(c.prefix[0].k, sizeof(uint16_t), (size_t)c.stride * c.kv, fp) != (size_t)c.stride * c.kv ||
                fwrite(c.prefix[0].v, sizeof(uint16_t), (size_t)c.stride * c.kv, fp) != (size_t)c.stride * c.kv)
                abort();
            fclose(fp);
            return 0;
        }
    } else {
        FILE *fp = fopen(bin_path, "rb");
        if (!fp) abort();
        uint32_t hdr[2] = {0, 0};
        if (fread(hdr, sizeof(uint32_t), 2, fp) != 2 ||
            fread(c.pre[1], sizeof(float), (size_t)m_pad * c.d, fp) != (size_t)m_pad * c.d ||
            fread(c.prefix[0].k, sizeof(uint16_t), (size_t)c.stride * c.kv, fp) != (size_t)c.stride * c.kv ||
            fread(c.prefix[0].v, sizeof(uint16_t), (size_t)c.stride * c.kv, fp) != (size_t)c.stride * c.kv)
            abort();
        fclose(fp);
        c.dyn_stolen_gu = hdr[0];
        c.dyn_stolen_dn = hdr[1];
    }

    /* 2) Independent pure scalar FP32 reference oracle */
    const int M = (int)m_pad, D = (int)c.d, KV = (int)c.kv, F = (int)c.f;
    uint16_t *x_bf = (uint16_t *)ace_aligned64_alloc((size_t)M * D * 2u, 0);
    float *q_ref   = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    float *k_ref   = (float *)ace_aligned64_alloc((size_t)M * KV * 4u, 0);
    float *v_ref   = (float *)ace_aligned64_alloc((size_t)M * KV * 4u, 0);
    uint16_t *kp_r = (uint16_t *)ace_aligned64_alloc((size_t)M * KV * 2u, 0);
    uint16_t *vp_r = (uint16_t *)ace_aligned64_alloc((size_t)M * KV * 2u, 0);
    float *at_f    = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    uint16_t *at_b = (uint16_t *)ace_aligned64_alloc((size_t)M * D * 2u, 0);
    float *o_ref   = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    float *h_mid   = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    float *g_ref   = (float *)ace_aligned64_alloc((size_t)M * F * 4u, 0);
    float *u_ref   = (float *)ace_aligned64_alloc((size_t)M * F * 4u, 0);
    uint16_t *sw_b = (uint16_t *)ace_aligned64_alloc((size_t)M * F * 2u, 0);
    float *dn_ref  = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    float *h_ref   = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);

    const int attn_grp_cap = (M / 16 > 0) ? (M / 16) : 1;
    const int attn_grps = ACE_P94_TP8_SINGLE_READ
                              ? 1
                              : (((8 / ACE_P94_TP) < attn_grp_cap) ? (8 / ACE_P94_TP) : attn_grp_cap);
    const int attn_local_m = M / attn_grps;
    const int ffn_local_m = M; /* ffn_tp == 8 -> ffn_groups == 1 */
    const int attn_split = (ACE_P94_D2_FRONTEND && attn_local_m == 16) ? 1 : 0;
    const int ffn_split  = (ACE_P94_D2_FRONTEND && ffn_local_m  == 16) ? 1 : 0;
    const int qkv_kblk   = (ACE_P94_TP == 4) ? 1792 : 3584;

    ace_rmsnorm_fp32_to_bf16(c.pre[0], w->rms_attn_w, x_bf, M, D, c.cfg.rms_norm_eps);
    ref_gemm_bf16_panel32(x_bf, w->w_q_vnni, w->b_q, q_ref, M, D, D, 1, qkv_kblk, attn_split);
    ref_gemm_bf16_panel32(x_bf, w->w_k_vnni, w->b_k, k_ref, M, KV, D, 1, qkv_kblk, attn_split);
    ref_gemm_bf16_panel32(x_bf, w->w_v_vnni, w->b_v, v_ref, M, KV, D, 1, qkv_kblk, attn_split);
    ace_rope_inplace_fp32(q_ref, M, 28, 128, (int)pos_off, c.cfg.rope_theta);
    ace_rope_inplace_fp32(k_ref, M, 4, 128, (int)pos_off, c.cfg.rope_theta);
    ace_pack_fp32_to_pim_vnni2(k_ref, kp_r, M, KV, 2);
    ace_pack_fp32_to_pim_vnni2(v_ref, vp_r, M, KV, 2);
    for (unsigned i = 0; i < valid_m; ++i) {
        unsigned t = pos_off + i;
        for (int n = 0; n < KV; ++n) {
            size_t src = ace_panel32_index((unsigned)M, i, (unsigned)n);
            size_t dst = ace_panel32_index(c.stride, t, (unsigned)n);
            ref_k[dst] = kp_r[src];
            ref_v[dst] = vp_r[src];
        }
    }
    ace_model_config_t rcfg = c.cfg;
    rcfg.chunk_m = M;
    ace_layer_workspace_t rws = {0};
    rws.q_fp32 = q_ref;
    rws.attn_fp32 = at_f;
    rws.attn_bf16 = at_b;
    ace_prefill_prefix_t rpfx = {.k = ref_k, .v = ref_v, .capacity = (int)c.stride, .rows = (int)pos_off};
    float *sc_ref = (float *)ace_aligned64_alloc((size_t)c.stride * 4u, 0);
    ace_slice_attention(&rcfg, &rws, &rpfx, (int)pos_off, (int)valid_m, sc_ref, 0);

    ref_gemm_bf16_panel32(at_b, w->w_o_vnni, NULL, o_ref, M, D, D, ACE_P94_TP, D / ACE_P94_TP, attn_split);
    for (size_t i = 0; i < (size_t)M * D; ++i) h_mid[i] = o_ref[i] + c.pre[0][i];
    ace_rmsnorm_fp32_to_bf16(h_mid, w->rms_ffn_w, x_bf, M, D, c.cfg.rms_norm_eps);
    ref_gemm_bf16_panel32(x_bf, w->w_gate_vnni, NULL, g_ref, M, F, D, 1, D, ffn_split);
    ref_gemm_bf16_panel32(x_bf, w->w_up_vnni, NULL, u_ref, M, F, D, 1, D, ffn_split);
    ace_swiglu_fp32_to_bf16(g_ref, u_ref, sw_b, M, F);
    ref_gemm_bf16_panel32(sw_b, w->w_down_vnni, NULL, dn_ref, M, D, F, ACE_P94_FFN_TP, F / ACE_P94_FFN_TP, ffn_split);
    for (size_t i = 0; i < (size_t)M * D; ++i) h_ref[i] = dn_ref[i] + h_mid[i];

    double max_abs = 0.0, sum_abs = 0.0, sum_sq_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    size_t count = (size_t)valid_m * (size_t)D;
    for (size_t i = 0; i < count; ++i) {
        double a = (double)c.pre[1][i];
        double b = (double)h_ref[i];
        double err = fabs(a - b);
        if (err > max_abs) max_abs = err;
        sum_abs += err;
        sum_sq_err += err * err;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    double mean_abs = sum_abs / (double)count;
    double rel_l2 = (nb > 0.0) ? sqrt(sum_sq_err / nb) : 0.0;
    double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    double kv_max_abs = 0.0;
    int kv_max_ulp = 0;
    unsigned kv_nonzero_ulp_cnt = 0;
    for (unsigned i = 0; i < valid_m; ++i) {
        unsigned t = pos_off + i;
        for (int n = 0; n < KV; ++n) {
            size_t ix = ace_panel32_index(c.stride, t, (unsigned)n);
            uint16_t ka = c.prefix[0].k[ix], kb = ref_k[ix];
            uint16_t va = c.prefix[0].v[ix], vb = ref_v[ix];
            int oa = (ka & 0x8000u) ? -(int)(ka & 0x7FFFu) : (int)ka;
            int ob = (kb & 0x8000u) ? -(int)(kb & 0x7FFFu) : (int)kb;
            int uk = abs(oa - ob);
            int ova = (va & 0x8000u) ? -(int)(va & 0x7FFFu) : (int)va;
            int ovb = (vb & 0x8000u) ? -(int)(vb & 0x7FFFu) : (int)vb;
            int uv = abs(ova - ovb);
            if (uk > kv_max_ulp) kv_max_ulp = uk;
            if (uv > kv_max_ulp) kv_max_ulp = uv;
            if (uk > 0) ++kv_nonzero_ulp_cnt;
            if (uv > 0) ++kv_nonzero_ulp_cnt;
            double ek = fabs((double)ace_bf16_to_fp32(ka) - (double)ace_bf16_to_fp32(kb));
            double ev = fabs((double)ace_bf16_to_fp32(va) - (double)ace_bf16_to_fp32(vb));
            if (ek > kv_max_abs) kv_max_abs = ek;
            if (ev > kv_max_abs) kv_max_abs = ev;
        }
    }
    /* Exact 1-ULP BF16 KV contract + Qwen2.5-7B full-layer FP32/BF16 reassociation bound */
    int pass = (cos_sim >= 0.99999 && rel_l2 <= 2e-3 && mean_abs <= 3e-3 &&
                max_abs <= 2.5e-2 && kv_max_ulp <= 1);
    printf("ACE_P94_VERIFY_JSON {\"valid_m\":%u,\"padded_m\":%u,\"pos_offset\":%u,"
           "\"tp\":%d,\"ffn_tp\":%d,\"tp8_single_read\":%d,\"dynamic_ffn_steal\":%d,"
           "\"max_abs_err\":%.8e,\"mean_abs_err\":%.8e,\"rel_l2_err\":%.8e,\"cosine_sim\":%.12f,"
           "\"kv_max_abs_err\":%.8e,\"kv_max_ulp\":%d,\"kv_1ulp_count\":%u,"
           "\"stolen_gu\":%u,\"stolen_dn\":%u,\"passed\":%s}\n",
           valid_m, m_pad, pos_off, ACE_P94_TP, ACE_P94_FFN_TP,
           ACE_P94_TP8_SINGLE_READ, ACE_P94_DYNAMIC_FFN_STEAL,
           max_abs, mean_abs, rel_l2, cos_sim, kv_max_abs, kv_max_ulp, kv_nonzero_ulp_cnt,
           c.dyn_stolen_gu, c.dyn_stolen_dn, pass ? "true" : "false");
    fflush(stdout);
    return pass ? 0 : 1;
}

static int parse_kv(ctx_t *c, const char *csv) {
    unsigned high = 0;
    for (unsigned j = 0; j < c->b_dec; ++j) {
        if (*csv < '0' || *csv > '9') return 0;
        char *end = NULL;
        errno = 0;
        unsigned long n = strtoul(csv, &end, 10);
        if (errno || !n || n > c->s_kv || *end != (j + 1u == c->b_dec ? '\0' : ','))
            return 0;
        c->input_kv[j] = (unsigned)n;
        if (n > high) high = (unsigned)n;
        csv = end + 1;
    }
    return high == c->s_kv;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "verify")) {
        unsigned vm = parse_u32(argv[2], 128u);
        unsigned po = parse_u32(argv[3], 4096u);
        return run_sde_verify_ex(vm, po, 0, NULL);
    }
    if (argc == 5 && !strcmp(argv[1], "verify-sde-run")) {
        unsigned vm = parse_u32(argv[2], 128u);
        unsigned po = parse_u32(argv[3], 4096u);
        return run_sde_verify_ex(vm, po, 1, argv[4]);
    }
    if (argc == 5 && !strcmp(argv[1], "verify-host-check")) {
        unsigned vm = parse_u32(argv[2], 128u);
        unsigned po = parse_u32(argv[3], 4096u);
        return run_sde_verify_ex(vm, po, 2, argv[4]);
    }
    if (argc != 16) {
        fprintf(stderr, "Usage:\n  %s verify M POS_OFFSET\n  %s MODE M B S_KV POS P_TH D_TH fused 1 WIN PHASE P_BEG P_CNT D_CNT KV_CSV\n",
                argv[0], argv[0]);
        return 1;
    }
    const char *raw_mode = argv[1];
    const char *mode = raw_mode;
    int use_qos_policy = -1;
    if (!strcmp(raw_mode, "preonly")) mode = "prefill";
    else if (!strcmp(raw_mode, "deconly")) mode = "decode";
    else if (!strcmp(raw_mode, "serial0")) mode = "serial";
    else if (!strcmp(raw_mode, "cross00")) mode = "cross";
    else if (!strcmp(raw_mode, "cross")) use_qos_policy = ACE_PLAN_DEFAULT_QOS;
    else if (!strcmp(raw_mode, "cross_qos0")) { mode = "cross"; use_qos_policy = ACE_MS_POLICY_FIXED_QOS0; }
    else if (!strcmp(raw_mode, "cross_qos1")) { mode = "cross"; use_qos_policy = ACE_MS_POLICY_FIXED_QOS1; }
    else if (!strcmp(raw_mode, "cross_dyn"))  { mode = "cross"; use_qos_policy = ACE_MS_POLICY_DYNAMIC; }
    else if (strcmp(mode, "prefill") && strcmp(mode, "decode") && strcmp(mode, "serial")) {
        fprintf(stderr, "Invalid execution mode: %s\n", raw_mode);
        return 2;
    }

    ctx_t c = {0};
    c.cfg = qwen7b_config();
    c.tp16 = &ace_tensor_m16;
    c.tp32 = &ace_tensor_m32;
    c.tp64 = &ace_tensor_m64;
    c.tp128 = &ace_tensor_m128;

    c.chunk_m     = parse_u32(argv[2], (unsigned)ACE_P94_MAX_M);
    c.b_dec       = parse_u32(argv[3], 64u);
    c.s_kv        = parse_u32(argv[4], ACE_MAX_POSITIONS);
    c.pos_offset  = parse_u32(argv[5], ACE_MAX_POSITIONS);
    c.p_threads   = parse_u32(argv[6], 8u);
    c.d_thread    = (int)parse_u32(argv[7], 1u);
    const char *ao = argv[8];
    c.dec_batches = parse_u32(argv[9], 64u);
    size_t window_bytes = (size_t)strtoull(argv[10], NULL, 10);
    c.phase_mode  = (int)parse_u32(argv[11], 10000000u);

    c.d  = (uint32_t)c.cfg.hidden_size;
    c.kv = (uint32_t)(c.cfg.num_kv_heads * c.cfg.head_dim);
    c.f  = (uint32_t)c.cfg.intermediate_size;
    c.l  = (uint32_t)c.cfg.num_layers;
    c.p_begin = parse_u32(argv[12], c.l);
    unsigned p_count = parse_u32(argv[13], c.l - c.p_begin);
    unsigned d_count = parse_u32(argv[14], c.l);
    if (c.p_threads != 8 || (!strcmp(mode, "cross") && !c.d_thread) ||
        !c.chunk_m || !c.b_dec || !c.dec_batches || strcmp(ao, "fused")) {
        fprintf(stderr, "Expected an 8-worker fused P95 window and a dedicated cross Decode worker\n");
        return 2;
    }
    c.p_end = c.p_begin + p_count;
    unsigned dec_l0 = 0u, dec_l1 = d_count;
    /* Allow parallel_o3_sim.py layer-window sharding when d_count < c.l */
    if (!parse_kv(&c, argv[15])) {
        fprintf(stderr, "Invalid KV_CSV: %s\n", argv[15]);
        return 2;
    }

    const unsigned m_max = padded_m(c.chunk_m);
    const unsigned slots = c.b_dec * c.dec_batches;
    uint32_t max_rows = (c.pos_offset + m_max > c.s_kv + 17u)
                            ? (c.pos_offset + m_max) : (c.s_kv + 17u);
    c.stride = (max_rows + 64u) & ~1u;

    unsigned vcap = c.f > c.d ? c.f : c.d;
    if (c.stride > vcap) vcap = c.stride;
    unsigned hq = (unsigned)c.cfg.num_q_heads, hkv = (unsigned)c.cfg.num_kv_heads;
    unsigned dh = (unsigned)c.cfg.head_dim, g_rep = hq / hkv;
    unsigned m_rx = c.b_dec > g_rep ? c.b_dec : g_rep;
    size_t rx_elems = (size_t)m_rx * vcap;
    size_t qkv_e = (((size_t)c.b_dec * c.d + 15u) / 16u) * 16u + 2u * ((((size_t)c.b_dec * c.kv + 15u) / 16u) * 16u);
    size_t gu_e = 2u * ((((size_t)c.b_dec * c.f + 15u) / 16u) * 16u);
    size_t qk_e = (size_t)c.b_dec * hkv * ((((size_t)g_rep * c.stride + 15u) / 16u) * 16u);
    size_t pv_e = (size_t)c.b_dec * hkv * ((((size_t)g_rep * dh + 15u) / 16u) * 16u);
    size_t ry_elems = qkv_e;
    if (gu_e > ry_elems) ry_elems = gu_e;
    if (qk_e + pv_e > ry_elems) ry_elems = qk_e + pv_e;

    ace_addressed_init_window(&c.dev, ACE_PLAN_PIM_CHANNEL_MASK, vcap, window_bytes);
    window_bytes = c.dev.window_bytes;
    ace_ring_init_buffers(&c.dev, rx_elems, ry_elems);
#ifndef ACE_GEM5_DOORBELL
    memset(c.dev.base, 0, window_bytes);
#endif

    c.layers = (ace_layer_weights_t *)calloc(c.l, sizeof(*c.layers));
    for (unsigned i = 0; i < c.l; ++i) {
        ace_layer_weights_t *w = c.layers + i;
        w->rms_attn_w = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        w->rms_ffn_w  = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        for (unsigned j = 0; j < c.d; ++j) w->rms_attn_w[j] = w->rms_ffn_w[j] = 1.0f;
        w->b_q = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        w->b_k = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
        w->b_v = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
        init_matrix(&c, &w->w_q_rm,    &w->w_q_vnni,    c.d, c.d);
        init_matrix(&c, &w->w_k_rm,    &w->w_k_vnni,    c.d, c.kv);
        init_matrix(&c, &w->w_v_rm,    &w->w_v_vnni,    c.d, c.kv);
        init_matrix(&c, &w->w_o_rm,    &w->w_o_vnni,    c.d, c.d);
        init_matrix(&c, &w->w_gate_rm, &w->w_gate_vnni, c.d, c.f);
        init_matrix(&c, &w->w_up_rm,   &w->w_up_vnni,   c.d, c.f);
        init_matrix(&c, &w->w_down_rm, &w->w_down_vnni, c.f, c.d);
    }

    c.pre_ws.x_norm_bf16    = (uint16_t *)alloc_lazy64((size_t)m_max * c.d * 2u);
    c.pre_ws.q_fp32         = (float    *)alloc_lazy64((size_t)m_max * c.d * 4u);
    c.pre_ws.k_fp32         = (float    *)alloc_lazy64((size_t)m_max * c.kv * 4u);
    c.pre_ws.v_scratch_fp32 = (float    *)alloc_lazy64((size_t)m_max * c.kv * 4u);
    c.pre_ws.attn_fp32      = (float    *)alloc_lazy64((size_t)m_max * c.d * 4u);
    c.pre_ws.attn_bf16      = (uint16_t *)alloc_lazy64((size_t)m_max * c.d * 2u);
    c.pre_ws.h_mid_fp32     = (float    *)alloc_lazy64((size_t)m_max * c.d * 4u);
    c.pre_ws.gate_fp32      = (float    *)alloc_lazy64((size_t)m_max * c.f * 4u);
    c.pre_ws.up_fp32        = (float    *)alloc_lazy64((size_t)m_max * c.f * 4u);
    c.pre_ws.swiglu_bf16    = (uint16_t *)alloc_lazy64((size_t)m_max * c.f * 2u);
    c.partial = (float *)alloc_lazy64(8ULL * m_max * c.d * 4u);

    ace_model_config_t single = c.cfg;
    single.chunk_m = 1;
    c.dec_ws = (ace_layer_workspace_t *)calloc(c.b_dec, sizeof(*c.dec_ws));
    c.steps  = (ace_decode_progress_t *)calloc(c.b_dec, sizeof(*c.steps));
    for (unsigned j = 0; j < c.b_dec; ++j) ace_workspace_init(c.dec_ws + j, &single);

    for (int i = 0; i < 2; ++i) {
        c.pre[i] = (float *)alloc_lazy64((size_t)m_max * c.d * 4u);
        c.dec[i] = (float *)alloc_lazy64((size_t)slots * c.d * 4u);
    }
    float *pre_input = c.pre[c.p_begin % 2];
    memset(pre_input, 0, (size_t)m_max * c.d * sizeof(float));
    memset(c.dec[0], 0, (size_t)slots * c.d * sizeof(float));
    for (unsigned j = 0; j < c.chunk_m; ++j) pre_input[(size_t)j * c.d] = 0.25f;
    for (unsigned j = 0; j < slots; ++j) c.dec[0][(size_t)j * c.d] = 0.25f * (j + 1u);

    c.scores = (float *)ace_aligned64_alloc((size_t)c.stride * 4u, 0);
    c.prob   = (uint16_t *)ace_aligned64_alloc((size_t)c.stride * 2u, 0);
    c.ring_x_cap = (size_t)c.b_dec * (c.f > c.d ? c.f : c.d);
    if ((size_t)c.b_dec * hq * c.stride > c.ring_x_cap) c.ring_x_cap = (size_t)c.b_dec * hq * c.stride;
    if (rx_elems > c.ring_x_cap) c.ring_x_cap = rx_elems;
    c.ring_x_batch = (uint16_t *)alloc_lazy64(c.ring_x_cap * 2u);
    c.ring_y_cap = c.b_dec * hkv;
    c.ring_y_attn = (float **)calloc(c.ring_y_cap, sizeof(float *));

    size_t kv_plane_bytes = (size_t)c.stride * c.kv * 2u;
    c.prefix = (ace_prefill_prefix_t *)calloc(c.l, sizeof(*c.prefix));
    c.cache  = (ace_pim_cache_t *)calloc((size_t)slots * c.l, sizeof(*c.cache));
    for (unsigned l = 0; l < c.l; ++l) {
        c.prefix[l] = (ace_prefill_prefix_t){
            .k = (uint16_t *)alloc_lazy64(kv_plane_bytes),
            .v = (uint16_t *)alloc_lazy64(kv_plane_bytes),
            .capacity = (int)c.stride,
            .rows = (int)c.pos_offset
        };
    }
    for (unsigned j = 0; j < slots; ++j) {
        for (unsigned l = 0; l < c.l; ++l) {
            ace_pim_cache_t *p = c.cache + (size_t)j * c.l + l;
            *p = (ace_pim_cache_t){
                .k = (uint16_t *)ace_addressed_alloc(&c.dev, kv_plane_bytes),
                .v = (uint16_t *)ace_addressed_alloc(&c.dev, kv_plane_bytes),
                .stride = c.stride,
                .width = c.kv
            };
            ace_addressed_publish(&c.dev, p, ((uint64_t)(j + 1u) << 32) | l, c.input_kv[j % c.b_dec]);
        }
    }

    ace_prefault_stack_512k();
    for (unsigned t = 0; t < c.p_threads; ++t) {
        c.k_local[t] = (uint16_t *)alloc_lazy64((size_t)m_max * c.kv * 2u);
        c.v_local[t] = (uint16_t *)alloc_lazy64((size_t)m_max * c.kv * 2u);
        c.scores_local[t] = (float *)alloc_lazy64((size_t)c.stride * 4u);
    }
    pthread_mutex_init(&c.pre_mu, NULL);
    pthread_cond_init(&c.pre_cv, NULL);
    pthread_cond_init(&c.pre_done_cv, NULL);
    c.pre_workers = c.p_threads - 1u;
    for (unsigned i = 0; i < c.pre_workers; ++i) {
        g_wargs[i] = (warg_t){&c, i + 1u};
        if (pthread_create(&c.pre_th[i], NULL, pre_worker, &g_wargs[i]) != 0) abort();
        while (atomic_load_explicit(&c.pre_ready_a, memory_order_acquire) < i + 1u)
            __asm__ __volatile__("pause");
    }
    if (c.d_thread) {
        pthread_mutex_init(&c.dec_mu, NULL);
        pthread_cond_init(&c.dec_cv, NULL);
        pthread_cond_init(&c.dec_done_cv, NULL);
        if (pthread_create(&c.dec_th, NULL, dec_worker, &c) != 0) abort();
        c.dec_alive = 1;
        while (!atomic_load_explicit(&c.dec_ready_a, memory_order_acquire))
            __asm__ __volatile__("pause");
    }

    ace_decode_batch_t batch = {
        .steps = c.steps, .count = c.b_dec,
        .y_attn = c.ring_y_attn, .y_attn_cap = c.ring_y_cap,
        .x_batch = c.ring_x_batch, .x_batch_cap = c.ring_x_cap
    };
    c.dev.completed = 0;
    ace_scheduler_reset();
    int gate_enabled = 0;
    uint32_t apriori_k1 = 0u, qos0_layers = 0u, qos1_layers = 0u;
    uint64_t kv_sum_all = 0ULL;
    for (unsigned j = 0; j < c.b_dec; ++j) kv_sum_all += (uint64_t)(c.input_kv[j] + 1u);
    const uint32_t d_total_layers = (dec_l1 - dec_l0) * c.dec_batches;
    /* ace_advance_decode_batch issues seven batched projections, plus
     * one GQA_QK and one GQA_PV per request and KV head. 0xB0 reports
     * completed physical ring tickets, not entries in the logical program. */
    const uint64_t ring_per_layer = ace_makespan_ring_tickets(c.b_dec, c.cfg.num_kv_heads);
    const uint64_t total_pim_cmds = (uint64_t)d_total_layers * ring_per_layer;

    ace_m5_work_begin();
    c.roi_t0_tick = ace_hw_cur_tick();
    const uint64_t ring_done_t0 = ace_pim_get_ring_completed();
    if (!strcmp(mode, "prefill")) {
        for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) run_prefill_layer(&c, pl);
    } else if (!strcmp(mode, "decode")) {
        if (c.dec_alive) { dec_start(&c, &batch, dec_l0, dec_l1, c.dec_batches); dec_wait(&c); }
        else run_decode_range(&c, &batch, dec_l0, dec_l1, c.dec_batches);
    } else if (!strcmp(mode, "serial")) {
        if (use_qos_policy >= 0) ace_pim_set_qos_mode(0u, 0u);
        if (c.dec_alive) { dec_start(&c, &batch, dec_l0, dec_l1, c.dec_batches); dec_wait(&c); }
        else run_decode_range(&c, &batch, dec_l0, dec_l1, c.dec_batches);
        for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) run_prefill_layer(&c, pl);
    } else if (!strcmp(mode, "cross")) {
        if (c.phase_mode == 1 && ace_phase_eligible(c.pos_offset, c.dec_batches)) {
            gate_enabled = 1;
            unsigned p_grp = ACE_P94_TP8_SINGLE_READ ? 1u : (c.p_threads / ACE_P94_TP);
            if (p_grp > m_max / 16u) p_grp = m_max / 16u;
            ace_phase_ctrl_init_ex(&c.pim_phase_ctrl, &c.cfg, c.chunk_m, c.pos_offset,
                                   p_grp, 1u, c.p_end - c.p_begin,
                                   d_total_layers, c.b_dec, kv_sum_all,
                                   0u, 65536u, 0u);
            c.pim_gate_active = 1;
            batch.pim_phase_gate = &c.pim_phase_ctrl.gate;
            batch.pim_phase_ctrl = &c.pim_phase_ctrl;
        }
        uint32_t cur_qos = 0xFFFFFFFFu;
        if (use_qos_policy >= 0) {
            ace_makespan_layer_decision_t d0 = ace_makespan_decide_layer(
                &ace_compiled_makespan_catalog, (uint32_t)use_qos_policy,
                0u, c.p_end - c.p_begin, c.chunk_m, c.pos_offset,
                dec_l1 - dec_l0, c.dec_batches, kv_sum_all, 0ULL, total_pim_cmds);
            apriori_k1 = d0.best_k1_layers;
            cur_qos = d0.chosen_qos;
            ace_pim_set_qos_mode(
                cur_qos == ACE_QOS_ACE_PRIORITY ? 1u : 0u,
                cur_qos == ACE_QOS_ACE_PRIORITY ? ace_compiled_makespan_catalog.qos1_host_turn_ns : 0u);
        }
        ace_ring_prefill_window(1);
        dec_start(&c, &batch, dec_l0, dec_l1, c.dec_batches);
        for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) {
            unsigned lidx = pl - c.p_begin;
            if (use_qos_policy >= 0) {
                uint64_t now_done = ace_pim_get_ring_completed();
                uint64_t rel_done = (now_done > ring_done_t0) ? (now_done - ring_done_t0) : 0ULL;
                if (lidx > 0u) {
                    ace_makespan_layer_decision_t dl = ace_makespan_decide_layer(
                        &ace_compiled_makespan_catalog, (uint32_t)use_qos_policy,
                        lidx, c.p_end - c.p_begin, c.chunk_m, c.pos_offset,
                        dec_l1 - dec_l0, c.dec_batches, kv_sum_all, rel_done, total_pim_cmds);
                    if (dl.chosen_qos != cur_qos) {
                        cur_qos = dl.chosen_qos;
                        ace_pim_set_qos_mode(
                            cur_qos == ACE_QOS_ACE_PRIORITY ? 1u : 0u,
                            cur_qos == ACE_QOS_ACE_PRIORITY ? ace_compiled_makespan_catalog.qos1_host_turn_ns : 0u);
                    }
                }
                if (cur_qos == ACE_QOS_ACE_PRIORITY) ++qos1_layers;
                else ++qos0_layers;
            }
            run_prefill_layer(&c, pl);
        }
        if (use_qos_policy >= 0 && cur_qos != ACE_QOS_PIM_THROUGHPUT) {
            /* Once all Prefill layers complete, restore full Dual-Rank PIM throughput! */
            ace_pim_set_qos_mode(0u, 0u);
        }
        if (c.pim_gate_active) {
            ace_phase_ctrl_free(&c.pim_phase_ctrl);
            c.pim_gate_active = 0;
        }
        ace_ring_prefill_window(0);
        dec_wait(&c);
    }
    uint64_t ovlp = ace_ring_read_prefill_overlap_ticks();
    ace_m5_work_end();

    if (c.pre_workers) {
        uint64_t quit_st = ((++c.pre_gen_seq) << 16) | ((uint64_t)(unsigned char)(-1) << 8);
        atomic_store_explicit(&c.pre_state_a, quit_st, memory_order_seq_cst);
        if (atomic_load_explicit(&c.pre_workers_sleeping, memory_order_seq_cst) > 0u) {
            pthread_mutex_lock(&c.pre_mu);
            pthread_cond_broadcast(&c.pre_cv);
            pthread_mutex_unlock(&c.pre_mu);
        }
        for (unsigned i = 0; i < c.pre_workers; ++i) pthread_join(c.pre_th[i], NULL);
    }
    if (c.dec_alive) {
        pthread_mutex_lock(&c.dec_mu);
        c.dec_quit = 1;
        pthread_cond_signal(&c.dec_cv);
        pthread_mutex_unlock(&c.dec_mu);
        pthread_join(c.dec_th, NULL);
    }

    const unsigned decoded = strcmp(mode, "prefill") ? slots : 0;
    const int prefilled = strcmp(mode, "decode") != 0;
    if (prefilled) {
        for (unsigned j = 0; j < c.chunk_m; ++j)
            if (c.pre[c.p_end % 2][(size_t)j * c.d] != 0.25f) abort();
    }
    if (decoded) {
        for (unsigned j = 0; j < slots; ++j)
            if (c.dec[(dec_l1 - dec_l0) % 2][(size_t)j * c.d] != 0.25f * (j + 1u)) abort();
    }

    printf("ACE_TP_JSON {\"mode\":\"%s\",\"raw_mode\":\"%s\",\"m\":%u,\"padded_m\":%u,\"b\":%u,\"s_kv\":%u,"
           "\"pos_offset\":%u,\"p_threads\":%u,\"d_thread\":%d,\"attn_order\":\"%s\","
           "\"tp\":%d,\"ffn_tp\":%d,\"tp8_single_read\":%d,\"dynamic_ffn_steal\":%d,"
           "\"p_begin\":%u,\"p_count\":%u,\"d_count\":%u,\"gate_enabled\":%d,"
           "\"qos_policy\":%d,\"apriori_k1\":%u,\"qos0_layers\":%u,\"qos1_layers\":%u,"
           "\"target_cache_policy\":\"%s\",\"selected_m64_ffn\":\"%s\","
           "\"gate_wait_us\":%.3f,\"norm_us\":%.3f,\"qkv_us\":%.3f,\"attn_o_us\":%.3f,"
           "\"reduce_o_us\":%.3f,\"ffn_us\":%.3f,\"reduce_down_us\":%.3f,"
           "\"barrier_us\":%.3f,\"prefill_us\":%.3f,\"decode_us\":%.3f,"
           "\"stolen_gu\":%u,\"stolen_dn\":%u,\"split_ffn_layers\":%u,"
           "\"prefill_ovlp_ticks\":%" PRIu64 ",\"commands\":%" PRIu64 "}\n",
           mode, raw_mode, c.chunk_m, m_max, c.b_dec, c.s_kv, c.pos_offset, c.p_threads, c.d_thread, ao,
           ACE_P94_TP, ACE_P94_FFN_TP, ACE_P94_TP8_SINGLE_READ, ACE_P94_DYNAMIC_FFN_STEAL,
           c.p_begin, p_count, dec_l1 - dec_l0, gate_enabled,
           use_qos_policy, apriori_k1, qos0_layers, qos1_layers,
           ACE_PLAN_TARGET_CACHE_POLICY, ACE_PLAN_SELECTED_M64_FFN,
           c.gate_wait_ticks / 1e6,
           c.prof.norm_ticks / 1e6, c.prof.qkv_ticks / 1e6, c.prof.attn_o_ticks / 1e6,
           c.prof.reduce_o_ticks / 1e6, c.prof.ffn_ticks / 1e6, c.prof.reduce_down_ticks / 1e6,
           c.prof.barrier_wait_ticks / 1e6, c.prof.total_prefill_ticks / 1e6,
           c.prof.decode_ticks / 1e6, c.dyn_stolen_gu, c.dyn_stolen_dn, c.split_ffn_layers,
           ovlp, c.dev.completed);
    fflush(stdout);
    return 0;
}
