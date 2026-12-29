/* Qwen2.5-7B shape-only TP & multi-batch Decode timing fixture.
 *
 * Executes production ace_tensor_phase() / ace_prefill_slice_phase_a/b() /
 * ace_msplit_attention() / ace_msplit_finish() kernels on zero BF16
 * projection weights (H=3584, D_ff=18944, 28Q/4KV, d_h=128) inside
 * WORKBEGIN..WORKEND with nanosecond per-phase and barrier-wait attribution.
 *
 * Usage:
 *   qwen7b_tp_driver MODE M B S_KV POS_OFFSET P_THREADS D_THREAD ATTN_ORDER DEC_BATCHES WINDOW_BYTES
 *   MODE:       prefill | decode | serial | cross
 *   ATTN_ORDER: fused | contiguous | zigzag  (4x1 only; TP grids always fused)
 *   DEC_BATCHES: disjoint B-request batches, each advancing a single token
 *   through all layers at S_KV. Sampling and embedding are outside this fixture.
 *   P8 appends PHASE_MODE P_BEGIN P_COUNT D_COUNT KV_CSV. M is the valid
 *   row count. All controls carry the same interval and lane lengths, even
 *   when Prefill or Decode is idle. S_KV must equal max(KV_CSV).
 *   Equal-width names: preonly | deconly | serial0 | cross00.
 *   Dual builds also accept joint01 (joint) and joint02 (sequential).
 *   For these modes PHASE_MODE is the Decode deadline in us (0 = none).
 */
#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_tensor.h"
#include "ace/Runtime/ace_phase.h"
#include "model_kernels.h"
#ifdef ACE_JOINT_PREFILL
#include "ace/Runtime/ace_joint_dispatch.h"
#include "ace/Runtime/ace_joint_report.h"
#endif
#ifdef ACE_CORUN_PREFILL
#include "ace/Runtime/ace_corun_dispatch.h"
#include "ace/Runtime/ace_corun_report.h"
#elif defined(ACE_CORUN_CALIB_DRIVER)
#include "corun/tensor_kernels.h"
#endif
#ifdef ACE_HAS_STAGE_PROFILE
#include "stage_profile.h"
#endif
#if ACE_CPU_ACE_DECODE
#include "decode_ace_m16.h"
static const ace_proj_nobias_fn_t g_dec_m16_table[7] = {
    model_dec16_q_proj, model_dec16_k_proj, model_dec16_v_proj, model_dec16_o_proj,
    model_dec16_gate_proj, model_dec16_up_proj, model_dec16_down_proj
};
#endif
#ifdef ACE_TENSOR_PARALLEL
#include "tensor_kernels.h"
#elif defined(ACE_TAIL_KERNELS)
#include "tail_kernels.h"
#endif
#include "metadata.h"
#include "plan.h"

#include <inttypes.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ACE_BARRIER_SPIN_LIMIT 8192u

static unsigned value(const char *s, unsigned limit) {
    char *end;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || !*s || *end || *s == '-' || v > limit) {
        fprintf(stderr, "Invalid driver argument: %s\n", s);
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
    ace_layer_kernel_table_t kt64, kt32, kt16;
#ifdef ACE_TENSOR_PARALLEL
    const ace_tensor_kernels_t *tp16, *tp32, *tp64;
    float *partial;
#endif
    ace_pim_device_t dev;
    ace_layer_weights_t *layers;
    ace_layer_workspace_t pre_ws, *dec_ws;
    ace_decode_progress_t *steps;
    ace_kv_pool_t scratch;
    ace_prefill_prefix_t *prefix;
    ace_pim_cache_t *cache;
    float *pre[2], *dec[2], *scores;
    uint16_t *prob, *ring_x_batch;
    size_t ring_x_cap;
    float **ring_y_attn;
    unsigned ring_y_cap;
    uint32_t d, kv, f, l, stride, b_dec, s_kv, pos_offset, chunk_m, dec_batches;
    unsigned p_begin, p_end, d_end, input_kv[64];
    int attn_order; /* 0=fused, 1=contiguous, 2=zigzag */
    int phase_mode; /* 0=off (immediate), 1=dynamic AW-PIM, 2=legacy static AW-PIM, 3=dyn no-defer-PV, 4=dyn spin4096 */
    _Alignas(64) ace_phase_ctrl_t pim_phase_ctrl;
    int pim_gate_active;
    int pim_ctrl_initialized;
    uint64_t gate_wait_ticks;
    uint32_t c2_stream_pv_calls;
    uint32_t c2_nonstream_pv_calls;
    uint32_t c2_defer_pv_triggers;
    uint32_t c2_defer_pv_cmds;
    uint64_t roi_t0_tick;
#ifdef ACE_JOINT_PREFILL
    ace_joint_record_t joint;
#endif
#ifdef ACE_CORUN_PREFILL
    ace_corun_record_t corun;
#endif
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
    int force_corun4;
#endif
    uint32_t tr_p_cnt;
    uint64_t tr_p_start[ACE_PHASE_TRACE_MAX];
    uint64_t tr_p_qkv_end[ACE_PHASE_TRACE_MAX];
    uint64_t tr_p_attn_end[ACE_PHASE_TRACE_MAX];
    uint64_t tr_p_end[ACE_PHASE_TRACE_MAX];
#if ACE_COLORED_LAYERS
    size_t cursor[2], end[2];
#endif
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
    _Alignas(64) _Atomic int dec_done_a;
    unsigned pre_active;

#ifdef ACE_TENSOR_PARALLEL
    ace_tensor_job_t tensor;
#else
    ace_model_config_t pre_sub_cfg;
    const ace_layer_kernel_table_t *pre_sub_kt;
    const ace_layer_weights_t *pre_w;
    ace_prefill_prefix_t *pre_prefix;
    int pre_pos_offset, pre_total_valid;
    const float *pre_h_in;
    float *pre_h_out;
#endif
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

static unsigned padded_m(unsigned rows) {
    return rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
}

static int parse_kv(ctx_t *c, const char *csv) {
    unsigned high = 0;
    for (unsigned j = 0; j < c->b_dec; ++j) {
        if (*csv < '0' || *csv > '9') return 0;
        char *end;
        errno = 0;
        unsigned long n = strtoul(csv, &end, 10);
        if (errno || !n || n > c->s_kv || *end != (j+1 == c->b_dec ? '\0' : ','))
            return 0;
        c->input_kv[j] = (unsigned)n;
        if (n > high) high = (unsigned)n;
        csv = end + 1;
    }
    return high == c->s_kv;
}

/* Match the allocator's 64-byte alignment before mapping any MMIO window. */
static int reserve_bytes(size_t *left, size_t count, size_t size) {
    if (!size || count > *left / size) return 0;
    size_t bytes = count * size;
    size_t aligned = (bytes + 63u) & ~(size_t)63u;
    if (aligned > *left || aligned < bytes) return 0;
    *left -= aligned;
    return 1;
}

typedef struct { ctx_t *c; unsigned tid; } warg_t;
static warg_t g_wargs[7];

static __attribute__((noinline)) void ace_prefault_stack_256k(void) {
    volatile unsigned char frame[256u * 1024u];
    for (size_t off = 0; off < sizeof(frame); off += 4096u)
        frame[off] = (unsigned char)(off >> 12);
}

static void *layer_alloc(ctx_t *c, unsigned layer, size_t bytes) {
#if ACE_COLORED_LAYERS
#ifndef ACE_GROUP_SIZE
#define ACE_GROUP_SIZE 1
#endif
    unsigned g = (layer / ACE_GROUP_SIZE) & 1u;
    size_t off = c->cursor[g];
    if (off > c->end[g] || bytes > c->end[g] - off || (bytes | off) % 64) abort();
    c->cursor[g] += bytes;
    return c->dev.base + off;
#else
    (void)layer;
    return ace_addressed_alloc(&c->dev, bytes);
#endif
}

static void init_matrix(ctx_t *c, uint16_t **rm, uint16_t **vnni,
                        unsigned k, unsigned n, unsigned layer, unsigned op) {
    size_t bytes = (size_t)k * n * 2u;
    *rm = (uint16_t *)layer_alloc(c, layer, bytes);
    *vnni = *rm;
#if ACE_PANEL_WEIGHTS
    if (ace_replica_masks[layer] & (1u << op)) {
        *vnni = (uint16_t *)alloc_lazy64(bytes);
    }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    else {
        uintptr_t off = (unsigned char *)*rm - c->dev.base;
        *vnni = (uint16_t *)(uintptr_t)(0x3000000000ULL + off);
    }
#endif
#else
    *vnni = (uint16_t *)alloc_lazy64(bytes);
#endif
}

static void run_decode_range(ctx_t *c, ace_decode_batch_t *batch,
                             unsigned l0, unsigned l1, unsigned reps) {
    batch->count = c->b_dec;
    /* A skew boundary can separate two layer ranges by several batches.
     * Only per-layer scratch is recycled. Keep all B*reps hidden states
     * and KV histories live until the last layer has finished. */
    for (unsigned rep = 0; rep < reps; ++rep) {
        for (unsigned l = l0; l < l1; ++l) {
#if ACE_COLORED_LAYERS
            c->dev.mask = ace_layer_channels[l];
#endif
            for (unsigned j = 0; j < c->b_dec; ++j) {
                unsigned slot = rep * c->b_dec + j;
                size_t off = (size_t)slot * c->d;
                c->steps[j] = (ace_decode_progress_t){
                    .cfg = &c->cfg, .weights = c->layers + l, .ws = c->dec_ws + j,
                    .dev = &c->dev, .kv = c->cache + (size_t)slot * c->l + l,
                    .owner = ((uint64_t)(slot + 1u) << 32) | l,
                    .pos = c->input_kv[j],
                    .input = c->dec[l % 2] + off, .output = c->dec[1 - l % 2] + off,
                    .scores = c->scores, .prob = c->prob,
                    .program = ace_program_commands,
                    .program_size = ACE_PLAN_DECODE_COMMANDS_PER_LAYER
                };
            }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
            int track_ctrl = (batch->pim_phase_ctrl != NULL && !batch->pim_phase_ctrl->rel_cold_free);
            uint64_t d_lt0 = track_ctrl ? ace_hw_cur_tick() : 0ULL;
            uint64_t d_w0  = batch->pim_gate_wait_ticks;
#endif
            for (int op = ACE_Q; op <= ACE_FINISH; ++op)
                ace_advance_decode_batch(batch, op);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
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

static void exec_phase(ctx_t *c, int phase, unsigned tid) {
#ifdef ACE_TENSOR_PARALLEL
    ace_tensor_phase(&c->tensor, phase, tid,
                     c->k_local[tid], c->v_local[tid], c->scores_local[tid]);
#else
    int m = c->pre_sub_cfg.chunk_m;
    int r0 = (int)tid * m;
    int rem = c->pre_total_valid - r0;
    int lv = rem <= 0 ? 0 : (rem > m ? m : rem);
    if (phase == 1) {
        ace_prefill_slice_phase_a(&c->pre_sub_cfg, c->pre_sub_kt, c->pre_w,
            &c->pre_ws, c->pre_prefix, c->pre_pos_offset, r0, lv,
            c->pre_h_in, c->k_local[tid], c->v_local[tid], 0);
    } else if (phase == 2 && c->attn_order != 0) {
        ace_msplit_attention(&c->pre_sub_cfg, &c->pre_ws, c->pre_prefix,
            c->pre_pos_offset, c->pre_total_valid, (int)c->pre_active + 1,
            (int)tid, c->scores_local[tid], c->attn_order == 2);
    } else if (phase == 3) {
        ace_msplit_finish(&c->pre_sub_cfg, c->pre_sub_kt, c->pre_w,
            &c->pre_ws, c->pre_prefix, c->pre_pos_offset, r0, lv,
            c->pre_h_in, c->pre_h_out, c->scores_local[tid], 0);
    } else {
        ace_prefill_slice_phase_b(&c->pre_sub_cfg, c->pre_sub_kt, c->pre_w,
            &c->pre_ws, c->pre_prefix, c->pre_pos_offset, r0, lv,
            c->pre_h_in, c->pre_h_out, c->scores_local[tid], 0);
    }
#endif
}

static void *pre_worker(void *arg) {
    warg_t *w = (warg_t *)arg;
    ctx_t *c = w->c;
    unsigned tid = w->tid;
    ace_tls_subworker = 1;
    ace_prefault_stack_256k();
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
            exec_phase(c, phase, tid);
            unsigned done = atomic_fetch_add_explicit(&c->pre_done_a, 1u, memory_order_seq_cst) + 1u;
            if (done == act &&
                atomic_load_explicit(&c->pre_main_sleeping, memory_order_seq_cst)) {
                pthread_mutex_lock(&c->pre_mu);
                pthread_cond_signal(&c->pre_done_cv);
                pthread_mutex_unlock(&c->pre_mu);
            }
        }
    }
    return NULL;
}

static uint64_t dispatch_timed(ctx_t *c, unsigned threads, int phase) {
    uint64_t t0 = ace_hw_cur_tick();
    unsigned act = threads - 1u;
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
    exec_phase(c, phase, 0u);
    uint64_t tw0 = ace_hw_cur_tick();
    if (atomic_load_explicit(&c->pre_done_a, memory_order_acquire) < act) {
        int done = 0;
        for (unsigned sp = 0; sp < ACE_BARRIER_SPIN_LIMIT; ++sp) {
            if (atomic_load_explicit(&c->pre_done_a, memory_order_acquire) >= act) {
                done = 1;
                break;
            }
            __asm__ __volatile__("pause");
        }
        if (!done) {
            pthread_mutex_lock(&c->pre_mu);
            atomic_store_explicit(&c->pre_main_sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&c->pre_done_a, memory_order_seq_cst) < act)
                pthread_cond_wait(&c->pre_done_cv, &c->pre_mu);
            atomic_store_explicit(&c->pre_main_sleeping, 0, memory_order_relaxed);
            pthread_mutex_unlock(&c->pre_mu);
        }
    }
    uint64_t t1 = ace_hw_cur_tick();
    c->prof.barrier_wait_ticks += tdiff(tw0, t1);
    return tdiff(t0, t1);
}

static void *dec_worker(void *arg) {
    ctx_t *c = (ctx_t *)arg;
    ace_tls_subworker = 1;
    ace_prefault_stack_256k();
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
        c->dec_batch.c2_stream_pv_calls = 0;
        c->dec_batch.c2_nonstream_pv_calls = 0;
        c->dec_batch.c2_defer_pv_triggers = 0;
        c->dec_batch.c2_defer_pv_cmds = 0;
        run_decode_range(c, &c->dec_batch, c->dec_l0, c->dec_l1, c->dec_reps);
        c->gate_wait_ticks += c->dec_batch.pim_gate_wait_ticks;
        c->c2_stream_pv_calls += c->dec_batch.c2_stream_pv_calls;
        c->c2_nonstream_pv_calls += c->dec_batch.c2_nonstream_pv_calls;
        c->c2_defer_pv_triggers += c->dec_batch.c2_defer_pv_triggers;
        c->c2_defer_pv_cmds += c->dec_batch.c2_defer_pv_cmds;
        uint64_t t1 = ace_hw_cur_tick();
        c->prof.decode_ticks += tdiff(t0, t1);
#ifdef ACE_JOINT_PREFILL
        if (c->joint.policy) c->joint.decode_end_ticks = tdiff(c->roi_t0_tick, t1);
#endif
#ifdef ACE_CORUN_PREFILL
        if (c->corun.policy) c->corun.decode_end_ticks = tdiff(c->roi_t0_tick, t1);
#endif
        atomic_store_explicit(&c->dec_done_a, 1, memory_order_release);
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
    atomic_store_explicit(&c->dec_done_a, 0, memory_order_release);
    ++c->dec_gen;
    pthread_cond_signal(&c->dec_cv);
    pthread_mutex_unlock(&c->dec_mu);
}

static void dec_wait(ctx_t *c) {
    pthread_mutex_lock(&c->dec_mu);
    while (!c->dec_done) pthread_cond_wait(&c->dec_done_cv, &c->dec_mu);
    pthread_mutex_unlock(&c->dec_mu);
}

static void run_prefill_layer(ctx_t *c, unsigned pl) {
    ace_model_config_t pcfg = c->cfg;
    pcfg.chunk_m = (int)padded_m(c->chunk_m);
    ace_prefill_prefix_t *pfx = c->prefix + pl;
    pfx->rows = (int)c->pos_offset;
    uint64_t tall0 = ace_hw_cur_tick();
#ifdef ACE_TENSOR_PARALLEL
#ifndef ACE_FFN_TENSOR_PARALLEL
#define ACE_FFN_TENSOR_PARALLEL ACE_TENSOR_PARALLEL
#endif
    unsigned tp = ACE_TENSOR_PARALLEL;
    unsigned ffn_tp = ACE_FFN_TENSOR_PARALLEL;
    unsigned groups = c->p_threads / tp;
    unsigned ffn_groups = c->p_threads / ffn_tp;
    if (groups > (unsigned)pcfg.chunk_m / 16u) groups = (unsigned)pcfg.chunk_m / 16u;
    if (ffn_groups > (unsigned)pcfg.chunk_m / 16u) ffn_groups = (unsigned)pcfg.chunk_m / 16u;
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
    int corun_d_fin = 1;
    unsigned corun_cur_k = 1u;
#ifdef ACE_CORUN_PREFILL
    if (c->corun.policy) {
        corun_d_fin = atomic_load_explicit(&c->dec_done_a, memory_order_acquire) != 0;
        corun_cur_k = ace_corun_layer_kernel(&c->corun, c->corun.bound_layers, corun_d_fin);
        if (corun_cur_k == ACE_CORUN_KERNEL_CORUN4) {
            tp = 4u;
            ffn_tp = 4u;
            groups = 1u;
            ffn_groups = 1u;
        }
    } else
#endif
    if (c->force_corun4) {
        corun_cur_k = 0u;
        tp = 4u;
        ffn_tp = 4u;
        groups = 1u;
        ffn_groups = 1u;
    }
#endif
    unsigned eff_p = groups * tp;
    unsigned ffn_eff_p = ffn_groups * ffn_tp;
    unsigned norm_eff_p = ffn_eff_p > eff_p ? ffn_eff_p : eff_p;
    unsigned local_m = (unsigned)pcfg.chunk_m / groups;
    unsigned ffn_local_m = (unsigned)pcfg.chunk_m / ffn_groups;
    c->tensor = (ace_tensor_job_t){
        .cfg = &pcfg, .weights = c->layers + pl, .ws = &c->pre_ws, .prefix = pfx,
        .kernels = (local_m == 16u) ? c->tp16 : (local_m == 32u ? c->tp32 : c->tp64),
        .h_in = c->pre[pl % 2], .h_out = c->pre[1 - pl % 2], .partial = c->partial,
        .pos_offset = (int)c->pos_offset, .valid = (int)c->chunk_m,
        .tp = (int)tp, .groups = (int)groups,
        .ffn_kernels = (ffn_local_m == 16u) ? c->tp16 : (ffn_local_m == 32u ? c->tp32 : c->tp64),
        .ffn_tp = (int)ffn_tp, .ffn_groups = (int)ffn_groups,
        .pim_phase_gate = c->pim_gate_active ? &c->pim_phase_ctrl.gate : NULL,
        .pim_phase_ctrl = c->pim_gate_active ? &c->pim_phase_ctrl : NULL
    };
#ifdef ACE_JOINT_PREFILL
    if (c->joint.policy && ace_joint_observe(&c->joint, &c->tensor, local_m, ffn_local_m)) abort();
#endif
#ifdef ACE_CORUN_PREFILL
    if (c->corun.policy) {
        c->tensor.kernels = ace_corun_table(corun_cur_k, local_m);
        c->tensor.ffn_kernels = ace_corun_table(corun_cur_k, ffn_local_m);
        if (ace_corun_observe(&c->corun, &c->tensor, local_m, ffn_local_m, corun_d_fin)) abort();
    } else
#endif
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
    if (c->force_corun4) {
        c->tensor.kernels = (local_m == 16u) ? &ace_tensor_m16_corun
                          : (local_m == 32u ? &ace_tensor_m32_corun : &ace_tensor_m64_corun);
        c->tensor.ffn_kernels = (ffn_local_m == 16u) ? &ace_tensor_m16_corun
                              : (ffn_local_m == 32u ? &ace_tensor_m32_corun : &ace_tensor_m64_corun);
    }
#endif
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (c->pim_gate_active)
        ace_phase_ctrl_on_prefill_layer_start(&c->pim_phase_ctrl, tall0);
#endif
    uint64_t d_norm = dispatch_timed(c, norm_eff_p, ACE_TP_NORM);
    uint64_t d_qkv  = dispatch_timed(c, eff_p, ACE_TP_QKV);
    uint64_t t_qkv_end = tall0 + d_norm + d_qkv;
    uint64_t d_attn = 0ULL;
    if (groups > 1u)
        d_attn = dispatch_timed(c, eff_p, ACE_TP_ATTN_O);
    uint64_t t_attn_end = t_qkv_end + d_attn;
    c->prof.norm_ticks   += d_norm;
    c->prof.qkv_ticks    += d_qkv;
    c->prof.attn_o_ticks += d_attn;
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (c->pim_gate_active)
        ace_phase_ctrl_record_prefill_stages(&c->pim_phase_ctrl, t_qkv_end, t_attn_end);
#endif
    /* Once the final Prefill layer finishes Attention, no further Attention
     * windows remain in this epoch: unconditionally release GO_FREE (2) so
     * any remaining Decode work runs concurrently with the final FFN. */
    if (c->pim_gate_active && pl + 1u == c->p_end)
        ace_phase_ctrl_free_final(&c->pim_phase_ctrl);
    c->prof.reduce_o_ticks    += dispatch_timed(c, norm_eff_p, ACE_TP_REDUCE_O);
    c->prof.ffn_ticks         += dispatch_timed(c, ffn_eff_p, ACE_TP_FFN);
    c->prof.reduce_down_ticks += dispatch_timed(c, norm_eff_p, ACE_TP_REDUCE_DOWN);
    uint64_t tall1 = ace_hw_cur_tick();
    if (c->tr_p_cnt < ACE_PHASE_TRACE_MAX) {
        c->tr_p_start[c->tr_p_cnt] = tall0;
        c->tr_p_qkv_end[c->tr_p_cnt] = t_qkv_end;
        c->tr_p_attn_end[c->tr_p_cnt] = t_attn_end;
        c->tr_p_end[c->tr_p_cnt] = tall1;
        ++c->tr_p_cnt;
    }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (c->pim_gate_active)
        ace_phase_ctrl_on_prefill_layer_done(&c->pim_phase_ctrl, tdiff(tall0, tall1), tall1);
#endif
    pfx->rows += (int)c->chunk_m;
    c->prof.total_prefill_ticks += tdiff(tall0, tall1);
    return;
#else
    const ace_layer_kernel_table_t *pkt = (pcfg.chunk_m == 16) ? &c->kt16 :
                                          (pcfg.chunk_m == 32 ? &c->kt32 : &c->kt64);
    unsigned eff_p = 1u;
    ace_model_config_t scfg = pcfg;
    const ace_layer_kernel_table_t *skt = pkt;
    if (c->pre_workers) {
        if (c->p_threads >= 4u && pcfg.chunk_m == 64) { eff_p = 4u; scfg.chunk_m = 16; skt = &c->kt16; }
        else if (c->p_threads >= 2u && pcfg.chunk_m == 64) { eff_p = 2u; scfg.chunk_m = 32; skt = &c->kt32; }
        else if (c->p_threads >= 2u && pcfg.chunk_m == 32) { eff_p = 2u; scfg.chunk_m = 16; skt = &c->kt16; }
    }
    if (eff_p == 1u) {
        ace_run_transformer_layer_chunk(&pcfg, pkt, c->layers + pl, &c->pre_ws, &c->scratch,
                                        (int)pl, (int)c->pos_offset,
                                        c->pre[pl % 2], c->pre[1 - pl % 2],
                                        NULL, pfx, (int)c->chunk_m);
        c->prof.total_prefill_ticks += tdiff(tall0, ace_hw_cur_tick());
        return;
    }
    c->pre_sub_cfg = scfg;
    c->pre_sub_kt = skt;
    c->pre_w = c->layers + pl;
    c->pre_prefix = pfx;
    c->pre_pos_offset = (int)c->pos_offset;
    c->pre_total_valid = (int)c->chunk_m;
    c->pre_h_in = c->pre[pl % 2];
    c->pre_h_out = c->pre[1 - pl % 2];
    c->prof.qkv_ticks += dispatch_timed(c, eff_p, 1);
    if (c->attn_order != 0) {
        c->prof.attn_o_ticks += dispatch_timed(c, eff_p, 2);
        c->prof.ffn_ticks    += dispatch_timed(c, eff_p, 3);
    } else {
        c->prof.ffn_ticks    += dispatch_timed(c, eff_p, 2);
    }
#endif
    pfx->rows += (int)c->chunk_m;
    c->prof.total_prefill_ticks += tdiff(tall0, ace_hw_cur_tick());
}

int main(int argc, char **argv) {
    const int p8 = argc == 16;
    if (argc != 11 && argc != 12 && !p8) {
        fprintf(stderr, "Usage: qwen7b_tp_driver MODE M B S_KV POS_OFFSET P_THREADS D_THREAD ATTN_ORDER DEC_BATCHES WINDOW_BYTES [PHASE_MODE [P_BEGIN P_COUNT D_COUNT KV_CSV]]\n");
        return 1;
    }
    const char *mode = argv[1];
    int use_profile_selector = 0;
#ifdef ACE_JOINT_PREFILL
    unsigned joint_policy = ACE_JOINT_OFF;
#endif
#ifdef ACE_CORUN_PREFILL
    unsigned corun_policy = ACE_CORUN_OFF;
#endif
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
    int calib_corun4 = 0;
#endif
    if (p8) {
        if (!strcmp(mode, "preonly")) mode = "prefill";
        else if (!strcmp(mode, "deconly")) mode = "decode";
        else if (!strcmp(mode, "serial0")) mode = "serial";
        else if (!strcmp(mode, "cross00")) mode = "cross";
        else if (!strcmp(mode, "profsel")) { mode = "cross"; use_profile_selector = 1; }
#ifdef ACE_JOINT_PREFILL
        else if (!strcmp(mode, "joint01")) { mode = "cross"; joint_policy = ACE_JOINT_SEARCH; }
        else if (!strcmp(mode, "joint02")) { mode = "cross"; joint_policy = ACE_JOINT_SEQUENTIAL; }
#endif
#ifdef ACE_CORUN_PREFILL
        else if (!strcmp(mode, "corun01")) { mode = "cross"; corun_policy = ACE_CORUN_JOINT; }
        else if (!strcmp(mode, "corun02")) { mode = "cross"; corun_policy = ACE_CORUN_SEQUENTIAL; }
        else if (!strcmp(mode, "corun03")) { mode = "cross"; corun_policy = ACE_CORUN_2A_ONLY; }
        else if (!strcmp(mode, "corun04")) { mode = "cross"; corun_policy = ACE_CORUN_2B_ONLY; }
        else if (!strcmp(mode, "corun05")) { mode = "cross"; corun_policy = ACE_CORUN_FIXED_CORUN4; }
        else if (!strcmp(mode, "corun06")) { mode = "cross"; corun_policy = ACE_CORUN_FIXED_SOLO8; }
#endif
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
        else if (!strcmp(mode, "pre8sol")) { mode = "prefill"; }
        else if (!strcmp(mode, "pre4cor")) { mode = "prefill"; calib_corun4 = 1; }
        else if (!strcmp(mode, "crs8sol")) { mode = "cross"; }
        else if (!strcmp(mode, "crs4cor")) { mode = "cross"; calib_corun4 = 1; }
#endif
        for (int i = 2; i <= 14; ++i)
            if (i != 8 && (!argv[i][0] || argv[i][strspn(argv[i], "0123456789")])) return 2;
    }
    ctx_t c = {0};
    atomic_store_explicit(&c.dec_done_a, 1, memory_order_relaxed);
#if defined(ACE_CORUN_PREFILL) || defined(ACE_CORUN_CALIB_DRIVER)
    c.force_corun4 = calib_corun4;
#endif
    c.cfg = model_get_model_config();
    c.kt64 = model_get_kernel_table();
#ifdef ACE_TENSOR_PARALLEL
    c.tp16 = &ace_tensor_m16;
    c.tp32 = &ace_tensor_m32;
    c.tp64 = &ace_tensor_m64;
#elif defined(ACE_TAIL_KERNELS)
    c.kt32 = model_m32_get_kernel_table();
    c.kt16 = model_m16_get_kernel_table();
#endif
    c.chunk_m     = value(argv[2], 64);
    c.b_dec       = value(argv[3], 64);
    c.s_kv        = value(argv[4], ACE_MAX_POSITIONS);
    c.pos_offset  = value(argv[5], ACE_MAX_POSITIONS);
    c.p_threads   = value(argv[6], 8);
    c.d_thread    = value(argv[7], 1);
    const char *ao = argv[8];
    c.attn_order  = !strcmp(ao, "zigzag") ? 2 : (!strcmp(ao, "contiguous") ? 1 : 0);
    c.dec_batches = value(argv[9], 64);
    errno = 0;
    size_t window_bytes = (size_t)strtoull(argv[10], NULL, 10);
    if (p8 && (errno || !window_bytes || window_bytes > ACE_MAX_OPERAND_BYTES || window_bytes % 4096))
        return 2;
    if (!strcmp(mode, "profile")) { mode = "cross"; use_profile_selector = 1; }
    c.phase_mode = (argc >= 12) ? (int)value(argv[11], 10000000) : 0;
    if (!c.chunk_m || !c.s_kv || !c.b_dec || !c.dec_batches ||
        !c.p_threads || (c.p_threads & (c.p_threads-1u)) ||
        (uint64_t)c.pos_offset + c.chunk_m > ACE_MAX_POSITIONS ||
        (!strcmp(mode, "cross") && !c.d_thread) ||
        (strcmp(mode, "prefill") && strcmp(mode, "decode") &&
         strcmp(mode, "serial") && strcmp(mode, "cross"))) return 2;
#ifdef ACE_TENSOR_PARALLEL
    if (c.p_threads % ACE_TENSOR_PARALLEL || c.p_threads % ACE_FFN_TENSOR_PARALLEL) return 2;
#endif
    const unsigned slots = c.b_dec * c.dec_batches;

    c.d  = (uint32_t)c.cfg.hidden_size;
    c.kv = (uint32_t)(c.cfg.num_kv_heads * c.cfg.head_dim);
    c.f  = (uint32_t)c.cfg.intermediate_size;
    c.l  = (uint32_t)c.cfg.num_layers;
    c.p_end = c.d_end = c.l;
    for (unsigned j = 0; j < c.b_dec; ++j) c.input_kv[j] = c.s_kv;
    if (p8) {
#if ACE_TENSOR_PARALLEL != 4 || ACE_FFN_TENSOR_PARALLEL != 8 || !ACE_PANEL_WEIGHTS || \
    ACE_COLORED_LAYERS || ACE_LAYER_SKEW || ACE_CPU_ONLY || ACE_REPLICA_BYTES || !ACE_ASYNC_RING
        fprintf(stderr, "P8 requires the shared TP4/FFN8 async PIM bundle\n");
        return 2;
#else
        if (c.p_threads != 8 || c.d_thread != 1 || c.dec_batches != 1 || strcmp(ao, "fused") ||
            c.l != ACE_PLACEMENT_LAYERS || ACE_PLAN_PIM_CHANNEL_MASK != 15 ||
            c.s_kv >= ACE_MAX_POSITIONS || !parse_kv(&c, argv[15])) return 2;
        c.p_begin = value(argv[12], c.l);
        unsigned count = value(argv[13], c.l - c.p_begin);
        c.d_end = value(argv[14], c.l);
        if (!count || !c.d_end) return 2;
        c.p_end = c.p_begin + count;
        for (unsigned l = 0; l < c.l; ++l)
            if (ace_replica_masks[l] || ace_layer_channels[l] != 15) return 2;
#endif
    }
    uint32_t max_rows = (c.pos_offset + c.chunk_m > c.s_kv + 17u)
                        ? (c.pos_offset + c.chunk_m) : (c.s_kv + 17u);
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

    size_t mat_bytes = 2ULL * c.d * (2ULL * c.d + 2ULL * c.kv + 3ULL * c.f);
    size_t hist_bytes = 4ULL * c.stride * c.kv;
    if (p8) {
        size_t left = window_bytes;
        if (!reserve_bytes(&left, vcap, 2) || !reserve_bytes(&left, vcap, 4) ||
            !reserve_bytes(&left, rx_elems, 2) || !reserve_bytes(&left, ry_elems, 4) ||
            !reserve_bytes(&left, c.l, mat_bytes) ||
            !reserve_bytes(&left, (size_t)c.l * slots, hist_bytes)) {
            fprintf(stderr, "P8 window too small for all layer weights and private KV\n");
            return 2;
        }
    }
    ace_addressed_init_window(&c.dev, ACE_PLAN_PIM_CHANNEL_MASK, vcap, window_bytes);
    window_bytes = c.dev.window_bytes;
    ace_ring_init_buffers(&c.dev, rx_elems, ry_elems);
    size_t per_layer = mat_bytes + (size_t)slots * hist_bytes;
#if ACE_COLORED_LAYERS
    size_t base_vec = c.dev.used;
    size_t half_win = window_bytes / 2u;
    unsigned g0 = 0;
    for (unsigned l = 0; l < c.l; ++l)
        if (((l / ACE_GROUP_SIZE) & 1u) == 0) ++g0;
    size_t need0 = base_vec + (size_t)g0 * per_layer;
    size_t need1 = (size_t)(c.l - g0) * per_layer;
    if (need0 > half_win || need1 > half_win) {
        fprintf(stderr, "qwen7b_tp_driver: half_win %zu too small\n", half_win);
        return 2;
    }
    c.cursor[0] = base_vec;
    c.end[0] = half_win;
    c.cursor[1] = half_win;
    c.end[1] = window_bytes;
#else
    if (c.l * per_layer > window_bytes - c.dev.used) {
        fprintf(stderr, "qwen7b_tp_driver: PIM window too small for %u independent requests\n", slots);
        return 2;
    }
#endif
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
        unsigned op = 0;
        init_matrix(&c, &w->w_q_rm,    &w->w_q_vnni,    c.d, c.d,  i, op++);
        init_matrix(&c, &w->w_k_rm,    &w->w_k_vnni,    c.d, c.kv, i, op++);
        init_matrix(&c, &w->w_v_rm,    &w->w_v_vnni,    c.d, c.kv, i, op++);
        init_matrix(&c, &w->w_o_rm,    &w->w_o_vnni,    c.d, c.d,  i, op++);
        init_matrix(&c, &w->w_gate_rm, &w->w_gate_vnni, c.d, c.f,  i, op++);
        init_matrix(&c, &w->w_up_rm,   &w->w_up_vnni,   c.d, c.f,  i, op++);
        init_matrix(&c, &w->w_down_rm, &w->w_down_vnni, c.f, c.d,  i, op++);
    }

    c.pre_ws.x_norm_bf16    = (uint16_t *)alloc_lazy64((size_t)64 * c.d * 2u);
    c.pre_ws.q_fp32         = (float    *)alloc_lazy64((size_t)64 * c.d * 4u);
    c.pre_ws.k_fp32         = (float    *)alloc_lazy64((size_t)64 * c.kv * 4u);
    c.pre_ws.v_scratch_fp32 = (float    *)alloc_lazy64((size_t)64 * c.kv * 4u);
    c.pre_ws.attn_fp32      = (float    *)alloc_lazy64((size_t)64 * c.d * 4u);
    c.pre_ws.attn_bf16      = (uint16_t *)alloc_lazy64((size_t)64 * c.d * 2u);
    c.pre_ws.h_mid_fp32     = (float    *)alloc_lazy64((size_t)64 * c.d * 4u);
    c.pre_ws.gate_fp32      = (float    *)alloc_lazy64((size_t)64 * c.f * 4u);
    c.pre_ws.up_fp32        = (float    *)alloc_lazy64((size_t)64 * c.f * 4u);
    c.pre_ws.swiglu_bf16    = (uint16_t *)alloc_lazy64((size_t)64 * c.f * 2u);
#ifdef ACE_TENSOR_PARALLEL
#ifndef ACE_FFN_TENSOR_PARALLEL
#define ACE_FFN_TENSOR_PARALLEL ACE_TENSOR_PARALLEL
#endif
    {
        unsigned max_tp = ACE_FFN_TENSOR_PARALLEL > ACE_TENSOR_PARALLEL
                              ? ACE_FFN_TENSOR_PARALLEL : ACE_TENSOR_PARALLEL;
        c.partial = (float *)alloc_lazy64((size_t)max_tp * 64u * c.d * 4u);
    }
#endif

    ace_model_config_t single = c.cfg;
    single.chunk_m = 1;
    c.dec_ws = (ace_layer_workspace_t *)calloc(c.b_dec, sizeof(*c.dec_ws));
    c.steps  = (ace_decode_progress_t *)calloc(c.b_dec, sizeof(*c.steps));
    for (unsigned j = 0; j < c.b_dec; ++j) ace_workspace_init(c.dec_ws + j, &single);
    ace_kv_pool_init(&c.scratch, ACE_KV_POOL_SHARED, (int)c.l, 64, (int)c.kv, 0);

    for (int i = 0; i < 2; ++i) {
        c.pre[i] = (float *)alloc_lazy64((size_t)64 * c.d * 4u);
        c.dec[i] = (float *)alloc_lazy64((size_t)slots * c.d * 4u);
    }
    float *pre_input = c.pre[c.p_begin % 2];
    memset(pre_input, 0, (size_t)64 * c.d * sizeof(float));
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
            .capacity = (int)c.stride, .rows = (int)c.pos_offset
        };
    }
#if ACE_COLORED_LAYERS
    c.dev.used = window_bytes;
#endif
    for (unsigned j = 0; j < slots; ++j) {
        for (unsigned l = 0; l < c.l; ++l) {
            ace_pim_cache_t *p = c.cache + (size_t)j * c.l + l;
            *p = (ace_pim_cache_t){
                .k = (uint16_t *)layer_alloc(&c, l, kv_plane_bytes),
                .v = (uint16_t *)layer_alloc(&c, l, kv_plane_bytes),
                .stride = c.stride, .width = c.kv
            };
#if ACE_COLORED_LAYERS
            c.dev.mask = ace_layer_channels[l];
#endif
            ace_addressed_publish(&c.dev, p, ((uint64_t)(j + 1u) << 32) | l, c.input_kv[j % c.b_dec]);
        }
    }

    ace_prefault_stack_256k();
    if (c.p_threads > 1u) {
        if (c.p_threads > 8u) abort();
        for (unsigned t = 0; t < c.p_threads; ++t) {
            c.k_local[t] = (uint16_t *)alloc_lazy64(64u * c.kv * 2u);
            c.v_local[t] = (uint16_t *)alloc_lazy64(64u * c.kv * 2u);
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
#if ACE_CPU_ACE_DECODE
    batch.dec_m16 = g_dec_m16_table;
    batch.dec_ace_x = (uint16_t *)alloc_lazy64((size_t)16u * vcap * 2u);
    batch.dec_ace_y = (float *)alloc_lazy64((size_t)16u * vcap * 4u);
#endif
    c.dev.completed = 0;
    ace_scheduler_reset();
    int gate_enabled = 0;
    uint32_t prof_sel_mode = 99u, prof_fb_reason = 0u;
    double prof_pred_ser = 0.0, prof_pred_bas = 0.0, prof_pred_awr = 0.0;
#ifdef ACE_HAS_STAGE_PROFILE
    if (use_profile_selector) {
        double tpot_slo_us = (c.phase_mode > 4) ? (double)c.phase_mode : 0.0;
        uint64_t kv_sum_sel = 0ULL;
        for (unsigned j = 0; j < c.b_dec; ++j) kv_sum_sel += (uint64_t)(c.input_kv[j] + 1u);
        ace_hw_stage_calib_t hw_cal = ace_default_hw_stage_calib();
        ace_exec_mode_decision_t d = ace_profile_select_execution_mode(
            &ace_compiled_stage_profile, &hw_cal,
            c.chunk_m, c.pos_offset, c.p_end - c.p_begin,
            c.d_end * c.dec_batches, c.b_dec, kv_sum_sel, tpot_slo_us);
        prof_sel_mode  = d.mode;
        prof_fb_reason = d.fallback_reason;
        prof_pred_ser  = d.pred_serial_us;
        prof_pred_bas  = d.pred_basic_us;
        prof_pred_awr  = d.pred_aware_us;
        if (d.mode == ACE_EXEC_SERIAL) {
            mode = "serial";
            c.phase_mode = 0;
        } else if (d.mode == ACE_EXEC_CROSS_IMMEDIATE) {
            mode = "cross";
            c.phase_mode = 0;
        } else {
            mode = "cross";
            c.phase_mode = 1;
        }
    }
#endif

    ace_m5_work_begin();
    c.roi_t0_tick = ace_hw_cur_tick();
#ifdef ACE_JOINT_PREFILL
    if (joint_policy) {
        uint64_t kv_sum = 0;
        for (unsigned j = 0; j < c.b_dec; ++j) kv_sum += (uint64_t)c.input_kv[j] + 1;
        ace_joint_window_t w = {c.chunk_m, c.pos_offset, c.p_end - c.p_begin, c.d_end,
                                c.b_dec, kv_sum, (uint32_t)c.phase_mode};
        if (ace_joint_select(&c.joint, joint_policy, w)) abort();
        unsigned k = c.joint.selected.kernel;
        c.tp16 = ace_joint_table(k, 16);
        c.tp32 = ace_joint_table(k, 32);
        c.tp64 = ace_joint_table(k, 64);
        mode = c.joint.selected.mode == ACE_EXEC_SERIAL ? "serial" : "cross";
        c.phase_mode = c.joint.selected.mode == ACE_EXEC_CROSS_GATED;
        c.joint.selector_ticks = tdiff(c.roi_t0_tick, ace_hw_cur_tick());
    }
#endif
#ifdef ACE_CORUN_PREFILL
    unsigned corun_host_k_ovlp = 0u;
    if (corun_policy) {
        uint64_t kv_sum = 0;
        for (unsigned j = 0; j < c.b_dec; ++j) kv_sum += (uint64_t)c.input_kv[j] + 1;
        ace_corun_window_t w = {c.chunk_m, c.pos_offset, c.p_end - c.p_begin, c.d_end,
                                c.b_dec, kv_sum, (uint32_t)c.phase_mode};
        if (ace_corun_select(&c.corun, corun_policy, w)) abort();
        mode = c.corun.selected.mode == ACE_CORUN_MODE_SERIAL ? "serial" : "cross";
        c.phase_mode = (c.corun.selected.mode == ACE_CORUN_MODE_PIM_GATED) ? 1 : 0;
        if (c.corun.selected.mode == ACE_CORUN_MODE_HOST_GATED)
            corun_host_k_ovlp = c.corun.selected.k_ovlp;
        c.corun.selector_ticks = tdiff(c.roi_t0_tick, ace_hw_cur_tick());
    }
#endif
    if (!strcmp(mode, "prefill")) {
        for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) run_prefill_layer(&c, pl);
    } else if (!strcmp(mode, "decode")) {
        if (c.dec_alive) { dec_start(&c, &batch, 0, c.d_end, c.dec_batches); dec_wait(&c); }
        else {
            run_decode_range(&c, &batch, 0, c.d_end, c.dec_batches);
            c.c2_stream_pv_calls += batch.c2_stream_pv_calls;
            c.c2_nonstream_pv_calls += batch.c2_nonstream_pv_calls;
            c.c2_defer_pv_triggers += batch.c2_defer_pv_triggers;
            c.c2_defer_pv_cmds += batch.c2_defer_pv_cmds;
        }
    } else if (!strcmp(mode, "serial")) {
        if (c.dec_alive) { dec_start(&c, &batch, 0, c.d_end, c.dec_batches); dec_wait(&c); }
        else {
            run_decode_range(&c, &batch, 0, c.d_end, c.dec_batches);
            c.c2_stream_pv_calls += batch.c2_stream_pv_calls;
            c.c2_nonstream_pv_calls += batch.c2_nonstream_pv_calls;
            c.c2_defer_pv_triggers += batch.c2_defer_pv_triggers;
            c.c2_defer_pv_cmds += batch.c2_defer_pv_cmds;
        }
        for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) run_prefill_layer(&c, pl);
    } else if (!strcmp(mode, "cross")) {
        unsigned skew = 0;
#if ACE_LAYER_SKEW
        if (c.l > (unsigned)ACE_LAYER_SKEW) skew = (unsigned)ACE_LAYER_SKEW;
#endif
        if (c.dec_alive) {
            if (skew == 0) {
                int use_aw = (c.phase_mode == 2) ||
                             ((c.phase_mode == 1 || c.phase_mode == 3 || c.phase_mode == 4) &&
                              ace_phase_eligible(c.pos_offset, c.dec_batches));
                if (use_aw) {
                    gate_enabled = 1;
                    unsigned p_grp = 1u, f_grp = 1u;
#ifdef ACE_TENSOR_PARALLEL
#ifndef ACE_FFN_TENSOR_PARALLEL
#define ACE_FFN_TENSOR_PARALLEL ACE_TENSOR_PARALLEL
#endif
                    unsigned m_pad = padded_m(c.chunk_m);
                    p_grp = c.p_threads / ACE_TENSOR_PARALLEL;
                    f_grp = c.p_threads / ACE_FFN_TENSOR_PARALLEL;
                    if (p_grp > m_pad / 16u) p_grp = m_pad / 16u;
                    if (f_grp > m_pad / 16u) f_grp = m_pad / 16u;
#ifdef ACE_CORUN_PREFILL
                    if (corun_policy && c.corun.selected.kernel == ACE_CORUN_KERNEL_CORUN4) {
                        p_grp = 1u;
                        f_grp = 1u;
                    }
#endif
#endif
                    uint64_t kv_sum = 0ULL;
                    for (unsigned j = 0; j < c.b_dec; ++j) kv_sum += (uint64_t)(c.input_kv[j] + 1u);
                    uint32_t is_static = (c.phase_mode == 2) ? 1u : 0u;
                    uint32_t spin_lim  = (c.phase_mode == 2 || c.phase_mode == 4) ? 4096u : 65536u;
                    ace_phase_ctrl_init_ex(&c.pim_phase_ctrl, &c.cfg, c.chunk_m, c.pos_offset,
                                           p_grp, f_grp, c.p_end - c.p_begin,
                                           c.d_end * c.dec_batches, c.b_dec, kv_sum,
                                           0u, spin_lim, is_static);
                    c.pim_gate_active = 1;
                    c.pim_ctrl_initialized = 1;
                    batch.pim_phase_gate = &c.pim_phase_ctrl.gate;
                    batch.pim_phase_ctrl = &c.pim_phase_ctrl;
                    batch.c2_enable_defer_pv = (c.phase_mode == 3) ? 1u : 0u;
                }
                ace_ring_prefill_window(1);
                dec_start(&c, &batch, 0, c.d_end, c.dec_batches);
                int host_gated_joined = 0;
                for (unsigned pl = c.p_begin; pl < c.p_end; ++pl) {
#ifdef ACE_CORUN_PREFILL
                    if (corun_policy && corun_host_k_ovlp &&
                        (pl - c.p_begin) == corun_host_k_ovlp) {
                        if (c.pim_gate_active) {
                            ace_phase_ctrl_free(&c.pim_phase_ctrl);
                            c.pim_gate_active = 0;
                            batch.pim_phase_gate = NULL;
                            batch.pim_phase_ctrl = NULL;
                        }
                        ace_ring_prefill_window(0);
                        uint64_t hg0 = ace_hw_cur_tick();
                        dec_wait(&c);
                        c.corun.host_gate_wait_ticks += tdiff(hg0, ace_hw_cur_tick());
                        host_gated_joined = 1;
                    }
#endif
                    run_prefill_layer(&c, pl);
                }
                if (!host_gated_joined) {
                    if (c.pim_gate_active) {
                        ace_phase_ctrl_free(&c.pim_phase_ctrl);
                        c.pim_gate_active = 0;
                        batch.pim_phase_gate = NULL;
                        batch.pim_phase_ctrl = NULL;
                    }
                    ace_ring_prefill_window(0);
                    dec_wait(&c);
                }
            } else {
                int all_pool0 = 0;
#if ACE_COLORED_LAYERS
                all_pool0 = 1;
                for (unsigned pl = 0; pl < c.l; ++pl) {
                    unsigned bits = ace_replica_masks[pl];
                    unsigned pmask = (bits ? 3u : 0u) | (bits == 127u ? 0u : ace_layer_channels[pl]);
                    if (pmask != 3u) { all_pool0 = 0; break; }
                }
#endif
                if (all_pool0) {
                    /* Whole-layer Pool-1->Pool-0 replication: all Prefill layers
                     * read Pool 0 and run 100% disjoint with Pool-1 Decode! */
                    dec_start(&c, &batch, 0, skew, c.dec_batches);
                    dec_wait(&c);
                    ace_ring_prefill_window(1);
                    dec_start(&c, &batch, skew, c.l, c.dec_batches);
                    for (unsigned pl = 0; pl < c.l; ++pl) run_prefill_layer(&c, pl);
                    ace_ring_prefill_window(0);
                    dec_wait(&c);
                } else {
                    dec_start(&c, &batch, 0, skew, c.dec_batches);
                    dec_wait(&c);
                    ace_ring_prefill_window(1);
                    dec_start(&c, &batch, skew, c.l, c.dec_batches);
                    for (unsigned pl = 0; pl < c.l - skew; ++pl) run_prefill_layer(&c, pl);
                    ace_ring_prefill_window(0);
                    dec_wait(&c);
                    for (unsigned pl = c.l - skew; pl < c.l; ++pl) run_prefill_layer(&c, pl);
                }
            }
        }
    }
    uint64_t ovlp = ace_ring_read_prefill_overlap_ticks();
    ace_m5_work_end();

    if (c.pre_workers) {
        c.pre_active = 0;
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
        c.dec_quit = 1; pthread_cond_signal(&c.dec_cv);
        pthread_mutex_unlock(&c.dec_mu);
        pthread_join(c.dec_th, NULL);
    }

    /* Zero projections leave each distinct residual intact. Check it after
     * the ROI along with one KV append per request per layer. */
    const unsigned decoded = strcmp(mode, "prefill") ? slots : 0;
    const int prefilled = strcmp(mode, "decode") != 0;
    for (unsigned j = 0; j < slots; ++j) {
        if (decoded && c.dec[c.d_end % 2][(size_t)j * c.d] != 0.25f * (j + 1u)) abort();
        for (unsigned l = 0; l < c.l; ++l) {
            ace_pim_cache_t *p = c.cache + (size_t)j * c.l + l;
            unsigned expected = c.input_kv[j % c.b_dec] + (decoded && l < c.d_end);
            if (p->owner != (((uint64_t)(j + 1u) << 32) | l) || p->rows != expected)
                abort();
        }
    }
    if (p8) {
        uint64_t commands = decoded ? (uint64_t)c.d_end * (7u + 2u * hkv * decoded) : 0;
        if (c.dev.pending || c.dev.submitted != commands || c.dev.completed != commands ||
            c.dev.ring_submitted != commands || c.dev.ring_completed != commands) abort();
        for (unsigned l = 0; l < c.l; ++l) {
            unsigned n = (prefilled && l >= c.p_begin && l < c.p_end) ? c.chunk_m : 0;
            if (c.prefix[l].rows != (int)(c.pos_offset + n)) abort();
        }
        if (prefilled) {
            for (unsigned j = 0; j < c.chunk_m; ++j)
                if (c.pre[c.p_end % 2][(size_t)j * c.d] != 0.25f) abort();
        }
    }
    printf("ACE_TP_JSON {\"mode\":\"%s\",\"m\":%u,\"b\":%u,\"s_kv\":%u,\"pos_offset\":%u,"
           "\"p_threads\":%u,\"d_thread\":%d,\"attn_order\":\"%s\",\"dec_batches\":%u,"
           "\"phase_mode\":%d,\"gate_wait_us\":%.3f,"
           "\"independent_decode_requests\":%u,"
           "\"norm_us\":%.3f,\"qkv_us\":%.3f,\"attn_o_us\":%.3f,\"reduce_o_us\":%.3f,"
           "\"ffn_us\":%.3f,\"reduce_down_us\":%.3f,\"barrier_us\":%.3f,"
           "\"prefill_us\":%.3f,\"decode_us\":%.3f,\"prefill_ovlp_ticks\":%" PRIu64
           ",\"commands\":%" PRIu64 ",\"sink\":%.4f",
           mode, c.chunk_m, c.b_dec, c.s_kv, c.pos_offset, c.p_threads, c.d_thread, ao,
           c.dec_batches, c.phase_mode, c.gate_wait_ticks / 1e6, decoded,
           c.prof.norm_ticks / 1e6, c.prof.qkv_ticks / 1e6, c.prof.attn_o_ticks / 1e6,
           c.prof.reduce_o_ticks / 1e6, c.prof.ffn_ticks / 1e6, c.prof.reduce_down_ticks / 1e6,
           c.prof.barrier_wait_ticks / 1e6, c.prof.total_prefill_ticks / 1e6,
           c.prof.decode_ticks / 1e6, ovlp, c.dev.completed,
           (double)(c.pre[(prefilled ? c.p_end : c.p_begin) % 2][0] + c.dec[decoded ? c.d_end % 2 : 0][0]));
    if (p8) {
        printf(",\"p_begin\":%u,\"p_count\":%u,\"d_count\":%u,"
               "\"gate_enabled\":%d,\"valid\":%u,\"padded_m\":%u,\"input_kv\":[",
               c.p_begin, c.p_end - c.p_begin, c.d_end, gate_enabled, c.chunk_m, padded_m(c.chunk_m));
        for (unsigned j = 0; j < c.b_dec; ++j)
            printf("%s%u", j ? "," : "", c.input_kv[j]);
        putchar(']');
    }
#ifdef ACE_JOINT_PREFILL
    if (joint_policy) {
        c.joint.actual_mode = !strcmp(mode, "serial") ? ACE_EXEC_SERIAL :
                              gate_enabled ? ACE_EXEC_CROSS_GATED : ACE_EXEC_CROSS_IMMEDIATE;
        if (c.joint.actual_mode != c.joint.selected.mode ||
            c.joint.bound_layers != c.p_end - c.p_begin || !c.joint.decode_end_ticks) abort();
        printf(",\"joint\":");
        ace_joint_report(&c.joint);
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (corun_policy) {
        if (!strcmp(mode, "serial")) {
            c.corun.actual_mode = ACE_CORUN_MODE_SERIAL;
            c.corun.actual_k_ovlp = 0u;
        } else if (corun_host_k_ovlp) {
            c.corun.actual_mode = ACE_CORUN_MODE_HOST_GATED;
            c.corun.actual_k_ovlp = corun_host_k_ovlp;
        } else {
            c.corun.actual_mode = gate_enabled ? ACE_CORUN_MODE_PIM_GATED : ACE_CORUN_MODE_IMMEDIATE;
            c.corun.actual_k_ovlp = c.p_end - c.p_begin;
        }
        if (c.corun.actual_mode != c.corun.selected.mode ||
            c.corun.actual_k_ovlp != c.corun.selected.k_ovlp ||
            c.corun.bound_layers != c.p_end - c.p_begin ||
            c.corun.corun4_layers + c.corun.solo8_layers != c.p_end - c.p_begin ||
            !c.corun.decode_end_ticks) abort();
        printf(",\"corun\":");
        ace_corun_report(&c.corun);
    }
#endif
    if (use_profile_selector) {
        printf(",\"profile_decision\":{\"selected_mode\":%u,\"fallback_reason\":%u,"
               "\"pred_serial_us\":%.3f,\"pred_basic_us\":%.3f,\"pred_aware_us\":%.3f}",
               prof_sel_mode, prof_fb_reason, prof_pred_ser, prof_pred_bas, prof_pred_awr);
    }
    printf(",\"c2\":{\"stream_pv\":%u,\"nonstream_pv\":%u,\"defer_triggers\":%u,\"defer_cmds\":%u}",
           c.c2_stream_pv_calls, c.c2_nonstream_pv_calls,
           c.c2_defer_pv_triggers, c.c2_defer_pv_cmds);
    if (c.tr_p_cnt) {
        printf(",\"p_layers_us\":[");
        for (unsigned i = 0; i < c.tr_p_cnt; ++i) {
            printf("%s[%.3f,%.3f,%.3f,%.3f]", i ? "," : "",
                   tdiff(c.roi_t0_tick, c.tr_p_start[i]) / 1e6,
                   tdiff(c.roi_t0_tick, c.tr_p_qkv_end[i]) / 1e6,
                   tdiff(c.roi_t0_tick, c.tr_p_attn_end[i]) / 1e6,
                   tdiff(c.roi_t0_tick, c.tr_p_end[i]) / 1e6);
        }
        putchar(']');
    }
    if (c.pim_ctrl_initialized) {
        const ace_phase_ctrl_t *pc = &c.pim_phase_ctrl;
        printf(",\"p8_ctrl\":{\"static\":%u,\"init_tp_us\":%.3f,\"init_td_us\":%.3f,"
               "\"final_p_bud_us\":%.3f,\"final_tot_bud_us\":%.3f,\"final_d_cap_us\":%.3f,"
               "\"wait_tot_us\":%.3f,\"hold_entries\":%u,"
               "\"rel\":{\"cold_free\":%u,\"attn_open\":%u,\"aux_open\":%u,"
               "\"layer_bud\":%u,\"total_bud\":%u,\"recomp_p\":%u,\"recomp_d\":%u,\"final\":%u},"
               "\"p_bud_us\":[",
               pc->static_mode, pc->init_est_tp_ticks / 1e6, pc->init_est_td_ticks / 1e6,
               pc->static_mode ? -1.0 : pc->layer_hold_budget_ticks / 1e6,
               pc->static_mode ? -1.0 : pc->total_hold_budget_ticks / 1e6,
               (pc->dec_total_budget_cap == UINT64_MAX) ? -1.0 : pc->dec_total_budget_cap / 1e6,
               pc->total_wait_used_ticks / 1e6, pc->gate_hold_entries,
               pc->rel_cold_free, pc->rel_attn_open, pc->rel_aux_open,
               pc->rel_layer_budget, pc->rel_total_budget,
               pc->rel_recompute_free_p, pc->rel_recompute_free_d, pc->rel_final_layer);
        for (unsigned i = 0; i < pc->p_trace_count && i < ACE_PHASE_TRACE_MAX; ++i)
            printf("%s%.3f", i ? "," : "", pc->static_mode ? -1.0 : pc->p_layer_budget_snap[i] / 1e6);
        printf("],\"d_layers_us\":[");
        for (unsigned i = 0; i < pc->d_trace_count && i < ACE_PHASE_TRACE_MAX; ++i)
            printf("%s[%.3f,%.3f,%.3f]", i ? "," : "",
                   tdiff(c.roi_t0_tick, pc->d_layer_start_ts[i]) / 1e6,
                   tdiff(c.roi_t0_tick, pc->d_layer_end_ts[i]) / 1e6,
                   pc->d_layer_wait_ticks[i] / 1e6);
        printf("]}");
    }
    puts("}");
    fflush(stdout);
    return 0;
}
