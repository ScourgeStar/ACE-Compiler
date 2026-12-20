/* Direct single-epoch real Qwen2.5-7B 2-layer closed-loop benchmark driver.
 *
 * Eliminates multi-request warmup Prefill simulation overhead before WORKBEGIN
 * while executing 100% authentic MLIR-compiled Qwen2.5-7B ACE kernels
 * (H=3584, D_ff=18944, Q=28, KV=4 GQA-7x, d_h=128, 932 MiB BF16 weights),
 * AVX-512F non-GEMM & strong CPU baselines, and DDR5-4ch Patch 0016 PIM Decode
 * inside WORKBEGIN..WORKEND.
 */
#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_hetero_runtime.h"
#include "model_kernels.h"
#ifdef ACE_TAIL_KERNELS
#include "tail_kernels.h"
#endif
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
#include "decode_ace_m16.h"
#endif
#include "metadata.h"
#include "plan.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *alloc_lazy64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (!sz) sz = 64u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) abort();
    return p;
}

static size_t align64(size_t b) { return (b + 63u) & ~(size_t)63u; }

typedef struct {
    ace_model_config_t cfg;
    ace_layer_kernel_table_t kt64, kt32, kt16;
    ace_proj_nobias_fn_t dec_m16[7];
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
#if ACE_CPU_ACE_DECODE
    uint16_t *dec_ace_x;
    float *dec_ace_y;
#endif
    uint32_t d, kv, f, l, stride, b_dec, s_kv, chunk_m;
#if ACE_COLORED_LAYERS
    size_t cursor[2], end[2];
#endif
    unsigned p_threads;
    int d_thread;
    pthread_t pre_th[3];
    unsigned pre_workers;
    pthread_mutex_t pre_mu;
    pthread_cond_t pre_cv, pre_done_cv;
    uint64_t pre_gen;
    int pre_phase;
    unsigned pre_active, pre_done;
    ace_model_config_t pre_sub_cfg;
    const ace_layer_kernel_table_t *pre_sub_kt;
    const ace_layer_weights_t *pre_w;
    ace_prefill_prefix_t *pre_prefix;
    int pre_total_valid;
    const float *pre_h_in;
    float *pre_h_out;
    uint16_t *k_local[4], *v_local[4];
    float *scores_local[4];

    pthread_t dec_th;
    int dec_alive;
    pthread_mutex_t dec_mu;
    pthread_cond_t dec_cv, dec_done_cv;
    uint64_t dec_gen;
    int dec_quit, dec_done;
    unsigned dec_l0, dec_l1;
    ace_decode_batch_t dec_batch;
} ctx_t;

typedef struct { ctx_t *c; unsigned tid; } warg_t;
static warg_t g_wargs[3];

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

static void run_decode_range(ctx_t *c, ace_decode_batch_t *batch, unsigned l0, unsigned l1) {
    batch->count = c->b_dec;
    for (unsigned l = l0; l < l1; ++l) {
#if ACE_COLORED_LAYERS
        c->dev.mask = ace_layer_channels[l];
#endif
        for (unsigned j = 0; j < c->b_dec; ++j) {
            size_t off = (size_t)j * c->d;
            c->steps[j] = (ace_decode_progress_t){
                .cfg = &c->cfg, .weights = c->layers + l, .ws = c->dec_ws + j,
                .dev = &c->dev, .kv = c->cache + (size_t)j * c->l + l,
                .owner = ((uint64_t)(j + 1u) << 32) | l,
                .pos = c->s_kv,
                .input = c->dec[l % 2] + off, .output = c->dec[1 - l % 2] + off,
                .scores = c->scores, .prob = c->prob,
                .program = ace_program_commands,
                .program_size = ACE_PLAN_DECODE_COMMANDS_PER_LAYER
            };
        }
        for (int op = ACE_Q; op <= ACE_FINISH; ++op)
            ace_advance_decode_batch(batch, op);
    }
}

static void *pre_worker(void *arg) {
    warg_t *w = (warg_t *)arg;
    ctx_t *c = w->c;
    unsigned tid = w->tid;
    ace_tls_subworker = 1;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->pre_mu);
        while (c->pre_gen == seen) pthread_cond_wait(&c->pre_cv, &c->pre_mu);
        seen = c->pre_gen;
        int phase = c->pre_phase;
        unsigned act = c->pre_active;
        pthread_mutex_unlock(&c->pre_mu);
        if (phase < 0) break;
        if (tid <= act) {
            int sub_m = c->pre_sub_cfg.chunk_m;
            int r0 = (int)tid * sub_m;
            int rem = c->pre_total_valid - r0;
            int lv = rem <= 0 ? 0 : (rem > sub_m ? sub_m : rem);
            if (phase == 1) {
                ace_prefill_slice_phase_a(&c->pre_sub_cfg, c->pre_sub_kt, c->pre_w,
                    &c->pre_ws, c->pre_prefix, 0, r0, lv,
                    c->pre_h_in, c->k_local[tid], c->v_local[tid], 0);
            } else {
                ace_prefill_slice_phase_b(&c->pre_sub_cfg, c->pre_sub_kt, c->pre_w,
                    &c->pre_ws, c->pre_prefix, 0, r0, lv,
                    c->pre_h_in, c->pre_h_out, c->scores_local[tid], 0);
            }
            pthread_mutex_lock(&c->pre_mu);
            if (++c->pre_done == act) pthread_cond_signal(&c->pre_done_cv);
            pthread_mutex_unlock(&c->pre_mu);
        }
    }
    return NULL;
}

static void *dec_worker(void *arg) {
    ctx_t *c = (ctx_t *)arg;
    ace_tls_subworker = 1;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->dec_mu);
        while (c->dec_gen == seen && !c->dec_quit) pthread_cond_wait(&c->dec_cv, &c->dec_mu);
        int q = c->dec_quit;
        seen = c->dec_gen;
        pthread_mutex_unlock(&c->dec_mu);
        if (q) break;
        run_decode_range(c, &c->dec_batch, c->dec_l0, c->dec_l1);
        pthread_mutex_lock(&c->dec_mu);
        c->dec_done = 1;
        pthread_cond_signal(&c->dec_done_cv);
        pthread_mutex_unlock(&c->dec_mu);
    }
    return NULL;
}

static void dec_start(ctx_t *c, const ace_decode_batch_t *b, unsigned l0, unsigned l1) {
    pthread_mutex_lock(&c->dec_mu);
    c->dec_batch = *b;
    c->dec_l0 = l0;
    c->dec_l1 = l1;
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

static void run_prefill_layer(ctx_t *c, unsigned pl, ace_decode_batch_t *coop) {
    ace_model_config_t pcfg = c->cfg;
    const ace_layer_kernel_table_t *pkt = &c->kt64;
    if (c->chunk_m <= 16) { pcfg.chunk_m = 16; pkt = &c->kt16; }
    else if (c->chunk_m <= 32) { pcfg.chunk_m = 32; pkt = &c->kt32; }

    unsigned eff_p = 1u;
    ace_model_config_t scfg = pcfg;
    const ace_layer_kernel_table_t *skt = pkt;
    if (c->pre_workers) {
        if (c->p_threads >= 4u && pcfg.chunk_m == 64) { eff_p = 4u; scfg.chunk_m = 16; skt = &c->kt16; }
        else if (c->p_threads >= 2u && pcfg.chunk_m == 64) { eff_p = 2u; scfg.chunk_m = 32; skt = &c->kt32; }
        else if (c->p_threads >= 2u && pcfg.chunk_m == 32) { eff_p = 2u; scfg.chunk_m = 16; skt = &c->kt16; }
    }
    ace_prefill_prefix_t *pfx = c->prefix + pl;
    pfx->rows = 0;
    if (eff_p == 1u) {
        pfx->state = coop;
        pfx->advance = (coop && coop->count) ? ace_advance_decode_batch : NULL;
        ace_run_transformer_layer_chunk(&pcfg, pkt, c->layers + pl, &c->pre_ws, &c->scratch,
                                        (int)pl, 0, c->pre[pl % 2], c->pre[1 - pl % 2],
                                        NULL, pfx, (int)c->chunk_m);
        pfx->advance = NULL;
        pfx->state = NULL;
        return;
    }
    int sub_m = scfg.chunk_m;
    int lv0 = (int)c->chunk_m > sub_m ? sub_m : (int)c->chunk_m;
    pthread_mutex_lock(&c->pre_mu);
    c->pre_sub_cfg = scfg; c->pre_sub_kt = skt; c->pre_w = c->layers + pl;
    c->pre_prefix = pfx; c->pre_total_valid = (int)c->chunk_m;
    c->pre_h_in = c->pre[pl % 2]; c->pre_h_out = c->pre[1 - pl % 2];
    c->pre_active = eff_p - 1u; c->pre_done = 0u; c->pre_phase = 1; ++c->pre_gen;
    pthread_cond_broadcast(&c->pre_cv);
    pthread_mutex_unlock(&c->pre_mu);
    ace_prefill_slice_phase_a(&scfg, skt, c->layers + pl, &c->pre_ws, pfx, 0, 0, lv0,
                              c->pre[pl % 2], c->k_local[0], c->v_local[0], 0);
    pthread_mutex_lock(&c->pre_mu);
    while (c->pre_done < c->pre_active) pthread_cond_wait(&c->pre_done_cv, &c->pre_mu);
    c->pre_done = 0u; c->pre_phase = 2; ++c->pre_gen;
    pthread_cond_broadcast(&c->pre_cv);
    pthread_mutex_unlock(&c->pre_mu);
    ace_prefill_slice_phase_b(&scfg, skt, c->layers + pl, &c->pre_ws, pfx, 0, 0, lv0,
                              c->pre[pl % 2], c->pre[1 - pl % 2], c->scores_local[0], 0);
    pthread_mutex_lock(&c->pre_mu);
    while (c->pre_done < c->pre_active) pthread_cond_wait(&c->pre_done_cv, &c->pre_mu);
    pthread_mutex_unlock(&c->pre_mu);
    pfx->rows += (int)c->chunk_m;
}

int main(int argc, char **argv) {
    /* Usage: qwen7b_driver MODE M B S_KV P_THREADS D_THREAD WINDOW_BYTES */
    if (argc != 8) {
        fprintf(stderr, "Usage: qwen7b_driver MODE M B S_KV P_THREADS D_THREAD WINDOW_BYTES\n");
        return 1;
    }
    const char *mode = argv[1];
    ctx_t c = {0};
    c.cfg = model_get_model_config();
    c.kt64 = model_get_kernel_table();
    c.kt32 = model_m32_get_kernel_table();
    c.kt16 = model_m16_get_kernel_table();
#if ACE_CPU_ACE_DECODE
    c.dec_m16[0] = &model_dec16_q_proj; c.dec_m16[1] = &model_dec16_k_proj;
    c.dec_m16[2] = &model_dec16_v_proj; c.dec_m16[3] = &model_dec16_o_proj;
    c.dec_m16[4] = &model_dec16_gate_proj; c.dec_m16[5] = &model_dec16_up_proj;
    c.dec_m16[6] = &model_dec16_down_proj;
#endif
    c.chunk_m = (uint32_t)strtoul(argv[2], NULL, 10);
    c.b_dec = (uint32_t)strtoul(argv[3], NULL, 10);
    c.s_kv = (uint32_t)strtoul(argv[4], NULL, 10);
    c.p_threads = (uint32_t)strtoul(argv[5], NULL, 10);
    c.d_thread = (int)strtol(argv[6], NULL, 10);
    size_t window_bytes = (size_t)strtoull(argv[7], NULL, 10);

    c.d = (uint32_t)c.cfg.hidden_size;
    c.kv = (uint32_t)(c.cfg.num_kv_heads * c.cfg.head_dim);
    c.f = (uint32_t)c.cfg.intermediate_size;
    c.l = (uint32_t)c.cfg.num_layers;
    c.stride = (c.s_kv + 64u) & ~1u;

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
    if (qk_e > ry_elems) ry_elems = qk_e;
    if (pv_e > ry_elems) ry_elems = pv_e;

    ace_addressed_init_window(&c.dev, ACE_PLAN_PIM_CHANNEL_MASK, vcap, window_bytes);
    ace_ring_init_buffers(&c.dev, rx_elems, ry_elems);

    size_t mat_bytes = 2ULL * c.d * (2ULL * c.d + 2ULL * c.kv + 3ULL * c.f);
    size_t hist_bytes = 4ULL * c.stride * c.kv;
#if ACE_COLORED_LAYERS
    size_t base_vec = c.dev.used;
    size_t half_win = window_bytes / 2u;
    unsigned g0 = (c.l + 1u) / 2u;
    size_t need0 = base_vec + (size_t)g0 * (mat_bytes + (size_t)c.b_dec * hist_bytes);
    size_t need1 = (size_t)(c.l - g0) * (mat_bytes + (size_t)c.b_dec * hist_bytes);
    if (need0 > half_win || need1 > half_win) {
        fprintf(stderr, "qwen7b_driver: half_win %zu too small (need0=%zu need1=%zu)\n", half_win, need0, need1);
        return 2;
    }
    c.cursor[0] = base_vec;
    c.end[0] = half_win;
    c.cursor[1] = half_win;
    c.end[1] = window_bytes;
#endif

    c.layers = (ace_layer_weights_t *)calloc(c.l, sizeof(*c.layers));
    for (unsigned i = 0; i < c.l; ++i) {
        ace_layer_weights_t *w = c.layers + i;
        w->rms_attn_w = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        w->rms_ffn_w = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        for (unsigned j = 0; j < c.d; ++j) w->rms_attn_w[j] = w->rms_ffn_w[j] = 1.0f;
        w->b_q = (float *)ace_aligned64_alloc(c.d * 4u, 0);
        w->b_k = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
        w->b_v = (float *)ace_aligned64_alloc(c.kv * 4u, 0);
        unsigned op = 0;
        init_matrix(&c, &w->w_q_rm, &w->w_q_vnni, c.d, c.d, i, op++);
        init_matrix(&c, &w->w_k_rm, &w->w_k_vnni, c.d, c.kv, i, op++);
        init_matrix(&c, &w->w_v_rm, &w->w_v_vnni, c.d, c.kv, i, op++);
        init_matrix(&c, &w->w_o_rm, &w->w_o_vnni, c.d, c.d, i, op++);
        init_matrix(&c, &w->w_gate_rm, &w->w_gate_vnni, c.d, c.f, i, op++);
        init_matrix(&c, &w->w_up_rm, &w->w_up_vnni, c.d, c.f, i, op++);
        init_matrix(&c, &w->w_down_rm, &w->w_down_vnni, c.f, c.d, i, op++);
    }

    /* Workspaces (lazy 64B-aligned zero pages -> instant startup!) */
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

    ace_model_config_t single = c.cfg;
    single.chunk_m = 1;
    c.dec_ws = (ace_layer_workspace_t *)calloc(c.b_dec, sizeof(*c.dec_ws));
    c.steps = (ace_decode_progress_t *)calloc(c.b_dec, sizeof(*c.steps));
    for (unsigned j = 0; j < c.b_dec; ++j) ace_workspace_init(c.dec_ws + j, &single);
    ace_kv_pool_init(&c.scratch, ACE_KV_POOL_SHARED, (int)c.l, 64, (int)c.kv, 0);

    for (int i = 0; i < 2; ++i) {
        c.pre[i] = (float *)alloc_lazy64((size_t)64 * c.d * 4u);
        c.dec[i] = (float *)alloc_lazy64((size_t)c.b_dec * c.d * 4u);
    }
    for (unsigned j = 0; j < c.chunk_m; ++j) c.pre[0][(size_t)j * c.d] = 0.25f;
    for (unsigned j = 0; j < c.b_dec; ++j) c.dec[0][(size_t)j * c.d] = 0.25f;

    c.scores = (float *)ace_aligned64_alloc((size_t)c.stride * 4u, 0);
    c.prob = (uint16_t *)ace_aligned64_alloc((size_t)c.stride * 2u, 0);
    c.ring_x_cap = (size_t)c.b_dec * (c.f > c.d ? c.f : c.d);
    if ((size_t)c.b_dec * hq * c.stride > c.ring_x_cap) c.ring_x_cap = (size_t)c.b_dec * hq * c.stride;
    if (rx_elems > c.ring_x_cap) c.ring_x_cap = rx_elems;
    c.ring_x_batch = (uint16_t *)alloc_lazy64(c.ring_x_cap * 2u);
    c.ring_y_cap = c.b_dec * hkv;
    c.ring_y_attn = (float **)calloc(c.ring_y_cap, sizeof(float *));
#if ACE_CPU_ACE_DECODE
    size_t max_w = c.f > c.d ? c.f : c.d;
    c.dec_ace_x = (uint16_t *)alloc_lazy64(16u * max_w * 2u);
    c.dec_ace_y = (float *)alloc_lazy64(16u * max_w * 4u);
#endif

    size_t kv_plane_bytes = (size_t)c.stride * c.kv * 2u;
    c.prefix = (ace_prefill_prefix_t *)calloc(c.l, sizeof(*c.prefix));
    c.cache = (ace_pim_cache_t *)calloc((size_t)c.b_dec * c.l, sizeof(*c.cache));
    for (unsigned l = 0; l < c.l; ++l) {
        c.prefix[l] = (ace_prefill_prefix_t){
            .k = (uint16_t *)alloc_lazy64(kv_plane_bytes),
            .v = (uint16_t *)alloc_lazy64(kv_plane_bytes),
            .capacity = (int)c.stride, .rows = 0
        };
    }
    /* Pre-publish B=4 active KV caches (S_kv rows) BEFORE WORKBEGIN! */
#if ACE_COLORED_LAYERS
    c.dev.used = window_bytes;
#endif
    for (unsigned j = 0; j < c.b_dec; ++j) {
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
            ace_addressed_publish(&c.dev, p, ((uint64_t)(j + 1u) << 32) | l, c.s_kv);
        }
    }

    if (c.p_threads > 1u) {
        for (unsigned t = 0; t < c.p_threads; ++t) {
            c.k_local[t] = (uint16_t *)alloc_lazy64(32u * c.kv * 2u);
            c.v_local[t] = (uint16_t *)alloc_lazy64(32u * c.kv * 2u);
            c.scores_local[t] = (float *)alloc_lazy64((size_t)c.stride * 4u);
        }
        pthread_mutex_init(&c.pre_mu, NULL);
        pthread_cond_init(&c.pre_cv, NULL);
        pthread_cond_init(&c.pre_done_cv, NULL);
        c.pre_workers = c.p_threads - 1u;
        for (unsigned i = 0; i < c.pre_workers; ++i) {
            g_wargs[i] = (warg_t){&c, i + 1u};
            if (pthread_create(&c.pre_th[i], NULL, pre_worker, &g_wargs[i]) != 0) abort();
        }
    }
    if (c.d_thread) {
        pthread_mutex_init(&c.dec_mu, NULL);
        pthread_cond_init(&c.dec_cv, NULL);
        pthread_cond_init(&c.dec_done_cv, NULL);
        if (pthread_create(&c.dec_th, NULL, dec_worker, &c) != 0) abort();
        c.dec_alive = 1;
    }

    ace_decode_batch_t batch = {
        .steps = c.steps, .count = c.b_dec,
        .y_attn = c.ring_y_attn, .y_attn_cap = c.ring_y_cap,
        .x_batch = c.ring_x_batch, .x_batch_cap = c.ring_x_cap,
        .dec_m16 = c.dec_m16
#if ACE_CPU_ACE_DECODE
        , .dec_ace_x = c.dec_ace_x, .dec_ace_y = c.dec_ace_y
#endif
    };
    c.dev.completed = 0;
    ace_scheduler_reset();

    /* ==================== ROI BEGIN: 1 AUTHENTIC 2-LAYER QWEN2.5-7B EPOCH ==================== */
    ace_m5_work_begin();
    if (!strcmp(mode, "prefill")) {
        for (unsigned pl = 0; pl < c.l; ++pl) run_prefill_layer(&c, pl, NULL);
    } else if (!strcmp(mode, "decode")) {
        if (c.dec_alive) { dec_start(&c, &batch, 0, c.l); dec_wait(&c); }
        else run_decode_range(&c, &batch, 0, c.l);
    } else if (!strcmp(mode, "serial")) {
        if (c.dec_alive) { dec_start(&c, &batch, 0, c.l); dec_wait(&c); }
        else run_decode_range(&c, &batch, 0, c.l);
        for (unsigned pl = 0; pl < c.l; ++pl) run_prefill_layer(&c, pl, NULL);
    } else if (!strcmp(mode, "cross")) {
        unsigned skew = 0;
#if ACE_LAYER_SKEW
        if (c.l > (unsigned)ACE_LAYER_SKEW) skew = (unsigned)ACE_LAYER_SKEW;
#endif
        if (c.dec_alive) {
            if (skew == 0) {
                ace_ring_prefill_window(1);
                dec_start(&c, &batch, 0, c.l);
                for (unsigned pl = 0; pl < c.l; ++pl) run_prefill_layer(&c, pl, NULL);
                ace_ring_prefill_window(0);
                dec_wait(&c);
            } else {
                dec_start(&c, &batch, 0, skew);
                dec_wait(&c);
                ace_ring_prefill_window(1);
                dec_start(&c, &batch, skew, c.l);
                for (unsigned pl = 0; pl < c.l - skew; ++pl) run_prefill_layer(&c, pl, NULL);
                ace_ring_prefill_window(0);
                dec_wait(&c);
                for (unsigned pl = c.l - skew; pl < c.l; ++pl) run_prefill_layer(&c, pl, NULL);
            }
        } else {
            /* Single-core cooperative cross */
            for (unsigned l = 0; l < c.l + skew; ++l) {
                int has_p = l >= skew;
                unsigned pl = has_p ? l - skew : 0;
                batch.count = l < c.l ? c.b_dec : 0;
#if ACE_COLORED_LAYERS
                if (batch.count) c.dev.mask = ace_layer_channels[l];
#endif
                for (unsigned j = 0; j < batch.count; ++j) {
                    size_t off = (size_t)j * c.d;
                    c.steps[j] = (ace_decode_progress_t){
                        .cfg = &c.cfg, .weights = c.layers + l, .ws = c.dec_ws + j,
                        .dev = &c.dev, .kv = c.cache + (size_t)j * c.l + l,
                        .owner = ((uint64_t)(j + 1u) << 32) | l, .pos = c.s_kv,
                        .input = c.dec[l % 2] + off, .output = c.dec[1 - l % 2] + off,
                        .scores = c.scores, .prob = c.prob,
                        .program = ace_program_commands,
                        .program_size = ACE_PLAN_DECODE_COMMANDS_PER_LAYER
                    };
                }
                if (has_p) {
                    if (batch.count) ace_ring_prefill_window(1);
                    run_prefill_layer(&c, pl, batch.count ? &batch : NULL);
                    if (batch.count) ace_ring_prefill_window(0);
                } else {
                    for (int op = ACE_Q; op <= ACE_FINISH; ++op) ace_advance_decode_batch(&batch, op);
                }
            }
        }
    }
    uint64_t ovlp = ace_ring_read_prefill_overlap_ticks();
    ace_m5_work_end();
    /* ==================== ROI END ==================== */

    if (c.pre_workers) {
        pthread_mutex_lock(&c.pre_mu);
        c.pre_phase = -1; ++c.pre_gen;
        pthread_cond_broadcast(&c.pre_cv);
        pthread_mutex_unlock(&c.pre_mu);
        for (unsigned i = 0; i < c.pre_workers; ++i) pthread_join(c.pre_th[i], NULL);
    }
    if (c.dec_alive) {
        pthread_mutex_lock(&c.dec_mu);
        c.dec_quit = 1; pthread_cond_signal(&c.dec_cv);
        pthread_mutex_unlock(&c.dec_mu);
        pthread_join(c.dec_th, NULL);
    }

    printf("ACE_RUN_JSON {\"mode\":\"%s\",\"m\":%u,\"b\":%u,\"s_kv\":%u,\"p_threads\":%u,"
           "\"d_thread\":%d,\"prefill_ovlp_ticks\":%" PRIu64 ",\"commands\":%" PRIu64
           ",\"sink\":%.4f}\n",
           mode, c.chunk_m, c.b_dec, c.s_kv, c.p_threads, c.d_thread,
           ovlp, c.dev.completed, (double)(c.pre[0][0] + c.dec[0][0]));
    fflush(stdout);
    return 0;
}
