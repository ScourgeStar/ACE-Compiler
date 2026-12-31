#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_inference.h"
#if defined(__x86_64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("pause")
#elif defined(__aarch64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define ACE_CPU_PAUSE() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif
#include "ace/Runtime/ace_phase.h"
#include "ace/Runtime/ace_tensor.h"
#ifdef ACE_JOINT_PREFILL
#include "ace/Runtime/ace_joint_dispatch.h"
_Static_assert(sizeof(ace_joint_record_t) <= 160, "adjust joint_trace host estimate");
static uint64_t joint_tick(void) {
#ifdef ACE_GEM5_DOORBELL
    return ace_hw_cur_tick();
#else
    return 0;
#endif
}
#endif
#ifdef ACE_CORUN_PREFILL
#include "ace/Runtime/ace_corun_dispatch.h"
_Static_assert(sizeof(ace_corun_record_t) <= 192, "adjust joint_trace host estimate");
static uint64_t corun_tick(void) {
#ifdef ACE_GEM5_DOORBELL
    return ace_hw_cur_tick();
#else
    return 0;
#endif
}
#endif

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ACE_BARRIER_SPIN_LIMIT 8192u

unsigned ace_prefill_threads = 1u;
enum ace_attention_order ace_attention_order = ACE_ATTN_FUSED;
int ace_decode_thread = 0;
int ace_fast_zero_weights = 0;
uint64_t ace_tpot_slo_ns = 0;
uint64_t ace_ttft_slo_ns = 0;
uint32_t ace_slice_coarse = 0;
int ace_pim_phase_aware = 0;
enum ace_scheduler_policy ace_scheduler_policy = ACE_SCHED_CADENCE;
uint32_t ace_scheduler_perm_shift = 2u;

#define NONE ACE_QUEUE_NONE
#define MAX_PREFILL_THREADS 8u
#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "ACE inference: %s (line %d)\n", #expr, __LINE__); \
    return -1; } } while (0)

/* All mutable state belongs to one execution. There is one workspace for
 * each live stage and a separate pair of K/V histories per slot and layer. */
typedef struct {
    const ace_program_t *program;
    const ace_batch_t *batch;
    ace_result_t *result;
    ace_queue_t queue;
    ace_graph_t graph;
    ace_pim_device_t device;
    ace_layer_weights_t *layers;
    ace_layer_workspace_t pre_ws, *dec_ws;
    ace_decode_progress_t *steps;
    uint32_t *next_tokens;
    ace_kv_pool_t scratch;
    ace_prefill_prefix_t *prefix;
    ace_pim_cache_t *cache;
    uint16_t *embedding, *lm_head;
    float *gamma, *pre[2], *dec[2], *scores;
    uint16_t *prob, *normalized;
    uint32_t d, kv, f, l, m, stride;
    size_t arena_size;
#if ACE_COLORED_LAYERS
    size_t cursor[2], end[2];
#endif
#if ACE_ASYNC_RING
    uint16_t *ring_x_batch;
    size_t ring_x_batch_cap;
    float **ring_y_attn;
    unsigned ring_y_attn_cap;
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
    uint16_t *dec_ace_x;
    float *dec_ace_y;
#endif
#endif
    size_t replica_bytes;
    /* P3 multi-core persistent worker pools (only created if threads > 1 or decode_thread). */
    unsigned prefill_threads;
    int decode_thread_on;
    unsigned pre_worker_count;
    pthread_t pre_threads[MAX_PREFILL_THREADS-1];
    pthread_mutex_t pre_mu;
    pthread_cond_t pre_cv, pre_done_cv;
    uint64_t pre_gen_seq;
    _Alignas(64) _Atomic uint64_t pre_state_a; /* (gen<<16) | ((u8)phase<<8) | active */
    _Alignas(64) _Atomic unsigned pre_done_a;
    _Alignas(64) _Atomic unsigned pre_workers_sleeping;
    _Alignas(64) _Atomic int pre_main_sleeping;
    _Alignas(64) _Atomic unsigned pre_ready_a;
    _Alignas(64) _Atomic unsigned dec_ready_a;
    _Alignas(64) _Atomic int dec_done_a;
    unsigned pre_active;
    ace_model_config_t pre_sub_cfg;
    const ace_layer_kernel_table_t *pre_sub_kt;
    const ace_layer_weights_t *pre_w;
    ace_prefill_prefix_t *pre_prefix;
    int pre_pos_offset, pre_total_valid;
    const float *pre_h_in;
    float *pre_h_out;
    uint16_t *pre_k_local[MAX_PREFILL_THREADS], *pre_v_local[MAX_PREFILL_THREADS];
    float *pre_scores_local[MAX_PREFILL_THREADS];
#ifdef ACE_TENSOR_PARALLEL
    ace_tensor_job_t tensor;
#ifdef ACE_PAIRED_GQA_TP8
    _Alignas(64) volatile unsigned tp8_sync[4];
    _Alignas(64) volatile unsigned dyn_gu_cursor[8];
    _Alignas(64) volatile unsigned dyn_gu_done[8];
#endif
    float *partial;
#endif

    int dec_worker_alive;
    pthread_t dec_thread;
    pthread_mutex_t dec_mu;
    pthread_cond_t dec_cv, dec_done_cv;
    uint64_t dec_gen;
    int dec_quit, dec_done, dec_status;
    const uint32_t *dec_decoders;
    unsigned dec_count, dec_l_begin, dec_l_end;
    ace_decode_batch_t dec_batch;
    uint64_t dec_in_flight;
    _Alignas(64) ace_phase_ctrl_t pim_phase_ctrl;
    int pim_gate_active;
    int pre_is_last_layer;
#ifdef ACE_JOINT_PREFILL
    ace_joint_record_t joint;
    uint64_t joint_start;
#endif
#ifdef ACE_CORUN_PREFILL
    ace_corun_record_t corun;
    uint64_t corun_start;
#endif
} session_t;

typedef struct {
    session_t *s;
    unsigned tid;
} pre_worker_arg_t;
static pre_worker_arg_t g_pre_args[MAX_PREFILL_THREADS-1];

/* Fault 64 contiguous 4 KiB stack pages (8 full sweeps of all 8 L2 page colors
 * for a 512 KiB 16-way L2) sequentially per worker before ROI entry. */
static __attribute__((noinline)) void ace_prefault_stack_256k(void) {
    volatile unsigned char frame[256u * 1024u];
    for (size_t off = 0; off < sizeof(frame); off += 4096u)
        frame[off] = (unsigned char)(off >> 12);
}

static void *allocate(size_t elements, size_t bytes) {
    return ace_aligned64_alloc(elements * bytes, 0);
}

static uint64_t owner(const session_t *s, unsigned index, unsigned layer) {
    return ((uint64_t)s->batch->requests[index].id << 32) | layer;
}

static size_t cache_index(const session_t *s, unsigned i, unsigned l) {
    return (size_t)s->queue.items[i].slot * s->l + l;
}

/* The FIFO admits at most one unfinished prompt. After publication only
 * the per-slot PIM cache is live, even if decoding spans many epochs. */
static size_t prefix_count(const session_t *s) {
#if ACE_COMPACT_PREFIX
    return s->l;
#else
    return (size_t)s->batch->slots*s->l;
#endif
}

static ace_prefill_prefix_t *prefix_for(session_t *s, unsigned i, unsigned l) {
#if ACE_COMPACT_PREFIX
    (void)i;
    return s->prefix+l;
#else
    return s->prefix+cache_index(s,i,l);
#endif
}

static ace_graph_slot_t *tracker(session_t *s, unsigned i) {
    return &s->graph.slots[s->queue.items[i].slot];
}

static size_t align64(size_t bytes) {
    return (bytes + 63) & ~(size_t)63;
}

static unsigned vector_capacity(const session_t *s) {
    unsigned n = s->f > s->d ? s->f : s->d;
    return s->stride > n ? s->stride : n;
}

#if ACE_ASYNC_RING
static size_t ring_x_elems(const session_t *s) {
    unsigned g = (unsigned)(s->program->cfg.num_q_heads / s->program->cfg.num_kv_heads);
    unsigned lanes = s->batch->decode_batch ? s->batch->decode_batch : 1u;
    unsigned m = lanes > g ? lanes : g;
    return (size_t)m * vector_capacity(s);
}

static size_t ring_y_elems(const session_t *s) {
    unsigned lanes = s->batch->decode_batch ? s->batch->decode_batch : 1u;
    unsigned hq = (unsigned)s->program->cfg.num_q_heads;
    unsigned hkv = (unsigned)s->program->cfg.num_kv_heads;
    unsigned dh = (unsigned)s->program->cfg.head_dim;
    unsigned g = hq / hkv;
    size_t qkv = (((size_t)lanes * s->d + 15u) / 16u) * 16u +
                 2u * ((((size_t)lanes * s->kv + 15u) / 16u) * 16u);
    size_t gu = 2u * ((((size_t)lanes * s->f + 15u) / 16u) * 16u);
    size_t qk = (size_t)lanes * hkv * ((((size_t)g * s->stride + 15u) / 16u) * 16u);
    size_t pv = (size_t)lanes * hkv * ((((size_t)g * dh + 15u) / 16u) * 16u);
    size_t need = qkv;
    if (gu > need) need = gu;
    if (qk + pv > need) need = qk + pv;
#if ACE_PIM_LM_HEAD
    size_t logits = (size_t)lanes * s->program->vocab_size;
    if (logits > need) need = logits;
#endif
    return need ? need : 64u;
}
#endif

static int validate_shape(session_t *s) {
    const ace_program_t *p = s->program;
    const ace_model_config_t *c = &p->cfg;
    const ace_batch_t *b = s->batch;
    REQUIRE(b->slots && b->slots <= 65536 && b->decode_batch <= b->slots);
    REQUIRE(b->capacity && !(b->capacity % 2) && b->capacity <= INT32_MAX &&
            b->capacity - 1 <= p->max_positions && p->vocab_size);
    REQUIRE(p->pipeline_mode == ACE_PIPE_CROSS_REQUEST && p->staged);
#ifdef ACE_JOINT_PREFILL
    REQUIRE(p->joint_policy || !p->decode_budget_us);
    if (p->joint_policy) {
        REQUIRE(p->joint_policy <= ACE_JOINT_TFP_ONLY && !b->serial && ace_decode_thread &&
                ace_prefill_threads == 8 && ace_attention_order == ACE_ATTN_FUSED &&
                !ace_pim_phase_aware && !ace_tpot_slo_ns && !ace_ttft_slo_ns &&
                !ace_slice_coarse && ace_scheduler_policy == ACE_SCHED_CADENCE);
    }
#endif
#ifdef ACE_CORUN_PREFILL
    REQUIRE(p->corun_policy || !p->decode_budget_us);
    if (p->corun_policy) {
        REQUIRE(p->corun_policy <= ACE_CORUN_FIXED_SOLO8 && !b->serial && ace_decode_thread &&
                ace_prefill_threads == 8 && ace_attention_order == ACE_ATTN_FUSED &&
                !ace_pim_phase_aware && !ace_tpot_slo_ns && !ace_ttft_slo_ns &&
                !ace_slice_coarse && ace_scheduler_policy == ACE_SCHED_CADENCE);
    }
#endif
#if ACE_ASYNC_RING && defined(ACE_TENSOR_PARALLEL) && ACE_PANEL_WEIGHTS && !ACE_COLORED_LAYERS && !ACE_CPU_ONLY
    REQUIRE(!ace_pim_phase_aware || (ace_decode_thread && b->serial != 1));
#else
    REQUIRE(!ace_pim_phase_aware);
#endif
#if ACE_PANEL_WEIGHTS
    REQUIRE(p->prefill_mask == 15 && p->pim_mask == 15);
#else
    REQUIRE(p->prefill_mask == 3 && p->pim_mask == 12);
#endif
#ifdef ACE_PLACEMENT_LAYERS
    REQUIRE(c->num_layers == ACE_PLACEMENT_LAYERS);
#endif
    REQUIRE(c->num_layers > 0 && c->chunk_m == 64 && c->num_q_heads > 0 &&
            c->num_kv_heads > 0 && c->num_q_heads % c->num_kv_heads == 0 &&
            c->head_dim > 0 && c->head_dim % 2 == 0 &&
            c->hidden_size > 0 && c->hidden_size == (int64_t)c->num_q_heads*c->head_dim &&
            c->intermediate_size > 0 && p->commands &&
            p->command_count == 7 + 2u*c->num_q_heads);
    s->d = c->hidden_size;
    s->kv = c->num_kv_heads*c->head_dim;
    s->f = c->intermediate_size;
    s->l = c->num_layers;
    REQUIRE(p->prefill_slice_layers <= s->l);
    s->m = c->chunk_m;
    s->stride = b->capacity;
    REQUIRE(!(s->d % 32 || s->kv % 32 || s->f % 32));
    unsigned threads = ace_prefill_threads;
    REQUIRE(threads && threads <= MAX_PREFILL_THREADS && !(threads & (threads - 1)));
#ifdef ACE_TENSOR_PARALLEL
#ifndef ACE_FFN_TENSOR_PARALLEL
#define ACE_FFN_TENSOR_PARALLEL ACE_TENSOR_PARALLEL
#endif
    const unsigned tp = ACE_TENSOR_PARALLEL;
    const unsigned ffn_tp = ACE_FFN_TENSOR_PARALLEL;
#ifdef ACE_PAIRED_GQA_TP8
    REQUIRE(tp == 8 && ffn_tp == 8 && threads == 8 && c->num_kv_heads == 4);
    REQUIRE(s->f >= s->d && !(s->f % (8*64)));
#else
    REQUIRE((tp == 2 || tp == 4) && !(threads % tp) && !(c->num_kv_heads % tp));
#endif
    REQUIRE((ffn_tp == 2 || ffn_tp == 4 || ffn_tp == 8) && ffn_tp >= tp &&
            !(ffn_tp % tp) && !(threads % ffn_tp));
    REQUIRE(!(s->d % (32*tp) || s->kv % (32*tp) || s->f % (32*ffn_tp)));
    REQUIRE(p->tensor_m16 && p->tensor_m32 && p->tensor_m64);
    REQUIRE(ace_attention_order == ACE_ATTN_FUSED);
#else
    REQUIRE(threads <= 4);
    REQUIRE(ace_attention_order == ACE_ATTN_FUSED ||
            (threads > 1 && p->kernels_m16.o_proj_res && p->kernels_m32.o_proj_res));
#endif
    /* Bound the products before multiplying by layer or slot counts. */
    const size_t window = b->window_bytes ? b->window_bytes : (64u << 20);
    const size_t v = vector_capacity(s);
    REQUIRE(window <= ACE_MAX_OPERAND_BYTES && window % 4096 == 0);
    size_t widths = 2ULL*s->d + 2ULL*s->kv + 3ULL*s->f;
    REQUIRE(widths <= window / 2 / s->d);
    size_t matrices = 2ULL*s->d*widths;
    size_t history = 4ULL*s->stride*s->kv;
    REQUIRE(matrices <= window / s->l && history <= window / s->l / b->slots);
    size_t base_vec = align64(v*2) + align64(v*4);
#if ACE_ASYNC_RING
    base_vec += align64(ring_x_elems(s)*2) + align64(ring_y_elems(s)*4);
#endif
    s->arena_size = base_vec + s->l*(matrices + b->slots*history);
#if ACE_PIM_LM_HEAD
    REQUIRE(ACE_ASYNC_RING && p->pim_mask == 15 && !(p->vocab_size % 32));
    REQUIRE(p->vocab_size <= window / 2 / s->d);
    s->arena_size += 2ULL * s->d * p->vocab_size;
#endif
#if ACE_COLORED_LAYERS
#ifndef ACE_GROUP_SIZE
#define ACE_GROUP_SIZE 1
#endif
#ifndef ACE_GROUP0_LAYERS
#define ACE_GROUP0_LAYERS ((s->l + 1u) / 2u)
#endif
    s->cursor[0] = base_vec;
    s->end[0] = s->cursor[0] + (size_t)ACE_GROUP0_LAYERS * (matrices + b->slots*history);
    s->cursor[1] = (s->end[0]+4095) & ~(size_t)4095;
    s->arena_size += s->cursor[1] - s->end[0];
    s->end[1] = s->arena_size;
#endif
    REQUIRE(s->arena_size <= window);
    return ace_graph_init(&s->graph,p->graph,b->slots,s->l,c->num_q_heads,s->m);
}

static int validate(session_t *s) {
    const ace_program_t *p = s->program;
    const ace_batch_t *b = s->batch;
    REQUIRE(b->count && b->requests && b->prompts && b->slots <= b->count);
    REQUIRE(validate_shape(s) == 0);
    REQUIRE(ace_queue_init_batch(&s->queue, b->requests, b->count, b->slots, s->m,
                                 b->decode_batch ? b->decode_batch : 1) == 0);
    REQUIRE(!ace_queue_set_prefill_slices(&s->queue, s->l, p->prefill_slice_layers));
    size_t slices = 1 + (s->l - 1) / s->queue.slice_layers;
    size_t max_epochs = 0, max_decodes = 0;
    for (unsigned i = 0; i < b->count; ++i) {
        const ace_queue_request_t *r = b->requests+i;
        uint64_t rows = (uint64_t)r->prompt_len + r->max_new_tokens - 1;
        REQUIRE(rows <= s->stride && rows <= p->max_positions && b->prompts[i] &&
                (r->eos_token == NONE || r->eos_token < p->vocab_size));
        for (unsigned j = 0; j < r->prompt_len; ++j)
            REQUIRE(b->prompts[i][j] < p->vocab_size);
        size_t chunks = 1 + (r->prompt_len-1)/s->m;
        REQUIRE(chunks <= (SIZE_MAX - max_epochs) / slices);
        max_epochs += chunks * slices;
        REQUIRE(r->max_new_tokens-1 <= SIZE_MAX - max_epochs);
        max_epochs += r->max_new_tokens - 1;
        max_decodes += r->max_new_tokens - 1;
    }
    ace_result_t *res = s->result;
    res->outputs = calloc(b->count, sizeof(*res->outputs));
    res->events = calloc(max_epochs, sizeof(*res->events));
    REQUIRE(res->outputs && res->events);
#ifdef ACE_JOINT_PREFILL
    if (p->joint_policy) {
        res->joint = calloc(max_epochs, sizeof(*res->joint));
        REQUIRE(res->joint);
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (p->corun_policy) {
        res->corun = calloc(max_epochs, sizeof(*res->corun));
        REQUIRE(res->corun);
    }
#endif
    if (max_decodes) {
        res->decode_indices = calloc(max_decodes, sizeof(*res->decode_indices));
        REQUIRE(res->decode_indices);
    }
    res->count = b->count;
    for (unsigned i = 0; i < b->count; ++i) {
        const unsigned g = b->requests[i].max_new_tokens;
        ace_output_t *o = res->outputs+i;
        o->tokens = calloc(g, sizeof(*o->tokens));
        REQUIRE(o->tokens);
        if (b->capture) {
            o->logits = calloc((size_t)g*p->vocab_size, sizeof(*o->logits));
            o->kv = calloc((size_t)s->l*2*s->stride*s->kv, sizeof(*o->kv));
            REQUIRE(o->logits && o->kv);
        }
    }
    return 0;
}

static float *vector(FILE *file, unsigned n) {
    float *v = allocate(n, sizeof(float));
    uint16_t *buf = allocate(n, 2);
    int ok = fread(buf, 2, n, file) == n;
    if (ok)
        for (unsigned j = 0; j < n; ++j) v[j] = ace_bf16_to_fp32(buf[j]);
    free(buf);
    if (ok) return v;
    free(v);
    return NULL;
}

/* One contiguous PIM window. In the parity mapping each cursor only
 * allocates tensors in its own physical channel pair, including KV. */
static void *layer_alloc(session_t *s, unsigned layer, size_t bytes) {
#if ACE_COLORED_LAYERS
    unsigned g = (layer / ACE_GROUP_SIZE) & 1u;
    size_t off = s->cursor[g];
    if (off > s->end[g] || bytes > s->end[g]-off || (bytes|off)%64) abort();
    s->cursor[g] += bytes;
    return s->device.base + off;
#else
    (void)layer;
    return ace_addressed_alloc(&s->device, bytes);
#endif
}

static void *alloc_aligned64_lazy(size_t bytes) {
    /* The timing fixture reads these bytes as zeros. posix_memalign may
     * return recycled pages. Preserve lazy calloc and 64-byte alignment. */
    if (bytes > SIZE_MAX - 64 - sizeof(void *)) abort();
    void *raw = calloc(1, bytes + 64 + sizeof(void *));
    if (!raw) abort();
    void **p = (void **)(((uintptr_t)raw + sizeof(void *) + 63) & ~(uintptr_t)63);
    p[-1] = raw;
    return p;
}

static void free_weight(void *p) {
    if (p) free(ace_fast_zero_weights ? ((void **)p)[-1] : p);
}

static int matrix(session_t *s, FILE *file, uint16_t **rm, uint16_t **packed,
                  unsigned k, unsigned n, unsigned layer, unsigned op) {
    size_t bytes = (size_t)k*n*2;
    (void)op;
    /* The historical _rm field is the device operand. The compiler
     * selects its row-major or panel32 address generator. */
    *rm = layer_alloc(s, layer, bytes);
    if (ace_fast_zero_weights) {
#if !defined(ACE_GEM5_DOORBELL) || ACE_CPU_ONLY
        /* Hardware runs map fresh zero-filled physical pages. The software
         * device uses the ordinary heap and has no such guarantee. */
        memset(*rm, 0, bytes);
#endif
        *packed = *rm;
#if !defined(ACE_HOST_REFERENCE)
#if ACE_PANEL_WEIGHTS
        if (ace_replica_masks[layer] & (1u << op)) {
            *packed = alloc_aligned64_lazy(bytes);
            s->replica_bytes += bytes;
        }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
        else {
            uintptr_t off = (unsigned char *)*rm - s->device.base;
            *packed = (uint16_t *)(uintptr_t)(0x3000000000ULL + off);
        }
#endif
#else
        *packed = alloc_aligned64_lazy(bytes);
        s->replica_bytes += bytes;
#endif
#endif
        return 0;
    }
#ifdef ACE_HOST_REFERENCE
    *packed = *rm;
    REQUIRE(fread(*rm, 1, bytes, file) == bytes);
#else
    uint16_t *host = allocate(bytes, 1);
    if (fread(host, 1, bytes, file) != bytes) {
        free(host);
        return -1;
    }
#if ACE_PANEL_WEIGHTS
    /* Stream complete aligned panels to the uncached window. A single
     * 2 KiB block suffices, without materializing a second full tensor. */
    _Alignas(64) uint16_t tile[32*32];
    for (unsigned j = 0; j < n; j += 32) {
        for (unsigned i = 0; i < k; i += 32) {
            for (unsigned r = 0; r < 32; ++r)
                for (unsigned c = 0; c < 32; ++c)
                    tile[ace_panel32_index(32,r,c)] = host[(size_t)(i+r)*n+j+c];
            memcpy(*rm + ace_panel32_index(k,i,j), tile, sizeof(tile));
        }
    }
    *packed = *rm;
    if (ace_replica_masks[layer] & (1u << op)) {
        *packed = allocate(bytes, 1);
        ace_pack_weight_rm_to_vnni2(host, *packed, k, n, 2);
        s->replica_bytes += bytes;
    }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    else {
        /* A read-only-by-contract cacheable alias, mapped to the same
         * immutable physical pages. Never accessed for mutable KV or I/O. */
        uintptr_t off = (unsigned char *)*rm - s->device.base;
        *packed = (uint16_t *)(uintptr_t)(0x3000000000ULL + off);
    }
#endif
#else
    *packed = allocate(bytes, 1);
    ace_pack_weight_rm_to_vnni2(host, *packed, k, n, 2);
    memcpy(*rm, host, bytes);
    s->replica_bytes += bytes;
#endif
    free(host);
#endif
    return 0;
}

#if ACE_PIM_LM_HEAD
/* The checkpoint is [V,D]. Transpose 32 rows at a time into the PIM
 * panel layout [D,V]. Tied models gather embeddings from this same panel. */
static int load_head(session_t *s, FILE *file) {
    const unsigned d = s->d, v = s->program->vocab_size;
    size_t bytes = (size_t)d*v*2;
    s->lm_head = ace_addressed_alloc(&s->device, bytes);
    if (s->program->tied) s->embedding = s->lm_head;
    if (ace_fast_zero_weights) {
#ifndef ACE_GEM5_DOORBELL
        memset(s->lm_head, 0, bytes);
#endif
        if (s->program->tied)
            for (unsigned t = 0; t < v; ++t)
                s->lm_head[ace_panel32_index(d,t%d,t)] = 0x3b80u;
        return 0;
    }
    size_t n = (size_t)32*d;
    uint16_t *rows = allocate(n, 2);
    REQUIRE(rows);
    for (unsigned t = 0; t < v; t += 32) {
        if (fread(rows, 2, n, file) != n) { free(rows); return -1; }
        for (unsigned j = 0; j < d; j += 2) {
            uint16_t *panel = s->lm_head + ace_panel32_index(d, j, t);
            for (unsigned r = 0; r < 32; ++r) {
                panel[2*r] = rows[(size_t)r*d+j];
                panel[2*r+1] = rows[(size_t)r*d+j+1];
            }
        }
    }
    free(rows);
    return 0;
}
#endif

static int load_weights(session_t *s, FILE *file) {
    const unsigned d = s->d, h = s->kv, f = s->f;
    const size_t elements = (size_t)s->program->vocab_size*d;
    if (ace_fast_zero_weights) {
        s->gamma = allocate(d, sizeof(float));
        REQUIRE(s->gamma);
        for (unsigned j = 0; j < d; ++j) s->gamma[j] = 1.0f;
#if ACE_PIM_LM_HEAD
        REQUIRE(!load_head(s, NULL));
        if (!s->program->tied)
#endif
        {
            s->embedding = alloc_aligned64_lazy(elements * 2);
            for (unsigned t = 0; t < s->program->vocab_size; ++t)
                s->embedding[(size_t)t * d + (t % d)] = 0x3b80u;
        }
#if !ACE_PIM_LM_HEAD
        s->lm_head = s->program->tied ? s->embedding : alloc_aligned64_lazy(elements * 2);
#endif
        s->layers = calloc(s->l, sizeof(*s->layers));
        REQUIRE(s->layers);
        for (unsigned i = 0; i < s->l; ++i) {
            ace_layer_weights_t *w = s->layers+i;
            w->rms_attn_w = allocate(d, sizeof(float));
            w->rms_ffn_w = allocate(d, sizeof(float));
            REQUIRE(w->rms_attn_w && w->rms_ffn_w);
            for (unsigned j = 0; j < d; ++j) w->rms_attn_w[j] = w->rms_ffn_w[j] = 1.0f;
            if (s->program->cfg.has_qkv_bias) {
                w->b_q = allocate(d, sizeof(float));
                w->b_k = allocate(h, sizeof(float));
                w->b_v = allocate(h, sizeof(float));
                REQUIRE(w->b_q && w->b_k && w->b_v);
            }
            unsigned op = 0;
#define MATRIX(name, k, n) REQUIRE(matrix(s, NULL, &w->w_##name##_rm, &w->w_##name##_vnni, k, n, i, op++) == 0)
            MATRIX(q, d, d);
            MATRIX(k, d, h);
            MATRIX(v, d, h);
            MATRIX(o, d, d);
            MATRIX(gate, d, f);
            MATRIX(up, d, f);
            MATRIX(down, f, d);
#undef MATRIX
        }
#if defined(ACE_REPLICA_BYTES) && !defined(ACE_HOST_REFERENCE)
        REQUIRE(s->replica_bytes == ACE_REPLICA_BYTES);
#endif
        return 0;
    }
#if ACE_PIM_LM_HEAD
    if (s->program->tied) {
        REQUIRE(!load_head(s, file));
    } else
#endif
    {
        s->embedding = allocate(elements, 2);
        REQUIRE(fread(s->embedding, 2, elements, file) == elements);
    }
    s->gamma = vector(file, d);
    REQUIRE(s->gamma);
#if ACE_PIM_LM_HEAD
    if (!s->program->tied) REQUIRE(!load_head(s, file));
#else
    s->lm_head = s->embedding;
    if (!s->program->tied) {
        s->lm_head = allocate(elements, 2);
        REQUIRE(fread(s->lm_head, 2, elements, file) == elements);
    }
#endif
    s->layers = calloc(s->l, sizeof(*s->layers));
    REQUIRE(s->layers);
    for (unsigned i = 0; i < s->l; ++i) {
        ace_layer_weights_t *w = s->layers+i;
        w->rms_attn_w = vector(file, d);
        w->rms_ffn_w = vector(file, d);
        REQUIRE(w->rms_attn_w && w->rms_ffn_w);
        if (s->program->cfg.has_qkv_bias) {
            w->b_q = vector(file, d);
            w->b_k = vector(file, h);
            w->b_v = vector(file, h);
            REQUIRE(w->b_q && w->b_k && w->b_v);
        }
        unsigned op = 0;
#define MATRIX(name, k, n) REQUIRE(matrix(s, file, &w->w_##name##_rm, &w->w_##name##_vnni, k, n, i, op++) == 0)
        MATRIX(q, d, d);
        MATRIX(k, d, h);
        MATRIX(v, d, h);
        MATRIX(o, d, d);
        MATRIX(gate, d, f);
        MATRIX(up, d, f);
        MATRIX(down, f, d);
#undef MATRIX
    }
#if defined(ACE_REPLICA_BYTES) && !defined(ACE_HOST_REFERENCE)
    REQUIRE(s->replica_bytes == ACE_REPLICA_BYTES);
#endif
    REQUIRE(fgetc(file) == EOF && !ferror(file));
    return 0;
}

static int setup(session_t *s) {
    const ace_model_config_t *c = &s->program->cfg;
    ace_workspace_init(&s->pre_ws, c);
    ace_model_config_t single = *c;
    single.chunk_m = 1;
    unsigned lanes = s->queue.decode_capacity;
    s->dec_ws = calloc(lanes, sizeof(*s->dec_ws));
    s->steps = calloc(lanes, sizeof(*s->steps));
    s->next_tokens = calloc(lanes, sizeof(*s->next_tokens));
    REQUIRE(s->dec_ws && s->steps && s->next_tokens);
    for (unsigned j = 0; j < lanes; ++j) ace_workspace_init(s->dec_ws+j, &single);
    ace_kv_pool_init(&s->scratch, ACE_KV_POOL_SHARED, s->l, s->m, s->kv, 0);
    for (unsigned i = 0; i < 2; ++i) {
        s->pre[i] = allocate(s->m*s->d, 4);
        s->dec[i] = allocate((size_t)lanes*s->d, 4);
    }
    s->scores = allocate(s->stride, 4);
    s->prob = allocate(s->stride, 2);
    s->normalized = allocate(s->d, 2);
#if ACE_ASYNC_RING
    {
        unsigned hq = (unsigned)c->num_q_heads, hkv = (unsigned)c->num_kv_heads;
        size_t bx = (size_t)lanes * (s->f > s->d ? s->f : s->d);
        size_t px = (size_t)lanes * hq * s->stride;
        s->ring_x_batch_cap = bx > px ? bx : px;
        if (s->ring_x_batch_cap < ring_x_elems(s)) s->ring_x_batch_cap = ring_x_elems(s);
        s->ring_x_batch = allocate(s->ring_x_batch_cap, 2);
        s->ring_y_attn_cap = lanes * hkv;
        s->ring_y_attn = calloc(s->ring_y_attn_cap, sizeof(*s->ring_y_attn));
        REQUIRE(s->ring_x_batch && s->ring_y_attn);
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
        size_t max_w = s->f > s->d ? s->f : s->d;
        s->dec_ace_x = allocate(16u * max_w, sizeof(uint16_t));
        s->dec_ace_y = allocate(16u * max_w, sizeof(float));
        REQUIRE(s->dec_ace_x && s->dec_ace_y);
#endif
    }
#endif
    size_t pairs = (size_t)s->batch->slots*s->l, bytes = (size_t)s->stride*s->kv*2;
    s->prefix = calloc(prefix_count(s), sizeof(*s->prefix));
    s->cache = calloc(pairs, sizeof(*s->cache));
    REQUIRE(s->prefix && s->cache);
    for (size_t i = 0; i < pairs; ++i) {
        if (i < prefix_count(s))
            s->prefix[i] = (ace_prefill_prefix_t){.capacity=s->stride,
                .k=allocate(bytes, 1), .v=allocate(bytes, 1)};
        s->cache[i] = (ace_pim_cache_t){.stride=s->stride, .width=s->kv};
        s->cache[i].k = layer_alloc(s, i%s->l, bytes);
        s->cache[i].v = layer_alloc(s, i%s->l, bytes);
    }
#if ACE_COLORED_LAYERS
    REQUIRE(s->cursor[0] == s->end[0] && s->cursor[1] == s->end[1]);
    s->device.used = s->arena_size;
#endif
    REQUIRE(s->device.used == s->arena_size);
    s->result->arena_bytes = s->arena_size;

    s->prefill_threads = ace_prefill_threads;
    s->decode_thread_on = ace_decode_thread ? 1 : 0;
    if (s->prefill_threads > 1u) {
        size_t kv_local_elems = 32u * (size_t)s->kv;
#ifdef ACE_TENSOR_PARALLEL
        kv_local_elems = (size_t)s->m * s->kv / ACE_TENSOR_PARALLEL;
        /* O and Down share a buffer. Their reductions are separated by the FFN. */
        const unsigned max_tp = ACE_FFN_TENSOR_PARALLEL > ACE_TENSOR_PARALLEL
                                    ? ACE_FFN_TENSOR_PARALLEL : ACE_TENSOR_PARALLEL;
        s->partial = allocate((size_t)s->m * s->d * max_tp, sizeof(float));
        REQUIRE(s->partial);
#endif
        for (unsigned t = 0; t < s->prefill_threads; ++t) {
            s->pre_k_local[t] = allocate(kv_local_elems, sizeof(uint16_t));
            s->pre_v_local[t] = allocate(kv_local_elems, sizeof(uint16_t));
            s->pre_scores_local[t] = allocate(s->stride, sizeof(float));
            REQUIRE(s->pre_k_local[t] && s->pre_v_local[t] && s->pre_scores_local[t]);
        }
    }
    return 0;
}

static int run_decode_layer_range(session_t *s, const uint32_t *decoders, unsigned count,
                                  ace_decode_batch_t *batch, unsigned l_begin, unsigned l_end,
                                  unsigned base, uint64_t *in_flight_out) {
    const ace_program_t *program = s->program;
    ace_queue_item_t *items = s->queue.items;
    uint64_t in_flight = 0;
    batch->count = count;
    for (unsigned l = l_begin; l < l_end; ++l) {
#if ACE_COLORED_LAYERS
        s->device.mask = ace_layer_channels[l];
#endif
        for (unsigned j = 0; j < count; ++j) {
            unsigned b = decoders[j];
            REQUIRE(!ace_graph_layer(tracker(s, b), owner(s, b, l)));
            size_t offset = (size_t)(base+j) * s->d;
            s->steps[j] = (ace_decode_progress_t){
                .cfg=&program->cfg, .weights=s->layers+l, .ws=s->dec_ws+base+j,
                .dev=&s->device, .kv=s->cache+cache_index(s, b, l), .owner=owner(s, b, l),
                .pos=items[b].prefilled+items[b].produced-1,
                .input=s->dec[l%2]+offset, .output=s->dec[1-l%2]+offset,
                .scores=s->scores, .prob=s->prob,
                .program=program->commands, .program_size=program->command_count};
        }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
        int track_ctrl = !ace_phase_ctrl_is_free(batch->pim_phase_ctrl);
        uint64_t dec_lt0 = track_ctrl ? ace_hw_cur_tick() : 0ULL;
        uint64_t dec_w0  = batch->pim_gate_wait_ticks;
#endif
        for (int op = ACE_Q; op <= ACE_FINISH; ++op)
            ace_advance_decode_batch(batch, op);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
        if (track_ctrl && !ace_phase_ctrl_is_free(batch->pim_phase_ctrl)) {
            uint64_t dec_lt1 = ace_hw_cur_tick();
            uint64_t w_used = (batch->pim_gate_wait_ticks > dec_w0)
                                  ? (batch->pim_gate_wait_ticks - dec_w0) : 0ULL;
            ace_phase_ctrl_on_decode_layer_done(batch->pim_phase_ctrl, dec_lt0, dec_lt1, w_used);
        }
#endif
        REQUIRE(!s->device.pending);
        for (unsigned j = 0; j < count; ++j) {
            REQUIRE(!ace_graph_end_layer(tracker(s, decoders[j]), owner(s, decoders[j], l)));
            REQUIRE(s->steps[j].pc == program->command_count &&
                    s->steps[j].next == ACE_FINISH + 1);
        }
        in_flight += s->steps[count - 1].in_flight_ticks;
    }
    if (in_flight_out) *in_flight_out = in_flight;
    return 0;
}
#include "ace_decode_microbatch.h"
static void prefill_phase(session_t *s, int phase, unsigned tid) {
#ifdef ACE_TENSOR_PARALLEL
    ace_tensor_phase(&s->tensor, phase, tid, s->pre_k_local[tid],
                     s->pre_v_local[tid], s->pre_scores_local[tid]);
#else
    int m = s->pre_sub_cfg.chunk_m;
    int r0 = (int)tid * m;
    int rem = s->pre_total_valid - r0;
    int lv = rem <= 0 ? 0 : (rem > m ? m : rem);
    if (phase == 1)
        ace_prefill_slice_phase_a(&s->pre_sub_cfg, s->pre_sub_kt, s->pre_w,
            &s->pre_ws, s->pre_prefix, s->pre_pos_offset, r0, lv,
            s->pre_h_in, s->pre_k_local[tid], s->pre_v_local[tid], tid == 0);
    else if (phase == 2 && ace_attention_order != ACE_ATTN_FUSED)
        ace_msplit_attention(&s->pre_sub_cfg, &s->pre_ws, s->pre_prefix, s->pre_pos_offset,
            s->pre_total_valid, (int)s->pre_active + 1, (int)tid, s->pre_scores_local[tid],
            ace_attention_order == ACE_ATTN_ZIGZAG);
    else if (phase == 3)
        ace_msplit_finish(&s->pre_sub_cfg, s->pre_sub_kt, s->pre_w,
            &s->pre_ws, s->pre_prefix, s->pre_pos_offset, r0, lv,
            s->pre_h_in, s->pre_h_out, s->pre_scores_local[tid], tid == 0);
    else
        ace_prefill_slice_phase_b(&s->pre_sub_cfg, s->pre_sub_kt, s->pre_w,
            &s->pre_ws, s->pre_prefix, s->pre_pos_offset, r0, lv,
            s->pre_h_in, s->pre_h_out, s->pre_scores_local[tid], tid == 0);
#endif
}

static void *pre_worker_main(void *arg) {
    pre_worker_arg_t *wa = (pre_worker_arg_t *)arg;
    session_t *s = wa->s;
    unsigned tid = wa->tid;
    ace_tls_subworker = 1;
    ace_prefault_stack_256k();
    atomic_fetch_add_explicit(&s->pre_ready_a, 1u, memory_order_release);
    uint64_t seen = 0;
    for (;;) {
        uint64_t st = atomic_load_explicit(&s->pre_state_a, memory_order_acquire);
        if ((st >> 16) == seen) {
            for (unsigned sp = 0; sp < ACE_BARRIER_SPIN_LIMIT; ++sp) {
                st = atomic_load_explicit(&s->pre_state_a, memory_order_acquire);
                if ((st >> 16) != seen) break;
                ACE_CPU_PAUSE();
            }
            if ((st >> 16) == seen) {
                pthread_mutex_lock(&s->pre_mu);
                atomic_fetch_add_explicit(&s->pre_workers_sleeping, 1u, memory_order_seq_cst);
                while (((st = atomic_load_explicit(&s->pre_state_a, memory_order_seq_cst)) >> 16) == seen)
                    pthread_cond_wait(&s->pre_cv, &s->pre_mu);
                atomic_fetch_sub_explicit(&s->pre_workers_sleeping, 1u, memory_order_relaxed);
                pthread_mutex_unlock(&s->pre_mu);
            }
        }
        seen = st >> 16;
        int phase = (int)(signed char)((st >> 8) & 0xFFu);
        unsigned active = (unsigned)(st & 0xFFu);
        if (phase < 0) break;
        if (tid <= active) {
            prefill_phase(s, phase, tid);
            unsigned done = atomic_fetch_add_explicit(&s->pre_done_a, 1u, memory_order_seq_cst) + 1u;
            if (done == active &&
                atomic_load_explicit(&s->pre_main_sleeping, memory_order_seq_cst)) {
                pthread_mutex_lock(&s->pre_mu);
                pthread_cond_signal(&s->pre_done_cv);
                pthread_mutex_unlock(&s->pre_mu);
            }
        }
    }
    return NULL;
}

static void *dec_worker_main(void *arg) {
    session_t *s = (session_t *)arg;
    ace_tls_subworker = 1;
    ace_prefault_stack_256k();
    atomic_store_explicit(&s->dec_ready_a, 1u, memory_order_release);
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&s->dec_mu);
        while (s->dec_gen == seen && !s->dec_quit)
            pthread_cond_wait(&s->dec_cv, &s->dec_mu);
        int quit = s->dec_quit;
        seen = s->dec_gen;
        pthread_mutex_unlock(&s->dec_mu);
        if (quit) break;
        uint64_t in_flight = 0;
        int rc = run_decode_batches(s, s->dec_decoders, s->dec_count, &s->dec_batch,
                                    s->dec_l_begin, s->dec_l_end, &in_flight);
#ifdef ACE_JOINT_PREFILL
        if (s->program->joint_policy) s->joint.decode_end_ticks = joint_tick() - s->joint_start;
#endif
#ifdef ACE_CORUN_PREFILL
        if (s->program->corun_policy) s->corun.decode_end_ticks = corun_tick() - s->corun_start;
#endif
        atomic_store_explicit(&s->dec_done_a, 1, memory_order_release);
        pthread_mutex_lock(&s->dec_mu);
        s->dec_status = rc;
        s->dec_in_flight = in_flight;
        s->dec_done = 1;
        pthread_cond_signal(&s->dec_done_cv);
        pthread_mutex_unlock(&s->dec_mu);
    }
    return NULL;
}

static int start_workers(session_t *s) {
#if defined(ACE_PAIRED_GQA_TP8) && defined(ACE_GEM5_DOORBELL)
    ace_pim_set_qos_mode(0u, 0u);  /* fixed dual-rank throughput, no host turn */
#endif
    ace_prefault_stack_256k();
    atomic_store_explicit(&s->dec_done_a, 1, memory_order_relaxed);
    if (s->prefill_threads > 1u) {
        pthread_mutex_init(&s->pre_mu, NULL);
        pthread_cond_init(&s->pre_cv, NULL);
        pthread_cond_init(&s->pre_done_cv, NULL);
        for (unsigned i = 0; i < s->prefill_threads - 1u; ++i) {
            g_pre_args[i] = (pre_worker_arg_t){.s = s, .tid = i + 1u};
            if (pthread_create(&s->pre_threads[i], NULL, pre_worker_main, &g_pre_args[i]) != 0)
                return -1;
            ++s->pre_worker_count;
            while (atomic_load_explicit(&s->pre_ready_a, memory_order_acquire) < i + 1u)
                ACE_CPU_PAUSE();
        }
    }
    if (s->decode_thread_on) {
        pthread_mutex_init(&s->dec_mu, NULL);
        pthread_cond_init(&s->dec_cv, NULL);
        pthread_cond_init(&s->dec_done_cv, NULL);
        if (pthread_create(&s->dec_thread, NULL, dec_worker_main, s) != 0)
            return -1;
        s->dec_worker_alive = 1;
        while (!atomic_load_explicit(&s->dec_ready_a, memory_order_acquire))
            ACE_CPU_PAUSE();
    }
    return 0;
}

static void stop_workers(session_t *s) {
    if (s->pre_worker_count) {
        s->pre_active = 0;
        uint64_t quit_st = ((++s->pre_gen_seq) << 16) | ((uint64_t)(unsigned char)(-1) << 8);
        atomic_store_explicit(&s->pre_state_a, quit_st, memory_order_seq_cst);
        if (atomic_load_explicit(&s->pre_workers_sleeping, memory_order_seq_cst) > 0u) {
            pthread_mutex_lock(&s->pre_mu);
            pthread_cond_broadcast(&s->pre_cv);
            pthread_mutex_unlock(&s->pre_mu);
        }
        for (unsigned i = 0; i < s->pre_worker_count; ++i)
            pthread_join(s->pre_threads[i], NULL);
        pthread_cond_destroy(&s->pre_done_cv);
        pthread_cond_destroy(&s->pre_cv);
        pthread_mutex_destroy(&s->pre_mu);
        s->pre_worker_count = 0;
    }
    if (s->dec_worker_alive) {
        pthread_mutex_lock(&s->dec_mu);
        s->dec_quit = 1;
        pthread_cond_signal(&s->dec_cv);
        pthread_mutex_unlock(&s->dec_mu);
        pthread_join(s->dec_thread, NULL);
        pthread_cond_destroy(&s->dec_done_cv);
        pthread_cond_destroy(&s->dec_cv);
        pthread_mutex_destroy(&s->dec_mu);
        s->dec_worker_alive = 0;
    }
}

static void dec_worker_start(session_t *s, const uint32_t *decoders, unsigned count,
                             const ace_decode_batch_t *batch, unsigned l_begin, unsigned l_end) {
    pthread_mutex_lock(&s->dec_mu);
    s->dec_decoders = decoders;
    s->dec_count = count;
    s->dec_batch = *batch;
    s->dec_l_begin = l_begin;
    s->dec_l_end = l_end;
    s->dec_done = 0;
    s->dec_status = 0;
    s->dec_in_flight = 0;
    atomic_store_explicit(&s->dec_done_a, 0, memory_order_release);
    ++s->dec_gen;
    pthread_cond_signal(&s->dec_cv);
    pthread_mutex_unlock(&s->dec_mu);
}

static int dec_worker_wait(session_t *s, uint64_t *in_flight_out) {
    pthread_mutex_lock(&s->dec_mu);
    while (!s->dec_done)
        pthread_cond_wait(&s->dec_done_cv, &s->dec_mu);
    int rc = s->dec_status;
    if (in_flight_out) *in_flight_out = s->dec_in_flight;
    pthread_mutex_unlock(&s->dec_mu);
    return rc;
}

/* Each generation publishes one immutable job to the active workers.
 * Inactive tail workers may skip generations, but never own a slice. */
static void dispatch_phase(session_t *s, unsigned threads, int phase) {
#ifdef ACE_TENSOR_PARALLEL
    if (phase == ACE_TP_FFN && s->tensor.dynamic_ffn_steal)
        s->tensor.ffn_start_telemetry = ace_pim_get_rank_telemetry();
#endif
    unsigned active = threads - 1u;
    s->pre_active = active;
    atomic_store_explicit(&s->pre_done_a, 0u, memory_order_relaxed);
    uint64_t st = ((++s->pre_gen_seq) << 16) |
                  ((uint64_t)(unsigned char)phase << 8) |
                  (uint64_t)(active & 0xFFu);
    atomic_store_explicit(&s->pre_state_a, st, memory_order_seq_cst);
    if (atomic_load_explicit(&s->pre_workers_sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&s->pre_mu);
        pthread_cond_broadcast(&s->pre_cv);
        pthread_mutex_unlock(&s->pre_mu);
    }
    prefill_phase(s, phase, 0);
    if (atomic_load_explicit(&s->pre_done_a, memory_order_acquire) < active) {
        for (unsigned sp = 0; sp < ACE_BARRIER_SPIN_LIMIT; ++sp) {
            if (atomic_load_explicit(&s->pre_done_a, memory_order_acquire) >= active)
                return;
            ACE_CPU_PAUSE();
        }
        pthread_mutex_lock(&s->pre_mu);
        atomic_store_explicit(&s->pre_main_sleeping, 1, memory_order_seq_cst);
        while (atomic_load_explicit(&s->pre_done_a, memory_order_seq_cst) < active)
            pthread_cond_wait(&s->pre_done_cv, &s->pre_mu);
        atomic_store_explicit(&s->pre_main_sleeping, 0, memory_order_relaxed);
        pthread_mutex_unlock(&s->pre_mu);
    }
}

static void cooperative_decode(ace_decode_batch_t *batch, int first, int last) {
    if (!batch || !batch->count) return;
#if ACE_ASYNC_RING
    ace_ring_prefill_window(0);
#endif
    for (int op = first; op <= last; ++op)
        ace_advance_decode_batch(batch, op);
#if ACE_ASYNC_RING
    ace_ring_prefill_window(1);
#endif
}

static void run_prefill_layer_mt(session_t *s, const ace_model_config_t *pre_cfg,
                                 const ace_layer_kernel_table_t *pre_kt,
                                 unsigned pl, int pos_offset, unsigned rows,
                                 ace_prefill_prefix_t *prefix,
                                 ace_decode_batch_t *coop_batch) {
    const ace_program_t *program = s->program;
#ifdef ACE_TENSOR_PARALLEL
    (void)pre_kt;
    unsigned tp = ACE_TENSOR_PARALLEL;
    unsigned ffn_tp = ACE_FFN_TENSOR_PARALLEL;
    unsigned groups = s->prefill_threads / tp;
    unsigned ffn_groups = s->prefill_threads / ffn_tp;
    unsigned m = pre_cfg->chunk_m;
    if (groups > m / 16) groups = m / 16;
    if (ffn_groups > m / 16) ffn_groups = m / 16;
#ifdef ACE_CORUN_PREFILL
    int corun_d_fin = 1;
    unsigned corun_cur_k = ACE_CORUN_KERNEL_SOLO8;
    if (program->corun_policy) {
        corun_d_fin = atomic_load_explicit(&s->dec_done_a, memory_order_acquire) != 0;
        corun_cur_k = ace_corun_layer_kernel(&s->corun, s->corun.bound_layers, corun_d_fin);
        if (corun_cur_k == ACE_CORUN_KERNEL_CORUN4) {
            tp = 4u;
            ffn_tp = 4u;
            groups = 1u;
            ffn_groups = 1u;
        }
    }
#endif
    unsigned eff_p = groups * tp;
    unsigned ffn_eff_p = ffn_groups * ffn_tp;
    unsigned norm_eff_p = ffn_eff_p > eff_p ? ffn_eff_p : eff_p;
    unsigned local_m = m / groups;
    unsigned ffn_local_m = m / ffn_groups;
#ifdef ACE_PAIRED_GQA_TP8
    unsigned bucket = m == 16 ? 0u : (m == 32 ? 1u : 2u);
    for (unsigned i = 0; i < 4; ++i) s->tp8_sync[i] = 0;
    for (unsigned i = 0; i < 8; ++i) s->dyn_gu_cursor[i] = s->dyn_gu_done[i] = 0;
#endif
    s->tensor = (ace_tensor_job_t){
#ifdef ACE_PAIRED_GQA_TP8
        .tp8_single_read=1, .dynamic_ffn_steal=1, .tp8_sync=s->tp8_sync,
        .dyn_gu_cursor=s->dyn_gu_cursor, .dyn_gu_done=s->dyn_gu_done,
        .dyn_stolen_gu=&s->result->tp8_stolen, .tail_calls=s->result->tp8_tail_calls[bucket],
#endif
        .cfg=pre_cfg, .weights=s->layers+pl, .ws=&s->pre_ws, .prefix=prefix,
        .kernels=local_m == 16 ? program->tensor_m16 :
                 local_m == 32 ? program->tensor_m32 : program->tensor_m64,
        .h_in=s->pre[pl%2], .h_out=s->pre[1-pl%2], .partial=s->partial,
        .pos_offset=pos_offset, .valid=(int)rows, .tp=(int)tp, .groups=(int)groups,
        .ffn_kernels=ffn_local_m == 16 ? program->tensor_m16 :
                     ffn_local_m == 32 ? program->tensor_m32 : program->tensor_m64,
        .ffn_tp=(int)ffn_tp, .ffn_groups=(int)ffn_groups,
        .pim_phase_gate=s->pim_gate_active ? &s->pim_phase_ctrl.gate : NULL,
        .pim_phase_ctrl=s->pim_gate_active ? &s->pim_phase_ctrl : NULL
    };
#ifdef ACE_JOINT_PREFILL
    if (program->joint_policy) {
        unsigned k = s->joint.selected.kernel;
        s->tensor.kernels = ace_joint_table(k, local_m);
        s->tensor.ffn_kernels = ace_joint_table(k, ffn_local_m);
        if (ace_joint_observe(&s->joint, &s->tensor, local_m, ffn_local_m)) abort();
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (program->corun_policy) {
        s->tensor.kernels = ace_corun_table(corun_cur_k, local_m);
        s->tensor.ffn_kernels = ace_corun_table(corun_cur_k, ffn_local_m);
        if (ace_corun_observe(&s->corun, &s->tensor, local_m, ffn_local_m, corun_d_fin)) abort();
    }
#endif
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    int track_p = s->pim_gate_active && !ace_phase_ctrl_is_free(&s->pim_phase_ctrl);
    uint64_t pre_lt0 = 0ULL;
    if (track_p) {
        pre_lt0 = ace_hw_cur_tick();
        ace_phase_ctrl_on_prefill_layer_start(&s->pim_phase_ctrl, pre_lt0);
    }
#endif
    cooperative_decode(coop_batch, ACE_Q, ACE_Q);
    dispatch_phase(s, norm_eff_p, ACE_TP_NORM);
    dispatch_phase(s, eff_p, ACE_TP_QKV);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    uint64_t pre_qkv_end = track_p ? ace_hw_cur_tick() : 0ULL;
#endif
    /* Paired GQA splits a head between workers even in a single M group. */
    if (groups > 1 || s->tensor.tp8_single_read) dispatch_phase(s, eff_p, ACE_TP_ATTN_O);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (track_p) {
        uint64_t pre_attn_end = ace_hw_cur_tick();
        ace_phase_ctrl_record_prefill_stages(&s->pim_phase_ctrl, pre_qkv_end, pre_attn_end);
    }
#endif
    if (s->pim_gate_active && s->pre_is_last_layer)
        ace_phase_ctrl_free_final(&s->pim_phase_ctrl);
    cooperative_decode(coop_batch, ACE_K, ACE_O);
    dispatch_phase(s, norm_eff_p, ACE_TP_REDUCE_O);
    dispatch_phase(s, ffn_eff_p, ACE_TP_FFN);
#ifdef ACE_PAIRED_GQA_TP8
    if (s->tensor.ffn_start_telemetry) {
        unsigned width = s->f / 8;
        unsigned tails = (width - (width >= 2048 ? 2048 : 0)) / 64;
        for (unsigned i = 0; i < 8; ++i)
            if (s->dyn_gu_done[i] != tails) abort();
        ++s->result->tp8_split[bucket];
    }
#endif
    dispatch_phase(s, norm_eff_p, ACE_TP_REDUCE_DOWN);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (track_p && !ace_phase_ctrl_is_free(&s->pim_phase_ctrl)) {
        uint64_t pre_lt1 = ace_hw_cur_tick();
        ace_phase_ctrl_on_prefill_layer_done(
            &s->pim_phase_ctrl,
            pre_lt1 > pre_lt0 ? (pre_lt1 - pre_lt0) : 0ULL,
            pre_lt1);
    }
#endif
#else
    unsigned eff_p = 1u;
    ace_model_config_t sub_cfg = *pre_cfg;
    const ace_layer_kernel_table_t *sub_kt = pre_kt;
    if (s->pre_worker_count) {
        if (s->prefill_threads >= 4u && pre_cfg->chunk_m == 64 && program->kernels_m16.o_proj_res) {
            eff_p = 4u; sub_cfg.chunk_m = 16; sub_kt = &program->kernels_m16;
        } else if (s->prefill_threads >= 2u && pre_cfg->chunk_m == 64 && program->kernels_m32.o_proj_res) {
            eff_p = 2u; sub_cfg.chunk_m = 32; sub_kt = &program->kernels_m32;
        } else if (s->prefill_threads >= 2u && pre_cfg->chunk_m == 32 && program->kernels_m16.o_proj_res) {
            eff_p = 2u; sub_cfg.chunk_m = 16; sub_kt = &program->kernels_m16;
        }
    }
    if (eff_p == 1u) {
        prefix->state = coop_batch;
        prefix->advance = (coop_batch && coop_batch->count) ? ace_advance_decode_batch : NULL;
        ace_run_transformer_layer_chunk(pre_cfg, pre_kt, s->layers + pl, &s->pre_ws, &s->scratch,
                                        (int)pl, pos_offset, s->pre[pl % 2], s->pre[1 - pl % 2],
                                        NULL, prefix, (int)rows);
        prefix->advance = NULL;
        prefix->state = NULL;
        return;
    }

    s->pre_sub_cfg = sub_cfg;
    s->pre_sub_kt = sub_kt;
    s->pre_w = s->layers + pl;
    s->pre_prefix = prefix;
    s->pre_pos_offset = pos_offset;
    s->pre_total_valid = (int)rows;
    s->pre_h_in = s->pre[pl % 2];
    s->pre_h_out = s->pre[1 - pl % 2];
    cooperative_decode(coop_batch, ACE_Q, ACE_Q);
    dispatch_phase(s, eff_p, 1);
    cooperative_decode(coop_batch, ACE_K, ACE_O);
    dispatch_phase(s, eff_p, 2);
    if (ace_attention_order != ACE_ATTN_FUSED) dispatch_phase(s, eff_p, 3);
#endif
    prefix->rows += (int)rows;
    cooperative_decode(coop_batch, ACE_GATE, ACE_FINISH);
}

static void embed(const session_t *s, float *x, unsigned token) {
#if ACE_PIM_LM_HEAD
    if (s->program->tied) {
        for (unsigned j = 0; j < s->d; ++j)
            x[j] = ace_bf16_to_fp32(s->lm_head[ace_panel32_index(s->d, j, token)]);
        return;
    }
#endif
    const uint16_t *e = s->embedding+(size_t)token*s->d;
    for (unsigned j = 0; j < s->d; ++j) x[j] = ace_bf16_to_fp32(e[j]);
}

#if ACE_PIM_LM_HEAD
/* The layer worker has drained its tickets. Reuse its X staging buffer
 * and Y pool for one GEMV per Decode batch or completed prompt. */
static int sample_batch(session_t *s, const uint32_t *ids, unsigned count,
                        const float *x, uint32_t *tokens) {
    unsigned v = s->program->vocab_size;
    REQUIRE(count && (size_t)count*s->d <= s->ring_x_batch_cap);
    for (unsigned j = 0; j < count; ++j) {
        const float *row = x + (size_t)j*s->d;
        uint16_t *z = s->ring_x_batch + (size_t)j*s->d;
#ifdef ACE_ENABLE_AVX10_OPS
        ace_rmsnorm_fp32_to_bf16_avx10(row, s->gamma, z, 1, s->d, s->program->cfg.rms_norm_eps);
#else
        ace_rmsnorm_fp32_to_bf16(row, s->gamma, z, 1, s->d, s->program->cfg.rms_norm_eps);
#endif
        REQUIRE(!ace_graph_node(tracker(s,ids[j]), ACE_G_FINAL_NORM));
    }
    float *y;
    ace_ring_reset_y(&s->device);
    uint64_t ticket = ace_ring_submit(&s->device, owner(s,ids[0],s->l), ACE_PANEL_GEMV,
        count, s->ring_x_batch, s->lm_head, s->d, v, NULL, 0, &y);
    ace_ring_wait(&s->device, ticket);
    for (unsigned j = 0; j < count; ++j) {
        unsigned i = ids[j], step = s->queue.items[i].produced;
        ace_output_t *out = s->result->outputs+i;
        const float *row = y + (size_t)j*v;
#ifdef ACE_ENABLE_AVX10_OPS
        int nonfinite = 0;
        unsigned best = ace_argmax_fp32_avx10(row, v, &nonfinite);
        REQUIRE(!nonfinite);
#else
        unsigned best = 0;
        for (unsigned t = 0; t < v; ++t) {
            REQUIRE(isfinite(row[t]));
            if (row[t] > row[best]) best = t;
        }
#endif
        if (out->logits) memcpy(out->logits + (size_t)step*v, row, (size_t)v*4);
        ace_graph_slot_t *g = tracker(s,i);
        REQUIRE(!ace_graph_node(g,ACE_G_LM_HEAD) && !ace_graph_sample(g,step));
        if (out->tokens) out->tokens[step] = best;
        tokens[j] = best;
    }
    return 0;
}
#else
static uint32_t sample(session_t *s, unsigned i, const float *x) {
    const unsigned v = s->program->vocab_size, step = s->queue.items[i].produced;
    ace_output_t *o = s->result->outputs+i;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(x, s->gamma, s->normalized, 1, s->d, s->program->cfg.rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(x, s->gamma, s->normalized, 1, s->d, s->program->cfg.rms_norm_eps);
#endif
    ace_graph_slot_t *g = tracker(s,i);
    if (ace_graph_node(g,ACE_G_FINAL_NORM)) return NONE;
    unsigned best = 0;
#ifdef ACE_ENABLE_AVX10_OPS
    int nonfinite = 0;
    best = ace_lm_head_bf16_avx10(s->normalized, s->lm_head,
                                  o->logits ? o->logits + (size_t)step * v : NULL,
                                  v, s->d, &nonfinite);
    if (nonfinite) return NONE;
#else
    float peak = -INFINITY;
    for (unsigned t = 0; t < v; ++t) {
        const uint16_t *w = s->lm_head+(size_t)t*s->d;
        float acc = 0;
        for (unsigned j = 0; j < s->d; ++j)
            acc += ace_bf16_to_fp32(s->normalized[j])*ace_bf16_to_fp32(w[j]);
        if (!isfinite(acc)) return NONE;
        if (o->logits) o->logits[(size_t)step*v+t] = acc;
        if (acc > peak) { best = t; peak = acc; }
    }
#endif
    if (ace_graph_node(g,ACE_G_LM_HEAD) || ace_graph_sample(g,step)) return NONE;
    if (o->tokens) o->tokens[step] = best;
    return best;
}
#endif

static int publish(session_t *s, unsigned i) {
    unsigned rows = s->batch->requests[i].prompt_len;
    for (unsigned l = 0; l < s->l; ++l) {
        size_t slot = cache_index(s,i,l);
        ace_prefill_prefix_t *a = prefix_for(s,i,l);
        ace_pim_cache_t *p = s->cache+slot;
        REQUIRE(!p->owner && !p->rows && (unsigned)a->rows == rows);
        if (rows % 2) {
            for (unsigned j = 0; j < s->kv; ++j) {
                size_t ix = ace_panel32_index(s->stride, rows, j);
                a->k[ix] = a->v[ix] = 0;
            }
        }
        for (unsigned j = 0; j < s->kv; j += 32) {
            size_t ix = ace_panel32_index(s->stride, 0, j);
            size_t bytes = (size_t)(rows + rows % 2)*32*2;
            memcpy(p->k+ix, a->k+ix, bytes);
            memcpy(p->v+ix, a->v+ix, bytes);
        }
        ace_addressed_publish(&s->device, p, owner(s,i,l), rows);
        REQUIRE(!ace_graph_publish(tracker(s,i),owner(s,i,l),rows));
#if ACE_COMPACT_PREFIX
        a->rows = 0;
#endif
        ++s->result->publications;
    }
    return 0;
}

static int retire_if_done(session_t *s, unsigned i) {
    if (i == NONE || s->queue.items[i].state != ACE_QUEUE_DONE) return 0;
    ace_output_t *o = s->result->outputs+i;
    o->slot = s->queue.items[i].slot;
    o->produced = s->queue.items[i].produced;
    o->rows = s->batch->requests[i].prompt_len + o->produced - 1;
    for (unsigned l = 0; l < s->l; ++l) {
        size_t slot = cache_index(s,i,l);
        ace_pim_cache_t *p = s->cache+slot;
        REQUIRE(p->owner == owner(s,i,l) && p->rows == o->rows);
        if (o->kv) {
            size_t plane = (size_t)o->rows*s->kv;
            uint16_t *out = o->kv+2*l*plane;
            for (unsigned t = 0; t < p->rows; ++t)
                for (unsigned j = 0; j < s->kv; ++j) {
                    size_t ix = ace_panel32_index(s->stride,t,j);
                    out[(size_t)t*s->kv+j] = p->k[ix];
                    out[plane+(size_t)t*s->kv+j] = p->v[ix];
                }
        }
        ace_addressed_release(&s->device,p);
#if !ACE_COMPACT_PREFIX
        s->prefix[slot].rows = 0;
#endif
    }
    REQUIRE(!ace_graph_release(tracker(s,i),s->batch->requests[i].id,0));
    return 0;
}

/* The dedicated worker waits at the end of each interval. Its Prefill side
 * and Decode side can contain different numbers of layers. */
typedef struct {
    session_t *s;
    unsigned a, rows;
    const uint32_t *decoders;
    ace_decode_batch_t *batch;
    const ace_model_config_t *cfg;
    const ace_layer_kernel_table_t *kernels;
} worker_epoch_t;

static unsigned projection_mask(const session_t *s, unsigned layer) {
#if ACE_COLORED_LAYERS
    /* Host replicas occupy pool 0. A partial replica of a pool-1 layer
     * reads both pools, so it cannot be a disjoint window. */
    (void)s;
    unsigned bits = ace_replica_masks[layer];
    return (bits ? 3u : 0u) | (bits == 127 ? 0u : ace_layer_channels[layer]);
#else
    (void)layer;
    return s->program->prefill_mask;
#endif
}

static uint64_t dispatch_mix(uint64_t hash, uint64_t word) {
    return (hash ^ word) * UINT64_C(1099511628211);
}

/* Roll the exact dispatched endpoints and masks into two bounded counters.
 * The Python auditor reconstructs this independently from the queue log. */
static int worker_window(worker_epoch_t *w, unsigned p, unsigned pe, unsigned d, unsigned de) {
    session_t *s = w->s;
    ace_result_t *r = s->result;
    REQUIRE(p <= pe && pe <= s->l && d <= de && de <= s->l && (p < pe || d < de));
    uint64_t sum = dispatch_mix(r->dispatch_checksum, r->epochs);
    sum = dispatch_mix(dispatch_mix(sum, p), pe);
    sum = dispatch_mix(dispatch_mix(sum, d), de);
    unsigned pmask = 0, dmask = 0;
    for (unsigned l = p; l < pe; ++l) {
        unsigned mask = projection_mask(s, l);
        pmask |= mask;
#if ACE_COMPACT_PREFIX
        unsigned replicas = ace_replica_masks[l];
#else
        unsigned replicas = 127u;
#endif
        sum = dispatch_mix(sum, (mask << 8) | replicas);
    }
    for (unsigned l = d; l < de; ++l) {
#if ACE_CPU_ONLY
        unsigned mask = 0;
#elif ACE_COLORED_LAYERS
        unsigned mask = ace_layer_channels[l];
#else
        unsigned mask = s->program->pim_mask;
#endif
        dmask |= mask;
        sum = dispatch_mix(sum, mask);
    }
#if ACE_COLORED_LAYERS && ACE_LAYER_SKEW
    REQUIRE(!(pmask & dmask));
#else
    (void)pmask;
    (void)dmask;
#endif
    r->dispatch_checksum = sum;
    ++r->dispatch_windows;
    s->pim_gate_active = 0;
    if (d < de) {
#if ACE_ASYNC_RING
        if (p < pe) {
            ace_ring_prefill_window(1);
#ifdef ACE_TENSOR_PARALLEL
            unsigned groups = 1;
#if ACE_DECODE_MICRO_BATCH
            groups = 1u + (w->batch->count - 1u) / ACE_DECODE_MICRO_BATCH;
#endif
            int gate = ace_pim_phase_aware;
#ifdef ACE_JOINT_PREFILL
            if (s->program->joint_policy)
                gate = s->joint.selected.mode == ACE_EXEC_CROSS_GATED;
#endif
#ifdef ACE_CORUN_PREFILL
            if (s->program->corun_policy)
                gate = s->corun.selected.mode == ACE_CORUN_MODE_PIM_GATED;
#endif
            if (gate && ace_phase_eligible(s->queue.items[w->a].prefilled, groups)) {
                unsigned tp = ACE_TENSOR_PARALLEL;
                unsigned ffn_tp = ACE_FFN_TENSOR_PARALLEL;
                unsigned p_groups = s->prefill_threads / tp;
                unsigned ffn_groups = s->prefill_threads / ffn_tp;
                unsigned m_pad = (unsigned)w->cfg->chunk_m;
                if (p_groups > m_pad / 16u) p_groups = m_pad / 16u;
                if (ffn_groups > m_pad / 16u) ffn_groups = m_pad / 16u;
#ifdef ACE_CORUN_PREFILL
                if (s->program->corun_policy &&
                    s->corun.selected.kernel == ACE_CORUN_KERNEL_CORUN4) {
                    p_groups = 1u;
                    ffn_groups = 1u;
                }
#endif
                uint64_t kv_sum = 0ULL;
                for (unsigned j = 0; j < w->batch->count; ++j) {
                    const ace_queue_item_t *it = s->queue.items + w->decoders[j];
                    kv_sum += (uint64_t)(it->prefilled + it->produced);
                }
                unsigned mb_cnt = (w->batch->count + groups - 1u) / groups;
                uint64_t mb_kv_sum = (kv_sum + groups - 1u) / groups;
                ace_phase_ctrl_init(&s->pim_phase_ctrl, w->cfg, w->rows,
                                    s->queue.items[w->a].prefilled,
                                    p_groups, ffn_groups,
                                    pe - p, (de - d) * groups,
                                    mb_cnt, mb_kv_sum, 0u, 65536u);
                s->pim_gate_active = 1;
                w->batch->pim_phase_gate = &s->pim_phase_ctrl.gate;
                w->batch->pim_phase_ctrl = &s->pim_phase_ctrl;
                ++r->pim_gate_windows;
                /* Bind the gate to the specific launch in the ordered audit. */
                r->dispatch_checksum = dispatch_mix(r->dispatch_checksum, 0x41575049u);
            }
#endif
        }
#endif
#ifdef ACE_JOINT_PREFILL
        if (s->program->joint_policy && p < pe)
            s->joint.actual_mode = s->pim_gate_active ? ACE_EXEC_CROSS_GATED : ACE_EXEC_CROSS_IMMEDIATE;
#endif
#ifdef ACE_CORUN_PREFILL
        if (s->program->corun_policy && p < pe) {
            if (s->corun.selected.mode == ACE_CORUN_MODE_HOST_GATED &&
                (pe - p) < s->corun.window.p_layers) {
                s->corun.actual_mode = ACE_CORUN_MODE_HOST_GATED;
            } else {
                s->corun.actual_mode = s->pim_gate_active ? ACE_CORUN_MODE_PIM_GATED
                                                          : ACE_CORUN_MODE_IMMEDIATE;
            }
            s->corun.actual_k_ovlp = pe - p;
        }
#endif
        dec_worker_start(s, w->decoders, w->batch->count, w->batch, d, de);
    }
    int pre_error = 0;
    for (unsigned l = p; l < pe; ++l) {
        if ((pre_error = ace_graph_layer(tracker(s, w->a), owner(s, w->a, l)))) break;
        s->pre_is_last_layer = (l + 1u == pe);
        run_prefill_layer_mt(s, w->cfg, w->kernels, l, s->queue.items[w->a].prefilled,
                             w->rows, prefix_for(s, w->a, l), NULL);
        if ((pre_error = ace_graph_end_layer(tracker(s, w->a), owner(s, w->a, l)))) break;
    }
    s->pre_is_last_layer = 0;
    if (d < de) {
        uint64_t ticks = 0;
        /* Also release and join on a graph error. The worker owns a copy
         * of the batch and may still be blocked at a command boundary. */
        if (s->pim_gate_active) {
            ace_phase_ctrl_free(&s->pim_phase_ctrl);
            w->batch->pim_phase_gate = NULL;
            w->batch->pim_phase_ctrl = NULL;
            s->pim_gate_active = 0;
        }
#if ACE_ASYNC_RING
        if (p < pe) ace_ring_prefill_window(0);
#endif
#ifdef ACE_CORUN_PREFILL
        uint64_t hg_t0 = (s->program->corun_policy && p < pe &&
                          s->corun.selected.mode == ACE_CORUN_MODE_HOST_GATED &&
                          (pe - p) < s->corun.window.p_layers) ? corun_tick() : 0ULL;
#endif
        REQUIRE(dec_worker_wait(s, &ticks) == 0);
#ifdef ACE_CORUN_PREFILL
        if (hg_t0) s->corun.host_gate_wait_ticks += corun_tick() - hg_t0;
#endif
        r->pim_gate_wait_ticks += s->dec_batch.pim_gate_wait_ticks;
        if (p < pe) r->paired_in_flight_ticks += ticks;
    }
    REQUIRE(!pre_error);
    return 0;
}

#if ACE_COLORED_LAYERS && ACE_LAYER_SKEW
static int has_pool_partner(const session_t *s, unsigned begin, unsigned end) {
    /* There are two contiguous channel pairs, with the first run in pool 0.
     * Both are reachable by every full-depth Decode once L exceeds G. */
    if (s->l <= ACE_GROUP_SIZE) return 0;
    for (unsigned l = begin; l < end; ++l)
        if (projection_mask(s, l) != 15) return 1;
    return 0;
}

static int dispatch_pools(worker_epoch_t *w, unsigned begin, unsigned end) {
    session_t *s = w->s;
    unsigned d = 0;
    for (unsigned p = begin; p < end;) {
        unsigned mask = projection_mask(s, p);
        unsigned stop = p + 1;
        while (stop < end && projection_mask(s, stop) == mask) ++stop;
        /* Unsliced chunks consume one opposite run per Prefill run. A
         * slice may distribute its layers among several remaining runs. */
        unsigned runs = 0;
        for (unsigned l = d; l < s->l; ++l) {
            if (!(mask & ace_layer_channels[l]) && (l == d || (mask & ace_layer_channels[l-1]))) {
                ++runs;
                if (end - begin == s->l || runs == stop - p) break;
            }
        }
        if (!runs) {
            /* Preserve the Decode suffix for the next eligible Prefill run. */
            REQUIRE(!worker_window(w, p, stop, 0, 0));
            p = stop;
            continue;
        }
        while (runs) {
            unsigned step = (stop - p + runs - 1) / runs;
            unsigned next = d;
            while (next < s->l && (mask & ace_layer_channels[next])) ++next;
            if (d < next) REQUIRE(!worker_window(w, 0, 0, d, next));
            d = next;
            while (next < s->l && !(mask & ace_layer_channels[next])) ++next;
            REQUIRE(d < next && !worker_window(w, p, p + step, d, next));
            p += step;
            d = next;
            --runs;
        }
    }
    if (d < s->l) REQUIRE(!worker_window(w, 0, 0, d, s->l));
    return 0;
}
#endif

/* Process either stage alone, or advance Decode at each Prefill projection.
 * Only a complete prompt may begin autoregression. */
static int execute_stages(session_t *s, unsigned a, const uint32_t *decoders,
                          unsigned count, unsigned rows, uint32_t *first) {
    const ace_program_t *program = s->program;
    ace_queue_item_t *items = s->queue.items;
    const unsigned begin = a == NONE ? 0 : s->queue.pending.layer_begin;
    const unsigned end = a == NONE ? 0 : s->queue.pending.layer_end;
    ace_model_config_t pre_cfg = program->cfg;
    const ace_layer_kernel_table_t *pre_kt = &program->kernels;
    if (a != NONE) {
#ifdef ACE_TENSOR_PARALLEL
        pre_cfg.chunk_m = rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
#else
        if (rows <= 16 && program->kernels_m16.o_proj_res) {
            pre_cfg.chunk_m = 16;
            pre_kt = &program->kernels_m16;
        } else if (rows <= 32 && program->kernels_m32.o_proj_res) {
            pre_cfg.chunk_m = 32;
            pre_kt = &program->kernels_m32;
        }
#endif
        REQUIRE(begin == items[a].next_layer && begin < end && end <= s->l);
        s->pre_ws.graph = tracker(s,a);
        if (!begin) {
            const uint32_t *tokens = s->batch->prompts[a]+items[a].prefilled;
            memset(s->pre[0], 0, (size_t)pre_cfg.chunk_m*s->d*4);
            for (unsigned j = 0; j < rows; ++j)
                embed(s, s->pre[0]+j*s->d, tokens[j]);
            REQUIRE(!ace_graph_begin(s->pre_ws.graph,s->batch->requests[a].id,
                    s->batch->requests[a].prompt_len,items[a].prefilled,rows,0));
            ++s->result->chunks;
        } else {
            const ace_graph_slot_t *g = s->pre_ws.graph;
            REQUIRE(g->active && !g->decoding && !g->published && !g->in_layer &&
                    g->request == s->batch->requests[a].id && g->layer == begin &&
                    g->rows == items[a].prefilled + rows);
        }
#ifdef ACE_HOST_REFERENCE
        extern unsigned ace_host_rows;
        ace_host_rows = rows;
#endif
        s->result->prefill_layers += end - begin;
    }
    ace_decode_batch_t batch = {.steps=s->steps, .count=count};
#if ACE_ASYNC_RING
    batch.y_attn = s->ring_y_attn;
    batch.y_attn_cap = s->ring_y_attn_cap;
    batch.x_batch = s->ring_x_batch;
    batch.x_batch_cap = s->ring_x_batch_cap;
    batch.dec_m16 = program->dec_m16;
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
    batch.dec_ace_x = s->dec_ace_x;
    batch.dec_ace_y = s->dec_ace_y;
#endif
#endif
    for (unsigned j = 0; j < count; ++j) {
        unsigned b = decoders[j];
        REQUIRE(items[b].state == ACE_QUEUE_DECODE && items[b].produced &&
                items[b].prefilled == s->batch->requests[b].prompt_len);
        REQUIRE(a == NONE || (a != b && items[a].slot != items[b].slot));
        embed(s, s->dec[0]+(size_t)j*s->d, items[b].last_token);
        s->dec_ws[j].graph = tracker(s,b);
        REQUIRE(!ace_graph_begin(s->dec_ws[j].graph,s->batch->requests[b].id,
                items[b].prefilled,items[b].prefilled+items[b].produced-1,1,items[b].produced));
    }
    s->result->decode_steps += count;
    if (a != NONE && count) {
        ++s->result->paired_steps;
        s->result->paired_decode_steps += count;
    }
    /* Every Decode restarts at layer zero. The cooperative dispatcher
     * preserves absolute skew. A colored worker uses whole pool runs. */
    unsigned skew = 0;
#if ACE_LAYER_SKEW
    if (a != NONE && count) skew = ACE_LAYER_SKEW;
#endif
    const unsigned offset = skew ? begin + skew : 0;
    const unsigned span = end - begin;
    if (s->dec_worker_alive && count) {
        if (a == NONE) {
            dec_worker_start(s, decoders, count, &batch, 0, s->l);
            REQUIRE(dec_worker_wait(s, NULL) == 0);
        } else {
            worker_epoch_t w = {s, a, rows, decoders, &batch, &pre_cfg, pre_kt};
#if ACE_COLORED_LAYERS && ACE_LAYER_SKEW
            REQUIRE(!dispatch_pools(&w, begin, end));
#else
#ifdef ACE_CORUN_PREFILL
            if (s->program->corun_policy &&
                s->corun.selected.mode == ACE_CORUN_MODE_HOST_GATED) {
                unsigned ko = s->corun.selected.k_ovlp;
                REQUIRE(!offset && ko >= 1u && ko < end - begin);
                REQUIRE(!worker_window(&w, begin, begin + ko, 0, s->l));
                REQUIRE(!worker_window(&w, begin + ko, end, 0, 0));
            } else
#endif
            {
                unsigned d = offset;
                REQUIRE(d < s->l);
                if (d) REQUIRE(!worker_window(&w, 0, 0, 0, d));
                for (unsigned p = begin; p < end;) {
                    unsigned width = skew && skew < end-p ? skew : end-p;
                    unsigned de = !skew || width > s->l-d ? s->l : d + width;
                    REQUIRE(!worker_window(&w, p, p + width, d < de ? d : 0, d < de ? de : 0));
                    p += width;
                    d = de;
                }
                if (d < s->l) REQUIRE(!worker_window(&w, 0, 0, d, s->l));
            }
#endif
        }
    } else {
        unsigned rounds = count && s->l > offset + span ? s->l : offset + span;
        for (unsigned l = 0; l < rounds; ++l) {
            const int has_prefill = l >= offset && l - offset < span;
            const unsigned pl = has_prefill ? begin + (l - offset) : 0;
            batch.count = l < s->l ? count : 0;
#if ACE_COLORED_LAYERS
            if (batch.count) s->device.mask = ace_layer_channels[l];
#endif
            if (has_prefill) REQUIRE(!ace_graph_layer(tracker(s,a),owner(s,a,pl)));
            for (unsigned j = 0; j < batch.count; ++j) {
                unsigned b = decoders[j];
                REQUIRE(!ace_graph_layer(tracker(s,b),owner(s,b,l)));
                size_t offset = (size_t)j*s->d;
                /* Attention consumes the scratch scores and probabilities
                 * synchronously. Projection outputs survive until the next callback. */
                s->steps[j] = (ace_decode_progress_t){
                    .cfg=&program->cfg, .weights=s->layers+l, .ws=s->dec_ws+j,
                    .dev=&s->device, .kv=s->cache+cache_index(s,b,l), .owner=owner(s,b,l),
                    .pos=items[b].prefilled+items[b].produced-1,
                    .input=s->dec[l%2]+offset, .output=s->dec[1-l%2]+offset,
                    .scores=s->scores, .prob=s->prob,
                    .program=program->commands, .program_size=program->command_count};
            }
            if (has_prefill) {
                ace_prefill_prefix_t *p = prefix_for(s,a,pl);
#if ACE_ASYNC_RING
                if (batch.count) ace_ring_prefill_window(1);
#endif
                run_prefill_layer_mt(s, &pre_cfg, pre_kt, pl, items[a].prefilled, rows,
                                     p, batch.count ? &batch : NULL);
#if ACE_ASYNC_RING
                if (batch.count) ace_ring_prefill_window(0);
#endif
            } else {
                for (int op = ACE_Q; op <= ACE_FINISH; ++op) ace_advance_decode_batch(&batch, op);
            }
            REQUIRE(!s->device.pending);
            if (has_prefill) REQUIRE(!ace_graph_end_layer(tracker(s,a),owner(s,a,pl)));
            for (unsigned j = 0; j < batch.count; ++j)
                REQUIRE(!ace_graph_end_layer(tracker(s,decoders[j]),owner(s,decoders[j],l)));
            /* Earlier lanes are waited on inside the callback. Only the final
             * lane can be outstanding while the independent Prefill proceeds. */
            if (has_prefill && batch.count)
                s->result->paired_in_flight_ticks += s->steps[batch.count-1].in_flight_ticks;
            for (unsigned j = 0; j < batch.count; ++j)
                REQUIRE(s->steps[j].pc == program->command_count &&
                        s->steps[j].next == ACE_FINISH + 1);
        }
    }
#if ACE_PIM_LM_HEAD
    if (count) REQUIRE(!sample_batch(s,decoders,count,s->dec[s->l%2],s->next_tokens));
#else
    for (unsigned j = 0; j < count; ++j)
        s->next_tokens[j] = sample(s,decoders[j],s->dec[s->l%2]+(size_t)j*s->d);
#endif
    if (a != NONE && end == s->l && items[a].prefilled+rows == s->batch->requests[a].prompt_len) {
        REQUIRE(publish(s,a) == 0);
#if ACE_PIM_LM_HEAD
        REQUIRE(!sample_batch(s,&a,1,s->pre[s->l%2]+(rows-1)*s->d,first));
#else
        *first = sample(s,a,s->pre[s->l%2]+(rows-1)*s->d);
#endif
    }
    return 0;
}

static int adaptive_should_serialize(const session_t *s, const ace_queue_plan_t *plan) {
    const uint32_t (*tbl)[3] = (s->decode_thread_on && s->program->adaptive_min_kv_dedicated)
        ? s->program->adaptive_min_kv_dedicated
        : s->program->adaptive_min_kv;
    if (!tbl) return 0;
    unsigned m_bkt = (plan->chunk <= 16u) ? 0u : (plan->chunk <= 32u ? 1u : 2u);
    unsigned b_bkt = (plan->decode_count <= 1u) ? 0u : (plan->decode_count == 2u ? 1u : 2u);
    uint64_t sum_kv = 0;
    for (unsigned j = 0; j < plan->decode_count; ++j) {
        const ace_queue_item_t *it = s->queue.items + plan->decodes[j];
        sum_kv += it->prefilled + it->produced;
    }
    uint64_t mean_kv = plan->decode_count ? (sum_kv / plan->decode_count) : 0;
    uint32_t min_kv = tbl[m_bkt][b_bkt];
    return mean_kv < min_kv;
}

static int advance(session_t *s, const ace_queue_plan_t *plan) {
    uint32_t first = NONE, a = plan->prefill, n = plan->decode_count;
    int do_serial = (s->batch->serial == 1);
#ifdef ACE_JOINT_PREFILL
    if (s->program->joint_policy) {
        s->joint_start = joint_tick();
        uint64_t kv_sum = 0;
        for (unsigned j = 0; j < n; ++j) {
            const ace_queue_item_t *it = s->queue.items + plan->decodes[j];
            kv_sum += (uint64_t)it->prefilled + it->produced;
        }
        ace_joint_window_t w = {
            a == NONE ? 0 : plan->chunk, a == NONE ? 0 : s->queue.items[a].prefilled,
            a == NONE ? 0 : plan->layer_end - plan->layer_begin, n ? s->l : 0,
            n, kv_sum, s->program->decode_budget_us
        };
        REQUIRE(!ace_joint_select(&s->joint, s->program->joint_policy, w));
        do_serial = s->joint.selected.mode == ACE_EXEC_SERIAL;
        s->joint.selector_ticks = joint_tick() - s->joint_start;
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (s->program->corun_policy) {
        s->corun_start = corun_tick();
        uint64_t kv_sum = 0;
        for (unsigned j = 0; j < n; ++j) {
            const ace_queue_item_t *it = s->queue.items + plan->decodes[j];
            kv_sum += (uint64_t)it->prefilled + it->produced;
        }
        ace_corun_window_t w = {
            a == NONE ? 0 : plan->chunk, a == NONE ? 0 : s->queue.items[a].prefilled,
            a == NONE ? 0 : plan->layer_end - plan->layer_begin, n ? s->l : 0,
            n, kv_sum, s->program->decode_budget_us
        };
        REQUIRE(!ace_corun_select(&s->corun, s->program->corun_policy, w));
        do_serial = s->corun.selected.mode == ACE_CORUN_MODE_SERIAL;
        s->corun.selector_ticks = corun_tick() - s->corun_start;
    }
#endif
    if (s->batch->serial == 2 && a != NONE && n)
        do_serial = adaptive_should_serialize(s, plan);
#if ACE_LAYER_SKEW
    if (a != NONE && n) {
#if ACE_COLORED_LAYERS
        if (s->dec_worker_alive) {
            if (!has_pool_partner(s, plan->layer_begin, plan->layer_end))
                do_serial = 1;
        } else
#endif
        if (plan->layer_begin >= s->l - (unsigned)ACE_LAYER_SKEW)
            do_serial = 1;
    }
#endif
    if (do_serial && a != NONE && n) {
        REQUIRE(execute_stages(s,NONE,plan->decodes,n,0,&first) == 0);
        REQUIRE(execute_stages(s,a,NULL,0,plan->chunk,&first) == 0);
    } else {
        REQUIRE(execute_stages(s,a,plan->decodes,n,plan->chunk,&first) == 0);
    }
#ifdef ACE_JOINT_PREFILL
    if (s->program->joint_policy) {
        REQUIRE(s->joint.bound_layers == s->joint.window.p_layers &&
                s->joint.actual_mode == s->joint.selected.mode);
        if (s->result->joint) s->result->joint[s->result->epochs] = s->joint;
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (s->program->corun_policy) {
        REQUIRE(s->corun.bound_layers == s->corun.window.p_layers &&
                s->corun.corun4_layers + s->corun.solo8_layers == s->corun.window.p_layers &&
                s->corun.actual_mode == s->corun.selected.mode &&
                s->corun.actual_k_ovlp == s->corun.selected.k_ovlp);
        if (s->result->corun) s->result->corun[s->result->epochs] = s->corun;
    }
#endif
    REQUIRE(!s->device.pending &&
            ace_queue_commit_batch(&s->queue,first,s->next_tokens,n) == 0);
    REQUIRE(retire_if_done(s,a) == 0);
    for (unsigned j = 0; j < n; ++j) REQUIRE(retire_if_done(s,plan->decodes[j]) == 0);
    return 0;
}

static int finish(session_t *s) {
    ace_result_t *r = s->result;
    REQUIRE(!s->device.pending && !ace_graph_finish(&s->graph));
    r->graph_events = s->graph.events;
    r->commands = s->device.completed;
#if ACE_ASYNC_RING
    REQUIRE(!r->decode_steps || r->commands > 0);
    r->paired_in_flight_ticks = ace_ring_read_prefill_overlap_ticks();
#else
    REQUIRE(r->commands == r->decode_steps*s->l*s->program->command_count);
#endif
#ifndef ACE_HOST_REFERENCE
    const ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    r->plan_callbacks = ctx->plan_callbacks;
    r->selected_pipeline_mode = ctx->selected_pipeline_mode;
    r->schedule_fallback_reason = ctx->schedule_fallback_reason;
    uint64_t expected_callbacks = r->prefill_layers * 7;
#ifdef ACE_PAIRED_GQA_TP8
    /* The global scheduler receives only worker 0's callbacks. Fused FFN
     * contributes one callback per whole, bulk, or actually executed tail. */
    expected_callbacks = r->prefill_layers * 6;
    for (unsigned b = 0; b < 3; ++b) {
        if (s->f / 8 < 2048) expected_callbacks -= r->tp8_split[b];
        expected_callbacks += r->tp8_tail_calls[b][0];
    }
#endif
    REQUIRE(ctx->profile_callbacks == r->plan_callbacks &&
            r->plan_callbacks == expected_callbacks);
    if (r->chunks)
        REQUIRE(ctx->has_plan && ctx->active_plan.pipeline_mode == s->program->pipeline_mode &&
                ctx->active_plan.pim_ch_mask == s->program->pim_mask &&
                ctx->active_plan.prefill_ch_mask == s->program->prefill_mask &&
                ctx->active_plan.epoch_staged_kv == s->program->staged);
#endif
    return 0;
}

static int run(session_t *s) {
    ace_queue_plan_t plan;
    ace_result_t *r = s->result;
    int ready;
    while ((ready = ace_queue_next(&s->queue,&plan)) == 1) {
        uint32_t n = plan.decode_count;
        if (n) {
            uint32_t *saved = r->decode_indices + r->decode_steps;
            memcpy(saved, plan.decodes, n*sizeof(*saved));
            plan.decodes = saved;
        }
        REQUIRE(advance(s,&plan) == 0);
        r->events[r->epochs++] = plan;
    }
    REQUIRE(ready == 0 && s->queue.done == r->count);
    REQUIRE(r->publications == (size_t)r->count*s->l);
    return finish(s);
}

static void close_session(session_t *s) {
    stop_workers(s);
#ifdef ACE_TENSOR_PARALLEL
    free(s->partial);
#endif
    for (unsigned t = 0; t < MAX_PREFILL_THREADS; ++t) {
        free(s->pre_k_local[t]);
        free(s->pre_v_local[t]);
        free(s->pre_scores_local[t]);
    }
    for (unsigned l = 0; s->layers && l < s->l; ++l) {
        ace_layer_weights_t *w = s->layers+l;
        free(w->rms_attn_w); free(w->rms_ffn_w);
        free(w->b_q); free(w->b_k); free(w->b_v);
#ifndef ACE_HOST_REFERENCE
#if ACE_PANEL_WEIGHTS
        unsigned mask = ace_replica_masks[l];
#else
        unsigned mask = 127;
#endif
#define RELEASE(name, bit) do { if (mask & (1u << bit)) free_weight(w->w_##name##_vnni); } while (0)
        RELEASE(q, 0); RELEASE(k, 1); RELEASE(v, 2); RELEASE(o, 3);
        RELEASE(gate, 4); RELEASE(up, 5); RELEASE(down, 6);
#undef RELEASE
#endif
    }
#if ACE_PIM_LM_HEAD
    if (!s->program->tied) free_weight(s->embedding);
#else
    if (s->lm_head != s->embedding) free_weight(s->lm_head);
    free_weight(s->embedding);
#endif
    free(s->gamma); free(s->layers);
    for (size_t j = 0; s->prefix && j < prefix_count(s); ++j) {
        free(s->prefix[j].k);
        free(s->prefix[j].v);
    }
    free(s->prefix); free(s->cache);
    for (int j = 0; j < 2; ++j) { free(s->pre[j]); free(s->dec[j]); }
    free(s->scores); free(s->prob); free(s->normalized);
#if ACE_ASYNC_RING
    free(s->ring_x_batch); free(s->ring_y_attn);
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
    free(s->dec_ace_x); free(s->dec_ace_y);
#endif
#endif
    ace_workspace_destroy(&s->pre_ws);
    for (unsigned j = 0; s->dec_ws && j < s->queue.decode_capacity; ++j)
        ace_workspace_destroy(s->dec_ws+j);
    free(s->dec_ws); free(s->steps); free(s->next_tokens);
    ace_kv_pool_destroy(&s->scratch);
    ace_addressed_destroy(&s->device);
    ace_queue_destroy(&s->queue);
    ace_graph_destroy(&s->graph);
}

void ace_result_destroy(ace_result_t *r) {
    if (!r) return;
    for (unsigned j = 0; j < r->count; ++j) {
        free(r->outputs[j].tokens);
        free(r->outputs[j].logits);
        free(r->outputs[j].kv);
    }
    free(r->outputs);
    free(r->events);
#ifdef ACE_JOINT_PREFILL
    free(r->joint);
#endif
#ifdef ACE_CORUN_PREFILL
    free(r->corun);
#endif
    free(r->decode_indices);
    *r = (ace_result_t){0};
}

static int load_session(session_t *s, const char *weights) {
    FILE *file = ace_fast_zero_weights ? NULL : fopen(weights,"rb");
    REQUIRE(ace_fast_zero_weights || file);
    ace_addressed_init_window(&s->device,s->program->pim_mask,vector_capacity(s),
                               s->batch->window_bytes);
#if ACE_ASYNC_RING
    ace_ring_init_buffers(&s->device, ring_x_elems(s), ring_y_elems(s));
#endif
    int failed = load_weights(s,file);
    REQUIRE((ace_fast_zero_weights || !fclose(file)) && !failed && !setup(s) && !start_workers(s));
    ace_scheduler_reset();
    return 0;
}

int ace_execute(const ace_program_t *program, const char *weights,
                const ace_batch_t *batch, ace_result_t *result) {
    REQUIRE(program && weights && batch && result && !result->outputs &&
            !result->events && !result->decode_indices && !result->count);
    *result = (ace_result_t){0};
    session_t s = {.program=program, .batch=batch, .result=result};
    int status = -1;
    if (validate(&s)) goto done;
    if (load_session(&s,weights)) goto done;
    ace_m5_work_begin();
    status = run(&s);
    ace_m5_work_end();
done:
    close_session(&s);
    if (status) ace_result_destroy(result);
    return status;
}

struct ace_stream {
    session_t s;
    ace_batch_t batch;
    ace_result_t result;
    const uint32_t **prompts;
    ace_sample_t *samples;
    uint32_t *decoded_ids;
};

ace_stream_t *ace_stream_open(const ace_program_t *p, const char *weights,
                              const ace_batch_t *options) {
    if (!p || !weights || !options || !options->slots || options->capture) return NULL;
    /* The inline phase gate raises the stream's alignment above max_align_t. */
    void *storage = NULL;
    if (posix_memalign(&storage, _Alignof(ace_stream_t), sizeof(ace_stream_t))) return NULL;
    ace_stream_t *st = storage;
    memset(st, 0, sizeof(*st));
    unsigned n = options->slots;
    st->batch = *options;
    st->batch.count = n;
    session_t *s = &st->s;
    *s = (session_t){.program=p,.batch=&st->batch,.result=&st->result};
    if (validate_shape(s) || ace_queue_open(&s->queue,n,s->m,
            options->decode_batch ? options->decode_batch : 1)) goto fail;
    if (ace_queue_set_prefill_slices(&s->queue,s->l,p->prefill_slice_layers)) goto fail;
    st->batch.requests = s->queue.live;
    st->prompts = calloc(n,sizeof(*st->prompts));
    st->batch.prompts = st->prompts;
    st->samples = calloc(s->queue.decode_capacity+1,sizeof(*st->samples));
    st->decoded_ids = calloc(s->queue.decode_capacity,sizeof(*st->decoded_ids));
    st->result.outputs = calloc(n,sizeof(*st->result.outputs));
    if (!st->prompts || !st->samples || !st->decoded_ids || !st->result.outputs ||
        load_session(s,weights)) goto fail;
    return st;
fail:
    ace_stream_destroy(st);
    return NULL;
}

int ace_stream_ready(const ace_stream_t *st) {
    return st && !st->s.queue.in_flight && st->s.queue.prefill_index == NONE && st->s.queue.done;
}

int ace_stream_offer(ace_stream_t *st, const ace_queue_request_t *r,
                     const uint32_t *prompt, uint32_t *slot) {
    REQUIRE(st && r && r->id && !r->arrival_epoch && r->prompt_len && r->max_new_tokens &&
            prompt && slot);
    uint64_t rows = (uint64_t)r->prompt_len + r->max_new_tokens - 1;
    const ace_program_t *p = st->s.program;
    REQUIRE(rows <= st->s.stride && rows <= p->max_positions &&
            (r->eos_token == NONE || r->eos_token < p->vocab_size));
    for (unsigned j = 0; j < r->prompt_len; ++j) REQUIRE(prompt[j] < p->vocab_size);
    size_t bytes = (size_t)r->prompt_len * sizeof(*prompt);
    uint32_t *copy = malloc(bytes);
    REQUIRE(copy);
    uint32_t admitted;
    int rc = ace_queue_offer(&st->s.queue,r,&admitted);
    if (rc != 1) { free(copy); return rc; }
    memcpy(copy,prompt,bytes);
    st->prompts[admitted] = copy;
    st->result.outputs[admitted] = (ace_output_t){0};
    *slot = admitted;
    return 1;
}

int ace_stream_cancel(ace_stream_t *st, uint32_t id) {
    REQUIRE(st && !st->s.device.pending);
    session_t *s = &st->s;
    uint32_t slot;
    int rc = ace_queue_cancel(&s->queue,id,&slot);
    if (rc != 1) return rc;
    /* A partial prompt has host prefix rows but no published device KV.
     * A decoder owns a publication on every layer. Drain both before reuse. */
    ace_queue_item_t *item = s->queue.items+slot;
    for (unsigned l = 0; l < s->l; ++l) {
        size_t k = cache_index(s,slot,l);
        ace_pim_cache_t *p = s->cache+k;
        if (item->produced) {
            REQUIRE(p->owner == owner(s,slot,l) && p->rows == item->prefilled+item->produced-1);
            ace_addressed_release(&s->device,p);
        } else {
            REQUIRE(!p->owner && !p->rows);
            /* A cancelled decoder may coexist with another live prompt.
             * Only the prompt itself can abandon these staging rows. */
            prefix_for(s,slot,l)->rows = 0;
        }
#if !ACE_COMPACT_PREFIX
        if (item->produced) s->prefix[k].rows = 0;
#endif
    }
    if (item->prefilled || item->next_layer)
        REQUIRE(!ace_graph_release(tracker(s,slot),id,1));
    free((void *)st->prompts[slot]);
    st->prompts[slot] = NULL;
    return 1;
}

int ace_stream_set_slice_layers(ace_stream_t *st, uint32_t slice_layers) {
    if (!st) return -1;
    return ace_queue_update_slice_layers(&st->s.queue, slice_layers);
}

int ace_stream_inspect_next_shape(const ace_stream_t *st,
                                  uint32_t *valid_rows,
                                  uint32_t *pos_offset,
                                  uint32_t *rem_p_layers,
                                  uint32_t *batch_size,
                                  uint64_t *kv_sum) {
    if (!st) return -1;
    const ace_queue_t *q = &st->s.queue;
    uint32_t v_rows = 0u, p_off = 0u, rem_p = 0u, b_cnt = 0u;
    uint64_t kv_tot = 0ULL;

    uint32_t pidx = q->prefill_index;
    if (pidx == ACE_QUEUE_NONE) {
        for (uint32_t sl = 0u; sl < q->slot_count; ++sl) {
            uint32_t idx = q->owners[sl];
            if (idx != ACE_QUEUE_NONE && q->items[idx].state == ACE_QUEUE_PREFILL) {
                pidx = idx;
                break;
            }
        }
    }
    if (pidx != ACE_QUEUE_NONE && pidx < q->count) {
        const ace_queue_item_t *pit = &q->items[pidx];
        uint32_t plen = q->requests[pidx].prompt_len;
        if (pit->prefilled < plen) {
            uint32_t rem_tok = plen - pit->prefilled;
            v_rows = rem_tok < q->chunk ? rem_tok : q->chunk;
            p_off  = pit->prefilled;
            uint32_t nl = q->layers ? q->layers : (uint32_t)st->s.l;
            rem_p  = (pit->next_layer < nl) ? (nl - pit->next_layer) : 0u;
        }
    }

    for (uint32_t step = 0u; step < q->slot_count && b_cnt < q->decode_capacity; ++step) {
        uint32_t sl = (q->decode_cursor + step) % (q->slot_count ? q->slot_count : 1u);
        uint32_t idx = q->owners[sl];
        if (idx != ACE_QUEUE_NONE && q->items[idx].state == ACE_QUEUE_DECODE) {
            ++b_cnt;
            kv_tot += (uint64_t)q->items[idx].prefilled + (uint64_t)q->items[idx].produced;
        }
    }

    if (valid_rows)   *valid_rows   = v_rows;
    if (pos_offset)   *pos_offset   = p_off;
    if (rem_p_layers) *rem_p_layers = rem_p;
    if (batch_size)   *batch_size   = b_cnt;
    if (kv_sum)       *kv_sum       = kv_tot;
    return 0;
}

int ace_stream_step(ace_stream_t *st, ace_step_t *step) {
    REQUIRE(st && step);
    *step = (ace_step_t){0};
    session_t *s = &st->s;
    ace_queue_plan_t plan;
    int rc = ace_queue_next(&s->queue,&plan);
    if (rc != 1) return rc;
    REQUIRE(advance(s,&plan) == 0);
    *step = (ace_step_t){.epoch=plan.epoch,.chunk=plan.chunk,.ndecode=plan.decode_count,
                         .layer_begin=plan.layer_begin,.layer_end=plan.layer_end,
                         .decodes=st->decoded_ids,.samples=st->samples};
#ifdef ACE_JOINT_PREFILL
    if (s->program->joint_policy) step->joint = &s->joint;
#endif
#ifdef ACE_CORUN_PREFILL
    if (s->program->corun_policy) step->corun = &s->corun;
#endif
    for (unsigned j = 0; j <= plan.decode_count; ++j) {
        unsigned i = j ? plan.decodes[j-1] : plan.prefill;
        if (i == NONE) continue;
        uint32_t id = st->batch.requests[i].id;
        if (j) st->decoded_ids[j-1] = id;
        else step->prefill = id;
        ace_queue_item_t *item = s->queue.items+i;
        if (!item->produced) continue;
        int done = item->state == ACE_QUEUE_DONE;
        st->samples[step->nsamples++] = (ace_sample_t){id,item->last_token,done};
        /* Only Prefill reads the copied prompt. Once the first sample is
         * committed, Decode consumes the last token and the published KV. */
        if (i == plan.prefill) {
            free((void *)st->prompts[i]);
            st->prompts[i] = NULL;
        }
    }
    ++st->result.epochs;
    return 1;
}

int ace_stream_finish(ace_stream_t *st, ace_result_t *stats) {
    REQUIRE(st && stats && st->s.queue.done == st->batch.slots && !finish(&st->s));
    *stats = st->result;
    stats->outputs = NULL;
    if (st->s.program->on_stream_finish) st->s.program->on_stream_finish(stats);
    return 0;
}

void ace_stream_destroy(ace_stream_t *st) {
    if (!st) return;
    for (uint32_t i = 0; st->prompts && i < st->batch.slots; ++i) free((void *)st->prompts[i]);
    free(st->prompts);
    free(st->samples);
    free(st->decoded_ids);
    free(st->result.outputs);
    close_session(&st->s);
    free(st);
}
