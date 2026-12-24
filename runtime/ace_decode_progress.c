#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_addressed_pim.h"
#if defined(__x86_64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("pause")
#elif defined(__aarch64__)
#define ACE_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define ACE_CPU_PAUSE() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif

#include <math.h>
#include <sched.h>
#include <stdlib.h>

#ifdef ACE_EXECUTION_GRAPH
#include "ace/Runtime/ace_graph.h"
#define DEC(op) do { if (w->graph && ace_graph_node(w->graph,ACE_G_D_##op)) abort(); } while (0)
#define HEAD(op) do { if (w->graph && ace_graph_head(w->graph,ACE_G_D_##op,head)) abort(); } while (0)
#else
#define DEC(op) ((void)0)
#define HEAD(op) ((void)0)
#endif

#if !ACE_ASYNC_RING
static void issue(ace_decode_progress_t *s, enum ace_pim_op kind,
                  const uint16_t *x, const uint16_t *matrix,
                  unsigned k, unsigned n, unsigned col) {
    /* Legacy callers supply concrete shapes. In compiled execution,
     * bind the command's dynamic KV dimension and check operand bounds
     * against the tensor shapes before touching the doorbell. */
    if (s->program) {
        if (s->pc >= s->program_size) abort();
        const ace_decode_command_t cmd = s->program[s->pc++];
        unsigned rows = s->kv->rows;
        unsigned expected = kind;
#if ACE_PANEL_WEIGHTS
        if (kind == ACE_GEMV) expected = ACE_PANEL_GEMV;
#endif
        if (cmd.op != expected || cmd.column != col ||
            cmd.k != (kind == ACE_PV ? 0 : k) || cmd.n != (kind == ACE_QK ? 0 : n) ||
            (kind == ACE_PV && k != rows) || (kind == ACE_QK && n != rows)) abort();
        k = cmd.k ? cmd.k : rows;
        n = cmd.n ? cmd.n : rows;
        col = cmd.column;
    }
    /* The portable oracle uses row-major input independently of packing. */
#if ACE_PANEL_WEIGHTS && !defined(ACE_HOST_REFERENCE)
    if (kind == ACE_GEMV) kind = ACE_PANEL_GEMV;
#endif
    ace_addressed_submit(s->dev, s->owner, kind, x, matrix, k, n,
                         kind == ACE_QK || kind == ACE_PV ? s->kv : NULL, col);
}

/* Dependence chain: Q/K/V, rotated KV publication, QK, host softmax, PV,
 * O+residual, RMSNorm, Gate/Up, SiLU, Down+residual. Q heads share KV
 * storage; each head issues separate GEMVs and pays its own traffic. */
static void attention(ace_decode_progress_t *s) {
    const ace_model_config_t *c = s->cfg;
    const int h = c->head_dim, kv = c->num_kv_heads * h;
    const unsigned t = s->pos;
    ace_layer_workspace_t *w = s->ws;
    ace_pim_cache_t *p = s->kv;
    ace_rope_inplace_fp32(w->q_fp32, 1, c->num_q_heads, h, t, c->rope_theta);
    ace_rope_inplace_fp32(w->k_fp32, 1, c->num_kv_heads, h, t, c->rope_theta);
    DEC(ROPE);
    for (int n = 0; n < kv; ++n) {
        size_t i = ace_panel32_index(p->stride, t, n);
        p->k[i] = ace_fp32_to_bf16_rne(w->k_fp32[n]);
        p->v[i] = ace_fp32_to_bf16_rne(w->v_scratch_fp32[n]);
    }
    DEC(APPEND);
    ace_addressed_publish(s->dev, p, s->owner, t + 1);
    DEC(VISIBLE);
    const float scale = 1.0f / sqrtf((float)h);
    for (int head = 0; head < c->num_q_heads; ++head) {
        int col = head / (c->num_q_heads / c->num_kv_heads) * h;
        uint16_t *a = w->attn_bf16 + head * h;
        for (int i = 0; i < h; ++i)
            a[i] = ace_fp32_to_bf16_rne(w->q_fp32[head*h+i]);
        issue(s, ACE_QK, a, p->k, h, t+1, col);
        ace_addressed_wait(s->dev, s->scores, t+1);
        HEAD(QK);
        float peak = -INFINITY, sum = 0;
        for (unsigned j = 0; j <= t; ++j) {
            s->scores[j] *= scale;
            if (s->scores[j] > peak) peak = s->scores[j];
        }
        for (unsigned j = 0; j <= t; ++j) {
            s->scores[j] = expf(s->scores[j] - peak);
            sum += s->scores[j];
        }
        float inv = 1.0f / sum;
        for (unsigned j = 0; j <= t; ++j)
            s->prob[j] = ace_fp32_to_bf16_rne(s->scores[j] * inv);
        HEAD(SOFTMAX);
        issue(s, ACE_PV, s->prob, p->v, t+1, h, col);
        ace_addressed_wait(s->dev, w->attn_fp32 + head*h, h);
        HEAD(PV);
        for (int i = 0; i < h; ++i)
            a[i] = ace_fp32_to_bf16_rne(w->attn_fp32[head*h+i]);
    }
}

static void submit(ace_decode_progress_t *s, const uint16_t *x,
                   const uint16_t *weight, int k, int n) {
    issue(s, ACE_GEMV, x, weight, k, n, 0);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    s->submit_return = ace_hw_cur_tick();
#endif
}

static void wait_projection(ace_decode_progress_t *s, float *out, int n) {
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    uint64_t before_wait = ace_hw_cur_tick();
#endif
    ace_addressed_wait(s->dev, out, n);
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    uint64_t end = ace_pim_get_done_tick();
    if (end > before_wait) end = before_wait;
    if (end > s->submit_return) s->in_flight_ticks += end - s->submit_return;
#endif
}

static void issue_phase(ace_decode_progress_t *s, int projection) {
    const ace_model_config_t *c = s->cfg;
    const ace_layer_weights_t *b = s->weights;
    ace_layer_workspace_t *w = s->ws;
    int d = c->hidden_size, q = c->num_q_heads * c->head_dim;
    int kv = c->num_kv_heads * c->head_dim, f = c->intermediate_size;
    if (s->next != projection || c->num_kv_heads <= 0 ||
        (c->has_qkv_bias && (!b->b_q || !b->b_k || !b->b_v)) ||
        c->num_q_heads % c->num_kv_heads || kv != (int)s->kv->width ||
        s->owner != s->kv->owner || s->pos >= s->kv->stride) abort();
    ++s->next;
    switch (projection) {
    case ACE_Q:
        if (s->kv->rows != s->pos) abort();
        ace_rmsnorm_fp32_to_bf16(s->input, b->rms_attn_w, w->x_norm_bf16,
                                 1, d, c->rms_norm_eps);
        DEC(RMS);
        submit(s, w->x_norm_bf16, b->w_q_rm, d, q);
        break;
    case ACE_K:
        submit(s, w->x_norm_bf16, b->w_k_rm, d, kv);
        break;
    case ACE_V:
        submit(s, w->x_norm_bf16, b->w_v_rm, d, kv);
        break;
    case ACE_O:
        if (c->has_qkv_bias) {
            for (int i = 0; i < q; ++i) w->q_fp32[i] += b->b_q[i];
            for (int i = 0; i < kv; ++i) {
                w->k_fp32[i] += b->b_k[i];
                w->v_scratch_fp32[i] += b->b_v[i];
            }
        }
        DEC(QKV_READY);
        attention(s);
        submit(s, w->attn_bf16, b->w_o_rm, q, d);
        break;
    case ACE_GATE:
        for (int i = 0; i < d; ++i) w->h_mid_fp32[i] += s->input[i];
        DEC(RES);
        ace_rmsnorm_fp32_to_bf16(w->h_mid_fp32, b->rms_ffn_w, w->x_norm_bf16,
                                 1, d, c->rms_norm_eps);
        DEC(FFN_NORM);
        submit(s, w->x_norm_bf16, b->w_gate_rm, d, f);
        break;
    case ACE_UP:
        submit(s, w->x_norm_bf16, b->w_up_rm, d, f);
        break;
    case ACE_DOWN:
        ace_swiglu_fp32_to_bf16(w->gate_fp32, w->up_fp32, w->swiglu_bf16, 1, f);
        DEC(SWIGLU);
        submit(s, w->swiglu_bf16, b->w_down_rm, f, d);
        break;
    case ACE_FINISH:
        if (s->program && s->pc != s->program_size) abort();
        for (int i = 0; i < d; ++i) s->output[i] += w->h_mid_fp32[i];
        DEC(ADD);
        break;
    default:
        abort();
    }
}

static void finish_phase(ace_decode_progress_t *s, int projection) {
    const ace_model_config_t *c = s->cfg;
    ace_layer_workspace_t *w = s->ws;
    int kv = c->num_kv_heads * c->head_dim;
    switch (projection) {
    case ACE_Q:    wait_projection(s, w->q_fp32, c->num_q_heads*c->head_dim); break;
    case ACE_K:    wait_projection(s, w->k_fp32, kv); break;
    case ACE_V:    wait_projection(s, w->v_scratch_fp32, kv); break;
    case ACE_O:    wait_projection(s, w->h_mid_fp32, c->hidden_size); break;
    case ACE_GATE: wait_projection(s, w->gate_fp32, c->intermediate_size); break;
    case ACE_UP:   wait_projection(s, w->up_fp32, c->intermediate_size); break;
    case ACE_DOWN: wait_projection(s, s->output, c->hidden_size); break;
    default: abort();
    }
#ifdef ACE_EXECUTION_GRAPH
    static const enum ace_graph_op completed[] = {
        [ACE_Q]=ACE_G_D_Q, [ACE_K]=ACE_G_D_K, [ACE_V]=ACE_G_D_V, [ACE_O]=ACE_G_D_O,
        [ACE_GATE]=ACE_G_D_GATE, [ACE_UP]=ACE_G_D_UP, [ACE_DOWN]=ACE_G_D_DOWN
    };
    if (w->graph && ace_graph_node(w->graph,completed[projection])) abort();
#endif
}
#endif /* !ACE_ASYNC_RING */

/* One device, one outstanding command. Complete the previous projection
 * before changing owners. Only the final lane's projection can remain in
 * flight while ACE processes the independent prompt. */
#if ACE_ASYNC_RING
#include <string.h>

static void ring_rmsnorm(const float *x, const float *w, uint16_t *out, int d, float eps) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(x, w, out, 1, d, eps);
#else
    ace_rmsnorm_fp32_to_bf16(x, w, out, 1, d, eps);
#endif
}

static void ring_swiglu(const float *g, const float *u, uint16_t *out, int f) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_swiglu_fp32_to_bf16_avx10(g, u, out, 1, f);
#else
    ace_swiglu_fp32_to_bf16(g, u, out, 1, f);
#endif
}

static void ring_add_fp32(float *dst, const float *a, const float *b, size_t n) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_add_fp32_avx10(dst, a, b, n);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
#endif
}

static void ring_fp32_to_bf16(const float *src, uint16_t *dst, size_t n) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_fp32_to_bf16_avx10(src, dst, n);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = ace_fp32_to_bf16_rne(src[i]);
#endif
}

static void ring_softmax_bf16(const float *sc, float *scratch, uint16_t *prob,
                              unsigned rows, float scale) {
#ifdef ACE_ENABLE_AVX10_OPS
    ace_decode_softmax_bf16_avx10(sc, scratch, prob, rows, scale);
#else
    float peak = -INFINITY, sum = 0.0f;
    for (unsigned t = 0; t < rows; ++t) {
        float v = sc[t] * scale;
        scratch[t] = v;
        if (v > peak) peak = v;
    }
    for (unsigned t = 0; t < rows; ++t) {
        scratch[t] = expf(scratch[t] - peak);
        sum += scratch[t];
    }
    float inv = 1.0f / sum;
    for (unsigned t = 0; t < rows; ++t)
        prob[t] = ace_fp32_to_bf16_rne(scratch[t] * inv);
#endif
}

static inline int ring_phase_gate_would_block(const ace_decode_batch_t *batch, int is_kv_op) {
    const ace_phase_ctrl_t *ctrl = batch->pim_phase_ctrl;
    if (is_kv_op && ctrl && ctrl->cmd_class_mode) return 0;
    const volatile uint32_t *gate = ctrl ? &ctrl->gate : batch->pim_phase_gate;
    return gate && __atomic_load_n(gate, __ATOMIC_ACQUIRE) == 0u;
}

static void ring_wait_phase_gate(ace_decode_batch_t *batch, int is_kv_op) {
    ace_phase_ctrl_t *ctrl = batch->pim_phase_ctrl;
    if (is_kv_op && ctrl && ctrl->cmd_class_mode) return;
    const volatile uint32_t *gate = ctrl ? &ctrl->gate : batch->pim_phase_gate;
    if (!gate) return;
    if (__builtin_expect(__atomic_load_n(gate, __ATOMIC_ACQUIRE) != 0u, 1)) return;
    if (ctrl) ++ctrl->gate_hold_entries;
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    uint64_t t0 = ace_hw_cur_tick();
    uint64_t base_total = ctrl ? ctrl->total_wait_used_ticks : 0ULL;
    if (ctrl) {
        uint32_t g = __atomic_load_n(&ctrl->layer_gen, __ATOMIC_ACQUIRE);
        if (g != ctrl->dec_seen_layer_gen) {
            ctrl->dec_seen_layer_gen = g;
            ctrl->dec_layer_wait_base = base_total;
        }
    }
#endif
    const unsigned yield_lim = ctrl ? ctrl->spin_yield_limit : 4096u;
    unsigned spins = 0u;
    while (__atomic_load_n(gate, __ATOMIC_ACQUIRE) == 0u) {
        ACE_CPU_PAUSE();
        ++spins;
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
        if (ctrl && !ctrl->static_mode && (spins & 31u) == 0u) {
            uint64_t now = ace_hw_cur_tick();
            uint64_t dt = (now > t0) ? (now - t0) : 0ULL;
            uint32_t g = __atomic_load_n(&ctrl->layer_gen, __ATOMIC_ACQUIRE);
            if (g != ctrl->dec_seen_layer_gen) {
                ctrl->dec_seen_layer_gen = g;
                ctrl->dec_layer_wait_base = base_total + dt;
            }
            uint64_t l_bud = __atomic_load_n(&ctrl->layer_hold_budget_ticks, __ATOMIC_ACQUIRE);
            uint64_t t_bud = ace_phase_ctrl_eff_total_budget(ctrl);
            if (base_total + dt >= t_bud) {
                ++ctrl->rel_total_budget;
                ace_phase_ctrl_free(ctrl);
                break;
            }
            uint64_t l_used = (base_total + dt > ctrl->dec_layer_wait_base)
                                  ? (base_total + dt - ctrl->dec_layer_wait_base) : 0ULL;
            if (l_used >= l_bud) {
                ++ctrl->rel_layer_budget;
                ace_phase_ctrl_set_if_not_free(ctrl, 1u);
                break;
            }
        }
#endif
        if (spins >= yield_lim) {
            spins = 0u;
            sched_yield();
        }
    }
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    uint64_t t1 = ace_hw_cur_tick();
    if (t1 > t0) {
        uint64_t delta = t1 - t0;
        batch->pim_gate_wait_ticks += delta;
        if (ctrl) {
            uint64_t next_tot = ctrl->total_wait_used_ticks + delta;
            __atomic_store_n(&ctrl->total_wait_used_ticks, next_tot, __ATOMIC_RELEASE);
        }
    }
#endif
}

static uint64_t ring_submit_linear(ace_decode_batch_t *batch, ace_pim_device_t *dev,
                                   uint64_t owner, enum ace_pim_op lin_op, unsigned op_idx,
                                   uint32_t B, const uint16_t *x,
                                   const uint16_t *w_rm, const uint16_t *w_vnni,
                                   unsigned k, unsigned n, float **out_slot) {
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
    if (batch->dec_m16 && batch->dec_m16[op_idx] && batch->dec_ace_x && batch->dec_ace_y) {
        size_t y_elems = (size_t)B * n;
        size_t y_aligned = (y_elems + 15u) & ~(size_t)15u;
        if (dev->ring_y_cursor > dev->ring_y_cap || y_aligned > dev->ring_y_cap - dev->ring_y_cursor)
            abort();
        float *y_ptr = dev->ring_y + dev->ring_y_cursor;
        dev->ring_y_cursor += y_aligned;
        *out_slot = y_ptr;
        ace_proj_nobias_fn_t fn = batch->dec_m16[op_idx];
        for (uint32_t m0 = 0; m0 < B; m0 += 16u) {
            uint32_t rows = (B - m0 < 16u) ? (B - m0) : 16u;
            memset(batch->dec_ace_x, 0, (size_t)16u * k * sizeof(uint16_t));
            memcpy(batch->dec_ace_x, x + (size_t)m0 * k, (size_t)rows * k * sizeof(uint16_t));
            fn(batch->dec_ace_x, batch->dec_ace_x, batch->dec_ace_y, w_vnni);
            memcpy(y_ptr + (size_t)m0 * n, batch->dec_ace_y, (size_t)rows * n * sizeof(float));
        }
        ++dev->submitted;
        ++dev->ring_submitted;
        ++dev->completed;
        return dev->ring_submitted;
    }
#endif
    (void)batch; (void)op_idx; (void)w_vnni;
    return ace_ring_submit(dev, owner, lin_op, B, x, w_rm, k, n, NULL, 0, out_slot);
}

/* Patch 0016 + Phase 2: 6-Stage 100%-Overlapped Depth-64 Async Ring Pipeline
 *   ACE_Q    -> RMSNorm1(all B) + fire batched Q(B), K(B), V(B) [overlaps Prefill Q, K]
 *   ACE_K    -> keep Q/K/V streaming undisturbed
 *   ACE_V    -> wait V(B), bias+RoPE+KV publish + fire all B*Hkv GQA_QK(g) [overlaps Prefill V, Attn]
 *   ACE_O    -> wait GQA_QK, Softmax + fire all B*Hkv GQA_PV(g) [overlaps Prefill O]
 *   ACE_GATE -> wait GQA_PV, BF16 pack + fire batched O(B) [overlaps Prefill Gate]
 *   ACE_UP   -> wait O(B), Res1+RMSNorm2 + fire batched Gate(B), Up(B) [overlaps Prefill Up, SwiGLU]
 *   ACE_DOWN -> wait Up(B), SwiGLU + fire batched Down(B) [overlaps Prefill Down]
 *   ACE_FINISH -> wait Down(B), Res2 */
void ace_advance_decode_batch(void *state, int projection) {
    ace_decode_batch_t *batch = (ace_decode_batch_t *)state;
    if (!batch->count || !batch->steps) abort();
    const unsigned B = batch->count;
    ace_decode_progress_t *s0 = batch->steps;
    const ace_model_config_t *c = s0->cfg;
    const ace_layer_weights_t *b = s0->weights;
    ace_pim_device_t *dev = s0->dev;
    const int d = c->hidden_size, dh = c->head_dim;
    const int hq = c->num_q_heads, hkv = c->num_kv_heads;
    const int q = hq * dh, kv = hkv * dh, f = c->intermediate_size;
    const int g = hq / hkv;
    const enum ace_pim_op lin_op =
#if ACE_PANEL_WEIGHTS && !defined(ACE_HOST_REFERENCE)
        ACE_PANEL_GEMV;
#else
        ACE_GEMV;
#endif

    for (unsigned j = 0; j < B; ++j) {
        if (batch->steps[j].next != projection) abort();
        ++batch->steps[j].next;
    }

    switch (projection) {
    case ACE_Q: {
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            if (s->kv->rows != s->pos) abort();
            ring_rmsnorm(s->input, b->rms_attn_w, batch->x_batch + (size_t)j * d, d, c->rms_norm_eps);
#ifdef ACE_EXECUTION_GRAPH
            if (s->ws->graph && ace_graph_node(s->ws->graph, ACE_G_D_RMS)) abort();
#endif
        }
        ring_wait_phase_gate(batch, 0);
        ace_ring_reset_y(dev);
        batch->t_q = ring_submit_linear(batch, dev, s0->owner, lin_op, 0u, B, batch->x_batch, b->w_q_rm, b->w_q_vnni, d, q, &batch->y_q);
        batch->t_k = ring_submit_linear(batch, dev, s0->owner, lin_op, 1u, B, batch->x_batch, b->w_k_rm, b->w_k_vnni, d, kv, &batch->y_k);
        batch->t_v = ring_submit_linear(batch, dev, s0->owner, lin_op, 2u, B, batch->x_batch, b->w_v_rm, b->w_v_vnni, d, kv, &batch->y_v);
        break;
    }
    case ACE_K:
        /* Let Q(B), K(B), V(B) keep streaming concurrently with Prefill K_proj */
        break;
    case ACE_V: {
        /* P1 #3 streaming Q -> K -> V completion: process Q bias+RoPE while K/V
         * still stream on PIM, then K bias+RoPE+pack while V streams on PIM. */
        ace_ring_wait(dev, batch->t_q);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ace_layer_workspace_t *w = s->ws;
            if (c->has_qkv_bias)
                ring_add_fp32(w->q_fp32, batch->y_q + (size_t)j * q, b->b_q, (size_t)q);
            else
                memcpy(w->q_fp32, batch->y_q + (size_t)j * q, (size_t)q * sizeof(float));
            ace_rope_inplace_fp32(w->q_fp32, 1, hq, dh, s->pos, c->rope_theta);
        }
        ace_ring_wait(dev, batch->t_k);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ace_layer_workspace_t *w = s->ws;
            if (c->has_qkv_bias)
                ring_add_fp32(w->k_fp32, batch->y_k + (size_t)j * kv, b->b_k, (size_t)kv);
            else
                memcpy(w->k_fp32, batch->y_k + (size_t)j * kv, (size_t)kv * sizeof(float));
            ace_rope_inplace_fp32(w->k_fp32, 1, hkv, dh, s->pos, c->rope_theta);
            for (int n = 0; n < kv; ++n) {
                size_t ix = ace_panel32_index(s->kv->stride, s->pos, n);
                s->kv->k[ix] = ace_fp32_to_bf16_rne(w->k_fp32[n]);
            }
        }
        ace_ring_wait(dev, batch->t_v);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ace_layer_workspace_t *w = s->ws;
            if (c->has_qkv_bias)
                ring_add_fp32(w->v_scratch_fp32, batch->y_v + (size_t)j * kv, b->b_v, (size_t)kv);
            else
                memcpy(w->v_scratch_fp32, batch->y_v + (size_t)j * kv, (size_t)kv * sizeof(float));
#ifdef ACE_EXECUTION_GRAPH
            if (w->graph) {
                if (ace_graph_node(w->graph, ACE_G_D_Q) ||
                    ace_graph_node(w->graph, ACE_G_D_K) ||
                    ace_graph_node(w->graph, ACE_G_D_V) ||
                    ace_graph_node(w->graph, ACE_G_D_QKV_READY)) abort();
            }
#endif
            for (int n = 0; n < kv; ++n) {
                size_t ix = ace_panel32_index(s->kv->stride, s->pos, n);
                s->kv->v[ix] = ace_fp32_to_bf16_rne(w->v_scratch_fp32[n]);
            }
            ace_addressed_publish(dev, s->kv, s->owner, s->pos + 1);
#ifdef ACE_EXECUTION_GRAPH
            if (w->graph) {
                if (ace_graph_node(w->graph, ACE_G_D_ROPE) ||
                    ace_graph_node(w->graph, ACE_G_D_APPEND) ||
                    ace_graph_node(w->graph, ACE_G_D_VISIBLE)) abort();
            }
#endif
        }
        ring_wait_phase_gate(batch, 1);
        ace_ring_reset_y(dev);
        uint64_t first_t = 0, last_t = 0;
        unsigned slot = 0;
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ace_layer_workspace_t *w = s->ws;
            for (int kh = 0; kh < hkv; ++kh) {
                ring_fp32_to_bf16(w->q_fp32 + (size_t)kh * g * dh, batch->x_batch, (size_t)g * dh);
                last_t = ace_ring_submit(dev, s->owner, ACE_GQA_QK, (uint32_t)g,
                                         batch->x_batch, s->kv->k, (unsigned)dh,
                                         s->pos + 1, s->kv, (unsigned)(kh * dh),
                                         &batch->y_attn[slot++]);
                if (!first_t) first_t = last_t;
            }
        }
        batch->t_qk_first = first_t;
        batch->t_qk = last_t;
        break;
    }
    case ACE_O: {
        const float scale = 1.0f / sqrtf((float)dh);
        /* P1 #3 Streaming per-(j, kh) GQA_QK -> AVX-512F Softmax -> GQA_PV pipeline:
         * - When ring_y has room for PV outputs alongside in-flight QK outputs
         *   (e.g., all S<=1024 on 7B), fire each GQA_PV immediately after its own
         *   GQA_QK + Softmax so PIM stays continuously busy with zero idle bubble.
         * - When ring_y is tight (long S), still stream wait(t_qk_first + slot) +
         *   Softmax per-group while remaining QKs execute, then reset_y and fire PV. */
        size_t total_prob = 0;
        for (unsigned j = 0; j < B; ++j)
            total_prob += (size_t)hq * (batch->steps[j].pos + 1);
        if (total_prob > batch->x_batch_cap) abort();
        uint16_t *prob_buf = batch->x_batch;
        const size_t pv_slot_elems = (((size_t)g * (size_t)dh + 15u) / 16u) * 16u;
        const size_t pv_total = (size_t)B * (size_t)hkv * pv_slot_elems;
        const int can_stream_pv = (B * (unsigned)hkv > 1u) &&
                                  (dev->ring_y_cursor <= dev->ring_y_cap) &&
                                  (pv_total <= dev->ring_y_cap - dev->ring_y_cursor);
        size_t p_off = 0;
        unsigned slot = 0;
        uint64_t first_pv = 0, last_pv = 0;
        if (can_stream_pv) {
            ++batch->c2_stream_pv_calls;
            /* Candidate 2: Non-blocking CPU Softmax under phase gating.
             * If the gate closes mid-stream, finish draining remaining GQA_QK
             * responses and running CPU Softmax into prob_buf before waiting
             * on the gate, converting dead wait into useful CPU overlap. */
            int defer_pv = 0;
            unsigned defer_slot = 0;
            size_t defer_p_off = 0;
            for (unsigned j = 0; j < B; ++j) {
                ace_decode_progress_t *s = batch->steps + j;
                const unsigned rows = s->pos + 1;
                for (int kh = 0; kh < hkv; ++kh) {
                    ace_ring_wait(dev, batch->t_qk_first + slot);
                    const float *qk_grp = batch->y_attn[slot];
                    uint16_t *prob_grp = prob_buf + p_off;
                    for (int r = 0; r < g; ++r) {
                        ring_softmax_bf16(qk_grp + (size_t)r * rows, s->scores,
                                          prob_grp + (size_t)r * rows, rows, scale);
                    }
                    if (!defer_pv && batch->c2_enable_defer_pv &&
                        ring_phase_gate_would_block(batch, 1)) {
                        defer_pv = 1;
                        defer_slot = slot;
                        defer_p_off = p_off;
                        ++batch->c2_defer_pv_triggers;
                    }
                    if (!defer_pv) {
                        ring_wait_phase_gate(batch, 1);
                        last_pv = ace_ring_submit(dev, s->owner, ACE_GQA_PV, (uint32_t)g,
                                                  prob_grp, s->kv->v, rows,
                                                  (unsigned)dh, s->kv, (unsigned)(kh * dh),
                                                  &batch->y_attn[slot]);
                        if (!first_pv) first_pv = last_pv;
                    }
                    p_off += (size_t)g * rows;
                    ++slot;
                }
            }
            if (defer_pv) {
                ring_wait_phase_gate(batch, 1);
                unsigned cur_slot = 0;
                size_t cur_p_off = 0;
                for (unsigned j = 0; j < B; ++j) {
                    ace_decode_progress_t *s = batch->steps + j;
                    const unsigned rows = s->pos + 1;
                    for (int kh = 0; kh < hkv; ++kh) {
                        if (cur_slot >= defer_slot) {
                            ++batch->c2_defer_pv_cmds;
                            last_pv = ace_ring_submit(dev, s->owner, ACE_GQA_PV, (uint32_t)g,
                                                      prob_buf + cur_p_off, s->kv->v, rows,
                                                      (unsigned)dh, s->kv, (unsigned)(kh * dh),
                                                      &batch->y_attn[cur_slot]);
                            if (!first_pv) first_pv = last_pv;
                        }
                        cur_p_off += (size_t)g * rows;
                        ++cur_slot;
                    }
                }
                (void)defer_p_off;
            }
        } else {
            ++batch->c2_nonstream_pv_calls;
            for (unsigned j = 0; j < B; ++j) {
                ace_decode_progress_t *s = batch->steps + j;
                const unsigned rows = s->pos + 1;
                for (int kh = 0; kh < hkv; ++kh) {
                    ace_ring_wait(dev, batch->t_qk_first + slot);
                    const float *qk_grp = batch->y_attn[slot++];
                    for (int r = 0; r < g; ++r) {
                        ring_softmax_bf16(qk_grp + (size_t)r * rows, s->scores,
                                          prob_buf + p_off, rows, scale);
                        p_off += rows;
                    }
                }
            }
            ring_wait_phase_gate(batch, 1);
            ace_ring_reset_y(dev);
            slot = 0;
            p_off = 0;
            for (unsigned j = 0; j < B; ++j) {
                ace_decode_progress_t *s = batch->steps + j;
                const unsigned rows = s->pos + 1;
                for (int kh = 0; kh < hkv; ++kh) {
                    last_pv = ace_ring_submit(dev, s->owner, ACE_GQA_PV, (uint32_t)g,
                                              prob_buf + p_off, s->kv->v, rows,
                                              (unsigned)dh, s->kv, (unsigned)(kh * dh),
                                              &batch->y_attn[slot++]);
                    if (!first_pv) first_pv = last_pv;
                    p_off += (size_t)g * rows;
                }
            }
        }
        batch->t_pv_first = first_pv;
        batch->t_pv = last_pv;
        break;
    }
    case ACE_GATE: {
        /* Stream PV wait + AVX-512F BF16 pack per-(j, kh) while later PVs finish. */
        unsigned slot = 0;
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            uint16_t *dst = batch->x_batch + (size_t)j * q;
            for (int kh = 0; kh < hkv; ++kh) {
                ace_ring_wait(dev, batch->t_pv_first + slot);
                const float *pv_grp = batch->y_attn[slot++];
                ring_fp32_to_bf16(pv_grp, dst + (size_t)kh * g * dh, (size_t)g * dh);
#ifdef ACE_EXECUTION_GRAPH
                if (s->ws->graph) {
                    for (int r = 0; r < g; ++r) {
                        int head = kh * g + r;
                        if (ace_graph_head(s->ws->graph, ACE_G_D_QK, head) ||
                            ace_graph_head(s->ws->graph, ACE_G_D_SOFTMAX, head) ||
                            ace_graph_head(s->ws->graph, ACE_G_D_PV, head)) abort();
                    }
                }
#endif
            }
        }
        ring_wait_phase_gate(batch, 0);
        ace_ring_reset_y(dev);
        batch->t_o = ring_submit_linear(batch, dev, s0->owner, lin_op, 3u, B, batch->x_batch, b->w_o_rm, b->w_o_vnni, q, d, &batch->y_o);
        break;
    }
    case ACE_UP: {
        ace_ring_wait(dev, batch->t_o);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ace_layer_workspace_t *w = s->ws;
            const float *yo = batch->y_o + (size_t)j * d;
            ring_add_fp32(w->h_mid_fp32, yo, s->input, (size_t)d);
            ring_rmsnorm(w->h_mid_fp32, b->rms_ffn_w, batch->x_batch + (size_t)j * d, d, c->rms_norm_eps);
#ifdef ACE_EXECUTION_GRAPH
            if (w->graph) {
                if (ace_graph_node(w->graph, ACE_G_D_O) ||
                    ace_graph_node(w->graph, ACE_G_D_RES) ||
                    ace_graph_node(w->graph, ACE_G_D_FFN_NORM)) abort();
            }
#endif
        }
        ring_wait_phase_gate(batch, 0);
        ace_ring_reset_y(dev);
        ring_submit_linear(batch, dev, s0->owner, lin_op, 4u, B, batch->x_batch, b->w_gate_rm, b->w_gate_vnni, d, f, &batch->y_gate);
        batch->t_up = ring_submit_linear(batch, dev, s0->owner, lin_op, 5u, B, batch->x_batch, b->w_up_rm, b->w_up_vnni, d, f, &batch->y_up);
        break;
    }
    case ACE_DOWN: {
        ace_ring_wait(dev, batch->t_up);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            ring_swiglu(batch->y_gate + (size_t)j * f, batch->y_up + (size_t)j * f,
                        batch->x_batch + (size_t)j * f, f);
#ifdef ACE_EXECUTION_GRAPH
            if (s->ws->graph) {
                if (ace_graph_node(s->ws->graph, ACE_G_D_GATE) ||
                    ace_graph_node(s->ws->graph, ACE_G_D_UP) ||
                    ace_graph_node(s->ws->graph, ACE_G_D_SWIGLU)) abort();
            }
#endif
        }
        ring_wait_phase_gate(batch, 0);
        ace_ring_reset_y(dev);
        batch->t_down = ring_submit_linear(batch, dev, s0->owner, lin_op, 6u, B, batch->x_batch, b->w_down_rm, b->w_down_vnni, f, d, &batch->y_down);
        break;
    }
    case ACE_FINISH: {
        ace_ring_wait(dev, batch->t_down);
        for (unsigned j = 0; j < B; ++j) {
            ace_decode_progress_t *s = batch->steps + j;
            const float *yd = batch->y_down + (size_t)j * d;
            ring_add_fp32(s->output, yd, s->ws->h_mid_fp32, (size_t)d);
            if (s->program) s->pc = s->program_size;
#ifdef ACE_EXECUTION_GRAPH
            if (s->ws->graph) {
                if (ace_graph_node(s->ws->graph, ACE_G_D_DOWN) ||
                    ace_graph_node(s->ws->graph, ACE_G_D_ADD)) abort();
            }
#endif
        }
        break;
    }
    default:
        abort();
    }
}
#else
void ace_advance_decode_batch(void *state, int projection) {
    ace_decode_batch_t *batch = state;
    if (!batch->count || !batch->steps) abort();
    ace_decode_progress_t *last = batch->steps + batch->count - 1;
    if (last->next != projection) abort();
    if (projection > ACE_Q) finish_phase(last, projection - 1);
    for (unsigned j = 0; j < batch->count; ++j) {
        ace_decode_progress_t *s = batch->steps + j;
        issue_phase(s, projection);
        if (projection < ACE_FINISH && s != last) finish_phase(s, projection);
    }
}
#endif

void ace_advance_decode(void *state, int projection) {
    ace_decode_batch_t batch = {.steps=state, .count=1};
    ace_advance_decode_batch(&batch, projection);
}
