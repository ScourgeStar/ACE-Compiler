#include "ace/Runtime/ace_addressed_pim.h"

#include <math.h>
#include <stdlib.h>

#ifdef ACE_EXECUTION_GRAPH
#include "ace/Runtime/ace_graph.h"
#define DEC(op) do { if (w->graph && ace_graph_node(w->graph,ACE_G_D_##op)) abort(); } while (0)
#define HEAD(op) do { if (w->graph && ace_graph_head(w->graph,ACE_G_D_##op,head)) abort(); } while (0)
#else
#define DEC(op) ((void)0)
#define HEAD(op) ((void)0)
#endif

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

/* One device, one outstanding command. Complete the previous projection
 * before changing owners. Only the final lane's projection can remain in
 * flight while ACE processes the independent prompt. */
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

void ace_advance_decode(void *state, int projection) {
    ace_decode_batch_t batch = {.steps=state, .count=1};
    ace_advance_decode_batch(&batch, projection);
}
