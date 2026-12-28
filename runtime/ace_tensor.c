#include "ace/Runtime/ace_tensor.h"
#include "ace/Runtime/ace_addressed_pim.h"

#include <stdlib.h>

#ifdef ACE_EXECUTION_GRAPH
#include "ace/Runtime/ace_graph.h"
#define TP_EVENT(op) do { \
    if (tid == 0 && job->ws->graph && ace_graph_node(job->ws->graph, ACE_G_P_##op)) abort(); \
} while (0)
#else
#define TP_EVENT(op) ((void)0)
#endif

static inline int job_ffn_tp(const ace_tensor_job_t *job) {
    return job->ffn_tp > 0 ? job->ffn_tp : job->tp;
}

static inline int job_ffn_groups(const ace_tensor_job_t *job) {
    return job->ffn_groups > 0 ? job->ffn_groups : job->groups;
}

static inline const ace_tensor_kernels_t *job_ffn_kernels(const ace_tensor_job_t *job) {
    return job->ffn_kernels ? job->ffn_kernels : job->kernels;
}

static void check_grid(const ace_tensor_job_t *job, unsigned tid) {
    const ace_model_config_t *c = job->cfg;
    const ace_prefill_prefix_t *p = job->prefix;
    const int tp = job->tp, groups = job->groups;
    const int ftp = job_ffn_tp(job), fgroups = job_ffn_groups(job);
    const int attn_w = tp * groups, ffn_w = ftp * fgroups;
    const int max_w = ffn_w > attn_w ? ffn_w : attn_w;
    if ((tp != 2 && tp != 4) || (groups != 1 && groups != 2 && groups != 4) ||
        (ftp != 2 && ftp != 4 && ftp != 8) || ftp < tp || (ftp % tp) ||
        (fgroups != 1 && fgroups != 2 && fgroups != 4) ||
        tid >= (unsigned)max_w || c->chunk_m % (16 * groups) ||
        c->chunk_m % (16 * fgroups) || c->chunk_m % max_w ||
        (c->chunk_m != 16 && c->chunk_m != 32 && c->chunk_m != 64) ||
        c->num_kv_heads <= 0 || c->num_kv_heads % tp ||
        c->num_q_heads < c->num_kv_heads || c->num_q_heads % c->num_kv_heads ||
        c->head_dim <= 0 || c->head_dim % 2 ||
        c->num_q_heads * c->head_dim != c->hidden_size ||
        c->hidden_size % (32 * tp) || c->intermediate_size % (32 * ftp) ||
        (c->num_kv_heads * c->head_dim) % (32 * tp) ||
        !job->kernels || !job_ffn_kernels(job) ||
        !job->partial || !p || !p->k || !p->v || p->capacity % 2 ||
        job->valid <= 0 || job->valid > c->chunk_m || job->pos_offset < 0 ||
        p->rows != job->pos_offset || job->pos_offset > p->capacity - job->valid)
        abort();
}

/* Each worker owns complete rows during both reductions and RMSNorm.
 * Rank order is fixed, independent of the order in which cores finish. */
static void reduce_and_norm(const ace_tensor_job_t *job, int phase, unsigned tid) {
    const ace_model_config_t *c = job->cfg;
    const int ftp = job_ffn_tp(job), fgroups = job_ffn_groups(job);
    const int attn_w = job->groups * job->tp, ffn_w = fgroups * ftp;
    const int workers = ffn_w > attn_w ? ffn_w : attn_w;
    const int rows = c->chunk_m / workers;
    const size_t count = (size_t)rows * c->hidden_size;
    const size_t start = tid * count;
    const size_t stride = (size_t)c->chunk_m * c->hidden_size;
    const float *input = job->h_in;
    const float *gamma = job->weights->rms_attn_w;
    if (phase != ACE_TP_NORM) {
        const int down = phase == ACE_TP_REDUCE_DOWN;
        const int red_tp = down ? ftp : job->tp;
        const float *residual = down ? job->ws->h_mid_fp32 : job->h_in;
        float *output = down ? job->h_out : job->ws->h_mid_fp32;
#ifdef ACE_ENABLE_AVX10_OPS
        ace_tp_reduce_res_rmsnorm_avx10(
            job->partial + start, stride, red_tp, residual + start, output + start,
            down ? NULL : job->weights->rms_ffn_w,
            down ? NULL : (job->ws->x_norm_bf16 + start),
            rows, c->hidden_size, c->rms_norm_eps);
        if (down) {
            TP_EVENT(DOWN);
        } else {
            TP_EVENT(O);
            TP_EVENT(FFN_NORM);
        }
        return;
#else
        for (size_t i = start; i < start + count; ++i) {
            float sum = job->partial[i];
            for (int rank = 1; rank < red_tp; ++rank)
                sum += job->partial[(size_t)rank * stride + i];
            output[i] = sum + residual[i];
        }
        if (down) {
            TP_EVENT(DOWN);
            return;
        }
        TP_EVENT(O);
        input = output;
        gamma = job->weights->rms_ffn_w;
#endif
    }
    uint16_t *x = job->ws->x_norm_bf16 + start;
#ifdef ACE_ENABLE_AVX10_OPS
    ace_rmsnorm_fp32_to_bf16_avx10(input + start, gamma, x, rows, c->hidden_size, c->rms_norm_eps);
#else
    ace_rmsnorm_fp32_to_bf16(input + start, gamma, x, rows, c->hidden_size, c->rms_norm_eps);
#endif
    if (phase == ACE_TP_NORM) TP_EVENT(RMS);
    else TP_EVENT(FFN_NORM);
}

/* Every rank owns a disjoint set of complete GQA groups. The activation
 * buffers are contiguous [row group, rank, local M, local width] views.
 * The published cache retains its original capacity and panel32 layout. */
static void attention(const ace_tensor_job_t *job, int phase, unsigned tid, int rank,
                      int r0, float *partial, uint16_t *k_local, uint16_t *v_local,
                      float *scores) {
    ace_model_config_t c = *job->cfg;
    c.chunk_m /= job->groups;
    c.num_q_heads /= job->tp;
    c.num_kv_heads /= job->tp;
    const int q = c.num_q_heads * c.head_dim;
    const int kv = c.num_kv_heads * c.head_dim;
    const size_t base = (size_t)tid * c.chunk_m;
    const int pos = job->pos_offset + r0;
    int valid = job->valid - r0;
    if (valid < 0) valid = 0;
    if (valid > c.chunk_m) valid = c.chunk_m;

    ace_layer_workspace_t ws = *job->ws;
    ws.x_norm_bf16 += (size_t)r0 * c.hidden_size;
    ws.q_fp32 += base * q;
    ws.k_fp32 += base * kv;
    ws.v_scratch_fp32 += base * kv;
    ws.attn_fp32 += base * q;
    ws.attn_bf16 += base * q;
    ace_prefill_prefix_t prefix = *job->prefix;
    const size_t cache_offset = ace_panel32_index(prefix.capacity, 0, rank * kv);
    prefix.k += cache_offset;
    prefix.v += cache_offset;

    if (phase == ACE_TP_QKV) {
        if (tid == 0 && job->pim_phase_ctrl)
            ace_phase_ctrl_hold_tier1(job->pim_phase_ctrl, 0);
        ace_layer_weights_t w = *job->weights;
        w.w_q_vnni += (size_t)rank * q * c.hidden_size;
        w.w_k_vnni += (size_t)rank * kv * c.hidden_size;
        w.w_v_vnni += (size_t)rank * kv * c.hidden_size;
        if (c.has_qkv_bias) {
            w.b_q += rank * q;
            w.b_k += rank * kv;
            w.b_v += rank * kv;
        }
        ace_slice_qkv_tensor(&c, job->kernels, &w, &ws, &prefix, pos, valid,
                             k_local, v_local, tid == 0);
        /* Only another row group can own earlier rows of these heads. */
        if (job->groups > 1) return;
    }
    if (tid == 0) {
        if (job->pim_phase_ctrl) {
            ace_phase_ctrl_open(job->pim_phase_ctrl);
        } else if (job->pim_phase_gate &&
                   __atomic_load_n(job->pim_phase_gate, __ATOMIC_RELAXED) == 0u) {
            __atomic_store_n(job->pim_phase_gate, 1u, __ATOMIC_RELEASE);
        }
    }
    ace_slice_attention(&c, &ws, &prefix, pos, valid, scores, tid == 0);
    if (tid == 0) {
        if (job->pim_phase_ctrl) {
            ace_phase_ctrl_hold_tier1(job->pim_phase_ctrl, 1);
        } else if (job->pim_phase_gate &&
                   __atomic_load_n(job->pim_phase_gate, __ATOMIC_RELAXED) == 1u) {
            __atomic_store_n(job->pim_phase_gate, 0u, __ATOMIC_RELEASE);
        }
    }
    const uint16_t *wo = job->weights->w_o_vnni + ace_panel32_index(c.hidden_size, rank * q, 0);
    job->kernels->o_partial(ws.attn_bf16, ws.attn_bf16, partial, wo);
}

static void ffn(const ace_tensor_job_t *job, unsigned tid, int rank, int r0, float *partial) {
    const ace_model_config_t *c = job->cfg;
    const ace_tensor_kernels_t *fk = job_ffn_kernels(job);
    const ace_layer_kernel_table_t *kt = &fk->projections;
    const int rows = c->chunk_m / job_ffn_groups(job);
    const int width = c->intermediate_size / job_ffn_tp(job);
    const size_t base = (size_t)tid * rows * width;
    const size_t col_offset = (size_t)rank * width * c->hidden_size;
    const uint16_t *x = job->ws->x_norm_bf16 + (size_t)r0 * c->hidden_size;
    float *gate = job->ws->gate_fp32 + base;
    float *up = job->ws->up_fp32 + base;
    uint16_t *swiglu = job->ws->swiglu_bf16 + base;
    if (fk->gate_up_fused) {
        fk->gate_up_fused(x, gate, job->weights->w_gate_vnni + col_offset,
                          up, job->weights->w_up_vnni + col_offset);
        TP_EVENT(GATE);
        TP_EVENT(UP);
    } else {
        kt->gate_proj(x, x, gate, job->weights->w_gate_vnni + col_offset);
        TP_EVENT(GATE);
        kt->up_proj(x, x, up, job->weights->w_up_vnni + col_offset);
        TP_EVENT(UP);
    }
#ifdef ACE_ENABLE_AVX10_OPS
    ace_swiglu_fp32_to_bf16_avx10(gate, up, swiglu, rows, width);
#else
    ace_swiglu_fp32_to_bf16(gate, up, swiglu, rows, width);
#endif
    TP_EVENT(SWIGLU);
    const size_t k_offset = ace_panel32_index(c->intermediate_size, rank * width, 0);
    fk->down_partial(swiglu, swiglu, partial, job->weights->w_down_vnni + k_offset);
}

void ace_tensor_phase(const ace_tensor_job_t *job, int phase, unsigned tid,
                      uint16_t *k_local, uint16_t *v_local, float *scores) {
    if (phase == ACE_TP_NORM) check_grid(job, tid);
    if (phase == ACE_TP_NORM || phase == ACE_TP_REDUCE_O || phase == ACE_TP_REDUCE_DOWN) {
        if (tid == 0 && job->pim_phase_ctrl)
            ace_phase_ctrl_open_aux(job->pim_phase_ctrl);
        reduce_and_norm(job, phase, tid);
        return;
    }
    if (phase == ACE_TP_FFN) {
        if (tid == 0 && job->pim_phase_ctrl)
            ace_phase_ctrl_hold_ffn(job->pim_phase_ctrl);
        const int ftp = job_ffn_tp(job);
        const int fgroups = job_ffn_groups(job);
        const int frank = (int)tid % ftp;
        const int fr0 = ((int)tid / ftp) * (job->cfg->chunk_m / fgroups);
        const size_t fstart = ((size_t)frank * job->cfg->chunk_m + fr0) * job->cfg->hidden_size;
        ffn(job, tid, frank, fr0, job->partial + fstart);
        return;
    }
    const int rank = (int)tid % job->tp;
    const int r0 = ((int)tid / job->tp) * (job->cfg->chunk_m / job->groups);
    const size_t start = ((size_t)rank * job->cfg->chunk_m + r0) * job->cfg->hidden_size;
    float *partial = job->partial + start;
    if (phase == ACE_TP_QKV || (phase == ACE_TP_ATTN_O && job->groups > 1))
        attention(job, phase, tid, rank, r0, partial, k_local, v_local, scores);
    else
        abort();
}
