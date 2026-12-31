#include "ace/Runtime/ace_tensor.h"
#include "ace/Runtime/ace_addressed_pim.h"

#include <stdlib.h>
#include <string.h>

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
    const int tp8_ok = (job->tp8_single_read && tp == 8 && groups == 1 &&
                        c->num_kv_heads == 4 && (c->num_q_heads % 4) == 0 &&
                        (c->chunk_m % 16) == 0 &&
                        c->hidden_size % (32 * 8) == 0 &&
                        (c->num_kv_heads * c->head_dim) % (32 * 8) == 0);
    if (((tp != 2 && tp != 4) && !tp8_ok) || (groups != 1 && groups != 2 && groups != 4) ||
        (ftp != 2 && ftp != 4 && ftp != 8) || ftp < tp || (ftp % tp) ||
        (fgroups != 1 && fgroups != 2 && fgroups != 4) ||
        tid >= (unsigned)max_w || c->chunk_m % (16 * groups) ||
        c->chunk_m % (16 * fgroups) || c->chunk_m % max_w ||
        (c->chunk_m != 16 && c->chunk_m != 32 && c->chunk_m != 64 && c->chunk_m != 128) ||
        c->num_kv_heads <= 0 || (!tp8_ok && (c->num_kv_heads % tp)) ||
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

/* P94 Full 8-Core Single-Read GQA-Split TP8 Attention + Folded-Zigzag Causal Balance:
 *   - Phase ACE_TP_QKV (8 workers, groups=1): each core `tid` reads all M rows of x_norm_bf16
 *     and computes Q_shard (D/8 = 448 cols) + K_shard (KV/8 = 64 cols) + V_shard (KV/8 = 64 cols),
 *     publishing its 2 disjoint Panel32s of V directly into prefix->v (-31.5 MiB/layer DDR5 reads).
 *   - Phase ACE_TP_ATTN_O (8 workers, 4 GQA pairs `g = tid >> 1`, `sub = tid & 1`):
 *     1) Sibling cores (2g, 2g+1) assemble their GQA group's [M, 896] Q and [M, 128] K across
 *        disjoint even row halves [0, M/2) and [M/2, M), apply exact NeoX RoPE, pack K into
 *        VNNI-2, and publish K into prefix->k panels [4g..4g+3].
 *     2) After a 2-thread atomic pair fence, both cores execute Folded-Zigzag Causal Attention
 *        (pairing row `r` with `valid - 1 - r` -> exact 0% causal key-count imbalance!).
 *     3) After a second 2-thread pair fence, each core extracts its [M, 448] half of Attn_bf16
 *        and executes 8-way single-read O_proj (-24.5 MiB/layer DDR5 reads). */
static void attention_tp8_single_read(const ace_tensor_job_t *job, int phase, unsigned tid,
                                      float *partial, uint16_t *k_local, uint16_t *v_local,
                                      float *scores) {
    const ace_model_config_t *cfg = job->cfg;
    const ace_tensor_kernels_t *tk = job->kernels;
    const ace_layer_kernel_table_t *kt = &tk->projections;
    const int M = cfg->chunk_m;
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int q_shard = D / 8;                  /* 448 = 14 Panel32s */
    const int kv_shard = (Hkv * dh) / 8;        /* 64  =  2 Panel32s */
    const int q_grp_w = (Hq / Hkv) * dh;        /* 896 =  7 Q heads  */
    const int kv_grp_w = dh;                    /* 128 =  1 KV head  */
    const int valid = job->valid;
    const int pos = job->pos_offset;

    if (phase == ACE_TP_QKV) {
        if (tid == 0 && job->pim_phase_ctrl)
            ace_phase_ctrl_hold_tier1(job->pim_phase_ctrl, 0);

        uint16_t *x_norm = job->ws->x_norm_bf16;
        float *q_s = job->ws->q_fp32 + (size_t)tid * (size_t)M * (size_t)q_shard;
        float *k_s = job->ws->k_fp32 + (size_t)tid * (size_t)M * (size_t)kv_shard;
        float *v_s = job->ws->v_scratch_fp32 + (size_t)tid * (size_t)M * (size_t)kv_shard;
        const uint16_t *wq = job->weights->w_q_vnni + (size_t)tid * (size_t)q_shard * (size_t)D;
        const uint16_t *wk = job->weights->w_k_vnni + (size_t)tid * (size_t)kv_shard * (size_t)D;
        const uint16_t *wv = job->weights->w_v_vnni + (size_t)tid * (size_t)kv_shard * (size_t)D;
        const float *bq = cfg->has_qkv_bias ? (job->weights->b_q + (size_t)tid * (size_t)q_shard) : NULL;
        const float *bk = cfg->has_qkv_bias ? (job->weights->b_k + (size_t)tid * (size_t)kv_shard) : NULL;
        const float *bv = cfg->has_qkv_bias ? (job->weights->b_v + (size_t)tid * (size_t)kv_shard) : NULL;

        if (cfg->has_qkv_bias && tk->qkv_fused_bias) {
            tk->qkv_fused_bias(x_norm, q_s, wq, bq, k_s, wk, bk, v_s, wv, bv, v_local);
        } else if (!cfg->has_qkv_bias && tk->qkv_fused_nobias) {
            tk->qkv_fused_nobias(x_norm, q_s, wq, k_s, wk, v_s, wv, v_local);
        } else {
            if (cfg->has_qkv_bias && kt->q_proj_bias)
                kt->q_proj_bias(x_norm, x_norm, q_s, wq, bq);
            else
                kt->q_proj_nobias(x_norm, x_norm, q_s, wq);
            if (cfg->has_qkv_bias && kt->k_proj_bias)
                kt->k_proj_bias(x_norm, x_norm, k_s, wk, bk);
            else
                kt->k_proj_nobias(x_norm, x_norm, k_s, wk);
            if (cfg->has_qkv_bias && kt->v_proj_bias)
                kt->v_proj_bias(x_norm, x_norm, v_s, wv, bv, v_local);
            else
                kt->v_proj_nobias(x_norm, x_norm, v_s, wv, v_local);
        }
        if (tid == 0) {
            TP_EVENT(Q);
            TP_EVENT(K);
            TP_EVENT(V);
        }
        if (tk->unfused_v_epilogue) {
#ifdef ACE_ENABLE_AVX10_OPS
            ace_pack_fp32_to_pim_vnni2_avx10(v_s, v_local, M, kv_shard, 2);
#else
            ace_pack_fp32_to_pim_vnni2(v_s, v_local, M, kv_shard, 2);
#endif
        }
        /* Publish disjoint 2-Panel32 slice [tid*64 .. tid*64+63] into prefix->v */
        uint16_t *pv = job->prefix->v + ace_panel32_index(job->prefix->capacity, 0, (int)tid * kv_shard);
        for (int i = 0; i < valid; ++i) {
            int t = pos + i;
            for (int n = 0; n < kv_shard; ++n) {
                size_t src = ace_panel32_index(M, i, n);
                size_t dst = ace_panel32_index(job->prefix->capacity, t, n);
                pv[dst] = v_local[src];
            }
        }
        return;
    }

    /* Phase ACE_TP_ATTN_O: paired GQA group `g = tid >> 1`, sibling `sub = tid & 1` */
    if (!job->tp8_sync) abort();
    const unsigned g = tid >> 1u;
    const unsigned sub = tid & 1u;
    const int m_half = M / 2; /* Always even (8, 16, 32, 64) for M in {16, 32, 64, 128} */
    const int r_beg = (sub == 0u) ? 0 : m_half;
    const int r_cnt = m_half;

    const float *q_s0 = job->ws->q_fp32 + (size_t)(2u * g) * (size_t)M * (size_t)q_shard;
    const float *q_s1 = job->ws->q_fp32 + (size_t)(2u * g + 1u) * (size_t)M * (size_t)q_shard;
    const float *k_s0 = job->ws->k_fp32 + (size_t)(2u * g) * (size_t)M * (size_t)kv_shard;
    const float *k_s1 = job->ws->k_fp32 + (size_t)(2u * g + 1u) * (size_t)M * (size_t)kv_shard;

    /* QKV has joined all eight workers, so V scratch is dead. Keep K here:
     * another pair may already be packing O into up_fp32 while this pair
     * still writes K. Pair-local barriers cannot protect overlapping views. */
    if (cfg->intermediate_size < D || !job->ws->v_scratch_fp32) abort();
    float *q_grp = job->ws->gate_fp32 + (size_t)g * (size_t)M * (size_t)q_grp_w;
    float *k_grp = job->ws->v_scratch_fp32 + (size_t)g * (size_t)M * (size_t)kv_grp_w;
    for (int r = r_beg; r < r_beg + r_cnt; ++r) {
        memcpy(q_grp + (size_t)r * (size_t)q_grp_w,
               q_s0 + (size_t)r * (size_t)q_shard, (size_t)q_shard * sizeof(float));
        memcpy(q_grp + (size_t)r * (size_t)q_grp_w + (size_t)q_shard,
               q_s1 + (size_t)r * (size_t)q_shard, (size_t)q_shard * sizeof(float));
        memcpy(k_grp + (size_t)r * (size_t)kv_grp_w,
               k_s0 + (size_t)r * (size_t)kv_shard, (size_t)kv_shard * sizeof(float));
        memcpy(k_grp + (size_t)r * (size_t)kv_grp_w + (size_t)kv_shard,
               k_s1 + (size_t)r * (size_t)kv_shard, (size_t)kv_shard * sizeof(float));
    }

    ace_rope_inplace_fp32(q_grp + (size_t)r_beg * (size_t)q_grp_w,
                          r_cnt, Hq / Hkv, dh, pos + r_beg, cfg->rope_theta);
    ace_rope_inplace_fp32(k_grp + (size_t)r_beg * (size_t)kv_grp_w,
                          r_cnt, 1, dh, pos + r_beg, cfg->rope_theta);
    if (tid == 0) TP_EVENT(ROPE);

#ifdef ACE_ENABLE_AVX10_OPS
    ace_pack_fp32_to_pim_vnni2_avx10(k_grp + (size_t)r_beg * (size_t)kv_grp_w,
                                     k_local, r_cnt, kv_grp_w, 2);
#else
    ace_pack_fp32_to_pim_vnni2(k_grp + (size_t)r_beg * (size_t)kv_grp_w,
                               k_local, r_cnt, kv_grp_w, 2);
#endif
    if (tid == 0) TP_EVENT(KPACK);

    uint16_t *pk_grp = job->prefix->k + ace_panel32_index(job->prefix->capacity, 0, (int)g * kv_grp_w);
    uint16_t *pv_grp = job->prefix->v + ace_panel32_index(job->prefix->capacity, 0, (int)g * kv_grp_w);
    int half_valid = valid - r_beg;
    if (half_valid < 0) half_valid = 0;
    if (half_valid > r_cnt) half_valid = r_cnt;
    for (int i = 0; i < half_valid; ++i) {
        int t = pos + r_beg + i;
        for (int n = 0; n < kv_grp_w; ++n) {
            size_t src = ace_panel32_index(r_cnt, i, n);
            size_t dst = ace_panel32_index(job->prefix->capacity, t, n);
            pk_grp[dst] = k_local[src];
        }
    }

    /* Sibling pair barrier 1: wait for both halves of K_grp & Q_grp */
    __atomic_fetch_add(&job->tp8_sync[g], 1u, __ATOMIC_ACQ_REL);
    while (__atomic_load_n(&job->tp8_sync[g], __ATOMIC_ACQUIRE) < 2u) {
#if defined(__x86_64__)
        __asm__ __volatile__("pause");
#endif
    }

    if (tid == 0) {
        if (job->pim_phase_ctrl) {
            ace_phase_ctrl_open(job->pim_phase_ctrl);
        } else if (job->pim_phase_gate &&
                   __atomic_load_n(job->pim_phase_gate, __ATOMIC_RELAXED) == 0u) {
            __atomic_store_n(job->pim_phase_gate, 1u, __ATOMIC_RELEASE);
        }
    }

    /* Folded-Zigzag Causal Attention across sibling cores (sub=0, sub=1) */
    float *attn_f_grp = job->ws->attn_fp32 + (size_t)g * (size_t)M * (size_t)q_grp_w;
    uint16_t *attn_b_grp = job->ws->attn_bf16 + (size_t)g * (size_t)M * (size_t)q_grp_w;
    const int pad_start = (valid > r_beg) ? valid : r_beg;
    if (pad_start < r_beg + r_cnt) {
        memset(attn_b_grp + (size_t)pad_start * (size_t)q_grp_w, 0,
               (size_t)(r_beg + r_cnt - pad_start) * (size_t)q_grp_w * sizeof(uint16_t));
    }
    int row_ids[128];
    int n_rows = 0;
    for (int i = (int)sub; i < (valid + 1) / 2; i += 2) {
        int other = valid - 1 - i;
        row_ids[n_rows++] = i;
        if (other != i) row_ids[n_rows++] = other;
    }
    const float scale = 1.0f / __builtin_sqrtf((float)dh);
    int handled = 0;
#ifdef ACE_ENABLE_AVX10_OPS
    handled = ace_slice_causal_attn_avx10(q_grp, pk_grp, pv_grp,
                                          (unsigned)job->prefix->capacity,
                                          attn_f_grp, attn_b_grp, pos,
                                          row_ids, n_rows, Hq / Hkv, 1, dh, scale);
#endif
    if (!handled) {
        ace_model_config_t sub_c = *cfg;
        sub_c.num_q_heads = Hq / Hkv;
        sub_c.num_kv_heads = 1;
        ace_prefill_prefix_t p_grp = *job->prefix;
        p_grp.k = pk_grp;
        p_grp.v = pv_grp;
        for (int ri = 0; ri < n_rows; ++ri) {
            int row = row_ids[ri];
            ace_layer_workspace_t ws_r = *job->ws;
            ws_r.q_fp32 = q_grp + (size_t)row * (size_t)q_grp_w;
            ws_r.attn_fp32 = attn_f_grp + (size_t)row * (size_t)q_grp_w;
            ws_r.attn_bf16 = attn_b_grp + (size_t)row * (size_t)q_grp_w;
            sub_c.chunk_m = 1;
            ace_slice_attention(&sub_c, &ws_r, &p_grp, pos + row, 1, scores, 0);
        }
    }
    if (tid == 0) TP_EVENT(ATTN);

    if (tid == 0) {
        if (job->pim_phase_ctrl) {
            ace_phase_ctrl_hold_tier1(job->pim_phase_ctrl, 1);
        } else if (job->pim_phase_gate &&
                   __atomic_load_n(job->pim_phase_gate, __ATOMIC_RELAXED) == 1u) {
            __atomic_store_n(job->pim_phase_gate, 0u, __ATOMIC_RELEASE);
        }
    }

    /* Sibling pair barrier 2: wait for all M rows of attn_b_grp [M, 896] */
    __atomic_fetch_add(&job->tp8_sync[g], 1u, __ATOMIC_ACQ_REL);
    while (__atomic_load_n(&job->tp8_sync[g], __ATOMIC_ACQUIRE) < 4u) {
#if defined(__x86_64__)
        __asm__ __volatile__("pause");
#endif
    }

    /* Extract contiguous [M, 448] slice into L1/L2 scratch (inside idle up_fp32) and run 8-way O_proj */
    uint16_t *o_in = ((uint16_t *)job->ws->up_fp32) + (size_t)tid * (size_t)M * (size_t)q_shard;
    const size_t col_off = (size_t)sub * (size_t)q_shard;
    for (int r = 0; r < M; ++r) {
        memcpy(o_in + (size_t)r * (size_t)q_shard,
               attn_b_grp + (size_t)r * (size_t)q_grp_w + col_off,
               (size_t)q_shard * sizeof(uint16_t));
    }
    const uint16_t *wo = job->weights->w_o_vnni + ace_panel32_index(D, (int)tid * q_shard, 0);
    tk->o_partial(o_in, o_in, partial, wo);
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
    const int ftp = job_ffn_tp(job);
    const int rows = c->chunk_m / job_ffn_groups(job);
    const int width = c->intermediate_size / ftp;
    const size_t base = (size_t)tid * rows * width;
    const size_t col_offset = (size_t)rank * width * c->hidden_size;
    const uint16_t *x = job->ws->x_norm_bf16 + (size_t)r0 * c->hidden_size;
    float *gate = job->ws->gate_fp32 + base;
    float *up = job->ws->up_fp32 + base;
    uint16_t *swiglu = job->ws->swiglu_bf16 + base;

    /* P94 Pillar 3: Telemetry-Gated Guided Bulk-512 + Stealable-Tail-64 FFN Work-Stealing
     *   - Queries AcePimDoorbell[0x98] real-time per-rank PIM busy telemetry:
     *     * When no PIM ranks are busy (telem == 0, e.g., Solo Prefill or post-Decode layers),
     *       falls straight through to 1-shot `gate_up_swiglu_fused` (ZERO repack overhead!).
     *     * When PIM ranks are active (telem != 0), executes 86.5% local bulk in one
     *       2048-column call (`gate_up_swiglu_c512`) and dynamically steals the 13.5% fine
     *       64-col tail chunks (`5 * 8 = 40` chunks) from PIM-stalled straggler shards! */
    if (job->dynamic_ffn_steal && job_ffn_groups(job) == 1 && ftp == 8 &&
        fk->gate_up_swiglu_c64 && (width % 64) == 0 &&
        job->dyn_gu_cursor && job->dyn_gu_done) {
        const uint64_t telem0 = job->ffn_start_telemetry;
        if (telem0 != 0ULL) {
            const unsigned bulk_cols = (fk->gate_up_swiglu_c512 && width >= 2048) ? 2048u : 0u;
            const unsigned bulk_steps = bulk_cols / 2048u;             /* 1 single zero-extra-pack 2048-col bulk! */
            const unsigned tail_chunks = ((unsigned)width - bulk_cols) / 64u; /* 5 stealable 64-col chunks = 320 cols */
            for (unsigned b = 0; b < bulk_steps; ++b) {
                size_t w_off = ((size_t)rank * (size_t)width + (size_t)b * 2048u) * (size_t)c->hidden_size;
                uint16_t *out_p = job->ws->swiglu_bf16 + (size_t)rank * (size_t)rows * (size_t)width + (size_t)b * 2048u;
                fk->gate_up_swiglu_c512(x, out_p, job->weights->w_gate_vnni + w_off, job->weights->w_up_vnni + w_off);
            }
            /* Optional deterministic straggler hook for SDE forced-transfer verification:
             * bits [63:56] encode (delayed_rank + 1); bits [55:48] == 0xFF yields all 5
             * tail chunks of delayed_rank to sibling stealers deterministically. */
            const unsigned slow_tag = (unsigned)((telem0 >> 56) & 0xFFu);
            const unsigned slow_mode = (unsigned)((telem0 >> 48) & 0xFFu);
            const int force_yield_tail = (slow_tag != 0u && (unsigned)rank == (slow_tag - 1u) && slow_mode == 0xFFu);
#ifdef ACE_PAIRED_GQA_TP8
            unsigned executed = 0;
#endif
            unsigned idx;
            while (!force_yield_tail &&
                   (idx = __atomic_fetch_add(&job->dyn_gu_cursor[rank], 1u, __ATOMIC_RELAXED)) < tail_chunks) {
                size_t col_in_shard = (size_t)bulk_cols + (size_t)idx * 64u;
                size_t w_off = ((size_t)rank * (size_t)width + col_in_shard) * (size_t)c->hidden_size;
                uint16_t *out_p = job->ws->swiglu_bf16 + (size_t)rank * (size_t)rows * (size_t)width + col_in_shard;
                fk->gate_up_swiglu_c64(x, out_p, job->weights->w_gate_vnni + w_off, job->weights->w_up_vnni + w_off);
                __atomic_fetch_add(&job->dyn_gu_done[rank], 1u, __ATOMIC_RELEASE);
#ifdef ACE_PAIRED_GQA_TP8
                ++executed;
#endif
            }
            /* Steal from the least-progressed straggler shard (smallest cursor < tail_chunks). */
            for (; !force_yield_tail;) {
                int best_v = -1;
                unsigned best_cur = tail_chunks;
                for (int step = 1; step < 8; ++step) {
                    const int victim = (rank + step) & 7;
                    const unsigned cur = __atomic_load_n(&job->dyn_gu_cursor[victim], __ATOMIC_RELAXED);
                    if (cur < best_cur) {
                        best_cur = cur;
                        best_v = victim;
                    }
                }
                if (best_v < 0)
                    break;
                idx = __atomic_fetch_add(&job->dyn_gu_cursor[best_v], 1u, __ATOMIC_RELAXED);
                if (idx >= tail_chunks)
                    continue;
                size_t col_in_shard = (size_t)bulk_cols + (size_t)idx * 64u;
                size_t w_off = ((size_t)best_v * (size_t)width + col_in_shard) * (size_t)c->hidden_size;
                uint16_t *out_p = job->ws->swiglu_bf16 + (size_t)best_v * (size_t)rows * (size_t)width + col_in_shard;
                fk->gate_up_swiglu_c64(x, out_p, job->weights->w_gate_vnni + w_off, job->weights->w_up_vnni + w_off);
                __atomic_fetch_add(&job->dyn_gu_done[best_v], 1u, __ATOMIC_RELEASE);
#ifdef ACE_PAIRED_GQA_TP8
                ++executed;
#endif
                if (job->dyn_stolen_gu)
                    __atomic_fetch_add(job->dyn_stolen_gu, 1u, __ATOMIC_RELAXED);
            }
#ifdef ACE_PAIRED_GQA_TP8
            job->tail_calls[tid] += executed;
#endif
            while (__atomic_load_n(&job->dyn_gu_done[rank], __ATOMIC_ACQUIRE) < tail_chunks) {
#if defined(__x86_64__)
                __asm__ __volatile__("pause");
#endif
            }
            TP_EVENT(GATE);
            TP_EVENT(UP);
            TP_EVENT(SWIGLU);
            const size_t k_offset = ace_panel32_index(c->intermediate_size, rank * width, 0);
            fk->down_partial(swiglu, swiglu, partial, job->weights->w_down_vnni + k_offset);
            return;
        }
    }

    /* P94 Pillar 1: Zero-Spill Fused Gate+Up->SwiGLU->BF16 */
    if (fk->gate_up_swiglu_fused) {
        fk->gate_up_swiglu_fused(x, swiglu,
                                 job->weights->w_gate_vnni + col_offset,
                                 job->weights->w_up_vnni + col_offset);
        TP_EVENT(GATE);
        TP_EVENT(UP);
        TP_EVENT(SWIGLU);
        const size_t k_offset = ace_panel32_index(c->intermediate_size, rank * width, 0);
        fk->down_partial(swiglu, swiglu, partial, job->weights->w_down_vnni + k_offset);
        return;
    }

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
    if (job->tp8_single_read && (phase == ACE_TP_QKV || phase == ACE_TP_ATTN_O)) {
        attention_tp8_single_read(job, phase, tid, partial, k_local, v_local, scores);
        return;
    }
    if (phase == ACE_TP_QKV || (phase == ACE_TP_ATTN_O && job->groups > 1))
        attention(job, phase, tid, rank, r0, partial, k_local, v_local, scores);
    else
        abort();
}
