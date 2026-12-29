#ifndef ACE_RUNTIME_CORUN_POLICY_H
#define ACE_RUNTIME_CORUN_POLICY_H

#include "ace/Runtime/ace_phase.h"
#include "ace/Runtime/ace_stage_profile.h"

/* Unified P93 2A+2B Co-Optimization Policy:
 *   - Option 2A: Bidirectional contention gating across partial-layer Host-Gate
 *     (k_ovlp in {0..P}) and Attention-window PIM-Gate (Controller v2).
 *   - Option 2B: Dual-concurrency shared-Panel32 kernel tables:
 *       CORUN4 (TP4/FFN4, 4 active cores, no software prefetch) vs
 *       SOLO8  (TP4/FFN8, 8 active cores, double-buffered TFP),
 *     with dynamic per-layer handover to SOLO8 as soon as Decode finishes. */
enum ace_corun_policy {
    ACE_CORUN_OFF          = 0,
    ACE_CORUN_JOINT        = 1, /* Full 2A + 2B joint search + handover */
    ACE_CORUN_SEQUENTIAL   = 2, /* Solo winner (SOLO8) + whole-window {0, P} */
    ACE_CORUN_2A_ONLY      = 3, /* Solo winner (SOLO8) + k_ovlp in {0..P} */
    ACE_CORUN_2B_ONLY      = 4, /* {CORUN4, SOLO8} + handover, whole-window {0, P} */
    ACE_CORUN_FIXED_CORUN4 = 5, /* Diagnostic fixed CORUN4 (no handover), {0, P} */
    ACE_CORUN_FIXED_SOLO8  = 6  /* Diagnostic fixed SOLO8, {0, P} */
};

enum ace_corun_kernel {
    ACE_CORUN_KERNEL_CORUN4 = 0,
    ACE_CORUN_KERNEL_SOLO8  = 1
};

enum ace_corun_mode {
    ACE_CORUN_MODE_SERIAL     = 0, /* k_ovlp = 0 */
    ACE_CORUN_MODE_IMMEDIATE  = 1, /* k_ovlp = p_layers, pim_gated = 0 */
    ACE_CORUN_MODE_PIM_GATED  = 2, /* k_ovlp = p_layers, pim_gated = 1 */
    ACE_CORUN_MODE_HOST_GATED = 3  /* 1 <= k_ovlp < p_layers, pim_gated = 0 */
};

enum ace_corun_reason {
    ACE_CORUN_OK          = 0,
    ACE_CORUN_NO_FEASIBLE = 1
};

#define ACE_CORUN_MAX_LAYERS  28u
#define ACE_CORUN_MAX_OPTIONS 64u

typedef struct {
    double gemm_work_per_us; /* (qkv + o + ffn) v3 time_work per solo GEMM us */
    double ffn_work_per_us;  /* ffn v3 time_work per solo FFN us */
    double prefill_loss;     /* fraction of Prefill GEMM progress lost during overlap */
    double decode_loss;      /* fraction of Decode progress lost during GEMM overlap */
} ace_corun_bucket_service_t;

typedef struct {
    const ace_compiled_model_profile_t *profile;
    const char *id;
    ace_corun_bucket_service_t service[3]; /* padded M16, M32, M64 */
} ace_corun_variant_t;

typedef struct {
    const char *id;
    double decode_time_scale;       /* 0P7D-calibrated scale on base 1L Decode model */
    double attn_us_per_worker_elem; /* on-chip causal attention us per worker dot-product */
    ace_corun_variant_t variants[2];
} ace_corun_catalog_t;

typedef struct {
    uint32_t rows, pos, p_layers, d_layers, batch;
    uint64_t kv_sum;
    uint32_t budget_us;
} ace_corun_window_t;

typedef struct {
    uint32_t kernel, mode, k_ovlp, handover, feasible;
    double roi_us, decode_us, host_gate_wait_us;
} ace_corun_point_t;

typedef struct {
    ace_corun_point_t selected;
    uint32_t fallback, solo_kernel, count;
    ace_corun_point_t options[ACE_CORUN_MAX_OPTIONS];
} ace_corun_decision_t;

typedef struct {
    ace_corun_window_t window;
    ace_corun_point_t selected;
    uint32_t policy, fallback, solo_kernel, count;
    uint32_t dispatched, bound_layers, corun4_layers, solo8_layers;
    uint32_t actual_mode, actual_k_ovlp;
    uint64_t selector_ticks, decode_end_ticks, host_gate_wait_ticks;
    const char *catalog, *profile;
} ace_corun_record_t;

static inline int ace_corun_faster(const ace_corun_point_t *a, const ace_corun_point_t *b) {
    if (a->roi_us != b->roi_us) return a->roi_us < b->roi_us;
    if (a->decode_us != b->decode_us) return a->decode_us < b->decode_us;
    if (a->mode != b->mode) return a->mode < b->mode;
    if (a->k_ovlp != b->k_ovlp) return a->k_ovlp > b->k_ovlp;
    return a->kernel < b->kernel;
}

static inline double ace_corun_decode_clean_us(const ace_corun_catalog_t *cat,
                                               const ace_compiled_model_profile_t *prof,
                                               uint32_t d_layers, uint32_t batch,
                                               uint64_t kv_sum) {
    if (!d_layers || !batch) return 0.0;
    const ace_hw_stage_calib_t hw = ace_default_hw_stage_calib();
    uint32_t mb = prof->decode.decode_micro_batch ? prof->decode.decode_micro_batch : batch;
    uint32_t groups = (batch + mb - 1u) / mb;
    double pim_bytes = (double)groups * (double)prof->decode.weight_bytes_per_layer +
                       (double)prof->decode.kv_bytes_per_token_per_layer * (double)kv_sum;
    double cmds = (double)groups * (double)prof->decode.linear_cmds_per_microbatch +
                  (double)batch * (double)prof->decode.kv_cmds_per_req;
    double pim_act_1l = pim_bytes / hw.pim_bw_bytes_per_us + cmds * hw.pim_cmd_us;
    double cpu_1l = hw.decode_cpu_fixed_us +
                    (double)prof->num_q_heads * (double)kv_sum * hw.decode_cpu_us_per_hq_tok;
    return (double)d_layers * (pim_act_1l + cpu_1l) * cat->decode_time_scale;
}

static inline void ace_corun_prefill_1l_segments(const ace_corun_catalog_t *cat,
                                                 uint32_t vk, uint32_t rows, uint32_t pos,
                                                 double *t_qkv_out, double *t_attn_out,
                                                 double *t_post_out) {
    uint32_t eff_rows = rows ? rows : 64u;
    uint32_t bidx = ace_profile_bucket_index(eff_rows);
    const ace_corun_variant_t *v = &cat->variants[vk];
    const ace_compiled_model_profile_t *p = v->profile;
    const ace_m_bucket_profile_t *b = &p->buckets[bidx];
    const ace_corun_bucket_service_t *s = &v->service[bidx];
    double w_qkv = b->stages[ACE_STAGE_QKV].time_work;
    double w_o   = b->stages[ACE_STAGE_O_PROJ].time_work;
    double w_ffn = b->stages[ACE_STAGE_FFN].time_work;
    double w_tot = w_qkv + w_o + w_ffn;
    double t_gemm = w_tot / s->gemm_work_per_us;
    double t_qkv = (w_tot > 0.0) ? (t_gemm * (w_qkv / w_tot)) : 0.0;
    double t_post = t_gemm - t_qkv;
    uint32_t attn_w = b->attn_groups * b->tp_attn;
    if (!attn_w) attn_w = 1u;
    uint64_t kv_ws = ace_profile_kv_workset_bytes_per_core(p, bidx, pos, eff_rows);
    double spill = ace_prof_max_f(0.0, ((double)kv_ws - 524288.0) / 524288.0);
    double avg_kv = (double)pos + 0.5 * (double)eff_rows;
    double t_attn = (((double)eff_rows * (double)p->num_q_heads * avg_kv) / (double)attn_w) *
                    cat->attn_us_per_worker_elem * (1.0 + 0.05 * ace_prof_min_f(1.5, spill));
    *t_qkv_out = t_qkv;
    *t_attn_out = t_attn;
    *t_post_out = t_post;
}

static inline void ace_corun_advance_segment(double seg_work, int is_gemm, int hold_pim,
                                             double hold_cap_rem, double r_p_gemm,
                                             double r_d_gemm, double *t, double *d_rem,
                                             double *t_d_done, double *pim_wait) {
    double p_rem = seg_work;
    if (p_rem <= 1e-12) return;
    if (*d_rem > 1e-9 && is_gemm && hold_pim && hold_cap_rem > 1e-9) {
        double dt_hold = ace_prof_min_f(p_rem, hold_cap_rem);
        *t += dt_hold;
        p_rem -= dt_hold;
        *pim_wait += dt_hold;
    }
    if (p_rem <= 1e-12) return;
    if (*d_rem > 1e-9) {
        double rp = is_gemm ? r_p_gemm : 1.0;
        double rd = is_gemm ? r_d_gemm : 1.0;
        double dt_ovlp = ace_prof_min_f(p_rem / rp, *d_rem / rd);
        *t += dt_ovlp;
        p_rem -= dt_ovlp * rp;
        *d_rem -= dt_ovlp * rd;
        if (*d_rem <= 1e-9) {
            *d_rem = 0.0;
            *t_d_done = *t;
        }
    }
    if (p_rem > 1e-12) {
        *t += p_rem;
    }
}

static inline void ace_corun_simulate_option(const ace_corun_catalog_t *cat,
                                             uint32_t kernel, uint32_t mode,
                                             uint32_t k_ovlp, uint32_t handover,
                                             const ace_corun_window_t *w,
                                             double *roi_out, double *decode_out,
                                             double *hg_wait_out) {
    const ace_compiled_model_profile_t *p_solo = cat->variants[ACE_CORUN_KERNEL_SOLO8].profile;
    double d_clean = ace_corun_decode_clean_us(cat, p_solo, w->d_layers, w->batch, w->kv_sum);
    if (!w->p_layers) {
        *roi_out = d_clean;
        *decode_out = d_clean;
        *hg_wait_out = 0.0;
        return;
    }
    double qkv_u[2], attn_u[2], post_u[2];
    for (uint32_t k = 0; k < 2u; ++k)
        ace_corun_prefill_1l_segments(cat, k, w->rows, w->pos, &qkv_u[k], &attn_u[k], &post_u[k]);

    if (mode == ACE_CORUN_MODE_SERIAL || !w->d_layers || !w->batch || k_ovlp == 0u) {
        uint32_t sk = handover ? (uint32_t)ACE_CORUN_KERNEL_SOLO8 : kernel;
        double p_clean = (double)w->p_layers * (qkv_u[sk] + attn_u[sk] + post_u[sk]);
        *roi_out = d_clean + p_clean;
        *decode_out = d_clean;
        *hg_wait_out = 0.0;
        return;
    }

    uint32_t bidx = ace_profile_bucket_index(w->rows ? w->rows : 64u);
    double t = 0.0, d_rem = d_clean, t_d_done = 0.0, hg_wait = 0.0, pim_wait = 0.0;
    int pim_gated = (mode == ACE_CORUN_MODE_PIM_GATED);

    for (uint32_t l = 0; l < w->p_layers; ++l) {
        if (l == k_ovlp && d_rem > 1e-9) {
            t += d_rem;
            hg_wait += d_rem;
            d_rem = 0.0;
            t_d_done = t;
        }
        uint32_t cur_k = (handover && d_rem <= 1e-9) ? (uint32_t)ACE_CORUN_KERNEL_SOLO8 : kernel;
        const ace_corun_bucket_service_t *svc = &cat->variants[cur_k].service[bidx];
        double rp = ace_prof_max_f(0.05, 1.0 - svc->prefill_loss);
        double rd = ace_prof_max_f(0.05, 1.0 - svc->decode_loss);
        double p1l = qkv_u[cur_k] + attn_u[cur_k] + post_u[cur_k];

        int hold_a = 0, hold_c = 0;
        double cap_a = 0.0, cap_c = 0.0;
        if (pim_gated && d_rem > 1e-9 && d_clean < 1.15 * (double)w->p_layers * p1l) {
            double rem_pl = (double)(w->p_layers - l);
            double sl_a = ace_prof_stage_slack_v2(rem_pl * p1l, rem_pl * attn_u[cur_k], d_rem);
            if (sl_a > 0.0) {
                hold_a = 1;
                cap_a = sl_a;
            }
        }
        ace_corun_advance_segment(qkv_u[cur_k], 1, hold_a, cap_a, rp, rd,
                                  &t, &d_rem, &t_d_done, &pim_wait);
        ace_corun_advance_segment(attn_u[cur_k], 0, 0, 0.0, rp, rd,
                                  &t, &d_rem, &t_d_done, &pim_wait);
        if (pim_gated && l + 1u < w->p_layers && d_rem > 1e-9 &&
            d_clean < 1.15 * (double)w->p_layers * p1l) {
            double fut_pl = (double)(w->p_layers - 1u - l);
            double sl_c = ace_prof_stage_slack_v2(post_u[cur_k] + fut_pl * p1l,
                                                  fut_pl * attn_u[cur_k], d_rem);
            double excess = ace_prof_max_f(0.0, sl_c - fut_pl * qkv_u[cur_k]);
            if (excess >= 0.70 * post_u[cur_k] && excess > 0.0) {
                hold_c = 1;
                cap_c = excess;
            }
        }
        ace_corun_advance_segment(post_u[cur_k], 1, hold_c, cap_c, rp, rd,
                                  &t, &d_rem, &t_d_done, &pim_wait);
    }
    if (d_rem > 1e-9) {
        t += d_rem;
        d_rem = 0.0;
        t_d_done = t;
    }
    *roi_out = t;
    *decode_out = t_d_done;
    *hg_wait_out = hg_wait;
}

static inline void ace_corun_add_point(ace_corun_decision_t *out,
                                       const ace_corun_catalog_t *cat,
                                       uint32_t k, uint32_t mode, uint32_t k_ovlp,
                                       uint32_t handover, const ace_corun_window_t *w) {
    ace_corun_point_t *p = out->options + out->count++;
    p->kernel = k;
    p->mode = mode;
    p->k_ovlp = k_ovlp;
    p->handover = handover;
    ace_corun_simulate_option(cat, k, mode, k_ovlp, handover, w,
                              &p->roi_us, &p->decode_us, &p->host_gate_wait_us);
    p->feasible = (!w->budget_us || p->decode_us <= (double)w->budget_us) ? 1u : 0u;
}

static inline int ace_corun_decide(const ace_corun_catalog_t *catalog, uint32_t policy,
                                   const ace_corun_window_t *w, ace_corun_decision_t *out) {
    if (!catalog || !w || !out || !catalog->id ||
        policy < ACE_CORUN_JOINT || policy > ACE_CORUN_FIXED_SOLO8 ||
        w->rows > 64u || w->batch > 64u || w->p_layers > ACE_CORUN_MAX_LAYERS ||
        (!w->rows != !w->p_layers) || (!w->batch != !w->d_layers) ||
        (!w->batch != !w->kv_sum) || w->kv_sum < w->batch ||
        (!w->rows && !w->batch) ||
        !(catalog->decode_time_scale > 0.0 && catalog->decode_time_scale < 10.0) ||
        !(catalog->attn_us_per_worker_elem > 0.0 && catalog->attn_us_per_worker_elem < 10.0))
        return -1;

    const uint32_t idx = ace_profile_bucket_index(w->rows ? w->rows : 64u);
    const int paired = (w->p_layers > 0u && w->batch > 0u);
    const uint32_t handover = (policy == ACE_CORUN_FIXED_CORUN4) ? 0u : 1u;

    out->count = 0u;
    out->fallback = ACE_CORUN_OK;
    out->solo_kernel = ACE_CORUN_KERNEL_SOLO8;

    double best_clean = 0.0;
    for (uint32_t k = 0; k < 2u; ++k) {
        const ace_corun_variant_t *v = &catalog->variants[k];
        const ace_compiled_model_profile_t *p = v->profile;
        const ace_corun_bucket_service_t *s = &v->service[idx];
        if (!p || !v->id || p->version != 3u || p->decode.decode_micro_batch ||
            w->p_layers > p->num_layers || w->d_layers > p->num_layers ||
            !(s->gemm_work_per_us > 0.0 && s->gemm_work_per_us < 1e12 &&
              s->ffn_work_per_us > 0.0 && s->ffn_work_per_us < 1e12 &&
              s->prefill_loss >= 0.0 && s->prefill_loss < 1.0 &&
              s->decode_loss >= 0.0 && s->decode_loss < 1.0))
            return -1;
        double qkv_1l = 0.0, attn_1l = 0.0, post_1l = 0.0;
        ace_corun_prefill_1l_segments(catalog, k, w->rows, w->pos, &qkv_1l, &attn_1l, &post_1l);
        double solo_1l = qkv_1l + attn_1l + post_1l;
        if (!k || solo_1l < best_clean) {
            best_clean = solo_1l;
            out->solo_kernel = k;
        }
        /* Serial point: use handover=0 for each variant's own Serial option so
         * solo Prefill comparison & diagnostic fixed-CORUN4 Serial stay distinct. */
        ace_corun_add_point(out, catalog, k, ACE_CORUN_MODE_SERIAL, 0u, 0u, w);
        if (!paired) continue;
        for (uint32_t ko = 1u; ko < w->p_layers; ++ko) {
            ace_corun_add_point(out, catalog, k, ACE_CORUN_MODE_HOST_GATED, ko, handover, w);
        }
        ace_corun_add_point(out, catalog, k, ACE_CORUN_MODE_IMMEDIATE, w->p_layers, handover, w);
        if (ace_phase_eligible(w->pos, 1u)) {
            ace_corun_add_point(out, catalog, k, ACE_CORUN_MODE_PIM_GATED, w->p_layers, handover, w);
        }
    }

    const ace_corun_point_t *best = NULL, *serial = NULL;
    for (uint32_t i = 0; i < out->count; ++i) {
        const ace_corun_point_t *p = &out->options[i];
        if (policy == ACE_CORUN_SEQUENTIAL &&
            (p->kernel != out->solo_kernel || p->mode == ACE_CORUN_MODE_HOST_GATED))
            continue;
        if (policy == ACE_CORUN_2A_ONLY && p->kernel != out->solo_kernel)
            continue;
        if (policy == ACE_CORUN_2B_ONLY &&
            (p->mode == ACE_CORUN_MODE_HOST_GATED ||
             (p->mode == ACE_CORUN_MODE_SERIAL && p->kernel != out->solo_kernel)))
            continue;
        if (policy == ACE_CORUN_JOINT &&
            (p->mode == ACE_CORUN_MODE_SERIAL && p->kernel != out->solo_kernel))
            continue;
        if (policy == ACE_CORUN_FIXED_CORUN4 &&
            (p->kernel != ACE_CORUN_KERNEL_CORUN4 || p->mode == ACE_CORUN_MODE_HOST_GATED))
            continue;
        if (policy == ACE_CORUN_FIXED_SOLO8 &&
            (p->kernel != ACE_CORUN_KERNEL_SOLO8 || p->mode == ACE_CORUN_MODE_HOST_GATED))
            continue;
        if (p->mode == ACE_CORUN_MODE_SERIAL && (!serial || ace_corun_faster(p, serial)))
            serial = p;
        if (p->feasible && (!best || ace_corun_faster(p, best)))
            best = p;
    }
    if (!serial) return -1;
    out->selected = best ? *best : *serial;
    if (!best) out->fallback = ACE_CORUN_NO_FEASIBLE;
    return 0;
}

#endif /* ACE_RUNTIME_CORUN_POLICY_H */
