#ifndef ACE_RUNTIME_JOINT_POLICY_H
#define ACE_RUNTIME_JOINT_POLICY_H

#include "ace/Runtime/ace_phase.h"
#include "ace/Runtime/ace_stage_profile.h"

/* Shared by the production queue, the sliced O3 guest and the host probe.
 * Durations are microseconds, KV includes the just-consumed Decode token.
 * A zero budget disables filtering. The bound is for Decode service, not ITL. */
enum ace_joint_policy {
    ACE_JOINT_OFF = 0, ACE_JOINT_SEARCH = 1, ACE_JOINT_SEQUENTIAL = 2,
    ACE_JOINT_TF_ONLY = 3, ACE_JOINT_TFP_ONLY = 4
};
enum ace_joint_kernel { ACE_KERNEL_TF = 0, ACE_KERNEL_TFP = 1 };
enum ace_joint_reason { ACE_JOINT_OK = 0, ACE_JOINT_NO_FEASIBLE = 1 };

typedef struct {
    const ace_compiled_model_profile_t *profile;
    const char *id;
    ace_ffn_service_t service[3]; /* padded M16, M32, M64 */
} ace_joint_variant_t;

typedef struct {
    const char *id;
    ace_joint_variant_t variants[2];
} ace_joint_catalog_t;

typedef struct {
    uint32_t rows, pos, p_layers, d_layers, batch;
    uint64_t kv_sum;
    uint32_t budget_us;
} ace_joint_window_t;

typedef struct {
    uint32_t kernel, mode, feasible;
    double roi_us, decode_us;
} ace_joint_point_t;

typedef struct {
    ace_joint_point_t selected;
    uint32_t fallback, solo_kernel, count;
    ace_joint_point_t options[6];
} ace_joint_decision_t;

/* The driver and the production runtime retain the same compact receipt
 * until after WORKEND. Ticks use the simulator clock and are zero on SDE. */
typedef struct {
    ace_joint_window_t window;
    ace_joint_point_t selected;
    uint32_t policy, fallback, solo_kernel, count, dispatched, bound_layers, actual_mode;
    uint64_t selector_ticks, decode_end_ticks;
    const char *catalog, *profile;
} ace_joint_record_t;

static inline int ace_joint_faster(const ace_joint_point_t *a, const ace_joint_point_t *b) {
    if (a->roi_us != b->roi_us) return a->roi_us < b->roi_us;
    if (a->decode_us != b->decode_us) return a->decode_us < b->decode_us;
    if (a->mode != b->mode) return a->mode < b->mode;
    return a->kernel < b->kernel;
}

static inline void ace_joint_add(ace_joint_decision_t *out, uint32_t k, uint32_t mode,
                                  double roi_us, double decode_us, uint32_t budget_us) {
    ace_joint_point_t *p = out->options + out->count++;
    p->kernel = k;
    p->mode = mode;
    p->roi_us = roi_us;
    p->decode_us = decode_us;
    p->feasible = !budget_us || decode_us <= (double)budget_us;
}

static inline int ace_joint_decide(const ace_joint_catalog_t *catalog, uint32_t policy,
                                   const ace_joint_window_t *w, ace_joint_decision_t *out) {
    if (!catalog || !w || !out || !catalog->id || policy < ACE_JOINT_SEARCH ||
        policy > ACE_JOINT_TFP_ONLY || w->rows > 64u || w->batch > 64u ||
        (!w->rows != !w->p_layers) || (!w->batch != !w->d_layers) ||
        (!w->batch != !w->kv_sum) || w->kv_sum < w->batch ||
        (!w->rows && !w->batch)) return -1;
    const ace_hw_stage_calib_t hw = ace_default_hw_stage_calib();
    const uint32_t idx = ace_profile_bucket_index(w->rows);
    const int paired = w->p_layers && w->batch;
    /* Both use exactly the same scores. Sequential restricts eligibility to
     * the solo winner before comparing actions. TF/TFP-only are diagnostics. */
    out->count = out->fallback = out->solo_kernel = 0;
    double best_clean = 0.0;
    for (uint32_t k = 0; k < 2; ++k) {
        const ace_joint_variant_t *v = &catalog->variants[k];
        const ace_compiled_model_profile_t *p = v->profile;
        const ace_ffn_service_t *s = v->service + idx;
        if (!p || !v->id || p->version != 3u || p->decode.decode_micro_batch ||
            w->p_layers > p->num_layers || w->d_layers > p->num_layers ||
            !(s->work_per_us > 0 && s->work_per_us < 1e12 &&
              s->lost_service >= 0 && s->lost_service < 1 &&
              s->decode_loss >= 0 && s->decode_loss < 1)) return -1;
        ace_joint_epoch_pred_t pred = ace_profile_simulate_epoch(
            p, &hw, w->rows, w->pos, w->p_layers, w->d_layers, w->batch, w->kv_sum, 0, 0, 0, s);
        if (!k || pred.prefill_clean_us < best_clean) {
            out->solo_kernel = k;
            best_clean = pred.prefill_clean_us;
        }
        ace_joint_add(out, k, ACE_EXEC_SERIAL, pred.prefill_clean_us + pred.decode_clean_us,
                      pred.decode_clean_us, w->budget_us);
        if (!paired) continue;
        ace_joint_add(out, k, ACE_EXEC_CROSS_IMMEDIATE, pred.roi_us,
                      pred.decode_cont_us, w->budget_us);
        if (ace_phase_eligible(w->pos, 1u)) {
            pred = ace_profile_simulate_epoch(
                p, &hw, w->rows, w->pos, w->p_layers, w->d_layers, w->batch, w->kv_sum, 1, 0, 0, s);
            ace_joint_add(out, k, ACE_EXEC_CROSS_GATED, pred.roi_us,
                          pred.decode_cont_us, w->budget_us);
        }
    }
    const ace_joint_point_t *best = NULL, *serial = NULL;
    for (uint32_t i = 0; i < out->count; ++i) {
        const ace_joint_point_t *p = &out->options[i];
        if ((policy == ACE_JOINT_SEQUENTIAL && p->kernel != out->solo_kernel) ||
            (policy == ACE_JOINT_TF_ONLY && p->kernel != ACE_KERNEL_TF) ||
            (policy == ACE_JOINT_TFP_ONLY && p->kernel != ACE_KERNEL_TFP)) continue;
        if (p->mode == ACE_EXEC_SERIAL && (!serial || ace_joint_faster(p, serial))) serial = p;
        if (p->feasible && (!best || ace_joint_faster(p, best))) best = p;
    }
    if (!serial) return -1;
    out->selected = best ? *best : *serial;
    if (!best) out->fallback = ACE_JOINT_NO_FEASIBLE;
    return 0;
}
#endif
