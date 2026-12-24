#ifndef ACE_RUNTIME_PHASE_CTRL_H
#define ACE_RUNTIME_PHASE_CTRL_H

#include <stdint.h>
#include "ace/Runtime/ace_hetero_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACE_PHASE_TRACE_MAX 32u

/* P8.1 Controller v2: Single-Writer Lock-Free Two-Tier Contention-Aware AW-PIM.
 *
 * Shared between Prefill (Core 0) and Decode (Core 8) inside one paired epoch.
 * Gate states (only variable written by both threads; GO_FREE is absorbing):
 *   0 = HOLD    (hold PIM during high-contention Prefill GEMM stages)
 *   1 = GO_OPEN (open during Attention, Aux, or un-held FFN stages)
 *   2 = GO_FREE (irreversible terminal release for the remainder of the epoch)
 *
 * Two-Tier Contention-Aware Priority Holding (eliminates v1 mid-FFN skew &
 * feedback-contention blindness):
 *   - Contended Prefill estimate accounts for non-held Decode overlapping GEMM:
 *       rem_p_cont = rem_p_clean + 0.42 * max(0, rem_d - rem_attn)
 *       slack      = max(0, rem_p_cont - 1.18 * rem_d)
 *   - Tier 1 (QKV & O_proj: TP=4 2x weight reads, short high-ROI bursts):
 *     Held whenever slack > 0, with cap = total_wait_used + slack.
 *   - Tier 2 (FFN: long 8-core TP=8 stage):
 *     Binary whole-stage decision at FFN entry after reserving future Tier-1
 *     QKV+O bursts: held ONLY if (slack - future_t1) >= 0.70 * ffn_est; else
 *     opened immediately at FFN entry (zero mid-FFN 8-core barrier skew).
 *
 * Single-writer 3-cacheline ownership eliminates cross-layer budget races:
 *   - Cacheline 0: shared atomic gate + immutable epoch configuration.
 *   - Cacheline 1: Core 0 (Prefill) SINGLE-WRITER ONLY.
 *   - Cacheline 2: Core 8 (Decode) SINGLE-WRITER ONLY. */
typedef struct ace_phase_ctrl {
    /* Cacheline 0: shared atomic gate + immutable configuration */
    ACE_ALIGNAS(64) volatile uint32_t gate;
    uint32_t static_mode;       /* 0 = dynamic v2 two-tier, 1 = legacy static AW-PIM */
    uint32_t cmd_class_mode;    /* 0 = gate all PIM ops, 1 = weight GEMVs only */
    uint32_t spin_yield_limit;  /* 4096 or 65536 */
    uint32_t p_layers_total;
    uint32_t d_layers_total;
    uint64_t init_est_tp_ticks;
    uint64_t init_est_td_ticks;

    /* Cacheline 1: Core 0 (Prefill) SINGLE-WRITER ONLY */
    ACE_ALIGNAS(64) volatile uint32_t layer_gen;
    volatile uint32_t open_aux;
    volatile uint64_t layer_hold_budget_ticks;
    volatile uint64_t total_hold_budget_ticks;
    volatile uint64_t p_layer_ticks_est;     /* clean 1-layer Prefill estimate */
    volatile uint64_t p_qkv_o_ticks_est;     /* Tier-1 (QKV + O_proj) 1-layer estimate */
    volatile uint64_t p_attn_ticks_est;      /* Attention window 1-layer estimate */
    volatile uint64_t p_ffn_ticks_est;       /* Tier-2 (clean FFN) 1-layer estimate */
    volatile uint64_t p_layer_start_tick;
    volatile uint32_t p_layers_done;
    uint32_t p_ffn_held_cur_layer;
    uint32_t p_clean_samples;
    uint64_t p_layer_wait_base;
    uint32_t rel_cold_free;
    uint32_t rel_attn_open;
    uint32_t rel_aux_open;
    uint32_t rel_recompute_free_p;
    uint32_t rel_final_layer;
    uint32_t p_trace_count;
    uint64_t p_layer_start_ts[ACE_PHASE_TRACE_MAX];
    uint64_t p_layer_qkv_end_ts[ACE_PHASE_TRACE_MAX];
    uint64_t p_layer_attn_end_ts[ACE_PHASE_TRACE_MAX];
    uint64_t p_layer_end_ts[ACE_PHASE_TRACE_MAX];
    uint64_t p_layer_budget_snap[ACE_PHASE_TRACE_MAX];
    uint32_t p_layer_aux_snap[ACE_PHASE_TRACE_MAX];

    /* Cacheline 2: Core 8 (Decode) SINGLE-WRITER ONLY */
    ACE_ALIGNAS(64) volatile uint32_t d_layers_done;
    volatile uint64_t d_layer_ticks_est;
    volatile uint64_t total_wait_used_ticks; /* Monotonically non-decreasing */
    volatile uint64_t dec_total_budget_cap;  /* Decode-side tighter total cap */
    uint32_t dec_seen_layer_gen;
    uint64_t dec_layer_wait_base;
    uint32_t gate_hold_entries;
    uint32_t rel_layer_budget;
    uint32_t rel_total_budget;
    uint32_t rel_recompute_free_d;
    uint32_t d_trace_count;
    uint64_t d_layer_start_ts[ACE_PHASE_TRACE_MAX];
    uint64_t d_layer_end_ts[ACE_PHASE_TRACE_MAX];
    uint64_t d_layer_wait_ticks[ACE_PHASE_TRACE_MAX];
} ace_phase_ctrl_t;

static inline void ace_phase_ctrl_free(ace_phase_ctrl_t *ctrl) {
    if (!ctrl) return;
    __atomic_store_n(&ctrl->gate, 2u, __ATOMIC_RELEASE);
}

static inline void ace_phase_ctrl_free_final(ace_phase_ctrl_t *ctrl) {
    if (!ctrl) return;
    if (__atomic_load_n(&ctrl->gate, __ATOMIC_RELAXED) != 2u)
        ++ctrl->rel_final_layer;
    __atomic_store_n(&ctrl->gate, 2u, __ATOMIC_RELEASE);
}

static inline int ace_phase_ctrl_is_free(const ace_phase_ctrl_t *ctrl) {
    return !ctrl || __atomic_load_n(&ctrl->gate, __ATOMIC_RELAXED) == 2u;
}

static inline void ace_phase_ctrl_set_if_not_free(ace_phase_ctrl_t *ctrl, uint32_t target) {
    if (!ctrl) return;
    uint32_t cur = __atomic_load_n(&ctrl->gate, __ATOMIC_RELAXED);
    while (cur != 2u && cur != target) {
        if (__atomic_compare_exchange_n(&ctrl->gate, &cur, target, 1,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            break;
    }
}

static inline uint64_t ace_phase_ctrl_eff_total_budget(const ace_phase_ctrl_t *ctrl) {
    uint64_t p_tot = __atomic_load_n(&ctrl->total_hold_budget_ticks, __ATOMIC_ACQUIRE);
    uint64_t d_cap = __atomic_load_n(&ctrl->dec_total_budget_cap, __ATOMIC_ACQUIRE);
    return d_cap < p_tot ? d_cap : p_tot;
}

static inline uint64_t ace_phase_stage_slack(uint64_t rem_p_clean,
                                             uint64_t rem_attn,
                                             uint64_t rem_d) {
    uint64_t overlap_d = (rem_d > rem_attn) ? (rem_d - rem_attn) : 0ULL;
    uint64_t rem_p_cont = rem_p_clean + (overlap_d * 42ULL) / 100ULL;
    uint64_t d_margin   = (rem_d * 118ULL) / 100ULL;
    return (rem_p_cont > d_margin) ? (rem_p_cont - d_margin) : 0ULL;
}

/* Core 0 ONLY: publish stage hold budget and engage gate=0 (HOLD). */
static inline void ace_phase_ctrl_engage_hold(ace_phase_ctrl_t *ctrl, uint64_t stage_cap_ticks) {
    uint64_t t_use = __atomic_load_n(&ctrl->total_wait_used_ticks, __ATOMIC_ACQUIRE);
    uint64_t d_cap = __atomic_load_n(&ctrl->dec_total_budget_cap, __ATOMIC_ACQUIRE);
    if (stage_cap_ticks == 0ULL || t_use >= d_cap) {
        ace_phase_ctrl_set_if_not_free(ctrl, 1u);
        return;
    }
    ctrl->p_layer_wait_base = t_use;
    __atomic_store_n(&ctrl->layer_hold_budget_ticks, stage_cap_ticks, __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->total_hold_budget_ticks, t_use + stage_cap_ticks, __ATOMIC_RELEASE);
    __atomic_store_n(&ctrl->layer_gen, ctrl->layer_gen + 1u, __ATOMIC_RELEASE);
    ace_phase_ctrl_set_if_not_free(ctrl, 0u);
}

static inline void ace_phase_ctrl_open(ace_phase_ctrl_t *ctrl) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    ++ctrl->rel_attn_open;
    ace_phase_ctrl_set_if_not_free(ctrl, 1u);
}

static inline void ace_phase_ctrl_open_aux(ace_phase_ctrl_t *ctrl) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    if (ctrl->open_aux) {
        ++ctrl->rel_aux_open;
        ace_phase_ctrl_set_if_not_free(ctrl, 1u);
    }
}

/* Core 0 ONLY: Tier-1 priority hold for QKV (is_o_proj=0) and O_proj (is_o_proj=1). */
static inline void ace_phase_ctrl_hold_tier1(ace_phase_ctrl_t *ctrl, int is_o_proj) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    if (ctrl->static_mode) {
        ace_phase_ctrl_set_if_not_free(ctrl, 0u);
        return;
    }
    uint32_t p_done = ctrl->p_layers_done;
    uint32_t d_done = __atomic_load_n(&ctrl->d_layers_done, __ATOMIC_ACQUIRE);
    if (p_done >= ctrl->p_layers_total || d_done >= ctrl->d_layers_total) {
        ++ctrl->rel_recompute_free_p;
        ace_phase_ctrl_free(ctrl);
        return;
    }
    uint32_t rem_pl = ctrl->p_layers_total - p_done;
    uint32_t future_pl = rem_pl - 1u;
    uint64_t p_clean = ctrl->p_layer_ticks_est;
    uint64_t qkv_o   = ctrl->p_qkv_o_ticks_est;
    uint64_t attn    = ctrl->p_attn_ticks_est;
    uint64_t ffn     = ctrl->p_ffn_ticks_est;
    uint64_t d_est   = __atomic_load_n(&ctrl->d_layer_ticks_est, __ATOMIC_ACQUIRE);

    uint64_t cur_p    = is_o_proj ? (ffn + (qkv_o * 35ULL) / 100ULL) : p_clean;
    uint64_t cur_attn = is_o_proj ? 0ULL : attn;
    uint64_t rem_p    = cur_p + (uint64_t)future_pl * p_clean;
    uint64_t rem_attn = cur_attn + (uint64_t)future_pl * attn;
    uint64_t rem_d    = (uint64_t)(ctrl->d_layers_total - d_done) * d_est;

    uint64_t slack = ace_phase_stage_slack(rem_p, rem_attn, rem_d);
    if (slack == 0ULL) {
        ++ctrl->rel_recompute_free_p;
        ace_phase_ctrl_free(ctrl);
        return;
    }
    uint64_t t1_res = (uint64_t)rem_pl * qkv_o;
    __atomic_store_n(&ctrl->open_aux, (slack > t1_res + ffn) ? 0u : 1u, __ATOMIC_RELEASE);
    ace_phase_ctrl_engage_hold(ctrl, slack);
}

/* Backwards-compatible alias for Tier-1 QKV hold. */
static inline void ace_phase_ctrl_hold(ace_phase_ctrl_t *ctrl) {
    ace_phase_ctrl_hold_tier1(ctrl, 0);
}

/* Core 0 ONLY: Tier-2 whole-stage binary decision at FFN entry.
 * Holds FFN ONLY if excess slack after reserving all future Tier-1 QKV+O bursts
 * covers at least 70% of clean FFN; otherwise opens cleanly at FFN entry so
 * 8-core FFN never experiences mid-stage PIM release barrier skew. */
static inline void ace_phase_ctrl_hold_ffn(ace_phase_ctrl_t *ctrl) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    if (ctrl->static_mode) {
        ctrl->p_ffn_held_cur_layer = 1u;
        ace_phase_ctrl_set_if_not_free(ctrl, 0u);
        return;
    }
    uint32_t p_done = ctrl->p_layers_done;
    uint32_t d_done = __atomic_load_n(&ctrl->d_layers_done, __ATOMIC_ACQUIRE);
    if (p_done >= ctrl->p_layers_total || d_done >= ctrl->d_layers_total) {
        ctrl->p_ffn_held_cur_layer = 0u;
        ++ctrl->rel_recompute_free_p;
        ace_phase_ctrl_free(ctrl);
        return;
    }
    uint32_t rem_pl = ctrl->p_layers_total - p_done;
    uint32_t future_pl = rem_pl - 1u;
    uint64_t p_clean = ctrl->p_layer_ticks_est;
    uint64_t qkv_o   = ctrl->p_qkv_o_ticks_est;
    uint64_t attn    = ctrl->p_attn_ticks_est;
    uint64_t ffn     = ctrl->p_ffn_ticks_est;
    uint64_t d_est   = __atomic_load_n(&ctrl->d_layer_ticks_est, __ATOMIC_ACQUIRE);

    uint64_t rem_p    = ffn + (uint64_t)future_pl * p_clean;
    uint64_t rem_attn = (uint64_t)future_pl * attn;
    uint64_t rem_d    = (uint64_t)(ctrl->d_layers_total - d_done) * d_est;

    uint64_t slack = ace_phase_stage_slack(rem_p, rem_attn, rem_d);
    if (slack == 0ULL) {
        ctrl->p_ffn_held_cur_layer = 0u;
        ++ctrl->rel_recompute_free_p;
        ace_phase_ctrl_free(ctrl);
        return;
    }
    uint64_t future_t1 = (uint64_t)future_pl * qkv_o;
    uint64_t excess = (slack > future_t1) ? (slack - future_t1) : 0ULL;
    if (excess * 100ULL >= ffn * 70ULL && excess > 0ULL) {
        ctrl->p_ffn_held_cur_layer = 1u;
        __atomic_store_n(&ctrl->open_aux, (excess > ffn) ? 0u : 1u, __ATOMIC_RELEASE);
        ace_phase_ctrl_engage_hold(ctrl, excess);
    } else {
        ctrl->p_ffn_held_cur_layer = 0u;
        __atomic_store_n(&ctrl->open_aux, 1u, __ATOMIC_RELEASE);
        ace_phase_ctrl_set_if_not_free(ctrl, 1u);
    }
}

static inline void ace_phase_ctrl_init_ex(ace_phase_ctrl_t *ctrl,
                                          const ace_model_config_t *cfg,
                                          unsigned valid, unsigned pos_offset,
                                          unsigned p_groups, unsigned ffn_groups,
                                          unsigned p_layers, unsigned d_layers,
                                          unsigned batch_size, uint64_t kv_sum,
                                          uint32_t cmd_class_mode,
                                          uint32_t spin_yield_limit,
                                          uint32_t static_mode) {
    const double h = (double)cfg->hidden_size;
    const double inter = (double)cfg->intermediate_size;
    const double hq = (double)cfg->num_q_heads;
    const double hkv = (double)cfg->num_kv_heads;
    const double dh = (double)cfg->head_dim;
    const double kv = hkv * dh;

    /* First-principles roofline cold-start (picoseconds; 1 us = 1e6 ticks). */
    const double w_attn = 2.0 * h * (2.0 * h + 2.0 * kv);
    const double w_ffn  = 6.0 * h * inter;
    const double dram_qkv_o = (double)(p_groups ? p_groups : 1u) * w_attn;
    const double dram_ffn   = (double)(ffn_groups ? ffn_groups : 1u) * w_ffn;
    const double dram_p     = dram_qkv_o + dram_ffn;
    const double t_gemm_us  = dram_p / 31500.0;
    const double avg_kv_p   = (double)pos_offset + 0.5 * (double)valid;
    const double attn_elems = (double)valid * hq * avg_kv_p;
    const double t_attn_us  = attn_elems * (0.0005 + 0.000006 * dh);
    const double t_p_us     = t_gemm_us + t_attn_us + 38.0;

    const double qkv_o_frac = dram_qkv_o / (dram_p > 1.0 ? dram_p : 1.0);
    double t_qkv_o_us = t_p_us * (qkv_o_frac * 0.85 < 0.30 ? qkv_o_frac * 0.85 : 0.30);
    double t_ffn_us   = t_p_us * ((1.0 - qkv_o_frac) * 0.85 < 0.75 ? (1.0 - qkv_o_frac) * 0.85 : 0.75);
    double t_attn_est_us = t_p_us - t_qkv_o_us - t_ffn_us;
    if (t_attn_est_us < 10.0) t_attn_est_us = 10.0;

    const double pim_bytes = 2.0 * (h * (2.0 * h + 2.0 * kv) + 3.0 * h * inter) +
                             4.0 * kv * (double)kv_sum;
    const double cmds      = 7.0 + 2.0 * hkv * (double)batch_size;
    const double t_d_us    = pim_bytes / 380000.0 + cmds * 1.15 +
                             hq * (double)kv_sum * 0.004;

    const uint64_t p_est     = (uint64_t)(t_p_us * 1e6);
    const uint64_t qkv_o_est = (uint64_t)(t_qkv_o_us * 1e6);
    const uint64_t attn_est  = (uint64_t)(t_attn_est_us * 1e6);
    const uint64_t ffn_est   = (uint64_t)(t_ffn_us * 1e6);
    const uint64_t d_est     = (uint64_t)(t_d_us * 1e6);
    const uint64_t est_tp    = (uint64_t)p_layers * p_est;
    const uint64_t est_td    = (uint64_t)d_layers * d_est;

    for (unsigned i = 0; i < ACE_PHASE_TRACE_MAX; ++i) {
        ctrl->p_layer_start_ts[i] = 0ULL;
        ctrl->p_layer_qkv_end_ts[i] = 0ULL;
        ctrl->p_layer_attn_end_ts[i] = 0ULL;
        ctrl->p_layer_end_ts[i] = 0ULL;
        ctrl->p_layer_budget_snap[i] = 0ULL;
        ctrl->p_layer_aux_snap[i] = 0u;
        ctrl->d_layer_start_ts[i] = 0ULL;
        ctrl->d_layer_end_ts[i] = 0ULL;
        ctrl->d_layer_wait_ticks[i] = 0ULL;
    }

    ctrl->static_mode          = static_mode ? 1u : 0u;
    ctrl->cmd_class_mode       = cmd_class_mode;
    ctrl->spin_yield_limit     = spin_yield_limit ? spin_yield_limit : 4096u;
    ctrl->p_layers_total       = p_layers;
    ctrl->d_layers_total       = d_layers;
    ctrl->init_est_tp_ticks    = est_tp;
    ctrl->init_est_td_ticks    = est_td;

    ctrl->layer_gen            = 1u;
    ctrl->p_layer_ticks_est    = p_est ? p_est : 1000000ULL;
    ctrl->p_qkv_o_ticks_est    = qkv_o_est ? qkv_o_est : 200000ULL;
    ctrl->p_attn_ticks_est     = attn_est ? attn_est : 200000ULL;
    ctrl->p_ffn_ticks_est      = ffn_est ? ffn_est : 500000ULL;
    ctrl->p_layer_start_tick   = 0ULL;
    ctrl->p_layers_done        = 0u;
    ctrl->p_ffn_held_cur_layer = 0u;
    ctrl->p_clean_samples      = 0u;
    ctrl->p_layer_wait_base    = 0ULL;
    ctrl->rel_cold_free        = 0u;
    ctrl->rel_attn_open        = 0u;
    ctrl->rel_aux_open         = 0u;
    ctrl->rel_recompute_free_p = 0u;
    ctrl->rel_final_layer      = 0u;
    ctrl->p_trace_count        = 0u;

    ctrl->d_layers_done        = 0u;
    ctrl->d_layer_ticks_est    = d_est ? d_est : 1000000ULL;
    ctrl->total_wait_used_ticks = 0ULL;
    ctrl->dec_total_budget_cap = UINT64_MAX;
    ctrl->dec_seen_layer_gen   = 1u;
    ctrl->dec_layer_wait_base  = 0ULL;
    ctrl->gate_hold_entries    = 0u;
    ctrl->rel_layer_budget     = 0u;
    ctrl->rel_total_budget     = 0u;
    ctrl->rel_recompute_free_d = 0u;
    ctrl->d_trace_count        = 0u;

    if (p_layers == 0u || d_layers == 0u) {
        ctrl->layer_hold_budget_ticks = 0ULL;
        ctrl->total_hold_budget_ticks = 0ULL;
        ctrl->open_aux = 1u;
        ctrl->rel_cold_free = 1u;
        __atomic_store_n(&ctrl->gate, 2u, __ATOMIC_RELEASE);
        return;
    }

    if (ctrl->static_mode) {
        ctrl->layer_hold_budget_ticks = UINT64_MAX;
        ctrl->total_hold_budget_ticks = UINT64_MAX;
        ctrl->open_aux = 0u;
        __atomic_store_n(&ctrl->gate, 0u, __ATOMIC_RELEASE);
        return;
    }

    /* Immediate GO_FREE when Decode-dominated OR when 1-layer weights fit inside
     * private 512 KiB L2 (L2-resident Prefill GEMM does not contend with DDR5-PIM). */
    if (dram_p <= 524288.0 || est_td * 100ULL >= est_tp * 115ULL) {
        ctrl->layer_hold_budget_ticks = 0ULL;
        ctrl->total_hold_budget_ticks = 0ULL;
        ctrl->open_aux = 1u;
        ctrl->rel_cold_free = 1u;
        __atomic_store_n(&ctrl->gate, 2u, __ATOMIC_RELEASE);
        return;
    }

    uint64_t slack = ace_phase_stage_slack(est_tp, (uint64_t)p_layers * ctrl->p_attn_ticks_est, est_td);
    if (slack > 0ULL) {
        uint64_t t1_res = (uint64_t)p_layers * ctrl->p_qkv_o_ticks_est;
        uint32_t aux = (slack > t1_res + ctrl->p_ffn_ticks_est) ? 0u : 1u;
        ctrl->layer_hold_budget_ticks = slack;
        ctrl->total_hold_budget_ticks = slack;
        ctrl->open_aux = aux;
        __atomic_store_n(&ctrl->gate, aux ? 1u : 0u, __ATOMIC_RELEASE);
    } else {
        ctrl->layer_hold_budget_ticks = 0ULL;
        ctrl->total_hold_budget_ticks = 0ULL;
        ctrl->open_aux = 1u;
        __atomic_store_n(&ctrl->gate, 1u, __ATOMIC_RELEASE);
    }
}

static inline void ace_phase_ctrl_init(ace_phase_ctrl_t *ctrl,
                                       const ace_model_config_t *cfg,
                                       unsigned valid, unsigned pos_offset,
                                       unsigned p_groups, unsigned ffn_groups,
                                       unsigned p_layers, unsigned d_layers,
                                       unsigned batch_size, uint64_t kv_sum,
                                       uint32_t cmd_class_mode,
                                       uint32_t spin_yield_limit) {
    ace_phase_ctrl_init_ex(ctrl, cfg, valid, pos_offset, p_groups, ffn_groups,
                           p_layers, d_layers, batch_size, kv_sum,
                           cmd_class_mode, spin_yield_limit, 0u);
}

/* Core 0 (Prefill) ONLY: record layer start timestamp and snapshot current wait base. */
static inline void ace_phase_ctrl_on_prefill_layer_start(ace_phase_ctrl_t *ctrl,
                                                         uint64_t start_tick) {
    if (!ctrl) return;
    uint32_t idx = ctrl->p_layers_done;
    ctrl->p_ffn_held_cur_layer = 0u;
    if (idx < ACE_PHASE_TRACE_MAX) {
        ctrl->p_layer_start_ts[idx] = start_tick;
        ctrl->p_layer_budget_snap[idx] = ctrl->layer_hold_budget_ticks;
        ctrl->p_layer_aux_snap[idx] = ctrl->open_aux;
    }
    if (ace_phase_ctrl_is_free(ctrl)) return;
    ctrl->p_layer_wait_base = __atomic_load_n(&ctrl->total_wait_used_ticks, __ATOMIC_ACQUIRE);
    __atomic_store_n(&ctrl->p_layer_start_tick, start_tick, __ATOMIC_RELEASE);
}

static inline void ace_phase_ctrl_record_prefill_stages(ace_phase_ctrl_t *ctrl,
                                                        uint64_t qkv_end_ts,
                                                        uint64_t attn_end_ts) {
    if (!ctrl) return;
    uint32_t idx = ctrl->p_layers_done;
    if (idx < ACE_PHASE_TRACE_MAX) {
        ctrl->p_layer_qkv_end_ts[idx] = qkv_end_ts;
        ctrl->p_layer_attn_end_ts[idx] = attn_end_ts;
    }
}

/* Core 0 (Prefill) ONLY: update per-stage online EMAs without contention double-counting. */
static inline void ace_phase_ctrl_on_prefill_layer_done(ace_phase_ctrl_t *ctrl,
                                                        uint64_t layer_ticks,
                                                        uint64_t end_tick) {
    if (!ctrl) return;
    uint32_t idx = ctrl->p_layers_done;
    if (idx < ACE_PHASE_TRACE_MAX) {
        ctrl->p_layer_end_ts[idx] = end_tick;
        ctrl->p_trace_count = idx + 1u;
    }
    uint32_t done = idx + 1u;
    __atomic_store_n(&ctrl->p_layers_done, done, __ATOMIC_RELEASE);
    if (ctrl->static_mode || ace_phase_ctrl_is_free(ctrl)) return;

    __atomic_store_n(&ctrl->p_layer_start_tick, end_tick, __ATOMIC_RELEASE);

    /* Update measured clean stage durations from per-layer timestamps when available. */
    if (idx < ACE_PHASE_TRACE_MAX && ctrl->p_layer_qkv_end_ts[idx] > ctrl->p_layer_start_ts[idx] &&
        ctrl->p_layer_attn_end_ts[idx] > ctrl->p_layer_qkv_end_ts[idx] &&
        end_tick > ctrl->p_layer_attn_end_ts[idx]) {
        uint64_t qkv_d  = ctrl->p_layer_qkv_end_ts[idx] - ctrl->p_layer_start_ts[idx];
        uint64_t atno_d = ctrl->p_layer_attn_end_ts[idx] - ctrl->p_layer_qkv_end_ts[idx];
        uint64_t ffn_d  = end_tick - ctrl->p_layer_attn_end_ts[idx];
        /* Split O_proj (~55% of QKV) out of fused attn_o for clean Tier-1 vs Attn tracking. */
        uint64_t o_est = (qkv_d * 55ULL) / 100ULL;
        if (o_est > (atno_d * 45ULL) / 100ULL) o_est = (atno_d * 45ULL) / 100ULL;
        uint64_t qkv_o_m = qkv_d + o_est;
        uint64_t attn_m  = (atno_d > o_est) ? (atno_d - o_est) : 100000ULL;
        if (done == 1u) {
            __atomic_store_n(&ctrl->p_qkv_o_ticks_est, qkv_o_m, __ATOMIC_RELEASE);
            __atomic_store_n(&ctrl->p_attn_ticks_est, attn_m, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&ctrl->p_qkv_o_ticks_est, (ctrl->p_qkv_o_ticks_est + qkv_o_m) >> 1, __ATOMIC_RELEASE);
            __atomic_store_n(&ctrl->p_attn_ticks_est, (ctrl->p_attn_ticks_est + attn_m) >> 1, __ATOMIC_RELEASE);
        }
        /* Only update clean FFN & clean full-layer estimates from held (clean) layers so
         * contended FFN durations never double-count with ace_phase_stage_slack's 0.42 term. */
        if (ctrl->p_ffn_held_cur_layer) {
            if (ctrl->p_clean_samples == 0u) {
                __atomic_store_n(&ctrl->p_ffn_ticks_est, ffn_d, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl->p_layer_ticks_est, layer_ticks, __ATOMIC_RELEASE);
            } else {
                __atomic_store_n(&ctrl->p_ffn_ticks_est, (ctrl->p_ffn_ticks_est + ffn_d) >> 1, __ATOMIC_RELEASE);
                __atomic_store_n(&ctrl->p_layer_ticks_est, (ctrl->p_layer_ticks_est + layer_ticks) >> 1, __ATOMIC_RELEASE);
            }
            ++ctrl->p_clean_samples;
        } else if (ffn_d < ctrl->p_ffn_ticks_est) {
            __atomic_store_n(&ctrl->p_ffn_ticks_est, ffn_d, __ATOMIC_RELEASE);
        }
    } else if (layer_ticks > 0ULL && ctrl->p_ffn_held_cur_layer) {
        uint64_t prev = ctrl->p_layer_ticks_est;
        uint64_t ema = (ctrl->p_clean_samples == 0u) ? layer_ticks : ((prev + layer_ticks) >> 1);
        __atomic_store_n(&ctrl->p_layer_ticks_est, ema, __ATOMIC_RELEASE);
        ++ctrl->p_clean_samples;
    }

    uint32_t p_tot = ctrl->p_layers_total;
    uint32_t d_tot = ctrl->d_layers_total;
    uint32_t d_done = __atomic_load_n(&ctrl->d_layers_done, __ATOMIC_ACQUIRE);
    if (done >= p_tot || d_done >= d_tot) {
        ++ctrl->rel_recompute_free_p;
        ace_phase_ctrl_free(ctrl);
    }
}

/* Core 8 (Decode) ONLY: record Decode layer trace, update Decode EMA, and tighten
 * Decode-owned dec_total_budget_cap (never writes Prefill-owned fields). */
static inline void ace_phase_ctrl_on_decode_layer_done(ace_phase_ctrl_t *ctrl,
                                                       uint64_t start_tick,
                                                       uint64_t end_tick,
                                                       uint64_t wait_ticks_in_layer) {
    if (!ctrl) return;
    uint32_t idx = ctrl->d_layers_done;
    if (idx < ACE_PHASE_TRACE_MAX) {
        ctrl->d_layer_start_ts[idx] = start_tick;
        ctrl->d_layer_end_ts[idx] = end_tick;
        ctrl->d_layer_wait_ticks[idx] = wait_ticks_in_layer;
        ctrl->d_trace_count = idx + 1u;
    }
    uint32_t done = idx + 1u;
    __atomic_store_n(&ctrl->d_layers_done, done, __ATOMIC_RELEASE);
    if (ctrl->static_mode || ace_phase_ctrl_is_free(ctrl)) return;

    uint64_t wall = (end_tick > start_tick) ? (end_tick - start_tick) : 0ULL;
    uint64_t active_ticks = (wall > wait_ticks_in_layer) ? (wall - wait_ticks_in_layer) : 0ULL;
    if (active_ticks > 0ULL) {
        uint64_t prev = ctrl->d_layer_ticks_est;
        uint64_t ema = (done == 1u) ? active_ticks : ((prev * 3ULL + active_ticks) >> 2);
        __atomic_store_n(&ctrl->d_layer_ticks_est, ema, __ATOMIC_RELEASE);
    }

    uint32_t p_done = __atomic_load_n(&ctrl->p_layers_done, __ATOMIC_ACQUIRE);
    uint32_t p_tot = ctrl->p_layers_total;
    uint32_t d_tot = ctrl->d_layers_total;
    if (p_done == 0u || p_done >= p_tot || done >= d_tot) return;

    uint64_t p_est    = __atomic_load_n(&ctrl->p_layer_ticks_est, __ATOMIC_ACQUIRE);
    uint64_t attn_est = __atomic_load_n(&ctrl->p_attn_ticks_est, __ATOMIC_ACQUIRE);
    uint64_t p_t0     = __atomic_load_n(&ctrl->p_layer_start_tick, __ATOMIC_ACQUIRE);
    uint64_t elapsed_p = (p_t0 > 0ULL && end_tick > p_t0) ? (end_tick - p_t0) : 0ULL;
    if (elapsed_p > p_est) elapsed_p = p_est;

    uint32_t rem_pl = p_tot - p_done;
    uint64_t full_rem_p = (uint64_t)rem_pl * p_est;
    uint64_t rem_p = (full_rem_p > elapsed_p) ? (full_rem_p - elapsed_p) : 0ULL;
    uint64_t rem_attn = (uint64_t)(rem_pl - 1u) * attn_est;
    uint64_t rem_d = (uint64_t)(d_tot - done) * ctrl->d_layer_ticks_est;
    uint64_t slack = ace_phase_stage_slack(rem_p, rem_attn, rem_d);
    uint64_t t_use = ctrl->total_wait_used_ticks;

    if (slack == 0ULL) {
        __atomic_store_n(&ctrl->dec_total_budget_cap, t_use, __ATOMIC_RELEASE);
        ++ctrl->rel_recompute_free_d;
        ace_phase_ctrl_free(ctrl);
        return;
    }
    uint64_t new_cap = t_use + slack;
    if (new_cap < ctrl->dec_total_budget_cap)
        __atomic_store_n(&ctrl->dec_total_budget_cap, new_cap, __ATOMIC_RELEASE);
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_PHASE_CTRL_H */
