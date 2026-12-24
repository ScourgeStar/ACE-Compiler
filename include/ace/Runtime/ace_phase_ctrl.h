#ifndef ACE_RUNTIME_PHASE_CTRL_H
#define ACE_RUNTIME_PHASE_CTRL_H

#include <stdint.h>
#include "ace/Runtime/ace_hetero_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* P8 Paced Slack-Bounded + Selective-Hold AW-PIM Phase Controller.
 *
 * Shared between Prefill (Core 0) and Decode (Core 8) inside one paired epoch.
 * Gate states:
 *   0 = HOLD    (hold PIM during DRAM-heavy Prefill GEMM stages)
 *   1 = GO_OPEN (open during Attention, plus Norm/Reduce or budget-spent GEMM)
 *   2 = GO_FREE (irreversible terminal release for the remainder of the epoch) */
typedef struct ace_phase_ctrl {
    _Alignas(64) volatile uint32_t gate;
    _Alignas(64) volatile uint64_t layer_hold_budget_ticks;
    volatile uint64_t total_hold_budget_ticks;
    volatile uint64_t layer_wait_used_ticks;
    volatile uint64_t total_wait_used_ticks;
    volatile uint64_t p_layer_ticks_est;
    volatile uint64_t d_layer_ticks_est;
    volatile uint64_t p_layer_start_tick;
    volatile uint32_t p_layers_total;
    volatile uint32_t p_layers_done;
    volatile uint32_t d_layers_total;
    volatile uint32_t d_layers_done;
    volatile uint32_t open_aux;         /* 0 = hold Norm/Reduce (large slack), 1 = open them */
    volatile uint32_t cmd_class_mode;   /* 0 = gate all PIM ops (C1), 1 = weight GEMVs only (C2) */
    volatile uint32_t spin_yield_limit; /* 4096 (C1) or 65536 (C2) */
} ace_phase_ctrl_t;

static inline void ace_phase_ctrl_free(ace_phase_ctrl_t *ctrl) {
    if (!ctrl) return;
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

static inline void ace_phase_ctrl_open(ace_phase_ctrl_t *ctrl) {
    ace_phase_ctrl_set_if_not_free(ctrl, 1u);
}

static inline void ace_phase_ctrl_open_aux(ace_phase_ctrl_t *ctrl) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    if (__atomic_load_n(&ctrl->open_aux, __ATOMIC_RELAXED))
        ace_phase_ctrl_open(ctrl);
}

static inline void ace_phase_ctrl_hold(ace_phase_ctrl_t *ctrl) {
    if (ace_phase_ctrl_is_free(ctrl)) return;
    uint64_t l_bud = __atomic_load_n(&ctrl->layer_hold_budget_ticks, __ATOMIC_ACQUIRE);
    uint64_t t_bud = __atomic_load_n(&ctrl->total_hold_budget_ticks, __ATOMIC_ACQUIRE);
    uint64_t l_use = __atomic_load_n(&ctrl->layer_wait_used_ticks, __ATOMIC_RELAXED);
    uint64_t t_use = __atomic_load_n(&ctrl->total_wait_used_ticks, __ATOMIC_RELAXED);
    if (l_bud == 0ULL || l_use >= l_bud || t_use >= t_bud) {
        ace_phase_ctrl_open(ctrl);
        return;
    }
    ace_phase_ctrl_set_if_not_free(ctrl, 0u);
}

static inline uint64_t ace_phase_compute_layer_budget(uint64_t rem_p, uint64_t rem_d,
                                                      uint32_t rem_p_layers,
                                                      uint32_t *open_aux_out,
                                                      uint64_t *rem_total_out) {
    if (rem_p <= rem_d || rem_p_layers == 0u || rem_d * 100ULL >= rem_p * 92ULL) {
        *open_aux_out = 1u;
        *rem_total_out = 0ULL;
        return 0ULL;
    }
    uint64_t slack = rem_p - rem_d;
    /* Large-slack regime (e.g. 2P2D): hold across full early layers and
     * auxiliary stages so short Decode packs cleanly inside Attention windows. */
    if (rem_d * 100ULL <= rem_p * 55ULL) {
        uint64_t tot = (slack * 75ULL) / 100ULL;
        *open_aux_out = 0u;
        *rem_total_out = tot;
        return tot;
    }
    /* Moderate/tight-slack regime (e.g. 4P28D, fast-attn 3P3D): open Norm/Reduce
     * and pace slack evenly across remaining Prefill layers so every QKV/O burst
     * is protected and every Attention window is filled with zero Decode tail. */
    *open_aux_out = 1u;
    uint64_t frac = (rem_d * 100ULL >= rem_p * 82ULL) ? 55ULL : 70ULL;
    uint64_t tot = (slack * frac) / 100ULL;
    *rem_total_out = tot;
    return tot / (uint64_t)rem_p_layers;
}

static inline void ace_phase_ctrl_init(ace_phase_ctrl_t *ctrl,
                                       const ace_model_config_t *cfg,
                                       unsigned valid, unsigned pos_offset,
                                       unsigned p_groups, unsigned ffn_groups,
                                       unsigned p_layers, unsigned d_layers,
                                       unsigned batch_size, uint64_t kv_sum,
                                       uint32_t cmd_class_mode,
                                       uint32_t spin_yield_limit) {
    const double h = (double)cfg->hidden_size;
    const double inter = (double)cfg->intermediate_size;
    const double hq = (double)cfg->num_q_heads;
    const double hkv = (double)cfg->num_kv_heads;
    const double dh = (double)cfg->head_dim;
    const double kv = hkv * dh;

    /* First-principles roofline cold-start (picoseconds; 1 us = 1e6 ticks). */
    const double w_attn = 2.0 * h * (2.0 * h + 2.0 * kv);
    const double w_ffn  = 6.0 * h * inter;
    const double dram_p = (double)(p_groups ? p_groups : 1u) * w_attn +
                          (double)(ffn_groups ? ffn_groups : 1u) * w_ffn;
    const double t_gemm_us  = dram_p / 31500.0;
    const double avg_kv_p   = (double)pos_offset + 0.5 * (double)valid;
    const double attn_elems = (double)valid * hq * avg_kv_p;
    const double t_attn_us  = attn_elems * (0.0005 + 0.000006 * dh);
    const double t_p_us     = t_gemm_us + t_attn_us + 38.0;

    const double pim_bytes = 2.0 * (h * (2.0 * h + 2.0 * kv) + 3.0 * h * inter) +
                             4.0 * kv * (double)kv_sum;
    const double cmds      = 7.0 + 2.0 * hkv * (double)batch_size;
    const double t_d_us    = pim_bytes / 380000.0 + cmds * 1.15 +
                             hq * (double)kv_sum * 0.004;

    const uint64_t p_est  = (uint64_t)(t_p_us * 1e6);
    const uint64_t d_est  = (uint64_t)(t_d_us * 1e6);
    const uint64_t est_tp = (uint64_t)p_layers * p_est;
    const uint64_t est_td = (uint64_t)d_layers * d_est;

    ctrl->p_layer_ticks_est     = p_est ? p_est : 1000000ULL;
    ctrl->d_layer_ticks_est     = d_est ? d_est : 1000000ULL;
    ctrl->p_layers_total        = p_layers;
    ctrl->p_layers_done         = 0u;
    ctrl->d_layers_total        = d_layers;
    ctrl->d_layers_done         = 0u;
    ctrl->layer_wait_used_ticks = 0ULL;
    ctrl->total_wait_used_ticks = 0ULL;
    ctrl->cmd_class_mode        = cmd_class_mode;
    ctrl->spin_yield_limit      = spin_yield_limit ? spin_yield_limit : 4096u;
    ctrl->p_layer_start_tick    = 0ULL;

    if (p_layers == 0u || d_layers == 0u || est_td * 100ULL >= est_tp * 115ULL) {
        /* Clearly Decode-dominated: immediate GO_FREE (zero MMIO, 0 us wait). */
        ctrl->layer_hold_budget_ticks = 0ULL;
        ctrl->total_hold_budget_ticks = 0ULL;
        ctrl->open_aux = 1u;
        __atomic_store_n(&ctrl->gate, 2u, __ATOMIC_RELEASE);
    } else if (est_tp > est_td) {
        uint32_t aux = 1u;
        uint64_t tot = 0ULL;
        ctrl->layer_hold_budget_ticks =
            ace_phase_compute_layer_budget(est_tp, est_td, p_layers, &aux, &tot);
        ctrl->total_hold_budget_ticks = tot;
        ctrl->open_aux = aux;
        __atomic_store_n(&ctrl->gate, aux ? 1u : 0u, __ATOMIC_RELEASE);
    } else {
        /* Borderline: leave Layer 0 OPEN (0 us wait) and let measured ticks
         * after Layer 0 decide whether real slack exists. */
        ctrl->layer_hold_budget_ticks = 0ULL;
        ctrl->total_hold_budget_ticks = 0ULL;
        ctrl->open_aux = 1u;
        __atomic_store_n(&ctrl->gate, 1u, __ATOMIC_RELEASE);
    }
}

static inline void ace_phase_ctrl_recompute(ace_phase_ctrl_t *ctrl,
                                            uint64_t now_tick,
                                            int from_prefill_boundary) {
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (ace_phase_ctrl_is_free(ctrl)) return;
    uint32_t p_tot  = ctrl->p_layers_total;
    uint32_t p_done = __atomic_load_n(&ctrl->p_layers_done, __ATOMIC_ACQUIRE);
    uint32_t d_tot  = ctrl->d_layers_total;
    uint32_t d_done = __atomic_load_n(&ctrl->d_layers_done, __ATOMIC_ACQUIRE);
    if (p_done >= p_tot || d_done >= d_tot) {
        ace_phase_ctrl_free(ctrl);
        return;
    }
    /* Wait until Prefill Layer 0 has measured its real duration before
     * modifying budgets from Decode-side callbacks. */
    if (p_done == 0u && !from_prefill_boundary) return;

    uint64_t p_est = __atomic_load_n(&ctrl->p_layer_ticks_est, __ATOMIC_RELAXED);
    uint64_t d_est = __atomic_load_n(&ctrl->d_layer_ticks_est, __ATOMIC_RELAXED);
    uint64_t p_st  = __atomic_load_n(&ctrl->p_layer_start_tick, __ATOMIC_RELAXED);
    uint64_t t_use = __atomic_load_n(&ctrl->total_wait_used_ticks, __ATOMIC_RELAXED);

    uint64_t elapsed_p = (!from_prefill_boundary && p_st > 0ULL && now_tick > p_st)
                             ? (now_tick - p_st) : 0ULL;
    if (elapsed_p > p_est) elapsed_p = p_est;
    uint32_t rem_p_layers = p_tot - p_done;
    uint64_t rem_p = (uint64_t)rem_p_layers * p_est - elapsed_p;
    uint64_t rem_d = (uint64_t)(d_tot - d_done) * d_est;

    uint32_t aux = 1u;
    uint64_t rem_tot = 0ULL;
    uint64_t new_layer_budget =
        ace_phase_compute_layer_budget(rem_p, rem_d, rem_p_layers, &aux, &rem_tot);
    if (rem_tot == 0ULL) {
        __atomic_store_n(&ctrl->layer_hold_budget_ticks, 0ULL, __ATOMIC_RELEASE);
        __atomic_store_n(&ctrl->total_hold_budget_ticks, t_use, __ATOMIC_RELEASE);
        __atomic_store_n(&ctrl->open_aux, 1u, __ATOMIC_RELEASE);
        ace_phase_ctrl_free(ctrl);
        return;
    }
    if (from_prefill_boundary) {
        __atomic_store_n(&ctrl->open_aux, aux, __ATOMIC_RELEASE);
        __atomic_store_n(&ctrl->layer_wait_used_ticks, 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&ctrl->total_hold_budget_ticks, t_use + rem_tot, __ATOMIC_RELEASE);
        __atomic_store_n(&ctrl->layer_hold_budget_ticks, new_layer_budget, __ATOMIC_RELEASE);
    } else {
        uint64_t cur_t = __atomic_load_n(&ctrl->total_hold_budget_ticks, __ATOMIC_RELAXED);
        if (t_use + rem_tot < cur_t)
            __atomic_store_n(&ctrl->total_hold_budget_ticks, t_use + rem_tot, __ATOMIC_RELEASE);
        uint64_t cur_l = __atomic_load_n(&ctrl->layer_hold_budget_ticks, __ATOMIC_RELAXED);
        if (new_layer_budget < cur_l)
            __atomic_store_n(&ctrl->layer_hold_budget_ticks, new_layer_budget, __ATOMIC_RELEASE);
    }
#else
    (void)ctrl; (void)now_tick; (void)from_prefill_boundary;
#endif
}

static inline void ace_phase_ctrl_on_prefill_layer_start(ace_phase_ctrl_t *ctrl,
                                                         uint64_t start_tick) {
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (ace_phase_ctrl_is_free(ctrl)) return;
    __atomic_store_n(&ctrl->p_layer_start_tick, start_tick, __ATOMIC_RELEASE);
#else
    (void)ctrl; (void)start_tick;
#endif
}

static inline void ace_phase_ctrl_on_prefill_layer_done(ace_phase_ctrl_t *ctrl,
                                                        uint64_t layer_ticks,
                                                        uint64_t end_tick) {
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (ace_phase_ctrl_is_free(ctrl)) return;
    uint32_t done = __atomic_add_fetch(&ctrl->p_layers_done, 1u, __ATOMIC_ACQ_REL);
    if (layer_ticks > 0ULL) {
        uint64_t prev = __atomic_load_n(&ctrl->p_layer_ticks_est, __ATOMIC_RELAXED);
        uint64_t ema = (done == 1u) ? layer_ticks : ((prev + layer_ticks) >> 1);
        __atomic_store_n(&ctrl->p_layer_ticks_est, ema, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&ctrl->p_layer_start_tick, end_tick, __ATOMIC_RELEASE);
    ace_phase_ctrl_recompute(ctrl, end_tick, 1);
#else
    (void)ctrl; (void)layer_ticks; (void)end_tick;
#endif
}

static inline void ace_phase_ctrl_on_decode_layer_done(ace_phase_ctrl_t *ctrl,
                                                       uint64_t active_layer_ticks,
                                                       uint64_t end_tick) {
#if defined(ACE_GEM5_DOORBELL) && !ACE_CPU_ONLY
    if (ace_phase_ctrl_is_free(ctrl)) return;
    uint32_t done = __atomic_add_fetch(&ctrl->d_layers_done, 1u, __ATOMIC_ACQ_REL);
    if (active_layer_ticks > 0ULL) {
        uint64_t prev = __atomic_load_n(&ctrl->d_layer_ticks_est, __ATOMIC_RELAXED);
        uint64_t ema = (done == 1u) ? active_layer_ticks
                                    : ((prev * 3ULL + active_layer_ticks) >> 2);
        __atomic_store_n(&ctrl->d_layer_ticks_est, ema, __ATOMIC_RELAXED);
    }
    ace_phase_ctrl_recompute(ctrl, end_tick, 0);
#else
    (void)ctrl; (void)active_layer_ticks; (void)end_tick;
#endif
}

#ifdef __cplusplus
}
#endif
#endif /* ACE_RUNTIME_PHASE_CTRL_H */
