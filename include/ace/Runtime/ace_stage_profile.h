#ifndef ACE_RUNTIME_STAGE_PROFILE_H
#define ACE_RUNTIME_STAGE_PROFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * P8.3 Compiler-Emitted Stage Access Profile & Unified Event-Driven Selector
 *
 * Bridges MLIR `ace.access_profile` + `tensor_m{16,32,64}` TP/FFN tile-blocking
 * lowering plans (`opt.mlir` -> `stage_profile.h`) directly to the production C
 * runtime (`ace-run` replay) with 1-to-1 mathematical parity to Python
 * `p8_stage_model.py` / `p82_episode_replay.py`:
 *   1. Three-layer memory descriptors per stage (`ace_stage_byte_desc_t`):
 *      - off-chip estimated DDR traffic (`dram_read_bytes`, `dram_write_bytes`)
 *      - algorithmic tensor bytes (`logical_read_bytes`, `logical_write_bytes`)
 *      - L2 active tile footprint & blocking (`l2_working_set_bytes`, `k_block`,
 *        `k_splits`, `n_block`, `n_blocks`, `apack_repacks`).
 *   2. Exact 2P2D-calibrated stage timing + 1-to-1 discrete-event contention &
 *      Controller-v2 phase-gating simulator (`ace_profile_predict_joint_epoch_us`).
 *   3. Both joint `(K, gate)` selection (`ace_profile_select_joint_action`) and
 *      fixed-Controller-v2 `K`-only selection (`ace_profile_select_k_fixed_gate`).
 * ============================================================================ */

enum ace_compiled_stage_kind {
    ACE_STAGE_QKV     = 0,
    ACE_STAGE_ATTN_KV = 1,
    ACE_STAGE_O_PROJ  = 2,
    ACE_STAGE_FFN     = 3,
    ACE_STAGE_COUNT   = 4
};

typedef struct ace_stage_byte_desc {
    uint64_t dram_read_bytes;
    uint64_t dram_write_bytes;
    uint64_t flops;
    uint64_t kv_publish_bytes;
    uint32_t k_block;
    uint32_t k_splits;
    uint32_t workers;
    uint32_t row_groups;
    uint64_t logical_read_bytes;
    uint64_t logical_write_bytes;
    uint64_t l2_working_set_bytes;
    uint32_t n_block;
    uint32_t n_blocks;
    uint32_t apack_repacks;
    /* v3: calibrated execution work, never a DRAM counter or a PIM transfer. */
    double time_work;
} ace_stage_byte_desc_t;

typedef struct ace_m_bucket_profile {
    uint32_t padded_m;
    uint32_t tp_attn;
    uint32_t tp_ffn;
    uint32_t attn_groups;
    uint32_t ffn_groups;
    uint32_t m16_fused_qkv_attn_o; /* 1 when attn_groups==1 fuses QKV+Attn+O */
    ace_stage_byte_desc_t stages[ACE_STAGE_COUNT];
} ace_m_bucket_profile_t;

typedef struct ace_decode_byte_desc {
    uint64_t weight_bytes_per_layer;
    uint64_t kv_bytes_per_token_per_layer;
    uint32_t linear_cmds_per_microbatch;
    uint32_t kv_cmds_per_req;
    uint32_t decode_micro_batch;
} ace_decode_byte_desc_t;

typedef struct ace_compiled_model_profile {
    uint32_t version;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t num_layers;
    uint32_t prefill_ch_mask;
    uint32_t pim_ch_mask;
    ace_m_bucket_profile_t buckets[3]; /* [0]=M16, [1]=M32, [2]=M64 */
    ace_decode_byte_desc_t decode;
} ace_compiled_model_profile_t;

typedef struct ace_hw_stage_calib {
    double qkv_bw_bytes_per_us;
    double o_bw_bytes_per_us;
    double ffn_bw_bytes_per_us;
    double attn_us_per_elem;
    double attn_l2_spill_gain;
    double norm_fixed_us;
    double reduce_o_bw_bytes_per_us;
    double reduce_down_bw_bytes_per_us;
    double pim_bw_bytes_per_us;
    double pim_cmd_us;
    double decode_cpu_us_per_hq_tok;
    double decode_cpu_fixed_us;
    double beta_p_rank;
    double alpha_d_pim;
    double alpha_d_cpu;
    double i_d_cpu;
    double private_l2_bytes;
} ace_hw_stage_calib_t;

typedef struct ace_joint_epoch_pred {
    double prefill_clean_us;
    double decode_clean_us;
    double prefill_cont_us;
    double decode_cont_us;
    double roi_us;
    double gate_wait_us;
} ace_joint_epoch_pred_t;

typedef struct ace_joint_action {
    uint32_t k_slice_layers;
    uint32_t use_phase_aware; /* 0 = basic, 1 = phase_aware (Controller v2) */
    double   pred_epoch_us;
    double   pred_decode_us;
    uint32_t tpot_feasible;
} ace_joint_action_t;

/* Default 2P2D-only hardware calibration fitted strictly on `p81_7b_stage_a_v2.json`
 * (`moderate_2p2d`, `long_2p2d`) against MLIR-emitted `stage_profile` v2 (`n_block=256`). */
static inline ace_hw_stage_calib_t ace_default_hw_stage_calib(void) {
    ace_hw_stage_calib_t c;
    c.qkv_bw_bytes_per_us         = 41318.787119987;
    c.o_bw_bytes_per_us           = 41318.787119987;
    c.ffn_bw_bytes_per_us         = 36608.1311778497;
    c.attn_us_per_elem            = 0.00203264792521909;
    c.attn_l2_spill_gain          = 0.05;
    c.norm_fixed_us               = 109.35225;
    c.reduce_o_bw_bytes_per_us    = 15000.6835334997;
    c.reduce_down_bw_bytes_per_us = 30058.2696650857;
    c.pim_bw_bytes_per_us         = 371937.016684006;
    c.pim_cmd_us                  = 1.05;
    c.decode_cpu_us_per_hq_tok    = 0.00362598768752595;
    c.decode_cpu_fixed_us         = 119.951244247638;
    c.beta_p_rank                 = 0.75;
    c.alpha_d_pim                 = 0.16;
    c.alpha_d_cpu                 = 0.40;
    c.i_d_cpu                     = 0.15;
    c.private_l2_bytes            = 524288.0;
    return c;
}

/* Default 2P2D-only hardware calibration fitted on compulsory ABI logical bytes (`R_grid`). */
static inline ace_hw_stage_calib_t ace_default_r_grid_calib(void) {
    ace_hw_stage_calib_t c = ace_default_hw_stage_calib();
    c.ffn_bw_bytes_per_us = 34716.4320269362;
    return c;
}

static inline uint32_t ace_profile_expected_prefill_threads(
        const ace_compiled_model_profile_t *prof) {
    const ace_m_bucket_profile_t *b64 = &prof->buckets[2];
    uint32_t attn_w = b64->attn_groups * b64->tp_attn;
    uint32_t ffn_w  = b64->ffn_groups * b64->tp_ffn;
    uint32_t req    = attn_w > ffn_w ? attn_w : ffn_w;
    return req ? req : 1u;
}

static inline double ace_prof_min_f(double a, double b) { return a < b ? a : b; }
static inline double ace_prof_max_f(double a, double b) { return a > b ? a : b; }

static inline uint32_t ace_profile_bucket_index(uint32_t valid_rows) {
    if (valid_rows <= 16u) return 0u;
    if (valid_rows <= 32u) return 1u;
    return 2u;
}

static inline const ace_stage_byte_desc_t *ace_stage_get_permuted(
        const ace_m_bucket_profile_t *bucket,
        uint32_t stage_idx,
        uint32_t perm_shift) {
    uint32_t idx = (stage_idx + (perm_shift % ACE_STAGE_COUNT)) % ACE_STAGE_COUNT;
    return &bucket->stages[idx];
}

static inline uint64_t ace_profile_layer_total_read_bytes(
        const ace_m_bucket_profile_t *bucket,
        uint32_t perm_shift) {
    uint64_t sum = 0ULL;
    for (uint32_t s = 0u; s < ACE_STAGE_COUNT; ++s) {
        sum += ace_stage_get_permuted(bucket, s, perm_shift)->dram_read_bytes;
    }
    return sum;
}

static inline uint64_t ace_profile_kv_workset_bytes_per_core(
        const ace_compiled_model_profile_t *prof,
        uint32_t bucket_idx,
        uint32_t pos_offset,
        uint32_t valid_rows) {
    const ace_m_bucket_profile_t *b = &prof->buckets[bucket_idx < 3u ? bucket_idx : 2u];
    uint32_t tp = b->tp_attn ? b->tp_attn : 1u;
    uint32_t kv_heads_local = prof->num_kv_heads / tp;
    if (kv_heads_local == 0u) kv_heads_local = 1u;
    uint64_t span = (uint64_t)pos_offset + (uint64_t)valid_rows;
    return (uint64_t)kv_heads_local * span * (uint64_t)prof->head_dim * 4ULL;
}

static inline double ace_prof_stage_slack_v2(double rem_p_clean, double rem_attn, double rem_d) {
    double overlap_d = ace_prof_max_f(0.0, rem_d - rem_attn);
    double rem_p_cont = rem_p_clean + 0.42 * overlap_d;
    double d_margin = 1.18 * rem_d;
    return ace_prof_max_f(0.0, rem_p_cont - d_margin);
}

typedef struct ace_prof_pstage_item {
    uint32_t kind; /* 0=norm,1=qkv,2=attn,3=o_proj,4=reduce_o,5=ffn,6=reduce_down */
    double   dur;
    double   ip;
} ace_prof_pstage_item_t;

typedef struct ace_prof_dstep_item {
    double   dur;
    uint32_t is_pim;
} ace_prof_dstep_item_t;

typedef struct ace_prof_ctrl_v2_state {
    uint32_t p_layers;
    uint32_t d_layers;
    int      go_free;
    int      open_aux;
    int      stage_held;
    int      ffn_held_cur;
    uint32_t clean_samples;
    double   stage_cap;
    double   dec_cap;
    double   p_clean_est;
    double   qkv_o_est;
    double   ffn_est;
    double   attn_est;
    double   d_act_est;
} ace_prof_ctrl_v2_state_t;

static inline void ace_prof_ctrl_v2_on_stage_enter(
        ace_prof_ctrl_v2_state_t *cs,
        uint32_t skind,
        uint32_t p_done,
        uint32_t d_done,
        double total_wait) {
    if (cs->go_free) {
        cs->stage_held = 0;
        return;
    }
    if (p_done >= cs->p_layers || d_done >= cs->d_layers) {
        cs->go_free = 1;
        cs->stage_held = 0;
        return;
    }
    if (skind == 2u) { /* attn */
        cs->stage_held = 0;
        return;
    }
    if (skind == 0u || skind == 4u || skind == 6u) { /* norm / reduce_o / reduce_down */
        cs->stage_held = (cs->open_aux == 0) ? 1 : 0;
        return;
    }
    double rem_pl = (double)(cs->p_layers - p_done);
    double future_pl = rem_pl - 1.0;
    double rem_d = (double)(cs->d_layers - d_done) * cs->d_act_est;
    if (skind == 1u || skind == 3u) { /* qkv or o_proj */
        int is_o = (skind == 3u);
        double cur_p = is_o ? (cs->ffn_est + 0.35 * cs->qkv_o_est) : cs->p_clean_est;
        double cur_attn = is_o ? 0.0 : cs->attn_est;
        double slack = ace_prof_stage_slack_v2(
            cur_p + future_pl * cs->p_clean_est,
            cur_attn + future_pl * cs->attn_est,
            rem_d);
        if (slack <= 0.0) {
            cs->go_free = 1;
            cs->stage_held = 0;
            return;
        }
        cs->open_aux = (slack > rem_pl * cs->qkv_o_est + cs->ffn_est) ? 0 : 1;
        cs->stage_held = (total_wait < cs->dec_cap - 1e-9) ? 1 : 0;
        cs->stage_cap = total_wait + slack;
        return;
    }
    if (skind == 5u) { /* ffn */
        double slack = ace_prof_stage_slack_v2(
            cs->ffn_est + future_pl * cs->p_clean_est,
            future_pl * cs->attn_est,
            rem_d);
        if (slack <= 0.0) {
            cs->ffn_held_cur = 0;
            cs->go_free = 1;
            cs->stage_held = 0;
            return;
        }
        double excess = ace_prof_max_f(0.0, slack - future_pl * cs->qkv_o_est);
        if (excess >= 0.70 * cs->ffn_est && excess > 0.0) {
            cs->ffn_held_cur = 1;
            cs->open_aux = (excess > cs->ffn_est) ? 0 : 1;
            cs->stage_held = (total_wait < cs->dec_cap - 1e-9) ? 1 : 0;
            cs->stage_cap = total_wait + excess;
        } else {
            cs->ffn_held_cur = 0;
            cs->open_aux = 1;
            cs->stage_held = 0;
        }
    }
}

static inline double ace_stage_time_work(const ace_compiled_model_profile_t *prof,
                                        const ace_stage_byte_desc_t *s,
                                        uint32_t logical_only) {
    if (logical_only)
        return (double)(s->logical_read_bytes + s->logical_write_bytes);
    if (prof->version == 3u)
        return s->time_work;
    return (double)(s->dram_read_bytes + s->dram_write_bytes);
}

/* Exact 1-to-1 C port of `profile_from_compiler_descriptors()` + `simulate_epoch()`
 * (`"basic"` when `use_phase_aware == 0u`, `"dynamic_v2"` when `use_phase_aware != 0u`). */
typedef struct ace_ffn_service {
    double work_per_us;       /* solo v3 FFN loop work per microsecond */
    double lost_service;      /* fraction of FFN progress lost during overlap */
    double decode_loss;       /* marginal loss of Decode progress during FFN */
} ace_ffn_service_t;

static inline ace_joint_epoch_pred_t ace_profile_simulate_epoch(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        uint32_t use_phase_aware,
        uint32_t perm_shift,
        uint32_t use_logical_bytes_only,
        const ace_ffn_service_t *service) {
    ace_joint_epoch_pred_t out;
    out.prefill_clean_us = 0.0;
    out.decode_clean_us  = 0.0;
    out.prefill_cont_us  = 0.0;
    out.decode_cont_us   = 0.0;
    out.roi_us           = 0.0;
    out.gate_wait_us     = 0.0;

    uint32_t eff_rows = valid_rows ? valid_rows : 64u;
    uint32_t bidx = ace_profile_bucket_index(eff_rows);
    const ace_m_bucket_profile_t *b = &prof->buckets[bidx];
    const ace_stage_byte_desc_t *s_qkv  = ace_stage_get_permuted(b, ACE_STAGE_QKV, perm_shift);
    const ace_stage_byte_desc_t *s_attn = ace_stage_get_permuted(b, ACE_STAGE_ATTN_KV, perm_shift);
    const ace_stage_byte_desc_t *s_o    = ace_stage_get_permuted(b, ACE_STAGE_O_PROJ, perm_shift);
    const ace_stage_byte_desc_t *s_ffn  = ace_stage_get_permuted(b, ACE_STAGE_FFN, perm_shift);

    double d_dim = (double)prof->hidden_size;
    double inter = (double)prof->intermediate_size;
    double hq    = (double)prof->num_q_heads;
    double hkv   = (double)prof->num_kv_heads;
    double dh    = (double)prof->head_dim;
    double pad_m = (double)b->padded_m;
    double l2_cap = hw->private_l2_bytes > 1.0 ? hw->private_l2_bytes : 524288.0;

    double qkv_bytes  = ace_stage_time_work(prof, s_qkv, use_logical_bytes_only);
    double o_bytes    = ace_stage_time_work(prof, s_o, use_logical_bytes_only);
    double ffn_bytes  = ace_stage_time_work(prof, s_ffn, use_logical_bytes_only);
    double attn_bytes = ace_stage_time_work(prof, s_attn, use_logical_bytes_only);

    double qkv_1l = (p_layers > 0u) ? (qkv_bytes / hw->qkv_bw_bytes_per_us) : 0.0;
    double o_1l   = (p_layers > 0u) ? (o_bytes / hw->o_bw_bytes_per_us) : 0.0;
    double ffn_rate = service ? service->work_per_us : hw->ffn_bw_bytes_per_us;
    double ffn_1l = (p_layers > 0u) ? (ffn_bytes / ffn_rate) : 0.0;

    uint64_t kv_ws = ace_profile_kv_workset_bytes_per_core(prof, bidx, pos_offset, eff_rows);
    double spill_raw = ace_prof_max_f(0.0, ((double)kv_ws - l2_cap) / l2_cap);
    double avg_kv = (double)pos_offset + 0.5 * (double)eff_rows;
    double attn_1l = 0.0;
    if (p_layers > 0u) {
        attn_1l = ((double)eff_rows * hq * avg_kv) * hw->attn_us_per_elem *
                  (1.0 + hw->attn_l2_spill_gain * ace_prof_min_f(1.5, spill_raw)) +
                  (attn_bytes / hw->ffn_bw_bytes_per_us);
    }

    double redo_bytes = ((double)b->tp_attn + 1.0) * pad_m * d_dim * 4.0 + pad_m * d_dim * 6.0;
    double redd_bytes = ((double)b->tp_ffn + 1.0) * pad_m * d_dim * 4.0 + pad_m * d_dim * 4.0;
    double reduce_o_1l    = (p_layers > 0u) ? (redo_bytes / hw->reduce_o_bw_bytes_per_us) : 0.0;
    double reduce_down_1l = (p_layers > 0u) ? (redd_bytes / hw->reduce_down_bw_bytes_per_us) : 0.0;
    double norm_1l        = (p_layers > 0u) ? hw->norm_fixed_us : 0.0;

    double p_1l = norm_1l + qkv_1l + attn_1l + o_1l + reduce_o_1l + ffn_1l + reduce_down_1l;
    out.prefill_clean_us = (double)p_layers * p_1l;

    double d_1l = 0.0;
    double rho  = 0.0;
    if (d_layers > 0u && batch_size > 0u) {
        uint32_t mb = prof->decode.decode_micro_batch ? prof->decode.decode_micro_batch : batch_size;
        uint32_t groups = (batch_size + mb - 1u) / mb;
        double pim_bytes = (double)groups * (double)prof->decode.weight_bytes_per_layer +
                           (double)prof->decode.kv_bytes_per_token_per_layer * (double)kv_sum;
        double cmds = (double)groups * (double)prof->decode.linear_cmds_per_microbatch +
                      (double)batch_size * (double)prof->decode.kv_cmds_per_req;
        double pim_act_1l = pim_bytes / hw->pim_bw_bytes_per_us + cmds * hw->pim_cmd_us;
        double cpu_1l     = hw->decode_cpu_fixed_us + hq * (double)kv_sum * hw->decode_cpu_us_per_hq_tok;
        d_1l = pim_act_1l + cpu_1l;
        rho  = ace_prof_min_f(0.95, ace_prof_max_f(0.05, pim_act_1l / d_1l));
        out.decode_clean_us = (double)d_layers * d_1l;
    }

    if (p_layers == 0u || d_layers == 0u || batch_size == 0u) {
        out.prefill_cont_us = out.prefill_clean_us;
        out.decode_cont_us  = out.decode_clean_us;
        out.roi_us          = out.prefill_clean_us + out.decode_clean_us;
        return out;
    }

    double spill_i = ace_prof_min_f(1.0, spill_raw);
    double i_attn = 0.45 + spill_i * (0.45 - 0.45);
    ace_prof_pstage_item_t raw_p[7];
    raw_p[0].kind = 0u; raw_p[0].dur = norm_1l;        raw_p[0].ip = 0.35;
    raw_p[1].kind = 1u; raw_p[1].dur = qkv_1l;         raw_p[1].ip = 1.00;
    raw_p[2].kind = 2u; raw_p[2].dur = attn_1l;        raw_p[2].ip = i_attn;
    raw_p[3].kind = 3u; raw_p[3].dur = o_1l;           raw_p[3].ip = 0.90;
    raw_p[4].kind = 4u; raw_p[4].dur = reduce_o_1l;    raw_p[4].ip = 0.45;
    raw_p[5].kind = 5u; raw_p[5].dur = ffn_1l;         raw_p[5].ip = 0.92;
    raw_p[6].kind = 6u; raw_p[6].dur = reduce_down_1l; raw_p[6].ip = 0.35;

    ace_prof_pstage_item_t pstg[7];
    uint32_t n_pstg = 0u;
    for (uint32_t s = 0u; s < 7u; ++s) {
        if (raw_p[s].dur > 0.0) pstg[n_pstg++] = raw_p[s];
    }

    static const double d_weights[12] = {
        0.15, 0.12, 0.15, 0.06, 0.45, 0.06, 0.05, 0.10, 0.10, 0.44, 0.10, 0.22
    };
    ace_prof_dstep_item_t dstg[12];
    uint32_t n_dstg = 0u;
    double cpu_frac = 1.0 - rho;
    for (uint32_t s = 0u; s < 12u; ++s) {
        uint32_t is_pim = (s & 1u) ? 1u : 0u;
        double dur = d_1l * (is_pim ? rho : cpu_frac) * d_weights[s];
        if (dur > 0.0) {
            dstg[n_dstg].dur = dur;
            dstg[n_dstg].is_pim = is_pim;
            ++n_dstg;
        }
    }

    uint32_t total_p_items = p_layers * n_pstg;
    uint32_t total_d_items = d_layers * n_dstg;
    if (total_p_items == 0u || total_d_items == 0u) {
        out.prefill_cont_us = out.prefill_clean_us;
        out.decode_cont_us  = out.decode_clean_us;
        out.roi_us          = ace_prof_max_f(out.prefill_cont_us, out.decode_cont_us);
        return out;
    }

    /* Initialize Controller v2 cold-start state (matches `_ctrl_v1_cold_start` + `_simulate_twotier_v2`) */
    ace_prof_ctrl_v2_state_t cs;
    cs.p_layers      = p_layers;
    cs.d_layers      = d_layers;
    cs.stage_held    = 0;
    cs.ffn_held_cur  = 0;
    cs.clean_samples = 0u;
    cs.stage_cap     = 1e30;
    cs.dec_cap       = 1e30;

    double kv_width = hkv * dh;
    double w_attn = 2.0 * d_dim * (2.0 * d_dim + 2.0 * kv_width);
    double w_ffn  = 6.0 * d_dim * inter;
    double p_grp  = b->attn_groups ? (double)b->attn_groups : 1.0;
    double f_grp  = b->ffn_groups ? (double)b->ffn_groups : 1.0;
    double dram_qkv_o = p_grp * w_attn;
    double dram_ffn   = f_grp * w_ffn;
    double dram_p     = ace_prof_max_f(1.0, dram_qkv_o + dram_ffn);

    double t_gemm = dram_p / 31500.0;
    double t_attn = ((double)eff_rows * hq * avg_kv) * (0.0005 + 0.000006 * dh);
    double p_est  = t_gemm + t_attn + 38.0;
    double pim_b_cold = 2.0 * (d_dim * (2.0 * d_dim + 2.0 * kv_width) + 3.0 * d_dim * inter) +
                        4.0 * kv_width * (double)kv_sum;
    double cmds_cold  = 7.0 + 2.0 * hkv * (double)batch_size;
    double d_est      = pim_b_cold / 380000.0 + cmds_cold * 1.15 + hq * (double)kv_sum * 0.004;

    double qkv_o_frac = dram_qkv_o / dram_p;
    cs.qkv_o_est   = p_est * ace_prof_min_f(0.30, qkv_o_frac * 0.85);
    cs.ffn_est     = p_est * ace_prof_min_f(0.75, (1.0 - qkv_o_frac) * 0.85);
    cs.attn_est    = ace_prof_max_f(10.0, p_est - cs.qkv_o_est - cs.ffn_est);
    cs.p_clean_est = p_est;
    cs.d_act_est   = d_est;

    int gate_eligible = (use_phase_aware != 0u) && (pos_offset >= 128u);
    cs.go_free = gate_eligible ? 0 : 1;
    if (!cs.go_free && (dram_p <= l2_cap || (double)d_layers * d_est >= 1.15 * (double)p_layers * p_est)) {
        cs.go_free = 1;
    }
    cs.open_aux = 1;
    if (!cs.go_free) {
        double init_slack = ace_prof_stage_slack_v2(
            (double)p_layers * cs.p_clean_est,
            (double)p_layers * cs.attn_est,
            (double)d_layers * cs.d_act_est);
        cs.open_aux = (init_slack > (double)p_layers * cs.qkv_o_est + cs.ffn_est) ? 0 : 1;
    }

    uint32_t pi = 0u, di = 0u;
    double p_rem = pstg[0].dur;
    double d_rem = dstg[0].dur;
    double t = 0.0, t_p_done = 0.0, t_d_done = 0.0, gate_wait = 0.0;
    double p_layer_t0 = 0.0, d_layer_t0 = 0.0, d_layer_wait0 = 0.0;
    uint32_t p_layers_done = 0u, d_layers_done = 0u;
    double qkv_end_t = 0.0, attn_end_t = 0.0;

    ace_prof_ctrl_v2_on_stage_enter(&cs, pstg[0].kind, 0u, 0u, 0.0);

    while (pi < total_p_items || di < total_d_items) {
        if (pi < total_p_items && di >= total_d_items) {
            t += p_rem;
            ++pi;
            if (pi < total_p_items) p_rem = pstg[pi % n_pstg].dur;
            else t_p_done = t;
            continue;
        }
        if (di < total_d_items && pi >= total_p_items) {
            t += d_rem;
            ++di;
            if (di < total_d_items) d_rem = dstg[di % n_dstg].dur;
            else t_d_done = t;
            continue;
        }

        uint32_t pl = pi / n_pstg;
        uint32_t p_sub = pi % n_pstg;
        uint32_t pkind = pstg[p_sub].kind;
        double   ip    = pstg[p_sub].ip;

        uint32_t dl = di / n_dstg;
        uint32_t is_pim = dstg[di % n_dstg].is_pim;

        double eff_cap = ace_prof_min_f(cs.stage_cap, cs.dec_cap);
        int held = (!cs.go_free) && cs.stage_held && (gate_wait < eff_cap - 1e-9);

        if (held && is_pim) {
            double dt = ace_prof_min_f(p_rem, ace_prof_max_f(0.0, eff_cap - gate_wait));
            if (dt <= 1e-12) {
                if (gate_wait >= eff_cap - 1e-9) cs.go_free = 1;
                cs.stage_held = 0;
                continue;
            }
            t += dt;
            p_rem -= dt;
            gate_wait += dt;
            if (gate_wait >= eff_cap - 1e-9) {
                cs.go_free = 1;
                cs.stage_held = 0;
            }
        } else {
            double i_d_eff = is_pim ? 1.0 : hw->i_d_cpu;
            double r_p = ace_prof_max_f(0.05, 1.0 - hw->beta_p_rank * ip * i_d_eff);
            double r_d = 1.0 / (1.0 + (is_pim ? hw->alpha_d_pim : hw->alpha_d_cpu) * ip);
            /* One calibrated wall-time service fraction, including host work
             * and synchronization, replaces the analytical FFN slowdown. It is
             * never charged to a solo tail or to a gated PIM wait. */
            if (service && pkind == 5u) {
                r_p = 1.0 - service->lost_service;
                r_d *= 1.0 - service->decode_loss;
            }
            double dt  = ace_prof_min_f(p_rem / r_p, d_rem / r_d);
            t += dt;
            p_rem -= dt * r_p;
            d_rem -= dt * r_d;
        }

        if (p_rem <= 1e-9) {
            if (pkind == 1u) qkv_end_t = t;
            else if (pkind == 3u) attn_end_t = t;
            ++pi;
            if (pkind == 3u && pl == p_layers - 1u) {
                cs.go_free = 1;
                cs.stage_held = 0;
            }
            if (pi == total_p_items || (pi / n_pstg) != pl) {
                ++p_layers_done;
                double p_wall = t - p_layer_t0;
                if (!cs.go_free && qkv_end_t > p_layer_t0 && attn_end_t > qkv_end_t && t > attn_end_t) {
                    double qkv_d  = qkv_end_t - p_layer_t0;
                    double atno_d = attn_end_t - qkv_end_t;
                    double ffn_d  = t - attn_end_t;
                    double o_m    = ace_prof_min_f(0.55 * qkv_d, 0.45 * atno_d);
                    double qkv_o_m = qkv_d + o_m;
                    double attn_m  = ace_prof_max_f(100.0, atno_d - o_m);
                    if (p_layers_done == 1u) {
                        cs.qkv_o_est = qkv_o_m;
                        cs.attn_est  = attn_m;
                    } else {
                        cs.qkv_o_est = 0.5 * (cs.qkv_o_est + qkv_o_m);
                        cs.attn_est  = 0.5 * (cs.attn_est + attn_m);
                    }
                    if (cs.ffn_held_cur) {
                        if (cs.clean_samples == 0u) {
                            cs.ffn_est     = ffn_d;
                            cs.p_clean_est = p_wall;
                        } else {
                            cs.ffn_est     = 0.5 * (cs.ffn_est + ffn_d);
                            cs.p_clean_est = 0.5 * (cs.p_clean_est + p_wall);
                        }
                        ++cs.clean_samples;
                    } else if (ffn_d < cs.ffn_est) {
                        cs.ffn_est = ffn_d;
                    }
                }
                p_layer_t0 = t;
                cs.ffn_held_cur = 0;
            }
            if (pi < total_p_items) {
                p_rem = pstg[pi % n_pstg].dur;
                ace_prof_ctrl_v2_on_stage_enter(&cs, pstg[pi % n_pstg].kind,
                                                p_layers_done, d_layers_done, gate_wait);
            } else {
                t_p_done = t;
                cs.go_free = 1;
            }
        }

        if (d_rem <= 1e-9) {
            ++di;
            if (di == total_d_items || (di / n_dstg) != dl) {
                ++d_layers_done;
                double d_wall = t - d_layer_t0;
                double d_w    = gate_wait - d_layer_wait0;
                double d_act  = ace_prof_max_f(0.0, d_wall - d_w);
                d_layer_t0    = t;
                d_layer_wait0 = gate_wait;
                if (!cs.go_free) {
                    cs.d_act_est = (d_layers_done == 1u) ? d_act : (0.75 * cs.d_act_est + 0.25 * d_act);
                    if (p_layers_done >= 1u && p_layers_done < p_layers && d_layers_done < d_layers) {
                        double el_p     = ace_prof_min_f(cs.p_clean_est, ace_prof_max_f(0.0, t - p_layer_t0));
                        double rem_pl   = (double)(p_layers - p_layers_done);
                        double rem_p    = ace_prof_max_f(0.0, rem_pl * cs.p_clean_est - el_p);
                        double rem_attn = (rem_pl - 1.0) * cs.attn_est;
                        double rem_d    = (double)(d_layers - d_layers_done) * cs.d_act_est;
                        double sl       = ace_prof_stage_slack_v2(rem_p, rem_attn, rem_d);
                        if (sl <= 0.0) {
                            cs.dec_cap    = gate_wait;
                            cs.go_free    = 1;
                            cs.stage_held = 0;
                        } else {
                            cs.dec_cap = ace_prof_min_f(cs.dec_cap, gate_wait + sl);
                        }
                    }
                }
            }
            if (di < total_d_items) {
                d_rem = dstg[di % n_dstg].dur;
            } else {
                t_d_done = t;
            }
        }
    }

    out.prefill_cont_us = t_p_done;
    out.decode_cont_us  = t_d_done;
    out.gate_wait_us    = gate_wait;
    out.roi_us          = ace_prof_max_f(t_p_done, t_d_done);
    return out;
}

static inline ace_joint_epoch_pred_t ace_profile_predict_joint_epoch_us_ex(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        uint32_t use_phase_aware,
        uint32_t perm_shift,
        uint32_t use_logical_bytes_only) {
    return ace_profile_simulate_epoch(prof, hw, valid_rows, pos_offset, p_layers, d_layers,
                                      batch_size, kv_sum, use_phase_aware, perm_shift,
                                      use_logical_bytes_only, NULL);
}

static inline ace_joint_epoch_pred_t ace_profile_predict_joint_epoch_us(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        uint32_t use_phase_aware,
        uint32_t perm_shift) {
    return ace_profile_predict_joint_epoch_us_ex(
        prof, hw, valid_rows, pos_offset, p_layers, d_layers, batch_size, kv_sum,
        use_phase_aware, perm_shift, 0u);
}

/* Runtime-aware fixed-gate slice selector obeying live `--pim-phase-aware` switch & logical/MLIR mode. */
static inline ace_joint_action_t ace_profile_select_k_runtime(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t rem_p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        double max_itl_age_us,
        double pre_wait_us,
        double tpot_slo_us,
        double ttft_slo_us,
        uint32_t perm_shift,
        uint32_t runtime_phase_aware_enabled,
        uint32_t use_logical_bytes_only) {
    static const uint32_t k_raw[3] = {2u, 4u, 8u};
    ace_joint_action_t best;
    best.k_slice_layers  = rem_p_layers < 2u ? rem_p_layers : 2u;
    best.use_phase_aware = 0u;
    best.pred_epoch_us   = 1e18;
    best.pred_decode_us  = 1e18;
    best.tpot_feasible   = 0u;

    if (rem_p_layers == 0u) {
        ace_joint_epoch_pred_t pr = ace_profile_predict_joint_epoch_us_ex(
            prof, hw, 0u, 0u, 0u, d_layers, batch_size, kv_sum, 0u, perm_shift, use_logical_bytes_only);
        best.k_slice_layers = 0u;
        best.pred_epoch_us  = pr.roi_us;
        best.pred_decode_us = pr.decode_cont_us;
        best.tpot_feasible  = (d_layers == 0u || tpot_slo_us <= 0.0 ||
                               (max_itl_age_us + pr.roi_us <= tpot_slo_us)) ? 1u : 0u;
        return best;
    }

    uint32_t uniq_k[3];
    uint32_t n_k = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        uint32_t k = k_raw[i] < rem_p_layers ? k_raw[i] : rem_p_layers;
        if (k == 0u) continue;
        int dup = 0;
        for (uint32_t j = 0u; j < n_k; ++j) {
            if (uniq_k[j] == k) dup = 1;
        }
        if (!dup) uniq_k[n_k++] = k;
    }

    uint32_t aware = (runtime_phase_aware_enabled != 0u && d_layers > 0u && pos_offset >= 128u) ? 1u : 0u;
    int best_tier = -1;
    double best_score = 1e18;

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        uint32_t k = uniq_k[ki];
        uint32_t slices_left = (rem_p_layers + k - 1u) / k;
        ace_joint_epoch_pred_t pr = ace_profile_predict_joint_epoch_us_ex(
            prof, hw, valid_rows, pos_offset, k, d_layers, batch_size, kv_sum,
            aware, perm_shift, use_logical_bytes_only);
        double roi    = pr.roi_us;
        double dec_us = (d_layers > 0u) ? pr.decode_cont_us : 0.0;
        double pred_ttft_us = pre_wait_us + (double)slices_left * roi;

        int tpot_ok = (d_layers == 0u) || (tpot_slo_us <= 0.0) ||
                      ((max_itl_age_us + roi) <= tpot_slo_us);
        int ttft_ok = (ttft_slo_us <= 0.0) || (pred_ttft_us <= ttft_slo_us);
        int tier = (tpot_ok && ttft_ok) ? 2 : (tpot_ok ? 1 : 0);

        double over_tpot = (d_layers > 0u && tpot_slo_us > 0.0 && (max_itl_age_us + roi) > tpot_slo_us)
                               ? ((max_itl_age_us + roi - tpot_slo_us) * 5.0) : 0.0;
        double over_ttft = (ttft_slo_us > 0.0 && pred_ttft_us > ttft_slo_us)
                               ? ((pred_ttft_us - ttft_slo_us) * 2.0) : 0.0;
        double score = roi / (double)k + 0.22 * dec_us + over_tpot + over_ttft;

        if (tier > best_tier || (tier == best_tier && score < best_score)) {
            best_tier            = tier;
            best_score           = score;
            best.k_slice_layers  = k;
            best.use_phase_aware = aware;
            best.pred_epoch_us   = roi;
            best.pred_decode_us  = dec_us;
            best.tpot_feasible   = tpot_ok ? 1u : 0u;
        }
    }
    return best;
}

/* Unified candidate scorer (1-to-1 match with `_select_profile_action` in Python). */
static inline ace_joint_action_t ace_profile_select_joint_action_ex(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t rem_p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        double max_itl_age_us,
        double pre_wait_us,
        double tpot_slo_us,
        double ttft_slo_us,
        uint32_t perm_shift,
        uint32_t fixed_v2_gate_only) {
    static const uint32_t k_raw[3] = {2u, 4u, 8u};
    ace_joint_action_t best;
    best.k_slice_layers  = rem_p_layers < 2u ? rem_p_layers : 2u;
    best.use_phase_aware = 0u;
    best.pred_epoch_us   = 1e18;
    best.pred_decode_us  = 1e18;
    best.tpot_feasible   = 0u;

    if (rem_p_layers == 0u) {
        ace_joint_epoch_pred_t pr = ace_profile_predict_joint_epoch_us(
            prof, hw, 0u, 0u, 0u, d_layers, batch_size, kv_sum, 0u, perm_shift);
        best.k_slice_layers = 0u;
        best.pred_epoch_us  = pr.roi_us;
        best.pred_decode_us = pr.decode_cont_us;
        best.tpot_feasible  = (d_layers == 0u || tpot_slo_us <= 0.0 ||
                               (max_itl_age_us + pr.roi_us <= tpot_slo_us)) ? 1u : 0u;
        return best;
    }

    uint32_t uniq_k[3];
    uint32_t n_k = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        uint32_t k = k_raw[i] < rem_p_layers ? k_raw[i] : rem_p_layers;
        if (k == 0u) continue;
        int dup = 0;
        for (uint32_t j = 0u; j < n_k; ++j) {
            if (uniq_k[j] == k) dup = 1;
        }
        if (!dup) uniq_k[n_k++] = k;
    }

    int best_tier = -1; /* 2 = joint_feasible, 1 = tpot_feasible, 0 = fallback */
    double best_score = 1e18;

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        uint32_t k = uniq_k[ki];
        uint32_t slices_left = (rem_p_layers + k - 1u) / k;

        ace_joint_epoch_pred_t pr_basic = ace_profile_predict_joint_epoch_us(
            prof, hw, valid_rows, pos_offset, k, d_layers, batch_size, kv_sum, 0u, perm_shift);
        double basic_roi = pr_basic.roi_us;

        uint32_t aware_lo = 0u;
        uint32_t aware_hi = (d_layers > 0u) ? 1u : 0u;
        if (fixed_v2_gate_only != 0u) {
            uint32_t fixed_aw = (d_layers > 0u && pos_offset >= 128u) ? 1u : 0u;
            aware_lo = fixed_aw;
            aware_hi = fixed_aw;
        }

        for (uint32_t aware = aware_lo; aware <= aware_hi; ++aware) {
            ace_joint_epoch_pred_t pr = (aware == 0u)
                ? pr_basic
                : ace_profile_predict_joint_epoch_us(
                      prof, hw, valid_rows, pos_offset, k, d_layers, batch_size, kv_sum, 1u, perm_shift);
            double roi    = pr.roi_us;
            double dec_us = (d_layers > 0u) ? pr.decode_cont_us : 0.0;
            double pred_ttft_us = pre_wait_us + (double)slices_left * roi;

            int tpot_ok = (d_layers == 0u) || (tpot_slo_us <= 0.0) ||
                          ((max_itl_age_us + roi) <= tpot_slo_us);
            int ttft_ok = (ttft_slo_us <= 0.0) || (pred_ttft_us <= ttft_slo_us);
            int tier = (tpot_ok && ttft_ok) ? 2 : (tpot_ok ? 1 : 0);

            double denom = basic_roi > 1.0 ? basic_roi : 1.0;
            double gain_vs_basic = (basic_roi - roi) / denom;
            double eff_roi = roi * ((fixed_v2_gate_only == 0u && aware != 0u && gain_vs_basic < 0.0035)
                                        ? 1.002 : 1.0);
            double over_tpot = (d_layers > 0u && tpot_slo_us > 0.0 && (max_itl_age_us + roi) > tpot_slo_us)
                                   ? ((max_itl_age_us + roi - tpot_slo_us) * 5.0) : 0.0;
            double over_ttft = (ttft_slo_us > 0.0 && pred_ttft_us > ttft_slo_us)
                                   ? ((pred_ttft_us - ttft_slo_us) * 2.0) : 0.0;
            double score = eff_roi / (double)k + 0.22 * dec_us + over_tpot + over_ttft;

            if (tier > best_tier || (tier == best_tier && score < best_score)) {
                best_tier            = tier;
                best_score           = score;
                best.k_slice_layers  = k;
                best.use_phase_aware = aware;
                best.pred_epoch_us   = roi;
                best.pred_decode_us  = dec_us;
                best.tpot_feasible   = tpot_ok ? 1u : 0u;
            }
        }
    }
    return best;
}

static inline ace_joint_action_t ace_profile_select_joint_action(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t rem_p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        double max_itl_age_us,
        double pre_wait_us,
        double tpot_slo_us,
        double ttft_slo_us,
        uint32_t perm_shift) {
    return ace_profile_select_joint_action_ex(
        prof, hw, valid_rows, pos_offset, rem_p_layers, d_layers, batch_size, kv_sum,
        max_itl_age_us, pre_wait_us, tpot_slo_us, ttft_slo_us, perm_shift, 0u);
}

static inline ace_joint_action_t ace_profile_select_k_fixed_gate(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t rem_p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        double max_itl_age_us,
        double pre_wait_us,
        double tpot_slo_us,
        double ttft_slo_us,
        uint32_t perm_shift) {
    return ace_profile_select_joint_action_ex(
        prof, hw, valid_rows, pos_offset, rem_p_layers, d_layers, batch_size, kv_sum,
        max_itl_age_us, pre_wait_us, tpot_slo_us, ttft_slo_us, perm_shift, 1u);
}


enum ace_exec_mode_kind {
    ACE_EXEC_SERIAL          = 0,
    ACE_EXEC_CROSS_IMMEDIATE = 1,
    ACE_EXEC_CROSS_GATED     = 2
};

typedef struct ace_exec_mode_decision {
    uint32_t mode;             /* 0=serial, 1=cross_immediate, 2=cross_gated */
    uint32_t fallback_reason;  /* 0=none, 1=tpot_slo_protect, 2=short_kv_overhead */
    double   pred_serial_us;
    double   pred_basic_us;
    double   pred_aware_us;
    double   pred_decode_clean_us;
    double   pred_decode_basic_us;
    double   pred_decode_aware_us;
} ace_exec_mode_decision_t;

static inline ace_exec_mode_decision_t ace_profile_select_execution_mode(
        const ace_compiled_model_profile_t *prof,
        const ace_hw_stage_calib_t *hw,
        uint32_t valid_rows,
        uint32_t pos_offset,
        uint32_t p_layers,
        uint32_t d_layers,
        uint32_t batch_size,
        uint64_t kv_sum,
        double tpot_slo_us) {
    ace_exec_mode_decision_t dec;
    ace_joint_epoch_pred_t pb = ace_profile_predict_joint_epoch_us(
        prof, hw, valid_rows, pos_offset, p_layers, d_layers, batch_size, kv_sum, 0u, 0u);
    int gate_elig = (pos_offset >= 128u && p_layers > 0u && d_layers > 0u && batch_size > 0u);
    ace_joint_epoch_pred_t pa = gate_elig
        ? ace_profile_predict_joint_epoch_us(
              prof, hw, valid_rows, pos_offset, p_layers, d_layers, batch_size, kv_sum, 1u, 0u)
        : pb;

    dec.pred_serial_us       = pb.prefill_clean_us + pb.decode_clean_us;
    dec.pred_basic_us        = pb.roi_us;
    dec.pred_aware_us        = pa.roi_us;
    dec.pred_decode_clean_us = pb.decode_clean_us;
    dec.pred_decode_basic_us = pb.decode_cont_us;
    dec.pred_decode_aware_us = pa.decode_cont_us;
    dec.fallback_reason      = 0u;

    if (p_layers == 0u || d_layers == 0u || batch_size == 0u) {
        dec.mode = ACE_EXEC_SERIAL;
        return dec;
    }

    int basic_ok = (tpot_slo_us <= 0.0) || (pb.decode_cont_us <= tpot_slo_us);
    int aware_ok = gate_elig && ((tpot_slo_us <= 0.0) || (pa.decode_cont_us <= tpot_slo_us));

    if (!basic_ok && !aware_ok) {
        dec.mode = ACE_EXEC_SERIAL;
        dec.fallback_reason = 1u; /* Protect Decode TPOT deadline via Decode-first Serial */
        return dec;
    }

    const double cross_overhead_us = 250.0;
    const double gate_deadband_us  = 1000.0;
    const int has_prefill_slack    = (pb.decode_clean_us > 0.0) &&
                                     (pb.prefill_clean_us >= 1.35 * pb.decode_clean_us);

    uint32_t best_cross = ACE_EXEC_CROSS_IMMEDIATE;
    double best_cross_us = pb.roi_us;
    if (!basic_ok && aware_ok) {
        best_cross = ACE_EXEC_CROSS_GATED;
        best_cross_us = pa.roi_us;
    } else if (basic_ok && aware_ok && has_prefill_slack &&
               (pb.roi_us - pa.roi_us > gate_deadband_us)) {
        best_cross = ACE_EXEC_CROSS_GATED;
        best_cross_us = pa.roi_us;
    }

    if (best_cross_us + cross_overhead_us >= dec.pred_serial_us) {
        dec.mode = ACE_EXEC_SERIAL;
        dec.fallback_reason = 2u; /* Short-KV / tiny overlap window: Serial avoids contention overhead */
        return dec;
    }

    dec.mode = best_cross;
    return dec;
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_STAGE_PROFILE_H */
