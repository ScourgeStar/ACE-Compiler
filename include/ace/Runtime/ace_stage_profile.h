#ifndef ACE_RUNTIME_STAGE_PROFILE_H
#define ACE_RUNTIME_STAGE_PROFILE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * P8.2 Compiler-Emitted Stage Access Profile & Joint Slice/Gating Interface
 *
 * Bridges MLIR `ace.access_profile` + `tensor_m{16,32,64}` TP/FFN tile-blocking
 * geometry to the runtime scheduler (`ace-run` replay & `ace_phase_ctrl.h`),
 * strictly separating:
 *   1. Compiler-known structural descriptors (`ace_compiled_model_profile_t`):
 *      exact per-stage sharded DRAM read/write bytes, FLOPs, KV publish bytes,
 *      Candidate-3B L2 `k_block`/`k_splits`, worker grid, and `M=16` fused
 *      `QKV+Attn+O` execution indicator.
 *   2. Hardware calibration parameters (`ace_hw_stage_calib_t`):
 *      calibrated strictly on shallow 2P2D microbenchmarks without target-case
 *      fitting.
 *   3. Permuted-profile negative control (`ace_stage_get_permuted`):
 *      rotates the 4 stage descriptors while conserving total 1-layer bytes and
 *      FLOPs to causally isolate compiler stage-structure knowledge.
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
    double prefill_dram_bw_bytes_per_us;
    double pim_dram_bw_bytes_per_us;
    double pim_cmd_overhead_us;
    double decode_cpu_kv_us_per_hq_tok;
    double prefill_layer_fixed_us;
    double beta_p_rank;
    double alpha_d_pim;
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
    uint32_t use_phase_aware; /* 0 = basic, 1 = phase_aware */
    double   pred_epoch_us;
    double   pred_decode_us;
    uint32_t tpot_feasible;
} ace_joint_action_t;

static inline ace_hw_stage_calib_t ace_default_hw_stage_calib(void) {
    ace_hw_stage_calib_t c;
    c.prefill_dram_bw_bytes_per_us = 31500.0;
    c.pim_dram_bw_bytes_per_us     = 380000.0;
    c.pim_cmd_overhead_us          = 1.15;
    c.decode_cpu_kv_us_per_hq_tok  = 0.004;
    c.prefill_layer_fixed_us       = 38.0;
    c.beta_p_rank                  = 0.75;
    c.alpha_d_pim                  = 0.16;
    c.private_l2_bytes             = 524288.0;
    return c;
}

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
    ace_joint_epoch_pred_t out;
    out.prefill_clean_us = 0.0;
    out.decode_clean_us  = 0.0;
    out.prefill_cont_us  = 0.0;
    out.decode_cont_us   = 0.0;
    out.roi_us           = 0.0;
    out.gate_wait_us     = 0.0;

    uint32_t bidx = ace_profile_bucket_index(valid_rows ? valid_rows : 64u);
    const ace_m_bucket_profile_t *b = &prof->buckets[bidx];
    const ace_stage_byte_desc_t *s_qkv  = ace_stage_get_permuted(b, ACE_STAGE_QKV, perm_shift);
    const ace_stage_byte_desc_t *s_attn = ace_stage_get_permuted(b, ACE_STAGE_ATTN_KV, perm_shift);
    const ace_stage_byte_desc_t *s_o    = ace_stage_get_permuted(b, ACE_STAGE_O_PROJ, perm_shift);
    const ace_stage_byte_desc_t *s_ffn  = ace_stage_get_permuted(b, ACE_STAGE_FFN, perm_shift);

    double bw_p = hw->prefill_dram_bw_bytes_per_us > 1.0 ? hw->prefill_dram_bw_bytes_per_us : 31500.0;
    double qkv_1l  = (double)(s_qkv->dram_read_bytes + s_qkv->dram_write_bytes) / bw_p;
    double o_1l    = (double)(s_o->dram_read_bytes + s_o->dram_write_bytes) / bw_p;
    double ffn_1l  = (double)(s_ffn->dram_read_bytes + s_ffn->dram_write_bytes) / bw_p;

    double avg_kv  = (double)pos_offset + 0.5 * (double)valid_rows;
    double attn_compute_1l = (double)valid_rows * (double)prof->num_q_heads * avg_kv *
                             (0.0005 + 0.000006 * (double)prof->head_dim);
    double attn_extra_1l = (double)s_attn->dram_read_bytes / (bw_p * 2.5);
    uint64_t kv_ws = ace_profile_kv_workset_bytes_per_core(prof, bidx, pos_offset, valid_rows);
    double spill_mult = (double)kv_ws > hw->private_l2_bytes
                            ? (1.0 + 0.20 * (((double)kv_ws - hw->private_l2_bytes) / hw->private_l2_bytes))
                            : 1.0;
    if (spill_mult > 1.35) spill_mult = 1.35;
    double attn_1l = attn_compute_1l * spill_mult + attn_extra_1l;

    double p_1l = qkv_1l + attn_1l + o_1l + ffn_1l + hw->prefill_layer_fixed_us;
    out.prefill_clean_us = (double)p_layers * p_1l;

    if (d_layers > 0u && batch_size > 0u) {
        uint32_t mb = prof->decode.decode_micro_batch ? prof->decode.decode_micro_batch : batch_size;
        uint32_t groups = (batch_size + mb - 1u) / mb;
        double pim_bytes = (double)groups * (double)prof->decode.weight_bytes_per_layer +
                           (double)prof->decode.kv_bytes_per_token_per_layer * (double)kv_sum;
        double cmds = (double)groups * (double)prof->decode.linear_cmds_per_microbatch +
                      (double)batch_size * (double)prof->decode.kv_cmds_per_req;
        double d_1l = pim_bytes / hw->pim_dram_bw_bytes_per_us +
                      cmds * hw->pim_cmd_overhead_us +
                      (double)prof->num_q_heads * (double)kv_sum * hw->decode_cpu_kv_us_per_hq_tok;
        out.decode_clean_us = (double)d_layers * d_1l;
    }

    if (p_layers == 0u || d_layers == 0u) {
        out.prefill_cont_us = out.prefill_clean_us;
        out.decode_cont_us  = out.decode_clean_us;
        out.roi_us          = out.prefill_clean_us + out.decode_clean_us;
        return out;
    }

    double tier1_tot = (double)p_layers * (qkv_1l + o_1l);
    double attn_tot  = (double)p_layers * attn_1l;
    double gemm_frac = (p_1l > 1e-6) ? ((qkv_1l + o_1l + ffn_1l) / p_1l) : 0.85;

    double hold_us = 0.0;
    uint64_t layer_dram_p = ace_profile_layer_total_read_bytes(b, perm_shift);
    if (use_phase_aware && (double)layer_dram_p > hw->private_l2_bytes &&
        out.decode_clean_us < 1.15 * out.prefill_clean_us) {
        double ov_d = out.decode_clean_us > attn_tot ? (out.decode_clean_us - attn_tot) : 0.0;
        double slack = (out.prefill_clean_us + 0.42 * ov_d) - 1.18 * out.decode_clean_us;
        if (slack > 0.0) {
            hold_us = slack < tier1_tot ? slack : tier1_tot;
            double rem_slack = slack - hold_us;
            if (rem_slack >= 0.70 * ffn_1l) {
                double max_ffn_hold = (double)(p_layers > 1u ? (p_layers - 1u) : 1u) * ffn_1l;
                hold_us += (rem_slack < max_ffn_hold ? rem_slack : max_ffn_hold);
            }
        }
    }

    double active_ov_d = out.decode_clean_us;
    double unheld_gemm = (out.prefill_clean_us * gemm_frac) - hold_us;
    if (unheld_gemm < 0.0) unheld_gemm = 0.0;
    double eff_ov = active_ov_d < (unheld_gemm + attn_tot) ? active_ov_d : (unheld_gemm + attn_tot);
    double gemm_share = (unheld_gemm + attn_tot > 1e-6) ? (unheld_gemm / (unheld_gemm + attn_tot)) : 0.5;

    double p_slow = eff_ov * hw->beta_p_rank * (0.85 * gemm_share + 0.35 * (1.0 - gemm_share)) * 0.55;
    double d_slow = eff_ov * hw->alpha_d_pim * (0.92 * gemm_share + 0.45 * (1.0 - gemm_share));

    out.gate_wait_us    = hold_us;
    out.prefill_cont_us = out.prefill_clean_us + p_slow;
    out.decode_cont_us  = out.decode_clean_us + hold_us + d_slow;
    out.roi_us          = out.prefill_cont_us > out.decode_cont_us
                              ? out.prefill_cont_us : out.decode_cont_us;
    return out;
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
    static const uint32_t k_cands[3] = {2u, 4u, 8u};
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
        best.tpot_feasible  = (tpot_slo_us <= 0.0 || max_itl_age_us + pr.roi_us <= tpot_slo_us) ? 1u : 0u;
        return best;
    }

    double best_score = 1e18;
    int any_feasible = 0;
    double urgency = (ttft_slo_us > 0.0 && pre_wait_us >= 0.70 * ttft_slo_us) ? 1.35 : 1.0;

    for (size_t ki = 0u; ki < 3u; ++ki) {
        uint32_t k = k_cands[ki];
        if (k > rem_p_layers) k = rem_p_layers;
        for (uint32_t aware = 0u; aware <= 1u; ++aware) {
            ace_joint_epoch_pred_t pr = ace_profile_predict_joint_epoch_us(
                prof, hw, valid_rows, pos_offset, k, d_layers, batch_size, kv_sum, aware, perm_shift);
            int feasible = (d_layers == 0u || tpot_slo_us <= 0.0 ||
                            (max_itl_age_us + pr.roi_us <= tpot_slo_us));
            if (any_feasible && !feasible) continue;
            if (feasible && !any_feasible) {
                any_feasible = 1;
                best_score = 1e18;
            }
            /* Score balances amortized per-Prefill-layer progress and ITL headroom,
             * preferring un-gated basic unless aware beats basic by >= 0.5%. */
            double eff_roi = pr.roi_us * (aware ? 1.005 : 1.0);
            double amortized_per_p = eff_roi / ((double)k * urgency);
            double over_tpot = (!feasible && tpot_slo_us > 0.0)
                                   ? (max_itl_age_us + pr.roi_us - tpot_slo_us) * 4.0 : 0.0;
            double score = amortized_per_p + 0.15 * pr.decode_cont_us + over_tpot;
            if (score < best_score) {
                best_score           = score;
                best.k_slice_layers  = k;
                best.use_phase_aware = aware;
                best.pred_epoch_us   = pr.roi_us;
                best.pred_decode_us  = pr.decode_cont_us;
                best.tpot_feasible   = feasible ? 1u : 0u;
            }
        }
    }
    return best;
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_STAGE_PROFILE_H */
