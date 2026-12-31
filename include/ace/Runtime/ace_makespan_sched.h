#ifndef ACE_RUNTIME_MAKESPAN_SCHED_H
#define ACE_RUNTIME_MAKESPAN_SCHED_H

#include <stdint.h>

/* ============================================================================
 * Unified Contention-Aware ACE–PIM Joint Makespan Resource Scheduler (P95)
 *
 * Objective: Minimize unconstrained joint completion time (Makespan) of ready
 * Prefill and PIM Decode work sharing DDR5 channels, using ONLY:
 *   1. Compiler-emitted per-bucket stage access profiles (from ace-opt MLIR),
 *   2. Platform-calibrated co-execution rate pairs (from out-of-sample 1P7D),
 *   3. Runtime-observable remaining layers and hardware PIM ring completions.
 * ============================================================================ */

enum ace_pim_qos_mode {
    ACE_QOS_PIM_THROUGHPUT = 0, /* Dual-rank PIM active (rank_stagger=0, host_turn_ns=0) */
    ACE_QOS_ACE_PRIORITY   = 1  /* Host-priority dual-rank stagger (rank_stagger=1, host_turn_ns=200) */
};

enum ace_makespan_sched_policy {
    ACE_MS_POLICY_FIXED_QOS0 = 0, /* Always ACE_QOS_PIM_THROUGHPUT */
    ACE_MS_POLICY_FIXED_QOS1 = 1, /* Always ACE_QOS_ACE_PRIORITY */
    ACE_MS_POLICY_DYNAMIC    = 2  /* Closed-loop compiler-guided layer QoS allocation */
};

typedef struct {
    uint32_t padded_m;
    const char *selected_ffn_kernel; /* "full_k", "half_k", or "ws128" */
    uint64_t dram_read_bytes_1l;     /* chip-wide 1L DRAM read bytes from ace.access_profile */
    uint64_t dram_write_bytes_1l;    /* chip-wide 1L DRAM write bytes from ace.access_profile */
    uint64_t committed_matrix_mov_1l;
    double est_gemm_1l_us;           /* a-priori 1L GEMM clean estimate from MLIR profile */
    double attn_us_per_worker_elem;  /* on-chip causal attention us per worker dot-product */
    uint32_t attn_workers;
} ace_makespan_bucket_profile_t;

typedef struct {
    double rp_qos0, rd_qos0;         /* Progress rates under ACE_QOS_PIM_THROUGHPUT */
    double rp_qos1, rd_qos1;         /* Progress rates under ACE_QOS_ACE_PRIORITY */
    uint32_t qos1_host_turn_ns;      /* e.g. 200 ns */
    double decode_1l_base_us;        /* 1L PIM Decode weight+command base us per micro-batch */
    double decode_1l_kv_us_per_tok;  /* 1L PIM Decode KV scan + host softmax us per kv_sum token */
    uint32_t decode_cmds_per_layer;  /* Physical ring tickets at the B=2 reference batch. */
    uint32_t num_buckets;
    ace_makespan_bucket_profile_t buckets[4]; /* M16, M32, M64, optional M128 */
} ace_makespan_compiler_catalog_t;

typedef struct {
    uint32_t layer_idx;
    uint32_t rem_p_layers;
    uint64_t done_pim_cmds;
    uint64_t total_pim_cmds;
    double est_p_rem_us;
    double est_d_rem_us;
    uint32_t best_k1_layers;
    uint32_t chosen_qos;
    double est_rem_makespan_us;
} ace_makespan_layer_decision_t;

/* One ticket per batched projection and two per request and KV head.
 * This is independent of the unbatched logical Decode program length. */
static inline uint64_t
ace_makespan_ring_tickets(uint32_t batch, uint32_t kv_heads) {
    return 7ULL + 2ULL * batch * kv_heads;
}

static inline const ace_makespan_bucket_profile_t *
ace_makespan_find_bucket(const ace_makespan_compiler_catalog_t *cat, uint32_t rows) {
    uint32_t pad = rows <= 16u ? 16u : (rows <= 32u ? 32u : (rows <= 64u ? 64u : 128u));
    for (uint32_t i = 0; i < cat->num_buckets; ++i) {
        if (cat->buckets[i].padded_m == pad)
            return &cat->buckets[i];
    }
    return &cat->buckets[cat->num_buckets - 1u];
}

static inline double
ace_makespan_est_prefill_1l_us(const ace_makespan_compiler_catalog_t *cat,
                               uint32_t rows, uint32_t pos_offset) {
    const ace_makespan_bucket_profile_t *b = ace_makespan_find_bucket(cat, rows);
    double eff_rows = (double)(rows ? rows : 64u);
    double avg_kv = (double)pos_offset + 0.5 * eff_rows;
    double w = (double)(b->attn_workers ? b->attn_workers : 8u);
    /* 28 query heads in Qwen2.5-7B */
    double t_attn = ((eff_rows * 28.0 * avg_kv) / w) * b->attn_us_per_worker_elem;
    return b->est_gemm_1l_us + t_attn;
}

static inline double
ace_makespan_est_decode_total_us(const ace_makespan_compiler_catalog_t *cat,
                                 uint32_t d_layers, uint32_t dec_batches, uint64_t kv_sum) {
    if (!d_layers || !dec_batches) return 0.0;
    double d1l = cat->decode_1l_base_us * (double)dec_batches +
                 cat->decode_1l_kv_us_per_tok * (double)kv_sum;
    return (double)d_layers * d1l;
}

/* Predict remaining joint completion time (us) when running k1 of the remaining
 * rem_p_layers in ACE_QOS_ACE_PRIORITY (QoS1) and (rem_p_layers - k1) in QoS0. */
static inline double
ace_makespan_predict_rem_us(const ace_makespan_compiler_catalog_t *cat,
                            uint32_t rem_p_layers, uint32_t k1,
                            double p_1l_us, double d_rem_us) {
    if (rem_p_layers == 0u) return d_rem_us;
    if (d_rem_us <= 1e-6) return (double)rem_p_layers * p_1l_us;
    if (k1 > rem_p_layers) k1 = rem_p_layers;
    const uint32_t k0 = rem_p_layers - k1;

    double t = 0.0;
    double d = d_rem_us;

    /* Stage 1: k1 layers under ACE_QOS_ACE_PRIORITY (rp1, rd1) */
    double p1 = (double)k1 * p_1l_us;
    if (p1 > 1e-9) {
        if (d > 1e-9) {
            double dt1_p = p1 / cat->rp_qos1;
            double dt1_d = d / cat->rd_qos1;
            double dt1 = dt1_p < dt1_d ? dt1_p : dt1_d;
            t += dt1;
            p1 -= dt1 * cat->rp_qos1;
            d  -= dt1 * cat->rd_qos1;
            if (p1 < 0.0) p1 = 0.0;
            if (d < 0.0)  d  = 0.0;
        }
        t += p1; /* Any residual solo Prefill if Decode completed mid-stage */
    }

    /* Stage 2: k0 layers under ACE_QOS_PIM_THROUGHPUT (rp0, rd0) */
    double p0 = (double)k0 * p_1l_us;
    if (p0 > 1e-9) {
        if (d > 1e-9) {
            double dt0_p = p0 / cat->rp_qos0;
            double dt0_d = d / cat->rd_qos0;
            double dt0 = dt0_p < dt0_d ? dt0_p : dt0_d;
            t += dt0;
            p0 -= dt0 * cat->rp_qos0;
            d  -= dt0 * cat->rd_qos0;
            if (p0 < 0.0) p0 = 0.0;
            if (d < 0.0)  d  = 0.0;
        }
        t += p0;
    }

    /* Any residual solo PIM Decode after all Prefill layers complete */
    t += d;
    return t;
}

static inline ace_makespan_layer_decision_t
ace_makespan_decide_layer(const ace_makespan_compiler_catalog_t *cat,
                          uint32_t policy,
                          uint32_t layer_idx, uint32_t p_layers,
                          uint32_t rows, uint32_t pos_offset,
                          uint32_t d_layers, uint32_t batch, uint64_t kv_sum,
                          uint64_t done_pim_cmds, uint64_t total_pim_cmds) {
    ace_makespan_layer_decision_t dec;
    dec.layer_idx = layer_idx;
    dec.rem_p_layers = (layer_idx < p_layers) ? (p_layers - layer_idx) : 0u;
    dec.done_pim_cmds = done_pim_cmds;
    dec.total_pim_cmds = total_pim_cmds;

    double p_1l = ace_makespan_est_prefill_1l_us(cat, rows, pos_offset);
    double d_tot = ace_makespan_est_decode_total_us(cat, d_layers, batch, kv_sum);
    double d_frac = 0.0;
    if (total_pim_cmds > 0u && done_pim_cmds < total_pim_cmds) {
        d_frac = (double)(total_pim_cmds - done_pim_cmds) / (double)total_pim_cmds;
    }
    dec.est_p_rem_us = (double)dec.rem_p_layers * p_1l;
    dec.est_d_rem_us = d_tot * d_frac;

    if (policy == ACE_MS_POLICY_FIXED_QOS0) {
        dec.best_k1_layers = 0u;
        dec.chosen_qos = ACE_QOS_PIM_THROUGHPUT;
        dec.est_rem_makespan_us = ace_makespan_predict_rem_us(
            cat, dec.rem_p_layers, 0u, p_1l, dec.est_d_rem_us);
        return dec;
    }
    if (policy == ACE_MS_POLICY_FIXED_QOS1) {
        dec.best_k1_layers = dec.rem_p_layers;
        dec.chosen_qos = ACE_QOS_ACE_PRIORITY;
        dec.est_rem_makespan_us = ace_makespan_predict_rem_us(
            cat, dec.rem_p_layers, dec.rem_p_layers, p_1l, dec.est_d_rem_us);
        return dec;
    }

    /* ACE_MS_POLICY_DYNAMIC: if Decode is already finished, disable rank staggering. */
    if (dec.est_d_rem_us <= 1e-6 || dec.rem_p_layers == 0u) {
        dec.best_k1_layers = 0u;
        dec.chosen_qos = ACE_QOS_PIM_THROUGHPUT;
        dec.est_rem_makespan_us = dec.est_p_rem_us;
        return dec;
    }

    uint32_t best_k1 = 0u;
    double best_ms = ace_makespan_predict_rem_us(cat, dec.rem_p_layers, 0u, p_1l, dec.est_d_rem_us);
    for (uint32_t k1 = 1u; k1 <= dec.rem_p_layers; ++k1) {
        double cand_ms = ace_makespan_predict_rem_us(cat, dec.rem_p_layers, k1, p_1l, dec.est_d_rem_us);
        if (cand_ms + 1.0 < best_ms) { /* 1 us tie-break hysteresis favoring QoS0 */
            best_ms = cand_ms;
            best_k1 = k1;
        }
    }
    dec.best_k1_layers = best_k1;
    dec.chosen_qos = (best_k1 > 0u) ? ACE_QOS_ACE_PRIORITY : ACE_QOS_PIM_THROUGHPUT;
    dec.est_rem_makespan_us = best_ms;
    return dec;
}

#endif /* ACE_RUNTIME_MAKESPAN_SCHED_H */
