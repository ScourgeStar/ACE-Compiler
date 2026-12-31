#ifndef ACE_HETERO_RUNTIME_H
#define ACE_HETERO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include "ace/Runtime/ace_ddr_pim_abi.h"

/* Must match the SE doorbell mapping. Guests built for --wide-mmio use
 * -DACE_DOORBELL_VA=0x2000000000ULL in every runtime translation unit. */
#ifndef ACE_DOORBELL_VA
#define ACE_DOORBELL_VA 0x80000000ULL
#endif

#ifdef __cplusplus
#define ACE_THREAD_LOCAL thread_local
#define ACE_ALIGNAS(n)   alignas(n)
extern "C" {
#else
#define ACE_THREAD_LOCAL _Thread_local
#define ACE_ALIGNAS(n)   _Alignas(n)
#endif

/* ============================================================================
 * ACE-Compiler Unified Heterogeneous Runtime Library (`libace_hetero_rt.a`)
 * Follows the LLVM/MLIR + LIBXSMM (TPP) architecture:
 *   - Consumes AOT MLIR-compiled ACEv1 primitive kernel tables (`ace_layer_kernel_table_t`)
 *   - Drives native gem5 `AcePimDoorbell` MMIO async DDR DIMM-PIM dispatch
 *   - Manages Paged KV-Cache across isolated DDR channel pools (Direct / Epoch-Staged / Ping-Pong)
 *   - Executes full Transformer layers (RMSNorm, Q/K/V, RoPE, GQA Attn, O+Res, SwiGLU FFN+Res)
 * ============================================================================ */

typedef struct ace_model_config {
    int hidden_size;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int intermediate_size;
    int num_layers;
    int chunk_m;
    int has_qkv_bias;
    float rms_norm_eps;
    float rope_theta;
} ace_model_config_t;

typedef void (*ace_proj_bias_fn_t)(const uint16_t *A, const uint16_t *B_unused,
                                   float *C, const uint16_t *W_vnni, const float *bias);
typedef void (*ace_kv_bias_fn_t)(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, const float *bias,
                                 uint16_t *KV_pim);
typedef void (*ace_proj_nobias_fn_t)(const uint16_t *A, const uint16_t *B_unused,
                                     float *C, const uint16_t *W_vnni);
typedef void (*ace_kv_nobias_fn_t)(const uint16_t *A, const uint16_t *B_unused,
                                   float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
typedef void (*ace_proj_res_fn_t)(const uint16_t *A, const uint16_t *B_unused,
                                  float *C, const uint16_t *W_vnni, const float *Res);

typedef struct ace_layer_kernel_table {
    ace_proj_bias_fn_t   q_proj_bias;
    ace_proj_bias_fn_t   k_proj_bias;
    ace_kv_bias_fn_t     v_proj_bias;
    ace_proj_nobias_fn_t q_proj_nobias;
    ace_proj_nobias_fn_t k_proj_nobias;
    ace_kv_nobias_fn_t   v_proj_nobias;
    ace_proj_res_fn_t    o_proj_res;
    ace_proj_nobias_fn_t gate_proj;
    ace_proj_nobias_fn_t up_proj;
    ace_proj_res_fn_t    down_proj_res;
} ace_layer_kernel_table_t;

typedef struct ace_layer_weights {
    /* Offline VNNI-2 packed BF16 weights for ACEv1 4x2 Prefill kernels */
    uint16_t *w_q_vnni;
    uint16_t *w_k_vnni;
    uint16_t *w_v_vnni;
    uint16_t *w_o_vnni;
    uint16_t *w_gate_vnni;
    uint16_t *w_up_vnni;
    uint16_t *w_down_vnni;
    /* Optional biases (Qwen2.5 Q/K/V) and RMSNorm scale vectors */
    float *b_q;
    float *b_k;
    float *b_v;
    float *rms_attn_w;
    float *rms_ffn_w;
    /* Optional row-major BF16 weights for Gate 1 software Decode functional reference */
    uint16_t *w_q_rm;
    uint16_t *w_k_rm;
    uint16_t *w_v_rm;
    uint16_t *w_o_rm;
    uint16_t *w_gate_rm;
    uint16_t *w_up_rm;
    uint16_t *w_down_rm;
} ace_layer_weights_t;

typedef struct ace_layer_workspace {
    uint16_t *x_norm_bf16;   /* [M, D] */
    float    *q_fp32;        /* [M, Hq*dh] */
    float    *k_fp32;        /* [M, Hkv*dh] */
    float    *v_scratch_fp32;/* [M, Hkv*dh] (intermediate K-block partial sums for v_proj) */
    float    *attn_fp32;     /* [M, Hq*dh] */
    uint16_t *attn_bf16;     /* [M, Hq*dh] */
    float    *h_mid_fp32;    /* [M, D] */
    float    *gate_fp32;     /* [M, I] */
    float    *up_fp32;       /* [M, I] */
    uint16_t *swiglu_bf16;   /* [M, I] */
#ifdef ACE_EXECUTION_GRAPH
    struct ace_graph_slot *graph;
#endif
} ace_layer_workspace_t;

typedef enum ace_kv_pool_policy {
    ACE_KV_POOL_SHARED       = 0, /* Unisolated shared_ddr heap */
    ACE_KV_POOL_EPOCH_STAGED = 1, /* Stage in Pool 0 during PIM, copy to Pool 1 post-barrier */
    ACE_KV_POOL_PINGPONG     = 2  /* Zero-copy Ping-Pong: write Pool A while PIM runs Pool B, flip roles */
} ace_kv_pool_policy_t;

typedef struct ace_kv_pool {
    ace_kv_pool_policy_t policy;
    int num_layers;
    size_t elems_per_layer_kv; /* M * KV_dim BF16 elements per K or V slice */
    uint16_t *pool0_k;
    uint16_t *pool0_v;
    uint16_t *pool1_k;         /* Mapped to PIM physical channel window (VA=0x50000000) in gem5 */
    uint16_t *pool1_v;
    int active_prefill_pool;   /* 0 or 1 for Ping-Pong role rotation */
    int owns_pool1;
    uint64_t total_publish_bytes;
    uint64_t total_publish_ticks;
} ace_kv_pool_t;

typedef struct ace_layer_breakdown {
    uint64_t rmsnorm1_ticks;
    uint64_t q_proj_ticks;
    uint64_t k_proj_ticks;
    uint64_t v_proj_fused_ticks;
    uint64_t rope_and_kpack_ticks;
    uint64_t prefill_attn_ticks;
    uint64_t o_proj_res_ticks;
    uint64_t rmsnorm2_ticks;
    uint64_t gate_proj_ticks;
    uint64_t up_proj_ticks;
    uint64_t swiglu_ticks;
    uint64_t down_proj_res_ticks;
    uint64_t total_prefill_ticks;
    uint64_t pim_wait_ticks;
    uint64_t kv_publish_ticks;
} ace_layer_breakdown_t;

typedef struct ace_scheduler_ctx {
    ace_schedule_plan_t active_plan;
    int has_plan;
    ace_hetero_device_plan_t active_device_plan;
    int has_device_plan;
    uint64_t profile_callbacks;
    uint64_t plan_callbacks;
    uint64_t device_plan_callbacks;
    uint64_t kv_publish_callbacks;
    uint64_t pim_submit_callbacks;
    uint64_t npu_submit_callbacks;
    uint64_t dma_barrier_callbacks;
    uint64_t observed_flops;
    uint64_t observed_rd_bytes;
    uint64_t observed_wr_bytes;
    uint64_t observed_kv_bytes;
    int32_t  last_chunk_id;
    uint32_t last_ch_mask;
    uint32_t preemptible_callbacks;
    uint32_t overlap_ok_callbacks;
    uint32_t selected_pipeline_mode;
    uint32_t schedule_fallback_reason;
} ace_scheduler_ctx_t;

extern ACE_THREAD_LOCAL int ace_tls_subworker;

/* ---- Allocation utility ---- */
void *ace_aligned64_alloc(size_t bytes, uint8_t fill_pat);

/* ---- Doorbell HAL (`runtime/ace_doorbell.c`) ---- */
void     ace_m5_work_begin(void);
void     ace_m5_work_end(void);
uint64_t ace_hw_cur_tick(void);
uint64_t ace_pim_get_done_tick(void);
uint64_t ace_pim_get_rank_telemetry(void);
uint64_t ace_pim_get_ring_completed(void);
void     ace_pim_set_qos_mode(uint32_t rank_stagger, uint32_t host_turn_ns);
uint64_t ace_pim_get_qos_mode(void);
void     ace_pim_submit_async(uint32_t m_eff, uint32_t n_dim, uint32_t k_dim,
                              uint32_t ch_mask, uint32_t rank_mask,
                              uint32_t num_chunks, uint32_t gap_ns);
uint64_t ace_pim_wait_channels(uint32_t ch_mask);
void     ace_kv_publish_fence(uint64_t token_tag);
uint64_t ace_pim_get_submit_count(void);
void     ace_pim_reset_counters(void);

/* ---- Paged KV-Cache Pool Manager (`runtime/ace_kv_pool.c`) ---- */
void ace_kv_pool_init(ace_kv_pool_t *pool, ace_kv_pool_policy_t policy,
                      int num_layers, int chunk_m, int kv_dim, int use_pim_va);
void ace_kv_pool_destroy(ace_kv_pool_t *pool);
uint16_t *ace_kv_pool_prefill_k_ptr(ace_kv_pool_t *pool, int layer_id);
uint16_t *ace_kv_pool_prefill_v_ptr(ace_kv_pool_t *pool, int layer_id);
uint16_t *ace_kv_pool_decode_k_ptr(ace_kv_pool_t *pool, int layer_id);
uint16_t *ace_kv_pool_decode_v_ptr(ace_kv_pool_t *pool, int layer_id);
uint64_t  ace_kv_pool_epoch_commit(ace_kv_pool_t *pool, int num_layers);

void     ace_pack_fp32_to_pim_vnni2(const float *src_fp32, uint16_t *dst_vnni,
                                    int M, int N, int nb_blocks);
uint16_t ace_read_pim_vnni2_elem(const uint16_t *kv_vnni, int M, int N,
                                 int nb_blocks, int m, int n);

/* ---- Transformer Non-GEMM Operators & Weight Packing (`runtime/ace_nn_ops.c` & `ace_nn_ops_avx10.c`) ---- */
void ace_pack_weight_rm_to_vnni2(const uint16_t *B_kn, uint16_t *W_vnni,
                                 int K, int N, int nb_blocks);
void ace_rmsnorm_fp32_to_bf16(const float *x, const float *weight,
                              uint16_t *out_bf16, int M, int D, float eps);
void ace_rope_inplace_fp32(float *x, int M, int num_heads, int head_dim,
                           int pos_offset, float rope_theta);
void ace_prefill_gqa_causal_attn(const float *Q, const float *K_rot,
                                 const uint16_t *V_pim_vnni,
                                 float *Attn_fp32, uint16_t *Attn_bf16,
                                 int M, int H_q, int H_kv, int d_h, int v_nb_blocks);
void ace_swiglu_fp32_to_bf16(const float *gate, const float *up,
                             uint16_t *out_bf16, int M, int inter);

/* Phase 2 AVX-512 / AVX10.2 Vectorized Non-GEMM Kernels */
void ace_rmsnorm_fp32_to_bf16_avx10(const float *x, const float *weight,
                                    uint16_t *out_bf16, int M, int D, float eps);
void ace_tp_reduce_res_rmsnorm_avx10(const float *partial, size_t stride, int tp,
                                     const float *residual, float *output,
                                     const float *gamma, uint16_t *out_bf16,
                                     int rows, int D, float eps);
void ace_rope_qk_inplace_fp32_avx10(float *Q, float *K, int M,
                                    int H_q, int H_kv, int head_dim,
                                    int pos_offset, float rope_theta);
void ace_pack_fp32_to_pim_vnni2_avx10(const float *src_fp32, uint16_t *dst_vnni,
                                      int M, int N, int nb_blocks);
void ace_prefill_gqa_causal_attn_avx10(const float *Q, const float *K_rot,
                                       const uint16_t *V_pim_vnni,
                                       float *Attn_fp32, uint16_t *Attn_bf16,
                                       int M, int H_q, int H_kv, int d_h, int v_nb_blocks);
void ace_swiglu_fp32_to_bf16_avx10(const float *gate, const float *up,
                                   uint16_t *out_bf16, int M, int inter);
/* AVX-512F Decode helpers. Full-vector BF16 packing flushes FP32 subnormals. */
void ace_add_fp32_avx10(float *dst, const float *a, const float *b, size_t n);
void ace_fp32_to_bf16_avx10(const float *src, uint16_t *dst, size_t n);
void ace_runtime_swiglu_microtile_bf16(const float *gate_tile, const float *up_tile,
                                       uint16_t *out_bf16, int32_t m_base,
                                       int32_t n_base, int32_t n_stride,
                                       int32_t m_rows, int32_t n_cols);
void ace_runtime_swiglu_microtile_bf16_avx10(const float *gate_tile, const float *up_tile,
                                             uint16_t *out_bf16, int32_t m_base,
                                             int32_t n_base, int32_t n_stride,
                                             int32_t m_rows, int32_t n_cols);
void ace_decode_softmax_bf16_avx10(const float *scores_in, float *scores_scratch,
                                   uint16_t *prob_out, unsigned rows, float scale);
uint32_t ace_lm_head_bf16_avx10(const uint16_t *x_bf16, const uint16_t *lm_head,
                                float *logits_out, unsigned vocab, unsigned D,
                                int *nonfinite_out);
uint32_t ace_argmax_fp32_avx10(const float *logits, unsigned vocab, int *nonfinite_out);
float ace_dot_fp32_bf16_panel_avx10(const float *q_fp32, const uint16_t *k_panel,
                                    unsigned capacity, unsigned row, unsigned col,
                                    unsigned dh);
void ace_axpy_bf16_panel_avx10(float *acc_fp32, float weight, const uint16_t *v_panel,
                               unsigned capacity, unsigned row, unsigned col,
                               unsigned dh);
/* Exact 0-ULP block-tiled AVX-512F GQA causal attention over panel32 KV cache */
int ace_slice_causal_attn_avx10(const float *q_s, const uint16_t *k_panel,
                                const uint16_t *v_panel, unsigned capacity,
                                float *attn_f_s, uint16_t *attn_b_s,
                                int pos_offset, const int *row_ids, int n_rows,
                                int Hq, int Hkv, int dh, float scale);
/* Strong AVX-512F batched single-pass CPU Decode kernels (weight/KV read once per batch/group) */
void ace_cpu_batched_panel_gemv_avx10(uint32_t m_eff, const uint16_t *x,
                                      const uint16_t *weights, unsigned stride,
                                      unsigned k, unsigned n, float *y);
void ace_cpu_batched_gqa_qk_avx10(uint32_t g, const uint16_t *q_bf16,
                                  const uint16_t *k_panel, unsigned stride,
                                  unsigned dh, unsigned rows, unsigned col,
                                  float *y_out);
void ace_cpu_batched_gqa_pv_avx10(uint32_t g, const uint16_t *prob_bf16,
                                  const uint16_t *v_panel, unsigned stride,
                                  unsigned rows, unsigned dh, unsigned col,
                                  float *y_out);

/* Functional Decode step reading directly from PIM-native VNNI-2 K/V cache (for Gate 1 SDE) */
void ace_sw_decode_layer_pim_ref(const ace_model_config_t *cfg,
                                 const ace_layer_weights_t *w,
                                 const float *h_in, float *h_out,
                                 uint16_t *k_cache_vnni, uint16_t *v_cache_vnni,
                                 int cache_m_stride, int seq_pos);

/* ---- Full Transformer Layer Engine (`runtime/ace_transformer_layer.c`) ---- */
void ace_workspace_init(ace_layer_workspace_t *ws, const ace_model_config_t *cfg);
void ace_workspace_destroy(ace_layer_workspace_t *ws);
/* One append-only host cache per request and layer, with fixed 32-column
 * panels. Stride includes room for future tokens, rows excludes padding. */
typedef struct {
    uint16_t *k, *v;
    int capacity, rows;
    /* Optional cooperative scheduling of an independent decode request. */
    void (*advance)(void *state, int projection);
    void *state;
} ace_prefill_prefix_t;

enum ace_projection {
    ACE_Q, ACE_K, ACE_V, ACE_O, ACE_GATE, ACE_UP, ACE_DOWN, ACE_FINISH
};

void ace_run_transformer_layer_chunk(const ace_model_config_t *cfg,
                                     const ace_layer_kernel_table_t *kt,
                                     const ace_layer_weights_t *w,
                                     ace_layer_workspace_t *ws,
                                     ace_kv_pool_t *kv_pool,
                                     int layer_id, int pos_offset,
                                     const float *h_in, float *h_out,
                                     ace_layer_breakdown_t *bd,
                                     ace_prefill_prefix_t *prefix, int valid);
void ace_run_transformer_layer_prefill(const ace_model_config_t *cfg,
                                       const ace_layer_kernel_table_t *kt,
                                       const ace_layer_weights_t *w,
                                       ace_layer_workspace_t *ws,
                                       ace_kv_pool_t *kv_pool,
                                       int layer_id, int pos_offset,
                                       const float *h_in_fp32, float *h_out_fp32,
                                       ace_layer_breakdown_t *bd);

/* Multi-core M-row slice helpers for scaling ACE Prefill across 2 or 4 cores.
 * Phase A: RMSNorm1 -> Q/K/V -> RoPE -> K-pack -> publish slice rows to prefix.
 * Phase B (after barrier): Causal Attention -> O+res -> RMSNorm2 -> Gate/Up/SwiGLU/Down+res. */
void ace_prefill_slice_phase_a(const ace_model_config_t *sub_cfg,
                               const ace_layer_kernel_table_t *sub_kt,
                               const ace_layer_weights_t *w,
                               ace_layer_workspace_t *ws,
                               ace_prefill_prefix_t *prefix,
                               int pos_offset, int r0, int local_valid,
                               const float *h_in_fp32,
                               uint16_t *k_local, uint16_t *v_local,
                               int emit_events);
void ace_prefill_slice_phase_b(const ace_model_config_t *sub_cfg,
                               const ace_layer_kernel_table_t *sub_kt,
                               const ace_layer_weights_t *w,
                               ace_layer_workspace_t *ws,
                               ace_prefill_prefix_t *prefix,
                               int pos_offset, int r0, int local_valid,
                               const float *h_in_fp32, float *h_out_fp32,
                               float *scores_scratch, int emit_events);

/* ---- Scheduler Context (`runtime/ace_scheduler.c`) ---- */
ace_scheduler_ctx_t *ace_scheduler_global(void);
void                 ace_scheduler_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* ACE_HETERO_RUNTIME_H */
