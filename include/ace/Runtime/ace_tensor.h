#ifndef ACE_RUNTIME_TENSOR_H
#define ACE_RUNTIME_TENSOR_H

#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_phase_ctrl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Q/K/V and Gate/Up have contiguous output-column shards. O/Down consume
 * a local K slice but retain the physical full-K stride between panels.
 * Both write a full-width FP32 partial sum without any residual. */
typedef void (*ace_qkv_fused_bias_fn_t)(
    const uint16_t *A,
    float *C_q, const uint16_t *W_q, const float *B_q,
    float *C_k, const uint16_t *W_k, const float *B_k,
    float *C_v, const uint16_t *W_v, const float *B_v, uint16_t *V_pim);

typedef void (*ace_qkv_fused_nobias_fn_t)(
    const uint16_t *A,
    float *C_q, const uint16_t *W_q,
    float *C_k, const uint16_t *W_k,
    float *C_v, const uint16_t *W_v, uint16_t *V_pim);

typedef void (*ace_gate_up_fused_fn_t)(
    const uint16_t *A,
    float *C_gate, const uint16_t *W_gate,
    float *C_up, const uint16_t *W_up);

typedef void (*ace_gate_up_swiglu_fn_t)(
    const uint16_t *A,
    uint16_t *Out_bf16,
    const uint16_t *W_gate,
    const uint16_t *W_up);

typedef struct {
    ace_layer_kernel_table_t projections;
    ace_proj_nobias_fn_t o_partial, down_partial;
    ace_qkv_fused_bias_fn_t qkv_fused_bias;
    ace_qkv_fused_nobias_fn_t qkv_fused_nobias;
    ace_gate_up_fused_fn_t gate_up_fused;
    ace_gate_up_swiglu_fn_t gate_up_swiglu_fused;
    ace_gate_up_swiglu_fn_t gate_up_swiglu_c512;
    ace_gate_up_swiglu_fn_t gate_up_swiglu_c64;
    ace_proj_nobias_fn_t down_c64;
    int unfused_qkv_bias;
    int unfused_v_epilogue;
} ace_tensor_kernels_t;

typedef struct {
    const ace_model_config_t *cfg;       /* complete padded chunk */
    const ace_tensor_kernels_t *kernels; /* selected for M / groups */
    const ace_layer_weights_t *weights;
    ace_layer_workspace_t *ws;
    ace_prefill_prefix_t *prefix;
    const float *h_in;
    float *h_out;
    float *partial;                     /* [max(tp, ffn_tp), M, D], reused after O */
    int pos_offset, valid, tp, groups;
    /* Optional decoupled FFN grid (e.g. Attn 2x4 + FFN 1x8 on 8P to avoid
     * duplicate FFN weight DRAM reads). Zero/NULL keeps ffn == attn grid. */
    const ace_tensor_kernels_t *ffn_kernels;
    int ffn_tp, ffn_groups;
    /* P7/P8 AW-PIM: optional phase gate / slack-bounded controller. */
    volatile uint32_t *pim_phase_gate;
    ace_phase_ctrl_t *pim_phase_ctrl;
    /* P94 Compiler-Microarch Co-Optimization:
     *   - tp8_single_read: Full 8-core GQA-split TP8 Attention + Folded-Zigzag causal balance
     *   - dynamic_ffn_steal: Lock-free 64-col Panel32 FFN work-stealing + 0x98 PIM rank telemetry */
    int tp8_single_read;
    int dynamic_ffn_steal;
    volatile unsigned *tp8_sync;       /* [4] atomic pair counters (zeroed before ATTN_O) */
    volatile unsigned *dyn_gu_cursor;  /* [8] atomic Gate+Up+SwiGLU 64-col chunk cursors */
    volatile unsigned *dyn_gu_done;    /* [8] atomic Gate+Up+SwiGLU completed chunks */
    volatile unsigned *dyn_dn_cursor;  /* [8] atomic Down_proj 64-col chunk cursors */
#ifdef ACE_PAIRED_GQA_TP8
    uint64_t *tail_calls;              /* [8] worker-private counts for this M bucket */
#endif
    volatile unsigned *dyn_stolen_gu;  /* total stolen Gate+Up+SwiGLU chunks */
    volatile unsigned *dyn_stolen_dn;  /* total stolen Down_proj chunks */
    /* Single FFN policy decision, published by the phase dispatcher before any work. */
    uint64_t ffn_start_telemetry;
} ace_tensor_job_t;

enum ace_tensor_stage {
    ACE_TP_NORM = 1,
    ACE_TP_QKV,
    ACE_TP_ATTN_O,
    ACE_TP_REDUCE_O,
    ACE_TP_FFN,
    ACE_TP_REDUCE_DOWN
};

/* Run each stage on all groups * tp workers and join before advancing.
 * With groups == 1, QKV also computes attention and O. Skip ATTN_O then.
 * The caller advances prefix->rows only after the final join.
 * Per worker, K and V each require (M / groups) * (KV / tp) BF16 elements,
 * and scores requires prefix->capacity floats. */
void ace_tensor_phase(const ace_tensor_job_t *job, int phase, unsigned tid,
                      uint16_t *k_local, uint16_t *v_local, float *scores);

/* Shared row-only and tensor-parallel primitives. Each view starts at the
 * first local row and head. pos_offset is the absolute first token. */
void ace_slice_qkv(const ace_model_config_t *cfg, const ace_layer_kernel_table_t *kt,
                   const ace_layer_weights_t *weights, ace_layer_workspace_t *ws,
                   ace_prefill_prefix_t *prefix, int pos_offset, int valid,
                   uint16_t *k_local, uint16_t *v_local, int emit_events);
void ace_slice_qkv_tensor(const ace_model_config_t *cfg, const ace_tensor_kernels_t *tk,
                          const ace_layer_weights_t *weights, ace_layer_workspace_t *ws,
                          ace_prefill_prefix_t *prefix, int pos_offset, int valid,
                          uint16_t *k_local, uint16_t *v_local, int emit_events);
void ace_slice_attention(const ace_model_config_t *cfg, ace_layer_workspace_t *ws,
                         const ace_prefill_prefix_t *prefix, int pos_offset,
                         int valid, float *scores, int emit_events);

/* Row-only ablation. Both policies use a global workspace, an immutable
 * post-QKV prefix and a join before returning to contiguous O/FFN slices.
 * valid counts the entire chunk, while sub_cfg->chunk_m is per worker. */
void ace_msplit_attention(const ace_model_config_t *sub_cfg, ace_layer_workspace_t *ws,
                          const ace_prefill_prefix_t *prefix, int pos_offset, int valid,
                          int workers, int tid, float *scores, int zigzag);
void ace_msplit_finish(const ace_model_config_t *sub_cfg,
                       const ace_layer_kernel_table_t *sub_kt,
                       const ace_layer_weights_t *w, ace_layer_workspace_t *ws,
                       ace_prefill_prefix_t *prefix, int pos_offset, int r0,
                       int local_valid, const float *h_in_fp32, float *h_out_fp32,
                       float *scores, int emit_events);

#ifdef __cplusplus
}
#endif
#endif
