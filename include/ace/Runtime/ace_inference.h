#ifndef ACE_RUNTIME_INFERENCE_H
#define ACE_RUNTIME_INFERENCE_H

#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_queue.h"
#ifdef ACE_JOINT_PREFILL
#include "ace/Runtime/ace_joint_policy.h"
#endif
#ifdef ACE_CORUN_PREFILL
#include "ace/Runtime/ace_corun_policy.h"
#endif
#include "ace/Runtime/ace_graph.h"
#ifdef ACE_TENSOR_PARALLEL
#include "ace/Runtime/ace_tensor.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct ace_result;

struct ace_compiled_model_profile;

/* Static AOT model and placement, independent of incoming requests. */
typedef struct {
    ace_model_config_t cfg;
    ace_layer_kernel_table_t kernels;
    ace_layer_kernel_table_t kernels_m16, kernels_m32; /* Optional shared-W_vnni tail kernels */
    ace_proj_nobias_fn_t dec_m16[7]; /* Optional CPU-ACE small-M (M=16) batched Decode kernels */
    uint32_t vocab_size, max_positions, tied;
    uint32_t prefill_mask, pim_mask, pipeline_mode, staged;
    const uint32_t (*adaptive_min_kv)[3]; /* Optional [3][3] (M_bucket x B_bucket) min S_kv for cross */
    const uint32_t (*adaptive_min_kv_dedicated)[3]; /* Optional [3][3] Private-L2 dedicated-Decode table */
    const ace_decode_command_t *commands;
    uint32_t command_count;
    const ace_graph_template_t *graph;
    /* Per-run cadence, independent of the compiled weight placement and skew.
     * Zero or num_layers keeps one Decode opportunity per complete chunk. */
    uint32_t prefill_slice_layers;
    /* Optional callback for extending a stream's report after its timed ROI. */
    void (*on_stream_finish)(const struct ace_result *);
#ifdef ACE_TENSOR_PARALLEL
    const ace_tensor_kernels_t *tensor_m16, *tensor_m32, *tensor_m64;
#endif
    const struct ace_compiled_model_profile *stage_profile;
#ifdef ACE_JOINT_PREFILL
    uint32_t joint_policy;
#endif
#ifdef ACE_CORUN_PREFILL
    uint32_t corun_policy;
#endif
#if defined(ACE_JOINT_PREFILL) || defined(ACE_CORUN_PREFILL)
    uint32_t decode_budget_us;
#endif
} ace_program_t;

/* Keep all prompt arrays alive until ace_execute returns. */
typedef struct {
    const ace_queue_request_t *requests;
    const uint32_t *const *prompts;
    uint32_t count, slots, capacity;
    int serial, capture;
    uint32_t decode_batch; /* Zero selects the original single decoder. */
    size_t window_bytes;   /* Zero selects the legacy mapping. */
} ace_batch_t;

typedef struct {
    uint32_t slot, produced, rows;
    uint32_t *tokens;
    float *logits;      /* Optional [generated, vocab] */
    uint16_t *kv;       /* Optional [layer, K/V, rows, KV_width] */
} ace_output_t;

typedef struct ace_result {
    uint32_t count;
    ace_output_t *outputs;
    ace_queue_plan_t *events; /* Indices into the original request array. */
    uint32_t *decode_indices; /* Storage retained for every event's decodes. */
    size_t epochs, chunks, decode_steps, paired_steps, paired_decode_steps;
    size_t arena_bytes;
    uint64_t commands, plan_callbacks, publications;
    uint64_t paired_in_flight_ticks; /* gem5 only, includes host work before wait */
    uint64_t graph_events;
    size_t prefill_layers; /* Includes layers of subsequently cancelled chunks. */
    /* Dedicated cross epochs only, including their unpaired prefix/tail windows.
     * The host reconstructs and checks this ordered summary after the ROI. */
    uint64_t dispatch_windows, dispatch_checksum;
    /* Gate installation count, and worker wait time (gem5 ticks only).
     * Neither measures DRAM overlap or end-to-end savings. */
    uint64_t pim_gate_windows, pim_gate_wait_ticks;
#ifdef ACE_PAIRED_GQA_TP8
    /* M16/32/64, indexed by the worker that executed a tail, not its owner. */
    uint64_t tp8_split[3], tp8_tail_calls[3][8];
    unsigned tp8_stolen;
#endif
    uint32_t selected_pipeline_mode;
    uint32_t schedule_fallback_reason;
#ifdef ACE_JOINT_PREFILL
    ace_joint_record_t *joint; /* One entry per batch epoch, null on a stream. */
#endif
#ifdef ACE_CORUN_PREFILL
    ace_corun_record_t *corun; /* One entry per batch epoch, null on a stream. */
#endif
} ace_result_t;

/* Optional P3 multi-core & large-model timing controls (default: 1 Prefill core, 0 Decode core, real weights). */
extern unsigned ace_prefill_threads;
enum ace_attention_order { ACE_ATTN_FUSED, ACE_ATTN_CONTIGUOUS, ACE_ATTN_ZIGZAG };
extern enum ace_attention_order ace_attention_order;
extern int ace_decode_thread;
extern int ace_fast_zero_weights;
/* Optional P2 #5 runtime TTFT/TPOT-aware dynamic slice cadence (0 = disabled, exact P5 fixed K). */
extern uint64_t ace_tpot_slo_ns;
extern uint64_t ace_ttft_slo_ns;
extern uint32_t ace_slice_coarse;
/* Optional P7 Attention-Window Phase-Aware PIM dispatch (0 = off, 1 = auto AW-PIM). */
extern int ace_pim_phase_aware;
enum ace_scheduler_policy {
    ACE_SCHED_CADENCE           = 0,
    ACE_SCHED_COMPILER_PROFILE  = 1,
    ACE_SCHED_COMPILER_PERMUTED = 2,
    ACE_SCHED_R_GRID            = 3
};
extern enum ace_scheduler_policy ace_scheduler_policy;
extern uint32_t ace_scheduler_perm_shift;

/* One caller at a time (global MLIR callbacks and one MMIO device).
 * Start with a zeroed result. The caller owns output until destroy. */
int ace_execute(const ace_program_t *program, const char *weights,
                const ace_batch_t *batch, ace_result_t *result);
void ace_result_destroy(ace_result_t *result);

/* Persistent execution. A single owner controls admission and cancellation
 * between epochs. Keep the program alive until destroy. Open uses slots,
 * capacity, serial, decode_batch and window_bytes. Capture is unsupported.
 * A single step returns at most (decode_batch + 1) token records. */
typedef struct ace_stream ace_stream_t;
typedef struct { uint32_t id, token, done; } ace_sample_t;
typedef struct {
    uint64_t epoch;
    uint32_t prefill, chunk, ndecode, nsamples;
    const uint32_t *decodes;
    const ace_sample_t *samples;
    uint32_t layer_begin, layer_end; /* Actual Prefill range [begin,end). */
#ifdef ACE_JOINT_PREFILL
    const ace_joint_record_t *joint; /* Valid until the next step. */
#endif
#ifdef ACE_CORUN_PREFILL
    const ace_corun_record_t *corun; /* Valid until the next step. */
#endif
} ace_step_t;
ace_stream_t *ace_stream_open(const ace_program_t *program, const char *weights,
                              const ace_batch_t *options);
int ace_stream_ready(const ace_stream_t *stream);
/* Offer copies the prompt on admission. Offer and cancel follow the return
 * conventions of ace_queue_offer and ace_queue_cancel. */
int ace_stream_offer(ace_stream_t *stream, const ace_queue_request_t *r,
                     const uint32_t *prompt, uint32_t *slot);
int ace_stream_cancel(ace_stream_t *stream, uint32_t id);
int ace_stream_set_slice_layers(ace_stream_t *stream, uint32_t slice_layers);
int ace_stream_inspect_next_shape(const ace_stream_t *stream,
                                  uint32_t *valid_rows,
                                  uint32_t *pos_offset,
                                  uint32_t *rem_p_layers,
                                  uint32_t *batch_size,
                                  uint64_t *kv_sum);
/* 1 for one complete epoch, 0 with an empty step when idle, -1 on failure.
 * Returned IDs are external request IDs, with zero for absent Prefill.
 * Step pointers remain valid until the next step or destroy. Finish checks
 * that all slots have drained and copies aggregate counters only. */
int ace_stream_step(ace_stream_t *stream, ace_step_t *step);
int ace_stream_finish(ace_stream_t *stream, ace_result_t *stats);
void ace_stream_destroy(ace_stream_t *stream);

#ifdef __cplusplus
}
#endif
#endif
