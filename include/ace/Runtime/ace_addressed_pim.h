#ifndef ACE_ADDRESSED_PIM_H
#define ACE_ADDRESSED_PIM_H

#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_phase_ctrl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One outstanding BF16 GEMV, FP32 output. The host owns the uncached
 * window. Do not modify operands or recycle a KV slot before wait. */
enum ace_pim_op {
    ACE_GEMV = 1, ACE_QK = 2, ACE_PV = 3, ACE_PANEL_GEMV = 4,
    ACE_GQA_QK = 5, ACE_GQA_PV = 6
};
#if ACE_PANEL_WEIGHTS
#define ACE_MAX_OPERAND_BYTES (64ULL << 30)
#else
#define ACE_MAX_OPERAND_BYTES (32ULL << 30)
#endif

typedef struct {
    uint64_t owner; /* request generation in high word, layer in low word */
    uint16_t *k, *v;
    unsigned rows, stride, width;
} ace_pim_cache_t;

typedef struct {
    unsigned char *base;
    size_t used, window_bytes;
    uint32_t mask;
    uint64_t submitted, completed;
    uint16_t *x;
    float *y;
    unsigned vector_capacity;
    unsigned pending;
    /* Patch 0016 Depth-64 Async Command Ring vector pools inside the window */
    uint16_t *ring_x;
    float *ring_y;
    size_t ring_x_cap, ring_y_cap, ring_y_cursor;
    uint64_t ring_submitted, ring_completed;
} ace_pim_device_t;

void ace_addressed_init(ace_pim_device_t *dev, uint32_t mask, unsigned capacity);
/* Zero selects the legacy 64 MiB window at VA 0x50000000. Explicit sizes
 * select the wide VA 0x1000000000 and must match the SE mapping. */
void ace_addressed_init_window(ace_pim_device_t *dev, uint32_t mask,
                               unsigned capacity, size_t window_bytes);
void ace_addressed_destroy(ace_pim_device_t *dev);
void *ace_addressed_alloc(ace_pim_device_t *dev, size_t bytes);
void ace_addressed_publish(ace_pim_device_t *dev, ace_pim_cache_t *cache,
                           uint64_t owner, unsigned rows);
void ace_addressed_release(ace_pim_device_t *dev, ace_pim_cache_t *cache);
void ace_addressed_submit(ace_pim_device_t *dev, uint64_t owner,
                          enum ace_pim_op op, const uint16_t *x,
                          const uint16_t *matrix, unsigned k, unsigned n,
                          const ace_pim_cache_t *kv, unsigned column);
void ace_addressed_wait(ace_pim_device_t *dev, float *out, unsigned n);
#define ACE_PIM_RING_DEPTH 64u

void ace_ring_init_buffers(ace_pim_device_t *dev, size_t x_elems, size_t y_elems);
void ace_ring_reset_y(ace_pim_device_t *dev);
uint64_t ace_ring_submit(ace_pim_device_t *dev, uint64_t owner, enum ace_pim_op op,
                         uint32_t m_eff, const uint16_t *x, const uint16_t *matrix,
                         unsigned k, unsigned n, const ace_pim_cache_t *kv,
                         unsigned column, float **out_slot);
void ace_ring_wait(ace_pim_device_t *dev, uint64_t ticket);
void ace_ring_prefill_window(int active);
uint64_t ace_ring_read_prefill_overlap_ticks(void);

/* The compiler emits a row for each addressed GEMV. A zero extent
 * resolves to the committed KV row count at this decode step. */
typedef struct {
    uint32_t op, k, n, column;
} ace_decode_command_t;

/* Single row, dense decoder. The workspace and auxiliary buffers
 * belong to this request and must not alias the concurrent Prefill. */
typedef struct {
    const ace_model_config_t *cfg;
    const ace_layer_weights_t *weights;
    ace_layer_workspace_t *ws;
    ace_pim_device_t *dev;
    ace_pim_cache_t *kv;
    uint64_t owner;
    const float *input;
    float *output, *scores;
    uint16_t *prob;
    unsigned pos;
    int next;
    uint64_t submit_return, in_flight_ticks;
    const ace_decode_command_t *program;
    unsigned program_size, pc;
} ace_decode_progress_t;
void ace_advance_decode(void *state, int projection);

typedef struct {
    ace_decode_progress_t *steps;
    unsigned count;
    /* Async ring per-layer state (used when ACE_ASYNC_RING=1) */
    uint64_t t_q, t_k, t_v, t_qk_first, t_qk, t_pv_first, t_pv, t_o, t_up, t_down;
    float *y_q, *y_k, *y_v, *y_o, *y_gate, *y_up, *y_down;
    float **y_attn;
    unsigned y_attn_cap;
    uint16_t *x_batch;
    size_t x_batch_cap;
    const ace_proj_nobias_fn_t *dec_m16; /* Optional CPU-ACE M=16 linear Decode kernels */
    uint16_t *dec_ace_x;                 /* 64B-aligned [16, max(D,F)] BF16 scratch */
    float *dec_ace_y;                    /* 64B-aligned [16, max(D,F)] FP32 scratch */
    /* P7/P8 AW-PIM: optional Attention-Window phase gate / slack controller. */
    const volatile uint32_t *pim_phase_gate;
    ace_phase_ctrl_t *pim_phase_ctrl;
    uint64_t pim_gate_wait_ticks;
    /* P8.1 C2 streaming / deferred-PV telemetry & ablation control. */
    uint32_t c2_stream_pv_calls;
    uint32_t c2_nonstream_pv_calls;
    uint32_t c2_defer_pv_triggers;
    uint32_t c2_defer_pv_cmds;
    uint32_t c2_enable_defer_pv; /* Default 0 (ablation showed deferring PV hurts -0.86 ms) */
} ace_decode_batch_t;
void ace_advance_decode_batch(void *state, int projection);

static inline size_t ace_panel32_index(unsigned stride, unsigned row, unsigned col) {
    return (size_t)(col / 32) * stride * 32 + (size_t)(row / 2) * 64 +
           (col % 32) * 2 + row % 2;
}

#ifdef __cplusplus
}
#endif
#endif
