#ifndef ACE_ADDRESSED_PIM_H
#define ACE_ADDRESSED_PIM_H

#include "ace/Runtime/ace_hetero_runtime.h"

/* One outstanding BF16 GEMV, FP32 output. The host owns the uncached
 * window. Do not modify operands or recycle a KV slot before wait. */
enum ace_pim_op { ACE_GEMV = 1, ACE_QK = 2, ACE_PV = 3, ACE_PANEL_GEMV = 4 };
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
} ace_decode_batch_t;
void ace_advance_decode_batch(void *state, int projection);

static inline size_t ace_panel32_index(unsigned stride, unsigned row, unsigned col) {
    return (size_t)(col / 32) * stride * 32 + (size_t)(row / 2) * 64 +
           (col % 32) * 2 + row % 2;
}
#endif
