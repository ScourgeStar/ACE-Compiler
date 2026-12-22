#ifndef ACE_RUNTIME_ACE_QUEUE_H
#define ACE_RUNTIME_ACE_QUEUE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel for absent indices, absent sampled tokens and disabled EOS.
 * Request IDs occupy a separate namespace. Every nonzero ID is legal. */
#define ACE_QUEUE_NONE UINT32_MAX

typedef struct {
    uint32_t id;
    uint32_t arrival_epoch;
    uint32_t prompt_len;
    uint32_t max_new_tokens; /* Includes the sample from the final prompt row. */
    uint32_t eos_token;
} ace_queue_request_t;

typedef enum {
    ACE_QUEUE_WAITING,
    ACE_QUEUE_PREFILL,
    ACE_QUEUE_DECODE,
    ACE_QUEUE_DONE
} ace_queue_state_t;

typedef struct {
    ace_queue_state_t state;
    uint32_t slot; /* DONE keeps its former slot for backend cleanup. */
    uint32_t prefilled; /* Rows that have finished every Prefill layer. */
    uint32_t produced;
    uint32_t last_token;
    uint32_t next_layer; /* Progress within the current chunk, retained on cancel. */
} ace_queue_item_t;

typedef struct {
    uint64_t epoch;
    uint32_t prefill; /* Request array index or ACE_QUEUE_NONE. */
    uint32_t decode;  /* First entry of decodes or ACE_QUEUE_NONE. */
    uint32_t chunk;   /* Actual number of prompt rows, zero if absent. */
    uint32_t decode_count;
    /* Distinct request indices in execution order, NULL for an empty batch.
     * Queue-owned through commit, until the next ace_queue_next or destroy. */
    const uint32_t *decodes;
    /* Half-open Prefill range for this epoch. All slices of a chunk report
     * the same row count. Both endpoints are zero without Prefill. */
    uint32_t layer_begin, layer_end;
} ace_queue_plan_t;

/* Single scheduler thread. Inspect items[index] before and after commit.
 * The scheduler owns all fields. Do not copy an initialized queue. */
typedef struct {
    ace_queue_item_t *items;
    const ace_queue_request_t *requests;
    uint32_t *owners; /* Slot to active request index or ACE_QUEUE_NONE. */
    uint32_t *decode_indices;
    uint32_t decode_capacity; /* min(batch_size, slot_count) */
    uint32_t count, slot_count, chunk; /* slot_count = min(slots, count). */
    uint32_t next_admit, prefill_index, decode_cursor, done;
    uint64_t epoch;
    ace_queue_plan_t pending;
    int in_flight;
    ace_queue_request_t *live; /* online mode, one request record per slot */
    uint32_t layers, slice_layers;
    int started;
} ace_queue_t;

/* Start with ace_queue_t q = {0}. Keep requests alive and unchanged through
 * destroy. Input is FIFO in nondecreasing arrival_epoch order, ties allowed.
 * IDs must be unique. Prompt length, output cap, slots, chunk and batch_size
 * are positive. An empty queue is valid. Returns 0 on success, -1 on error. */
int ace_queue_init_batch(ace_queue_t *q, const ace_queue_request_t *requests,
                         uint32_t count, uint32_t slots, uint32_t chunk,
                         uint32_t batch_size);
/* Convenience wrapper for batch_size = 1. */
int ace_queue_init(ace_queue_t *q, const ace_queue_request_t *requests,
                   uint32_t count, uint32_t slots, uint32_t chunk);

/* Online mode keeps only active requests in the queue. The producer owns
 * the waiting FIFO and offers requests with arrival_epoch zero. IDs must
 * be unique among active requests. Offer and cancel return 1 and the slot
 * on success, 0 on pressure or unknown ID respectively, and -1 for invalid
 * input or an in-flight plan. Both operations run between epochs. Release
 * backend KV for a retired slot before offering another request. */
int ace_queue_open(ace_queue_t *q, uint32_t slots, uint32_t chunk, uint32_t batch);
int ace_queue_offer(ace_queue_t *q, const ace_queue_request_t *r, uint32_t *slot);
int ace_queue_cancel(ace_queue_t *q, uint32_t id, uint32_t *slot);

/* Configure after init/open and before the first next. Each epoch runs up
 * to slice_layers of the current Prefill chunk and a full Decode step.
 * layers must be positive. Zero slice_layers means all layers, and values
 * above layers are invalid. Without configuration each chunk is one epoch
 * with a single logical layer. Returns 0 on success or -1 on error. */
int ace_queue_set_prefill_slices(ace_queue_t *q, uint32_t layers, uint32_t slice_layers);
/* Optional runtime slice width update between epochs (when !in_flight). */
int ace_queue_update_slice_layers(ace_queue_t *q, uint32_t slice_layers);

/* Reserve at most one FIFO Prefill slice and one step each for up to batch_size
 * independent decoders, in round-robin slot order. A final prompt sample
 * becomes eligible for decode in the next epoch. Skip fully idle epochs.
 * Repeated calls before commit return the same plan. Returns 1 for work,
 * 0 when drained, -1 on error. */
int ace_queue_next(ace_queue_t *q, ace_queue_plan_t *plan);

/* Call only after all work in the plan has completed. Supply a prefill token
 * on the last slice of the final prompt chunk and ACE_QUEUE_NONE otherwise.
 * Only the last slice commits the chunk's rows. Supply exactly
 * decode_count tokens in decodes order (NULL allowed when n = 0). Invalid
 * input returns -1 without advancing any request. Success returns 0. Release
 * backend KV for every newly DONE item after commit and before the next
 * ace_queue_next. */
int ace_queue_commit_batch(ace_queue_t *q, uint32_t prefill_token,
                           const uint32_t *decoded_tokens, uint32_t n);
/* Single-decoder wrapper. Use ACE_QUEUE_NONE if the plan has no decoder. */
int ace_queue_commit(ace_queue_t *q, uint32_t prefill_token,
                     uint32_t decode_token);
void ace_queue_destroy(ace_queue_t *q);

#ifdef __cplusplus
}
#endif
#endif
