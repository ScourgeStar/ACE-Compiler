#include "ace/Runtime/ace_queue.h"

#include <stdlib.h>

static int compare_ids(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/* Sort a temporary ID list only. Arrival ties retain the caller's order. */
static int valid_requests(const ace_queue_request_t *requests, uint32_t count) {
    if (!count) return 1;
    if (!requests) return 0;
    uint32_t *ids = calloc(count, sizeof(*ids));
    if (!ids) return 0;
    int valid = 1;
    for (uint32_t i = 0; i < count; ++i) {
        const ace_queue_request_t *r = &requests[i];
        if (!r->id || !r->prompt_len || !r->max_new_tokens ||
            (i && r->arrival_epoch < requests[i - 1].arrival_epoch)) {
            valid = 0;
            break;
        }
        ids[i] = r->id;
    }
    if (valid) {
        qsort(ids, count, sizeof(*ids), compare_ids);
        for (uint32_t i = 1; i < count; ++i) {
            if (ids[i] == ids[i - 1]) {
                valid = 0;
                break;
            }
        }
    }
    free(ids);
    return valid;
}

static int allocate_queue(ace_queue_t *q, const ace_queue_request_t *requests,
                          uint32_t count, uint32_t slots, uint32_t chunk,
                          uint32_t batch_size, int online) {
    if (!q || q->chunk || !slots || !chunk || !batch_size ||
        (!online && !valid_requests(requests, count)))
        return -1;

    /* At most count slots can ever be used, even with excess capacity. */
    const uint32_t used = slots < count ? slots : count;
    const uint32_t capacity = batch_size < used ? batch_size : used;
    ace_queue_item_t *items = count ? calloc(count, sizeof(*items)) : NULL;
    uint32_t *owners = used ? calloc(used, sizeof(*owners)) : NULL;
    uint32_t *indices = capacity ? calloc(capacity, sizeof(*indices)) : NULL;
    ace_queue_request_t *live = online ? calloc(used, sizeof(*live)) : NULL;
    if (count && (!items || !owners || !indices || (online && !live))) {
        free(items);
        free(owners);
        free(indices);
        free(live);
        return -1;
    }
    /* Online queues reserve one record per slot. Free records are retired
     * and the external producer is the only source of new admissions. */
    for (uint32_t i = 0; i < count; ++i) {
        items[i].state = online ? ACE_QUEUE_DONE : ACE_QUEUE_WAITING;
        items[i].slot = ACE_QUEUE_NONE;
        items[i].last_token = ACE_QUEUE_NONE;
    }
    for (uint32_t s = 0; s < used; ++s) owners[s] = ACE_QUEUE_NONE;
    *q = (ace_queue_t){
        .items = items, .requests = online ? live : requests, .owners = owners,
        .decode_indices = indices, .decode_capacity = capacity,
        .count = count, .slot_count = used, .chunk = chunk,
        .layers = 1, .slice_layers = 1,
        .prefill_index = ACE_QUEUE_NONE, .live = live,
        .next_admit = online ? count : 0, .done = online ? count : 0
    };
    return 0;
}

int ace_queue_init_batch(ace_queue_t *q, const ace_queue_request_t *requests,
                         uint32_t count, uint32_t slots, uint32_t chunk,
                         uint32_t batch_size) {
    return allocate_queue(q, requests, count, slots, chunk, batch_size, 0);
}

int ace_queue_init(ace_queue_t *q, const ace_queue_request_t *requests,
                   uint32_t count, uint32_t slots, uint32_t chunk) {
    return ace_queue_init_batch(q, requests, count, slots, chunk, 1);
}

int ace_queue_open(ace_queue_t *q, uint32_t slots, uint32_t chunk, uint32_t batch) {
    if (slots > 65536) return -1;
    return allocate_queue(q, NULL, slots, slots, chunk, batch, 1);
}

int ace_queue_set_prefill_slices(ace_queue_t *q, uint32_t layers, uint32_t slice_layers) {
    if (!q || !q->chunk || q->started || !layers || slice_layers > layers)
        return -1;
    q->layers = layers;
    q->slice_layers = slice_layers ? slice_layers : layers;
    return 0;
}

int ace_queue_update_slice_layers(ace_queue_t *q, uint32_t slice_layers) {
    if (!q || !q->chunk || q->in_flight || !q->layers || slice_layers > q->layers)
        return -1;
    q->slice_layers = slice_layers ? slice_layers : q->layers;
    return 0;
}

int ace_queue_offer(ace_queue_t *q, const ace_queue_request_t *r, uint32_t *slot) {
    if (!q || !q->live || q->in_flight || !r || !slot || !r->id ||
        !r->prompt_len || !r->max_new_tokens || r->arrival_epoch) return -1;
    uint32_t free_slot = ACE_QUEUE_NONE;
    for (uint32_t i = 0; i < q->slot_count; ++i) {
        if (q->owners[i] == ACE_QUEUE_NONE) {
            if (free_slot == ACE_QUEUE_NONE) free_slot = i;
        } else if (q->live[i].id == r->id) return -1;
    }
    if (free_slot == ACE_QUEUE_NONE || q->prefill_index != ACE_QUEUE_NONE) return 0;
    q->live[free_slot] = *r;
    q->items[free_slot] = (ace_queue_item_t){.slot=free_slot, .state=ACE_QUEUE_PREFILL,
                                             .last_token=ACE_QUEUE_NONE};
    q->owners[free_slot] = q->prefill_index = *slot = free_slot;
    --q->done;
    return 1;
}

int ace_queue_cancel(ace_queue_t *q, uint32_t id, uint32_t *slot) {
    if (!q || !q->live || q->in_flight || !id || !slot) return -1;
    for (uint32_t i = 0; i < q->slot_count; ++i) {
        if (q->owners[i] == ACE_QUEUE_NONE || q->live[i].id != id) continue;
        if (q->prefill_index == i) q->prefill_index = ACE_QUEUE_NONE;
        q->owners[i] = ACE_QUEUE_NONE;
        q->items[i].state = ACE_QUEUE_DONE;
        ++q->done;
        *slot = i;
        return 1;
    }
    return 0;
}

static void admit(ace_queue_t *q) {
    uint32_t i = q->next_admit;
    if (q->prefill_index != ACE_QUEUE_NONE || i == q->count ||
        q->requests[i].arrival_epoch > q->epoch)
        return;
    for (uint32_t slot = 0; slot < q->slot_count; ++slot) {
        if (q->owners[slot] != ACE_QUEUE_NONE) continue;
        q->owners[slot] = i;
        q->items[i].slot = slot;
        q->items[i].state = ACE_QUEUE_PREFILL;
        q->prefill_index = i;
        ++q->next_admit;
        return;
    }
    /* All slots belong to live requests. Decode alone can release one. */
}

/* One pass over the slot ring prevents selecting a live decoder twice even
 * when the batch is larger than the number of available decoders. */
static uint32_t select_decodes(ace_queue_t *q) {
    uint32_t count = 0;
    uint32_t slot = q->decode_cursor;
    for (uint32_t n = 0; n < q->slot_count && count < q->decode_capacity; ++n) {
        uint32_t i = q->owners[slot];
        if (i != ACE_QUEUE_NONE && q->items[i].state == ACE_QUEUE_DECODE)
            q->decode_indices[count++] = i;
        if (++slot == q->slot_count) slot = 0;
    }
    return count;
}

int ace_queue_next(ace_queue_t *q, ace_queue_plan_t *plan) {
    if (!q || !q->chunk || !plan) return -1;
    q->started = 1;
    if (q->in_flight) {
        *plan = q->pending;
        return 1;
    }
    if (q->done == q->count) {
        *plan = (ace_queue_plan_t){
            .epoch = q->epoch, .prefill = ACE_QUEUE_NONE, .decode = ACE_QUEUE_NONE
        };
        return 0;
    }
    if (q->done == q->next_admit) {
        uint32_t arrival = q->requests[q->next_admit].arrival_epoch;
        if (q->epoch < arrival) q->epoch = arrival;
    }
    admit(q);
    uint32_t i = q->prefill_index;
    uint32_t rows = 0, begin = 0, end = 0;
    if (i != ACE_QUEUE_NONE) {
        uint32_t left = q->requests[i].prompt_len - q->items[i].prefilled;
        rows = left < q->chunk ? left : q->chunk;
        begin = q->items[i].next_layer;
        end = q->layers - begin < q->slice_layers ? q->layers : begin + q->slice_layers;
    }
    uint32_t count = select_decodes(q);
    if (!rows && !count) return -1;
    q->pending = (ace_queue_plan_t){
        .epoch = q->epoch, .prefill = i, .chunk = rows,
        .decode = count ? q->decode_indices[0] : ACE_QUEUE_NONE,
        .decode_count = count, .decodes = count ? q->decode_indices : NULL,
        .layer_begin = begin, .layer_end = end
    };
    q->in_flight = 1;
    *plan = q->pending;
    return 1;
}

static void record_token(ace_queue_t *q, uint32_t i, uint32_t token) {
    ace_queue_item_t *item = &q->items[i];
    const ace_queue_request_t *request = &q->requests[i];
    ++item->produced;
    item->last_token = token;
    if (token == request->eos_token || item->produced == request->max_new_tokens) {
        item->state = ACE_QUEUE_DONE;
        q->owners[item->slot] = ACE_QUEUE_NONE;
        ++q->done;
    } else {
        item->state = ACE_QUEUE_DECODE;
    }
}

int ace_queue_commit_batch(ace_queue_t *q, uint32_t prefill_token,
                           const uint32_t *decoded_tokens, uint32_t n) {
    if (!q || !q->in_flight || q->epoch == UINT64_MAX ||
        n != q->pending.decode_count || (n && !decoded_tokens))
        return -1;
    const uint32_t p = q->pending.prefill;
    const int last_slice = p != ACE_QUEUE_NONE && q->pending.layer_end == q->layers;
    const int final_chunk = last_slice &&
        q->pending.chunk == q->requests[p].prompt_len - q->items[p].prefilled;
    /* Reject partial acknowledgements before advancing any request or slot. */
    if (final_chunk != (prefill_token != ACE_QUEUE_NONE)) return -1;
    for (uint32_t j = 0; j < n; ++j)
        if (decoded_tokens[j] == ACE_QUEUE_NONE) return -1;

    if (p != ACE_QUEUE_NONE) {
        q->items[p].next_layer = last_slice ? 0 : q->pending.layer_end;
        if (last_slice) q->items[p].prefilled += q->pending.chunk;
        if (final_chunk) {
            q->prefill_index = ACE_QUEUE_NONE;
            record_token(q, p, prefill_token);
        }
    }
    for (uint32_t j = 0; j < n; ++j)
        record_token(q, q->pending.decodes[j], decoded_tokens[j]);
    if (n) {
        uint32_t next = q->items[q->pending.decodes[n - 1]].slot + 1;
        q->decode_cursor = next == q->slot_count ? 0 : next;
    }
    ++q->epoch;
    q->in_flight = 0;
    return 0;
}

int ace_queue_commit(ace_queue_t *q, uint32_t prefill_token,
                     uint32_t decode_token) {
    return ace_queue_commit_batch(q, prefill_token, &decode_token,
                                  decode_token != ACE_QUEUE_NONE);
}

void ace_queue_destroy(ace_queue_t *q) {
    if (!q) return;
    free(q->items);
    free(q->owners);
    free(q->decode_indices);
    free(q->live);
    *q = (ace_queue_t){0};
}
