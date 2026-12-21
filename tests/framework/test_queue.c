/* From the repository root:
 * gcc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude runtime/ace_queue.c \
 *     tests/framework/test_queue.c -o /tmp/test_queue && /tmp/test_queue
 */
#include "ace/Runtime/ace_queue.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>

#define NONE ACE_QUEUE_NONE

static void expect_plan(ace_queue_t *q, uint64_t epoch, uint32_t prefill,
                        uint32_t decode, uint32_t chunk) {
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
        ace_queue_plan_t p;
        assert(ace_queue_next(q, &p) == 1);
        assert(p.epoch == epoch && p.prefill == prefill);
        assert(p.decode == decode && p.chunk == chunk);
        assert(p.decode_count == (uint32_t)(decode != NONE));
        if (decode == NONE) assert(!p.decodes);
        else assert(p.decodes && p.decodes[0] == decode);
    }
}

static void expect_drained(ace_queue_t *q) {
    ace_queue_plan_t p;
    assert(ace_queue_next(q, &p) == 0);
    assert(p.prefill == NONE && p.decode == NONE && !p.chunk);
    assert(!p.layer_begin && !p.layer_end);
    assert(!p.decode_count && !p.decodes);
    assert(q->done == q->count);
    for (uint32_t slot = 0; slot < q->slot_count; ++slot)
        assert(q->owners[slot] == NONE);
    assert(ace_queue_commit(q, NONE, NONE) < 0);
    assert(ace_queue_next(q, &p) == 0);
    ace_queue_destroy(q);
}

static void test_admission_and_completion(void) {
    const ace_queue_request_t requests[] = {
        {42, 3, 5, 4, NONE}, {7, 3, 1, 5, 0},
        {UINT32_MAX, 3, 3, 1, NONE}, {88, 14, 2, 4, 19}
    };
    ace_queue_t q = {0};
    assert(ace_queue_init(&q, requests, 4, 2, 2) == 0);
    expect_plan(&q, 3, 0, NONE, 2);
    assert(ace_queue_commit(&q, 8, NONE) < 0); /* Premature first token. */
    assert(!q.items[0].prefilled && !q.items[0].produced);
    assert(ace_queue_commit(&q, NONE, 11) < 0); /* Absent decode. */
    expect_plan(&q, 3, 0, NONE, 2);
    assert(ace_queue_commit(&q, NONE, NONE) == 0);
    assert(ace_queue_commit(&q, NONE, NONE) < 0);
    expect_plan(&q, 4, 0, NONE, 2);
    assert(ace_queue_commit(&q, NONE, NONE) == 0);
    expect_plan(&q, 5, 0, NONE, 1);
    assert(ace_queue_commit(&q, NONE, NONE) < 0);
    assert(q.items[0].prefilled == 4 && q.items[0].state == ACE_QUEUE_PREFILL);
    assert(ace_queue_commit(&q, 4, NONE) == 0);
    assert(q.items[0].state == ACE_QUEUE_DECODE && q.items[0].produced == 1);

    expect_plan(&q, 6, 1, 0, 1);
    assert(ace_queue_commit(&q, 0, NONE) < 0);
    assert(ace_queue_commit(&q, NONE, 7) < 0);
    assert(!q.items[1].produced && !q.items[1].prefilled);
    assert(q.items[0].last_token == 4 && q.items[0].produced == 1);
    expect_plan(&q, 6, 1, 0, 1);
    assert(ace_queue_commit(&q, 5, 7) == 0);

    /* Both slots are live. No admission until the EOS is acknowledged. */
    expect_plan(&q, 7, NONE, 1, 0);
    assert(q.items[2].state == ACE_QUEUE_WAITING && q.items[2].slot == NONE);
    assert(ace_queue_commit(&q, 3, 0) < 0);
    assert(q.owners[1] == 1 && q.done == 0);
    assert(ace_queue_commit(&q, NONE, 0) == 0);
    assert(q.items[1].state == ACE_QUEUE_DONE && q.items[1].produced == 2);
    assert(q.items[1].last_token == 0 && q.items[1].slot == 1);
    assert(q.owners[1] == NONE && q.items[2].slot == NONE);

    expect_plan(&q, 8, 2, 0, 2);
    assert(q.items[2].slot == 1 && q.owners[1] == 2);
    assert(ace_queue_commit(&q, NONE, 8) == 0);
    expect_plan(&q, 9, 2, 0, 1);
    assert(ace_queue_commit(&q, 1, 9) == 0);
    assert(q.done == 3 && q.items[0].produced == 4 && q.items[2].produced == 1);
    assert(q.owners[0] == NONE && q.owners[1] == NONE);
    expect_plan(&q, 14, 3, NONE, 2);
    assert(ace_queue_commit(&q, 19, NONE) == 0); /* EOS at first sample. */
    assert(q.items[3].state == ACE_QUEUE_DONE && q.items[3].produced == 1);
    expect_drained(&q);
}

static void test_one_slot_and_large_epochs(void) {
    const ace_queue_request_t req[] = {
        {2, UINT32_MAX, UINT32_MAX, 2, NONE},
        {1, UINT32_MAX, 1, 1, NONE}
    };
    ace_queue_t q = {0};
    const uint64_t start = UINT32_MAX;
    assert(ace_queue_init(&q, req, 2, 1, UINT32_MAX - 1) == 0);
    expect_plan(&q, start, 0, NONE, UINT32_MAX - 1);
    assert(ace_queue_commit(&q, NONE, NONE) == 0);
    expect_plan(&q, start + 1, 0, NONE, 1);
    assert(ace_queue_commit(&q, 0, NONE) == 0);
    expect_plan(&q, start + 2, NONE, 0, 0);
    assert(q.items[1].slot == NONE && q.items[0].prefilled == UINT32_MAX);
    assert(ace_queue_commit(&q, NONE, 1) == 0);
    expect_plan(&q, start + 3, 1, NONE, 1);
    assert(q.items[1].slot == 0);
    assert(ace_queue_commit(&q, 0, NONE) == 0);
    expect_drained(&q);
}

static void test_batch_commit_and_reuse(void) {
    const ace_queue_request_t req[] = {
        {42, 0, 1, 8, 90}, {7, 0, 1, 2, NONE}, {3, 0, 1, 1, NONE},
        {99, 0, 3, 4, 0}, {2, 0, 1, 2, NONE}, {50, 0, 1, 2, NONE}
    };
    ace_queue_t q = {0};
    assert(ace_queue_init_batch(&q, req, 6, 3, 2, UINT32_MAX) == 0);
    expect_plan(&q, 0, 0, NONE, 1);
    assert(ace_queue_commit_batch(&q, 10, NULL, 0) == 0);
    expect_plan(&q, 1, 1, 0, 1);
    assert(ace_queue_commit_batch(&q, 20, (uint32_t[]){11}, 1) == 0);

    /* One prefill and two decoders finish together, by distinct criteria.
     * No slot may be freed on a partial, malformed or excess ack. */
    ace_queue_plan_t p, retry;
    assert(ace_queue_next(&q, &p) == 1);
    assert(p.epoch == 2 && p.prefill == 2 && p.chunk == 1);
    assert(p.decode_count == 2 && p.decode == 1);
    assert(p.decodes[0] == 1 && p.decodes[1] == 0);
    const uint32_t tokens[] = {21, 90, 77};
    assert(ace_queue_commit(&q, 30, 21) < 0);
    assert(ace_queue_commit_batch(&q, 30, tokens, 0) < 0);
    assert(ace_queue_commit_batch(&q, 30, tokens, 1) < 0);
    assert(ace_queue_commit_batch(&q, 30, tokens, 3) < 0);
    assert(ace_queue_commit_batch(&q, 30, NULL, 2) < 0);
    assert(ace_queue_commit_batch(&q, 30, (uint32_t[]){21, NONE}, 2) < 0);
    assert(ace_queue_commit_batch(&q, NONE, tokens, 2) < 0);
    assert(q.done == 0 && q.epoch == 2 && q.decode_cursor == 1);
    assert(q.items[2].prefilled == 0 && q.items[2].state == ACE_QUEUE_PREFILL);
    assert(q.items[1].produced == 1 && q.items[1].last_token == 20);
    assert(q.items[0].produced == 2 && q.items[0].last_token == 11);
    for (uint32_t i = 0; i < 3; ++i) assert(q.owners[i] == i);
    assert(ace_queue_next(&q, &retry) == 1);
    assert(retry.decodes == p.decodes && retry.decode_count == 2);
    assert(retry.decodes[0] == 1 && retry.decodes[1] == 0);
    assert(ace_queue_commit_batch(&q, 30, tokens, 2) == 0);
    assert(ace_queue_commit_batch(&q, 30, tokens, 2) < 0);
    assert(q.done == 3 && q.epoch == 3 && q.items[3].slot == NONE);
    assert(q.items[p.prefill].last_token == 30);
    for (uint32_t i = 0; i < p.decode_count; ++i) {
        assert(p.decodes[i] == 1 - i);
        assert(q.items[p.decodes[i]].last_token == tokens[i]);
    }
    for (uint32_t i = 0; i < 3; ++i) {
        assert(q.items[i].state == ACE_QUEUE_DONE && q.items[i].produced == 3 - i);
        assert(q.items[i].slot == i && q.owners[i] == NONE);
    }

    /* Reused slots must not inherit previous decoders or sampled tokens. */
    expect_plan(&q, 3, 3, NONE, 2);
    assert(q.items[3].slot == 0 && q.items[3].last_token == NONE);
    assert(ace_queue_commit_batch(&q, NONE, NULL, 0) == 0);
    expect_plan(&q, 4, 3, NONE, 1);
    assert(ace_queue_commit_batch(&q, 40, NULL, 0) == 0);
    expect_plan(&q, 5, 4, 3, 1);
    assert(ace_queue_commit_batch(&q, 50, (uint32_t[]){0}, 1) == 0);
    assert(q.items[3].produced == 2 && q.items[3].state == ACE_QUEUE_DONE);
    expect_plan(&q, 6, 5, 4, 1);
    assert(q.items[5].slot == 0 && q.items[4].slot == 1);
    assert(ace_queue_commit_batch(&q, 60, (uint32_t[]){51}, 1) == 0);
    expect_plan(&q, 7, NONE, 5, 0);
    assert(ace_queue_commit_batch(&q, NONE, (uint32_t[]){61}, 1) == 0);
    expect_drained(&q);
}

static void test_validation(void) {
    ace_queue_t q = {0};
    ace_queue_plan_t p;
    ace_queue_request_t r[] = {
        {3, 1, 1, 1, NONE}, {7, 2, 1, 1, NONE}, {3, 3, 1, 1, NONE}
    };
    assert(ace_queue_init(NULL, r, 1, 1, 1) < 0);
    assert(ace_queue_init(&q, NULL, 1, 1, 1) < 0);
    assert(ace_queue_init(&q, r, 1, 0, 1) < 0);
    assert(ace_queue_init(&q, r, 1, 1, 0) < 0);
    assert(ace_queue_init_batch(&q, r, 1, 1, 1, 0) < 0);
    assert(ace_queue_init(&q, r, 3, 1, 1) < 0);
    r[2] = (ace_queue_request_t){0, 3, 1, 1, NONE};
    assert(ace_queue_init(&q, r, 3, 1, 1) < 0);
    r[2] = (ace_queue_request_t){4, 0, 1, 1, NONE};
    assert(ace_queue_init(&q, r, 3, 1, 1) < 0);
    r[2] = (ace_queue_request_t){4, 3, 0, 1, NONE};
    assert(ace_queue_init(&q, r, 3, 1, 1) < 0);
    r[2] = (ace_queue_request_t){4, 3, 1, 0, NONE};
    assert(ace_queue_init(&q, r, 3, 1, 1) < 0);
    assert(ace_queue_next(NULL, &p) < 0 && ace_queue_next(&q, &p) < 0);
    assert(ace_queue_commit(NULL, NONE, NONE) < 0);
    assert(ace_queue_commit_batch(NULL, NONE, NULL, 0) < 0);
    assert(ace_queue_init(&q, NULL, 0, 1, 1) == 0);
    assert(ace_queue_next(&q, NULL) < 0);
    assert(ace_queue_init(&q, r, 1, 1, 1) < 0); /* Cannot reinit a live queue. */
    expect_drained(&q);
    assert(ace_queue_init_batch(&q, NULL, 0, UINT32_MAX, 1, UINT32_MAX) == 0);
    expect_drained(&q);
    ace_queue_destroy(&q);
    ace_queue_destroy(NULL);
}

/* Check invariants across many arrivals, large slot counts and ring wraps. */
static void test_drain(uint32_t slots, uint32_t batch_size, int sliced) {
    enum { N = 137 };
    ace_queue_request_t req[N];
    uint32_t skipped[N] = {0};
    uint32_t expected_tokens = 0, samples = 0, next = 0, epochs = 0;
    for (uint32_t i = 0; i < N; ++i) {
        req[i] = (ace_queue_request_t){
            12345 - 7 * i, i / 5, 1 + (17 * i) % 19, 2 + i % 107, NONE
        };
        expected_tokens += req[i].max_new_tokens;
    }
    ace_queue_t q = {0};
    assert(ace_queue_init_batch(&q, req, N, slots, 5, batch_size) == 0);
    if (sliced) assert(ace_queue_set_prefill_slices(&q, 5, 2) == 0);
    uint32_t layers = sliced ? 5 : 1, begin = 0;
    ace_queue_plan_t p;
    uint32_t cursor = 0;
    int rc;
    while ((rc = ace_queue_next(&q, &p)) == 1) {
        assert(++epochs <= expected_tokens + (sliced ? 12 : 4) * N);
        assert(p.decode_count <= batch_size && p.decode_count <= q.slot_count);
        assert(p.decode == (p.decode_count ? p.decodes[0] : NONE));
        assert((p.decodes == NULL) == (p.decode_count == 0));
        uint32_t selected[N] = {0}, tokens[N], live = 0, previous = 0;
        for (uint32_t j = 0; j < p.decode_count; ++j) {
            const uint32_t i = p.decodes[j];
            assert(i < N && i != p.prefill && !selected[i]);
            const ace_queue_item_t *item = &q.items[i];
            assert(item->state == ACE_QUEUE_DECODE && item->produced > 0);
            assert(item->prefilled == req[i].prompt_len);
            uint32_t distance = (item->slot + q.slot_count - cursor) % q.slot_count;
            assert(!j || distance > previous);
            previous = distance;
            selected[i] = item->produced;
            tokens[j] = ++samples;
        }
        for (uint32_t i = 0; i < N; ++i) {
            ace_queue_item_t *item = &q.items[i];
            if (item->state == ACE_QUEUE_WAITING || item->state == ACE_QUEUE_DONE)
                continue;
            assert(item->slot < slots && q.owners[item->slot] == i);
            assert(req[i].arrival_epoch <= p.epoch);
            if (item->state == ACE_QUEUE_PREFILL) {
                assert(i == p.prefill && item->produced == 0);
            } else {
                ++live;
                if (selected[i]) skipped[i] = 0;
                else {
                    assert((uint64_t)++skipped[i] * batch_size < q.slot_count);
                    assert((item->slot + q.slot_count - cursor) % q.slot_count > previous);
                }
            }
        }
        assert(p.decode_count == (live < batch_size ? live : batch_size));
        if (p.decode_count) cursor = (cursor + previous + 1) % q.slot_count;
        uint32_t a = NONE;
        if (p.prefill != NONE) {
            assert(p.prefill == next && p.chunk > 0 && p.chunk <= 5);
            assert(p.layer_begin == begin && q.items[next].next_layer == begin);
            assert(p.layer_end == (begin + 2 < layers ? begin + 2 : layers));
            begin = p.layer_end == layers ? 0 : p.layer_end;
            uint32_t end = q.items[next].prefilled + p.chunk;
            assert(end <= req[next].prompt_len);
            if (!begin && end == req[next].prompt_len) {
                a = ++samples;
                ++next;
            }
        } else {
            assert(!p.layer_begin && !p.layer_end && !begin);
        }
        assert(ace_queue_commit_batch(&q, a, tokens, p.decode_count) == 0);
        for (uint32_t j = 0; j < p.decode_count; ++j) {
            uint32_t i = p.decodes[j];
            assert(q.items[i].produced == selected[i] + 1);
            assert(q.items[i].last_token == tokens[j]);
        }
    }
    assert(rc == 0 && next == N && samples == expected_tokens);
    for (uint32_t i = 0; i < N; ++i) {
        assert(q.items[i].state == ACE_QUEUE_DONE);
        assert(q.items[i].produced == req[i].max_new_tokens);
    }
    expect_drained(&q);
}

static void test_online(void) {
    ace_queue_t q = {0};
    ace_queue_request_t a = {.id=9,.prompt_len=65,.max_new_tokens=3,.eos_token=ACE_QUEUE_NONE};
    ace_queue_request_t b = {.id=10,.prompt_len=1,.max_new_tokens=3,.eos_token=ACE_QUEUE_NONE};
    ace_queue_plan_t plan;
    uint32_t s;
    assert(ace_queue_open(&q,2,64,2)==0 && !ace_queue_next(&q,&plan));
    assert(ace_queue_offer(&q,&a,&s)==1 && s==0);
    assert(!ace_queue_offer(&q,&b,&s) && ace_queue_offer(&q,&a,&s)==-1);
    assert(ace_queue_next(&q,&plan)==1 && plan.chunk==64);
    assert(ace_queue_cancel(&q,9,&s)==-1);
    assert(!ace_queue_commit_batch(&q,ACE_QUEUE_NONE,NULL,0));
    assert(ace_queue_cancel(&q,9,&s)==1 && !ace_queue_next(&q,&plan));
    assert(ace_queue_offer(&q,&b,&s)==1 && s==0);
    assert(ace_queue_next(&q,&plan)==1 && plan.chunk==1 && plan.epoch==1);
    assert(!ace_queue_commit(&q,0,ACE_QUEUE_NONE));
    assert(ace_queue_offer(&q,&a,&s)==1 && s==1);
    assert(ace_queue_next(&q,&plan)==1 && plan.decode==0 && plan.prefill==1);
    assert(!ace_queue_commit(&q,ACE_QUEUE_NONE,5));
    assert(ace_queue_cancel(&q,10,&s)==1 && s==0 && !ace_queue_cancel(&q,10,&s));
    assert(ace_queue_cancel(&q,9,&s)==1 && s==1);
    assert(!ace_queue_next(&q,&plan));
    ace_queue_destroy(&q);
}

static void test_online_boundaries(void) {
    ace_queue_t q = {0};
    ace_queue_request_t a = {UINT32_MAX, 0, 1, 3, NONE};
    ace_queue_request_t b = {7, 0, 1, 2, 0};
    ace_queue_request_t c = {2, 0, 1, 1, NONE};
    uint32_t slot = NONE;
    assert(ace_queue_open(NULL, 2, 64, 1) == -1);
    assert(ace_queue_open(&q, 0, 64, 1) == -1);
    assert(ace_queue_open(&q, 65537, 64, 1) == -1);
    assert(ace_queue_open(&q, 2, 0, 1) == -1);
    assert(ace_queue_open(&q, 2, 64, 0) == -1);
    assert(ace_queue_open(&q, 2, 64, UINT32_MAX) == 0);
    assert(ace_queue_open(&q, 2, 64, 1) == -1);
    assert(q.requests == q.live && q.done == 2 && q.decode_capacity == 2);
    assert(!q.requests[0].id && !q.requests[1].id);
    assert(ace_queue_cancel(&q, a.id, &slot) == 0 && slot == NONE);
    a.arrival_epoch = 1;
    assert(ace_queue_offer(&q, &a, &slot) == -1 && slot == NONE);
    a.arrival_epoch = 0;
    assert(ace_queue_offer(&q, &a, &slot) == 1 && slot == 0);
    assert(ace_queue_cancel(&q, a.id, &slot) == 1 && slot == 0);
    assert(ace_queue_offer(&q, &a, &slot) == 1 && slot == 0);
    expect_plan(&q, 0, 0, NONE, 1);
    assert(ace_queue_offer(&q, &b, &slot) == -1 && slot == 0);
    assert(ace_queue_commit(&q, 8, NONE) == 0);
    assert(ace_queue_offer(&q, &b, &slot) == 1 && slot == 1);
    expect_plan(&q, 1, 1, 0, 1);
    assert(ace_queue_commit(&q, 4, 3) == 0);
    assert(ace_queue_offer(&q, &c, &slot) == 0 && slot == 1);
    ace_queue_plan_t plan;
    assert(ace_queue_next(&q, &plan) == 1 && plan.decode_count == 2);
    assert(plan.decodes[0] == 1 && plan.decodes[1] == 0);
    assert(ace_queue_commit_batch(&q, NONE, (uint32_t[]){0, 1}, 2) == 0);
    assert(q.done == 2 && ace_queue_offer(&q, &c, &slot) == 1 && slot == 0);
    assert(!q.items[slot].produced && !q.items[slot].prefilled);
    expect_plan(&q, 3, 0, NONE, 1);
    assert(ace_queue_commit(&q, 2, NONE) == 0);
    expect_drained(&q);
}

static void test_slice_boundaries(void) {
    ace_queue_t q = {0};
    ace_queue_request_t req = {8, 0, 1, 1, NONE};
    ace_queue_plan_t plan;
    assert(ace_queue_set_prefill_slices(NULL, 4, 2) < 0);
    assert(ace_queue_set_prefill_slices(&q, 4, 2) < 0);
    for (unsigned k = 0; k <= 4; k += 4) {
        assert(!ace_queue_init(&q, &req, 1, 1, 1));
        assert(!ace_queue_set_prefill_slices(&q, 4, k));
        assert(ace_queue_set_prefill_slices(&q, 0, 0) < 0);
        assert(ace_queue_set_prefill_slices(&q, 4, 5) < 0);
        assert(ace_queue_next(&q, &plan) == 1);
        assert(!plan.layer_begin && plan.layer_end == 4 && plan.chunk == 1);
        assert(ace_queue_set_prefill_slices(&q, 4, 1) < 0);
        assert(!ace_queue_commit(&q, 9, NONE));
        assert(ace_queue_set_prefill_slices(&q, 4, 1) < 0);
        expect_drained(&q);
    }
    assert(!ace_queue_init(&q, &req, 1, 1, 1));
    assert(!ace_queue_set_prefill_slices(&q, UINT32_MAX, UINT32_MAX - 1));
    assert(ace_queue_next(&q, &plan) == 1 && plan.layer_end == UINT32_MAX - 1);
    assert(!ace_queue_commit(&q, NONE, NONE));
    assert(ace_queue_next(&q, &plan) == 1 && plan.layer_begin == UINT32_MAX - 1);
    assert(plan.layer_end == UINT32_MAX);
    assert(!ace_queue_commit(&q, 9, NONE));
    expect_drained(&q);
}

static void test_online_slices(void) {
    ace_queue_t q = {0};
    ace_queue_request_t a = {1, 0, 1, 10, 77};
    ace_queue_request_t b = {2, 0, 3, 1, NONE};
    ace_queue_request_t c = {3, 0, 1, 1, NONE};
    ace_queue_plan_t p;
    uint32_t slot;
    assert(!ace_queue_open(&q, 2, 2, 1));
    assert(!ace_queue_set_prefill_slices(&q, 3, 2));
    assert(!ace_queue_next(&q, &p) && !p.layer_begin && !p.layer_end);
    assert(ace_queue_set_prefill_slices(&q, 3, 1) < 0);
    assert(ace_queue_offer(&q, &a, &slot) == 1 && !slot);
    expect_plan(&q, 0, 0, NONE, 1);
    assert(ace_queue_commit(&q, 10, NONE) < 0);
    assert(!ace_queue_commit(&q, NONE, NONE));
    assert(!q.items[0].prefilled && q.items[0].next_layer == 2);
    expect_plan(&q, 1, 0, NONE, 1);
    assert(!ace_queue_commit(&q, 10, NONE));

    /* Three Decode steps across two chunks. A failed ack advances neither
     * the decoder nor the prompt. EOS frees a slot during a partial chunk. */
    assert(ace_queue_offer(&q, &b, &slot) == 1 && slot == 1);
    expect_plan(&q, 2, 1, 0, 2);
    assert(!ace_queue_commit(&q, NONE, 11));
    assert(!q.items[1].prefilled && q.items[1].next_layer == 2);
    expect_plan(&q, 3, 1, 0, 2);
    assert(ace_queue_commit(&q, NONE, NONE) < 0);
    assert(!q.items[1].prefilled && q.items[0].produced == 2);
    expect_plan(&q, 3, 1, 0, 2);
    assert(!ace_queue_commit(&q, NONE, 12));
    assert(q.items[1].prefilled == 2 && !q.items[1].next_layer);
    expect_plan(&q, 4, 1, 0, 1);
    assert(ace_queue_commit(&q, 21, 77) < 0);
    assert(!q.items[1].next_layer && q.items[0].last_token == 12);
    assert(!ace_queue_commit(&q, NONE, 77));
    assert(q.items[0].state == ACE_QUEUE_DONE && q.items[0].produced == 4);
    assert(!ace_queue_offer(&q, &c, &slot));
    assert(ace_queue_cancel(&q, b.id, &slot) == 1 && slot == 1);
    assert(q.items[slot].next_layer == 2 && q.items[slot].prefilled == 2);

    /* Cancel the first slice before any entire chunk has committed, then
     * reopen the same slot. The replacement starts at layer zero. */
    assert(ace_queue_offer(&q, &c, &slot) == 1 && slot == 0);
    expect_plan(&q, 5, 0, NONE, 1);
    assert(ace_queue_cancel(&q, c.id, &slot) < 0);
    assert(!ace_queue_commit(&q, NONE, NONE));
    assert(ace_queue_cancel(&q, c.id, &slot) == 1 && slot == 0);
    assert(!q.items[slot].prefilled && q.items[slot].next_layer == 2);
    assert(ace_queue_offer(&q, &c, &slot) == 1 && slot == 0);
    assert(ace_queue_next(&q, &p) == 1 && !p.layer_begin && p.layer_end == 2);
    assert(!ace_queue_commit(&q, NONE, NONE));
    assert(ace_queue_next(&q, &p) == 1 && p.layer_begin == 2 && p.layer_end == 3);
    assert(ace_queue_commit(&q, NONE, NONE) < 0);
    assert(!ace_queue_commit(&q, 32, NONE));
    expect_drained(&q);
}

int main(void) {
    test_slice_boundaries();
    test_online_slices();
    test_online();
    test_online_boundaries();
    test_validation();
    test_admission_and_completion();
    test_one_slot_and_large_epochs();
    test_batch_commit_and_reuse();
    const uint32_t sizes[] = {1, 2, 3, 65, UINT32_MAX};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        for (unsigned j = 0; j < sizeof(sizes) / sizeof(sizes[0]); ++j) {
            test_drain(sizes[i], sizes[j], 0);
            test_drain(sizes[i], sizes[j], 1);
        }
    puts("ACE_QUEUE_PASS");
    return 0;
}
