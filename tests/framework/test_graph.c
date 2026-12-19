/* Built by test_graph.py against the Qwen Tiny compiler-generated plan. */
#include "plan.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

static uint64_t owner(uint32_t request, uint32_t layer) {
    return ((uint64_t)request << 32) | layer;
}

static void sequence(ace_graph_slot_t *s, enum ace_graph_op first, enum ace_graph_op last) {
    for (enum ace_graph_op op = first; op <= last; ++op)
        assert(ace_graph_node(s, op) == 0);
}

static void prefill(ace_graph_slot_t *s, uint32_t request) {
    for (unsigned l = 0; l < ACE_PLAN_LAYERS; ++l) {
        uint64_t tag = owner(request, l);
        assert(ace_graph_layer(s, tag + 1) == -1);
        assert(ace_graph_layer(s, tag) == 0);
        assert(ace_graph_node(s, ACE_G_P_Q) == -1);
        sequence(s, ACE_G_P_RMS, ACE_G_P_Q);
        assert(ace_graph_node(s, ACE_G_P_Q) == -1);
        assert(ace_graph_node(s, ACE_G_P_ROPE) == -1);
        sequence(s, ACE_G_P_K, ACE_G_P_SWIGLU);
        assert(ace_graph_end_layer(s, tag) == -1);  /* Missing Down. */
        assert(ace_graph_node(s, ACE_G_P_DOWN) == 0);
        assert(ace_graph_end_layer(s, tag) == 0);
    }
}

static void sample(ace_graph_slot_t *s, unsigned step) {
    assert(ace_graph_node(s, ACE_G_FINAL_NORM) == 0);
    assert(ace_graph_sample(s, step) == -1);
    assert(ace_graph_node(s, ACE_G_LM_HEAD) == 0);
    assert(ace_graph_sample(s, step + 1) == -1);
    assert(ace_graph_sample(s, step) == 0);
}

static void commit(ace_graph_slot_t *s, unsigned request, unsigned rows) {
    assert(ace_graph_publish(s, owner(request, 1), rows) == -1);
    assert(ace_graph_publish(s, owner(request, 0), rows + 1) == -1);
    for (unsigned l = 0; l < ACE_PLAN_LAYERS; ++l) {
        assert(ace_graph_node(s, ACE_G_FINAL_NORM) == -1);
        assert(ace_graph_publish(s, owner(request, l), rows) == 0);
    }
    assert(ace_graph_begin(s, request, rows, rows, 1, 1) == -1);
    sample(s, 0);
}

static void decode(ace_graph_slot_t *s, unsigned step) {
    for (unsigned l = 0; l < ACE_PLAN_LAYERS; ++l) {
        uint64_t tag = owner(17, l);
        assert(ace_graph_layer(s, tag) == 0);
        sequence(s, ACE_G_D_RMS, ACE_G_D_ROPE);
        assert(ace_graph_node(s, ACE_G_D_VISIBLE) == -1);
        assert(ace_graph_node(s, ACE_G_D_APPEND) == 0);
        assert(ace_graph_head(s, ACE_G_D_QK, 0) == -1);
        assert(ace_graph_node(s, ACE_G_D_VISIBLE) == 0);
        for (unsigned h = 0; h < ace_program_graph.heads; ++h) {
            assert(ace_graph_node(s, ACE_G_D_O) == -1);
            assert(ace_graph_head(s, ACE_G_D_QK, h + 1) == -1);
            assert(ace_graph_head(s, ACE_G_D_QK, h) == 0);
            assert(ace_graph_head(s, ACE_G_D_PV, h) == -1);
            assert(ace_graph_head(s, ACE_G_D_SOFTMAX, h) == 0);
            assert(ace_graph_head(s, ACE_G_D_PV, h) == 0);
        }
        sequence(s, ACE_G_D_O, ACE_G_D_ADD);
        assert(ace_graph_end_layer(s, tag) == 0);
    }
    assert(ace_graph_publish(s, owner(17, 0), 65 + step) == -1);
    sample(s, step);
}

int main(void) {
    ace_graph_t g = {0};
    ace_graph_template_t bad = ace_program_graph;
    bad.nodes[ACE_G_D_VISIBLE].deps = 0;
    assert(ace_graph_init(&g, &bad, 2, 2, 4, 64) == -1);
    bad = ace_program_graph;
    bad.rules[ACE_RULE_PREV_PREFIX].src = ACE_G_P_EMBED;
    assert(ace_graph_init(&g, &bad, 2, 2, 4, 64) == -1);
    assert(ace_graph_init(&g, &ace_program_graph, 2, 2, 2, 64) == -1);
    assert(ace_graph_init(&g, &ace_program_graph, 2, 2, 4, 64) == 0);
    ace_graph_slot_t *a = &g.slots[0], *b = &g.slots[1];

    assert(ace_graph_begin(a, 17, 65, 0, 64, 0) == 0);
    prefill(a, 17);
    assert(ace_graph_publish(a, owner(17, 0), 64) == -1);
    assert(ace_graph_begin(a, 17, 65, 64, 1, 1) == -1);
    assert(ace_graph_begin(a, 17, 65, 64, 1, 0) == 0);
    prefill(a, 17);
    commit(a, 17, 65);

    /* Independent slots can advance while the first decoder is active. */
    assert(ace_graph_begin(a, 17, 65, 65, 1, 1) == 0);
    assert(ace_graph_begin(b, 9, 65, 0, 64, 0) == 0);
    assert(ace_graph_layer(b, owner(17, 0)) == -1);
    prefill(b, 9);
    assert(ace_graph_begin(b, 31, 1, 0, 1, 0) == -1); /* Still owned by 9. */
    assert(ace_graph_release(b, 9, 0) == -1);
    assert(ace_graph_release(b, 9, 1) == 0);
    decode(a, 1);
    assert(ace_graph_begin(a, 17, 65, 65, 1, 1) == -1);
    assert(ace_graph_begin(a, 17, 65, 66, 2, 2) == -1);
    assert(ace_graph_begin(a, 17, 65, 66, 1, 2) == 0);

    assert(ace_graph_begin(b, 31, 1, 0, 1, 0) == 0);
    assert(ace_graph_layer(b, owner(9, 0)) == -1);
    prefill(b, 31);
    commit(b, 31, 1);
    assert(ace_graph_release(b, 9, 1) == -1);
    assert(ace_graph_release(b, 31, 1) == 0);
    decode(a, 2);
    assert(ace_graph_finish(&g) == -1);
    assert(ace_graph_release(a, 17, 0) == 0);
    assert(ace_graph_finish(&g) == 0);
    printf("%" PRIu64 "\n", g.events);
    ace_graph_destroy(&g);
}
