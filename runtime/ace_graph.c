#include "ace/Runtime/ace_graph.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define D(name) (UINT64_C(1) << ACE_G_##name)
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"ACE graph rejected %s, line %d\n",#x,__LINE__); return -1; } } while (0)
_Static_assert(ACE_G_COUNT < 64, "graph mask width");

static const ace_graph_node_t schema[] = {
#define ACE_NODE(op, scope, engine, deps) {ACE_G_##op, ACE_SCOPE_##scope, ACE_ENGINE_##engine, deps},
#define ACE_RULE(label, src, dst)
#include "ace/Runtime/ace_graph.def"
#undef ACE_RULE
#undef ACE_NODE
};
static const ace_graph_edge_t edges[] = {
#define ACE_NODE(op, scope, engine, deps)
#define ACE_RULE(label, src, dst) {ACE_RULE_##label, ACE_G_##src, ACE_G_##dst},
#include "ace/Runtime/ace_graph.def"
#undef ACE_RULE
#undef ACE_NODE
};

int ace_graph_init(ace_graph_t *g, const ace_graph_template_t *p,
                   uint32_t slots, uint32_t layers, uint32_t heads, uint32_t chunk) {
    CHECK(g && !g->slots && p && slots && layers && heads && chunk &&
          layers == p->layers && heads == p->heads && chunk == p->chunk);
    for (unsigned i = 0; i < ACE_G_COUNT; ++i) {
        const ace_graph_node_t *n = p->nodes+i;
        CHECK(n->op == i && n->scope == schema[i].scope &&
              n->engine == schema[i].engine && n->deps == schema[i].deps);
    }
    for (unsigned i = 0; i < ACE_RULE_COUNT; ++i)
        CHECK(p->rules[i].rule == i && p->rules[i].src == edges[i].src &&
              p->rules[i].dst == edges[i].dst);
    *g = (ace_graph_t){.program=p, .count=slots, .slots=calloc(slots,sizeof(*g->slots))};
    CHECK(g->slots);
    for (unsigned i = 0; i < slots; ++i) g->slots[i].graph = g;
    for (unsigned i = 0; i < ACE_G_COUNT; ++i)
        g->masks[p->nodes[i].scope] |= UINT64_C(1) << i;
    return 0;
}

static int mark(ace_graph_slot_t *s, enum ace_graph_op op) {
    uint64_t bit = UINT64_C(1) << op;
    uint64_t deps = s->graph->program->nodes[op].deps;
    if ((s->done & bit) || (s->done & deps) != deps) {
        fprintf(stderr,"ACE graph request %u layer %u step %u head %u invalid node %u\n",
                s->request,s->layer,s->produced,s->head,(unsigned)op);
        return -1;
    }
    s->done |= bit;
    __atomic_fetch_add(&s->graph->events, 1, __ATOMIC_RELAXED);
    return 0;
}

int ace_graph_begin(ace_graph_slot_t *s, uint32_t request, uint32_t prompt,
                    uint32_t pos, uint32_t rows, uint32_t produced) {
    CHECK(s && s->graph && !s->in_layer && request && prompt && rows && rows <= UINT32_MAX-pos);
    const ace_graph_template_t *p = s->graph->program;
    if (!s->active) {
        CHECK(!pos && !produced);
    } else {
        CHECK(request == s->request && prompt == s->prompt && s->rows == pos &&
              s->produced == produced && s->layer == p->layers);
        if (produced) CHECK((s->done & D(SAMPLE)) && s->published == p->layers);
        else CHECK((s->done & D(P_DOWN)) && !s->published);
    }
    if (produced) {
        CHECK(rows == 1 && (uint64_t)pos+1 == (uint64_t)prompt+produced);
    } else {
        CHECK(pos < prompt && rows == (prompt-pos > p->chunk ? p->chunk : prompt-pos));
    }
    *s = (ace_graph_slot_t){.graph=s->graph,.request=request,.prompt=prompt,
        .rows=pos+rows,.active=1,.decoding=produced!=0,.produced=produced,
        .published=produced ? p->layers : 0,.done=produced ? D(P_VISIBLE) : 0};
    return mark(s, produced ? ACE_G_D_EMBED : ACE_G_P_EMBED);
}

static uint64_t tag(ace_graph_slot_t *s, unsigned layer) {
    return ((uint64_t)s->request << 32) | layer;
}

int ace_graph_layer(ace_graph_slot_t *s, uint64_t owner) {
    CHECK(s && s->active && !s->in_layer && s->layer < s->graph->program->layers &&
          owner == tag(s,s->layer));
    s->done &= D(P_VISIBLE) | D(D_EMBED) | D(P_EMBED);
    s->head = 0;
    s->in_layer = 1;
    return 0;
}

int ace_graph_node(ace_graph_slot_t *s, enum ace_graph_op op) {
    CHECK(s && s->active && (unsigned)op < ACE_G_COUNT);
    unsigned scope = s->graph->program->nodes[op].scope;
    if (s->in_layer) {
        CHECK(scope == (s->decoding ? ACE_SCOPE_D_LAYER : ACE_SCOPE_P_LAYER));
        if (op == ACE_G_D_O) CHECK(s->head == s->graph->program->heads);
    } else {
        CHECK((op == ACE_G_FINAL_NORM || op == ACE_G_LM_HEAD) &&
            s->layer == s->graph->program->layers && s->published == s->layer);
    }
    return mark(s,op);
}

int ace_graph_head(ace_graph_slot_t *s, enum ace_graph_op op, uint32_t head) {
    CHECK(s && s->in_layer && s->decoding && head == s->head &&
          head < s->graph->program->heads && (unsigned)op < ACE_G_COUNT &&
          s->graph->program->nodes[op].scope == ACE_SCOPE_HEAD);
    if (op == ACE_G_D_QK && (s->done & D(D_PV)))
        s->done &= ~s->graph->masks[ACE_SCOPE_HEAD];
    CHECK(!mark(s,op));
    if (op == ACE_G_D_PV) ++s->head;
    return 0;
}

int ace_graph_end_layer(ace_graph_slot_t *s, uint64_t owner) {
    CHECK(s && s->in_layer && owner == tag(s,s->layer));
    uint64_t required = s->graph->masks[s->decoding ? ACE_SCOPE_D_LAYER : ACE_SCOPE_P_LAYER];
    CHECK((s->done & required) == required);
    s->in_layer = 0;
    ++s->layer;
    return 0;
}

int ace_graph_publish(ace_graph_slot_t *s, uint64_t owner, uint32_t rows) {
    CHECK(s && s->active && !s->in_layer && !s->decoding &&
          s->layer == s->graph->program->layers && s->published < s->layer &&
          s->rows == s->prompt && rows == s->prompt && owner == tag(s,s->published));
    s->done &= ~s->graph->masks[ACE_SCOPE_P_COMMIT];
    CHECK(!mark(s,ACE_G_P_PUBLISH) && !mark(s,ACE_G_P_VISIBLE));
    ++s->published;
    return 0;
}

int ace_graph_sample(ace_graph_slot_t *s, uint32_t step) {
    CHECK(s && s->active && !s->in_layer && step == s->produced && !mark(s,ACE_G_SAMPLE));
    ++s->produced;
    return 0;
}

int ace_graph_release(ace_graph_slot_t *s, uint32_t request, int cancelled) {
    CHECK(s && s->active && s->request == request && !s->in_layer);
    /* A paused last chunk can already span all prompt rows, but still has
     * unfinished layers. Never permit partial Decode or partial publication. */
    int full = s->layer == s->graph->program->layers;
    CHECK((full && (s->done & D(SAMPLE))) ||
          (cancelled && !s->decoding && !s->published && (s->done & D(P_DOWN)) &&
           (!full || s->rows < s->prompt)));
    if (cancelled) CHECK(!mark(s,ACE_G_CANCEL));
    CHECK(!mark(s,ACE_G_RELEASE));
    *s = (ace_graph_slot_t){.graph=s->graph};
    return 0;
}

int ace_graph_finish(const ace_graph_t *g) {
    CHECK(g && g->slots);
    for (unsigned i = 0; i < g->count; ++i) CHECK(!g->slots[i].active);
    return 0;
}

void ace_graph_destroy(ace_graph_t *g) {
    if (g) { free(g->slots); *g = (ace_graph_t){0}; }
}
