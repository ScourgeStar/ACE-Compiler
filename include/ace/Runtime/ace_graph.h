#ifndef ACE_RUNTIME_GRAPH_H
#define ACE_RUNTIME_GRAPH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ace_graph_op {
#define ACE_NODE(name, scope, engine, deps) ACE_G_##name,
#define ACE_RULE(label, src, dst)
#include "ace/Runtime/ace_graph.def"
#undef ACE_NODE
#undef ACE_RULE
    ACE_G_COUNT
};

enum ace_graph_rule {
#define ACE_NODE(name, scope, engine, deps)
#define ACE_RULE(label, src, dst) ACE_RULE_##label,
#include "ace/Runtime/ace_graph.def"
#undef ACE_NODE
#undef ACE_RULE
    ACE_RULE_COUNT
};

enum ace_graph_scope {
    ACE_SCOPE_CHUNK, ACE_SCOPE_P_LAYER, ACE_SCOPE_P_COMMIT, ACE_SCOPE_STEP,
    ACE_SCOPE_D_LAYER, ACE_SCOPE_HEAD, ACE_SCOPE_OUTPUT, ACE_SCOPE_CANCEL,
    ACE_SCOPE_RELEASE, ACE_SCOPE_COUNT
};
enum ace_graph_engine { ACE_ENGINE_HOST, ACE_ENGINE_ACE, ACE_ENGINE_PIM };

typedef struct {
    uint32_t op, scope, engine;
    uint64_t deps;
} ace_graph_node_t;

typedef struct {
    uint32_t rule, src, dst;
} ace_graph_edge_t;

typedef struct {
    uint32_t layers, heads, chunk;
    ace_graph_node_t nodes[ACE_G_COUNT];
    ace_graph_edge_t rules[ACE_RULE_COUNT];
} ace_graph_template_t;

struct ace_graph;
typedef struct ace_graph_slot {
    struct ace_graph *graph;
    uint64_t done;
    uint32_t request, prompt, rows, produced, layer, head, published;
    int in_layer, decoding, active;
} ace_graph_slot_t;

typedef struct ace_graph {
    const ace_graph_template_t *program;
    ace_graph_slot_t *slots;
    uint32_t count;
    uint64_t events, masks[ACE_SCOPE_COUNT];
} ace_graph_t;

/* Each session owns a zero-initialized tracker. Return 0 on success and -1
 * for a mismatched template, stale owner, duplicate or premature event. */
int ace_graph_init(ace_graph_t *g, const ace_graph_template_t *program,
                   uint32_t slots, uint32_t layers, uint32_t heads, uint32_t chunk);
int ace_graph_begin(ace_graph_slot_t *s, uint32_t request, uint32_t prompt,
                    uint32_t pos, uint32_t rows, uint32_t produced);
int ace_graph_layer(ace_graph_slot_t *s, uint64_t owner);
int ace_graph_node(ace_graph_slot_t *s, enum ace_graph_op op);
int ace_graph_head(ace_graph_slot_t *s, enum ace_graph_op op, uint32_t head);
int ace_graph_end_layer(ace_graph_slot_t *s, uint64_t owner);
int ace_graph_publish(ace_graph_slot_t *s, uint64_t owner, uint32_t rows);
int ace_graph_sample(ace_graph_slot_t *s, uint32_t step);
int ace_graph_release(ace_graph_slot_t *s, uint32_t request, int cancelled);
int ace_graph_finish(const ace_graph_t *g);
void ace_graph_destroy(ace_graph_t *g);

#ifdef __cplusplus
}
#endif
#endif
