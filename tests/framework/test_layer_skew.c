/* Linker probes for the host-only scheduling test. Keep instrumentation
 * out of production guests and their measured instruction streams. */
#include "ace/Runtime/ace_inference.h"
#include <stdio.h>

int __real_ace_graph_layer(ace_graph_slot_t *, uint64_t);
int __wrap_ace_graph_layer(ace_graph_slot_t *slot, uint64_t owner) {
    int rc = __real_ace_graph_layer(slot,owner);
    if (!rc) fprintf(stderr, "layer %c%u.%u\n", slot->decoding ? 'D' : 'P',
                     slot->request, slot->layer);
    return rc;
}

void *__real_ace_aligned64_alloc(size_t, uint8_t);
void *__wrap_ace_aligned64_alloc(size_t bytes, uint8_t fill) {
    fprintf(stderr, "allocation %zu\n", bytes);
    return __real_ace_aligned64_alloc(bytes,fill);
}
