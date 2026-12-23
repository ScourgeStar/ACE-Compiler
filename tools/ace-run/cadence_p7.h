#ifndef ACE_RUN_CADENCE_P7_H
#define ACE_RUN_CADENCE_P7_H

#include "cadence.h"

/* P7 split-EMA cadence update: tracks Prefill layer duration separately from
 * Decode + sampling duration so vocabulary projection / sampling latency never
 * inflates the per-layer Prefill estimate used to size dynamic slices. */
static inline void ace_cadence_observe_split(ace_cadence_t *state,
                                              uint64_t prefill_ns, uint64_t decode_ns,
                                              uint32_t layers, uint32_t ndec) {
    if (layers && prefill_ns) {
        uint64_t per_layer = prefill_ns / layers;
        state->pre_1l_ns = ace_cadence_ema(state->pre_1l_ns, per_layer ? per_layer : 1);
    }
    if (ndec && decode_ns)
        state->dec_ns = ace_cadence_ema(state->dec_ns, decode_ns);
}

#endif
