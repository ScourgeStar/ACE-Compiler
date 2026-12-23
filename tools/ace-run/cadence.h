#ifndef ACE_RUN_CADENCE_H
#define ACE_RUN_CADENCE_H

#include <stdint.h>

/* Integer nanoseconds. This is also the reference for the analytical replay.
 * The caller truncates a requested width at the end of a Prefill chunk. */
typedef struct {
    uint64_t pre_1l_ns, dec_ns;
} ace_cadence_t;

static inline uint32_t ace_cadence_width(const ace_cadence_t *state,
        uint32_t layers, uint32_t fine, uint32_t coarse, uint32_t ndec,
        uint64_t age, uint64_t wait, uint64_t tpot, uint64_t ttft) {
    if (!ndec) return layers;
    if (coarse < fine || coarse > layers) coarse = layers;
    uint64_t dec = state->dec_ns ? state->dec_ns : tpot / 4;
    if (age >= tpot - tpot / 2 || dec >= tpot - age) return fine;
    uint64_t budget = tpot - age - dec;
    /* With both SLOs, reserve 10% of the TPOT budget until the waiting
     * Prefill reaches 70% of its TTFT limit. TTFT never overrides TPOT. */
    if (ttft && (__uint128_t)wait * 10 < (__uint128_t)ttft * 7) {
        if (budget <= tpot / 10) return fine;
        budget -= tpot / 10;
    }
    if (!state->pre_1l_ns) return coarse;
    uint64_t fit = budget / state->pre_1l_ns;
    return fit < fine ? fine : (fit > coarse ? coarse : (uint32_t)fit);
}

static inline uint64_t ace_cadence_ema(uint64_t old, uint64_t sample) {
    return old ? (uint64_t)(((__uint128_t)old * 3 + sample) / 4) : sample;
}

static inline void ace_cadence_observe(ace_cadence_t *state, uint64_t duration,
                                        uint32_t layers, uint32_t ndec) {
    if (layers) {
        uint64_t per_layer = duration / layers;
        state->pre_1l_ns = ace_cadence_ema(state->pre_1l_ns, per_layer ? per_layer : 1);
        if (ndec && !state->dec_ns) state->dec_ns = duration / 2;
    } else if (ndec) {
        state->dec_ns = ace_cadence_ema(state->dec_ns, duration);
    }
}

#endif
