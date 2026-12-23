/* Private to ace_inference.c. A worker dispatch owns a snapshot of ready
 * request IDs. Never feed the output back to the same request until the
 * queue commits a sampled token. The input/output lane and graph slot
 * belong to the original snapshot, only the command scratch is reused. */
static inline int run_decode_batches(session_t *s, const uint32_t *ids, unsigned count,
                                     ace_decode_batch_t *batch, unsigned begin, unsigned end,
                                     uint64_t *ticks) {
#if ACE_DECODE_MICRO_BATCH
    for (unsigned first = 0; first < count; first += ACE_DECODE_MICRO_BATCH) {
        unsigned n = count-first;
        if (n > ACE_DECODE_MICRO_BATCH) n = ACE_DECODE_MICRO_BATCH;
        uint64_t duration = 0;
        if (run_decode_layer_range(s, ids+first, n, batch, begin, end, first, &duration))
            return -1;
        *ticks += duration;
    }
    return 0;
#else
    return run_decode_layer_range(s, ids, count, batch, begin, end, 0, ticks);
#endif
}
