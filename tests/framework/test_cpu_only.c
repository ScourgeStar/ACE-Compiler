/* Compile as a gem5 guest without linking ace_doorbell.c. Any accidental
 * PIM submit, polling or timing dependency must fail to link or execute. */
#include "ace/Runtime/ace_addressed_pim.h"
#include <assert.h>
#include <string.h>

int main(void) {
    enum { K = 10, N = 96, COL = 32, WIDTH = 64, ROWS = 7 };
    const uint64_t owner = 1ULL << 32;
    ace_pim_device_t d;
    ace_addressed_init_window(&d, 15, N, 8192);
    assert(d.base != (void *)(uintptr_t)0x1000000000ULL && d.mask == 15);
    const size_t bytes = K * N * sizeof(uint16_t);
    uint16_t *matrix = ace_addressed_alloc(&d, bytes);
    ace_pim_cache_t cache = {.stride=K, .width=N,
        .k=ace_addressed_alloc(&d, bytes), .v=ace_addressed_alloc(&d, bytes)};
    uint16_t x[N], rm[K * N];
    for (unsigned i = 0; i < N; ++i)
        x[i] = ace_fp32_to_bf16_rne((float)((int)(i%9)-3) / 7.0f);
    for (unsigned i = 0; i < K*N; ++i)
        rm[i] = ace_fp32_to_bf16_rne((float)((int)(i%23)-13) / 11.0f);
    /* Distinguish sequential FP32 addition from grouped rounding. */
    for (unsigned i = 0; i < K; ++i) rm[i*N] = 0;
    x[0] = x[1] = x[2] = x[3] = ace_fp32_to_bf16_rne(1.0f);
    rm[0] = ace_fp32_to_bf16_rne(1.0f);
    rm[2*N] = ace_fp32_to_bf16_rne(16777216.0f);
    rm[3*N] = ace_fp32_to_bf16_rne(-16777216.0f);
    ace_pack_weight_rm_to_vnni2(rm, matrix, K, N, 2);
    memcpy(cache.k, matrix, bytes);
    memcpy(cache.v, matrix, bytes);
    ace_addressed_publish(&d, &cache, owner, ROWS);
    const enum ace_pim_op operations[] = {ACE_PANEL_GEMV, ACE_QK, ACE_PV};
    for (unsigned t = 0; t < 3; ++t) {
        enum ace_pim_op op = operations[t];
        const uint16_t *weights = t == 0 ? matrix : t == 1 ? cache.k : cache.v;
        unsigned k = t == 0 ? K : t == 1 ? WIDTH : ROWS;
        unsigned n = t == 0 ? N : t == 1 ? ROWS : WIDTH;
        ace_addressed_submit(&d, owner, op, x, weights, k, n, t ? &cache : NULL, t ? COL : 0);
        float got[N];
        ace_addressed_wait(&d, got, n);
        for (unsigned j = 0; j < n; ++j) {
            float sum = 0;
            for (unsigned i = 0; i < k; ++i) {
                unsigned ix = op == ACE_QK ? j*N + COL+i : i*N + (t ? COL : 0)+j;
                sum += ace_bf16_to_fp32(x[i])*ace_bf16_to_fp32(rm[ix]);
            }
            assert(!memcmp(&sum, got+j, sizeof(sum)));
        }
    }
    assert(!d.pending && d.submitted == 3 && d.completed == 3);
    ace_addressed_release(&d, &cache);
    ace_addressed_destroy(&d);
    return 0;
}
