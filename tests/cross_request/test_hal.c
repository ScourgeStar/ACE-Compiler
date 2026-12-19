/* Host fallback fixture. Run via test_hal.py so every abort is checked in
 * a separate process. No gem5, MLIR, model weights or ACE hardware needed. */
#include "ace/Runtime/ace_addressed_pim.h"

#include <assert.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

/* Avoid launching a system crash reporter for expected HAL failures. */
static void on_abort(int sig) {
    _Exit(128 + sig);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *test = argv[1];
    if (signal(SIGABRT, on_abort) == SIG_ERR) return 2;
    const uint64_t first = (1ULL << 32) | 1, next = (2ULL << 32) | 1;
    ace_pim_device_t d;
    ace_addressed_init(&d, 12, 16);
    const size_t bytes = 4 * 64 * sizeof(uint16_t);
    ace_pim_cache_t p = {.stride = 4, .width = 64};
    p.k = ace_addressed_alloc(&d, bytes);
    p.v = ace_addressed_alloc(&d, bytes);
    memset(p.k, 0, bytes);
    memset(p.v, 0, bytes);

    /* Packed offsets for logical rows 0..2, columns 31..33. Use an independent
     * fixture that crosses both a 32-column panel and an odd row boundary. */
    const unsigned offsets[] = {62, 128, 130, 63, 129, 131, 126, 192, 194};
    const float keys[] = {1, 2, 3, 4, 5, 6, -1, 0, 2};
    const float values[] = {4, 0, 1, 8, 2, 2, -4, 4, 3};
    for (unsigned i = 0; i < 9; ++i) {
        p.k[offsets[i]] = ace_fp32_to_bf16_rne(keys[i]);
        p.v[offsets[i]] = ace_fp32_to_bf16_rne(values[i]);
    }
    const uint16_t q[] = {0x3f00, 0x3f80, 0xc000}; /* 0.5, 1, -2 */
    const uint16_t prob[] = {0x3e80, 0x3e80, 0x3f00}; /* 0.25, 0.25, 0.5 */
    float y[3];
    if (!strcmp(test, "overlap")) p.v = p.k;
    if (!strcmp(test, "bad-kv-offset")) ++p.v;
    ace_addressed_publish(&d, &p, first, 2);
    if (!strcmp(test, "shrink")) ace_addressed_publish(&d, &p, first, 1);
    if (!strcmp(test, "over-capacity")) ace_addressed_publish(&d, &p, first, 5);
    if (!strcmp(test, "owner-change")) ace_addressed_publish(&d, &p, next, 3);
    ace_addressed_publish(&d, &p, first, 3);
    if (!strcmp(test, "bad-weight-offset"))
        ace_addressed_submit(&d, first, ACE_GEMV, q, p.v + 255, 3, 3, NULL, 0);
    if (!strcmp(test, "bad-column"))
        ace_addressed_submit(&d, first, ACE_QK, q, p.k, 3, 3, &p, 62);
    if (!strcmp(test, "qk-length"))
        ace_addressed_submit(&d, first, ACE_QK, q, p.k, 3, 2, &p, 31);
    if (!strcmp(test, "pv-length"))
        ace_addressed_submit(&d, first, ACE_PV, prob, p.v, 2, 3, &p, 31);

    ace_addressed_submit(&d, first, ACE_QK, q, p.k, 3, 3, &p, 31);
    if (!strcmp(test, "busy-release")) ace_addressed_release(&d, &p);
    if (!strcmp(test, "wait-length")) ace_addressed_wait(&d, y, 2);
    ace_addressed_wait(&d, y, 3);
    assert(y[0] == -3.5f && y[1] == -5.0f && y[2] == -4.5f);
    ace_addressed_submit(&d, first, ACE_PV, prob, p.v, 3, 3, &p, 31);
    ace_addressed_wait(&d, y, 3);
    assert(y[0] == 1.0f && y[1] == 2.5f && y[2] == 2.25f);
    ace_addressed_release(&d, &p);
    assert(!p.owner && !p.rows && !d.pending);

    /* Same storage and layer, different request generation and shorter prefix. */
    p.k[offsets[0]] = ace_fp32_to_bf16_rne(5.0f);
    ace_addressed_publish(&d, &p, next, 1);
    uint64_t owner = !strcmp(test, "stale-owner") ? first : next;
    ace_addressed_submit(&d, owner, ACE_QK, q, p.k, 3, 1, &p, 31);
    ace_addressed_wait(&d, y, 1);
    assert(y[0] == -1.5f && d.submitted == 3 && d.completed == 3);
    ace_addressed_release(&d, &p);
    ace_addressed_destroy(&d);
    return 0;
}
