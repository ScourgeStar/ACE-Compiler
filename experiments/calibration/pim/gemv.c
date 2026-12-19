/* One addressed GEMV per gem5 SE guest. Model weights are synthetic. */
#include "ace/Runtime/ace_addressed_pim.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_WIDTH = 18944, WINDOW = 256 << 20 };
static uint16_t x[MAX_WIDTH];
static float output[MAX_WIDTH];
static int expected[MAX_WIDTH];

static int value(unsigned seed) {
    static const int table[4] = {-2, 1, -1, 2};
    return table[(seed ^ (seed >> 3) ^ (seed >> 7)) & 3];
}

static uint16_t bf16(int v) {
    return (v < 0 ? 0x8000u : 0u) | (abs(v) == 1 ? 0x3f80u : 0x4000u);
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    unsigned k = (unsigned)strtoul(argv[1], NULL, 10);
    unsigned n = (unsigned)strtoul(argv[2], NULL, 10);
    size_t offset = strtoul(argv[3], NULL, 10);
    if (k < 8 || n < 64 || k > MAX_WIDTH || n > MAX_WIDTH ||
        (offset % 64) || offset > WINDOW - (size_t)k * n * 2) return 2;

    ace_pim_device_t dev;
    ace_addressed_init_window(&dev, 12, k > n ? k : n, WINDOW);
    if (offset <= dev.used) return 3;
    ace_addressed_alloc(&dev, offset - dev.used);
    uint16_t *w = ace_addressed_alloc(&dev, (size_t)k * n * 2);
    if ((unsigned char *)w - dev.base != (ptrdiff_t)offset) return 4;
    for (unsigned i = 0; i < k; ++i)
        x[i] = bf16(value(i + 2));
    /* Each run starts with a fresh, zero-filled SE mapping. Touch all
     * columns in the first/last and six interior rows of large matrices.
     * Hardware service and numeric evaluation still visit every BF16. */
    unsigned rows = k <= 128 ? k : 8;
    for (unsigned r = 0; r < rows; ++r) {
        unsigned i = r * (k - 1) / (rows - 1);
        for (unsigned j = 0; j < n; ++j) {
            int v = value(13*i + j*5 + 3);
            w[(size_t)i*n + j] = bf16(v);
            expected[j] += value(i + 2)*v;
        }
    }
    __asm__ __volatile__("mfence" ::: "memory");
    ace_m5_work_begin();
    uint64_t start = ace_hw_cur_tick();
    ace_addressed_submit(&dev, 1, ACE_GEMV, x, w, k, n, NULL, 0);
    uint64_t posted = ace_hw_cur_tick();
    ace_addressed_wait(&dev, output, n);
    uint64_t returned = ace_hw_cur_tick();
    ace_m5_work_end();
    uint64_t ready = ace_pim_get_done_tick();

    if (dev.submitted != 1 || dev.completed != 1 || !ready) return 5;
    unsigned nonzero = 0;
    for (unsigned j = 0; j < n; ++j) {
        if (output[j] != expected[j]) {
            fprintf(stderr, "Column %u received %g, expected %d\n", j, output[j], expected[j]);
            return 6;
        }
        nonzero += expected[j] != 0;
    }
    if (!nonzero) return 7;
    ace_addressed_destroy(&dev);
    printf("ACE_RUN_JSON {\"k\":%u,\"n\":%u,\"offset\":%zu,\"active_rows\":%u,"
           "\"nonzero_outputs\":%u,\"checked_outputs\":%u,\"start\":%" PRIu64
           ",\"posted\":%" PRIu64 ",\"ready\":%" PRIu64 ",\"returned\":%" PRIu64 "}\n",
           k, n, offset, rows, nonzero, n, start, posted, ready, returned);
    return 0;
}
