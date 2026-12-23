/* Standalone scalar oracle. Compile without AVX and link the production
 * vector object so compiler flags and rounding agree with deployment. */
#include "ace/Runtime/ace_hetero_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_ROWS = 32768 };
static float sc[MAX_ROWS], scratch[MAX_ROWS], reference[MAX_ROWS];
static uint16_t out[MAX_ROWS];

static void check(unsigned n, float scale) {
    float peak = -INFINITY;
    for (unsigned t = 0; t < n; ++t) {
        reference[t] = sc[t] * scale;
        if (reference[t] > peak) peak = reference[t];
    }
    float total = 0;
    for (unsigned t = 0; t < n; ++t) {
        reference[t] = expf(reference[t] - peak);
        total += reference[t];
    }
    float inv = 1.0f / total;
    ace_decode_softmax_bf16_avx10(sc, scratch, out, n, scale);
    for (unsigned t = 0; t < n; ++t) {
        uint16_t expected = ace_fp32_to_bf16_rne(reference[t] * inv);
        if (out[t] != expected) {
            fprintf(stderr, "softmax n=%u index=%u out=%04x expected=%04x\n",
                    n, t, out[t], expected);
            exit(1);
        }
    }
}

int main(void) {
    /* Previously the final BF16 probability was 0x3bd9 instead of 0x3bd8.
     * Individually tiny exponential errors accumulated in the denominator. */
    for (unsigned t = 1; t < 2047; ++t) sc[t] = -29.622272491455078f;
    sc[2047] = -0.010408611968159676f;
    check(2048, 1.0f / sqrtf(128.0f));
    if (out[2047] != 0x3bd8) return 2;

    /* VCVTNEPS2BF16 flushes nonzero FP32 subnormal input to zero. */
    for (unsigned t = 1; t < 33; ++t) sc[t] = t % 2 ? -88.0f : -128.0f;
    check(33, 1.0f);
    if (out[1] == 0 || out[2] != 0) return 3;

    const unsigned lengths[] = {1, 15, 16, 17, 31, 32, 33, 127, 128, 129,
                                255, 256, 257, 1024, 2047, 2048, 2049, 4096, MAX_ROWS};
    uint32_t rng = 42;
    for (unsigned i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        unsigned n = lengths[i];
        for (unsigned j = 0; j < 4; ++j) {
            for (unsigned t = 0; t < n; ++t) {
                rng = 1664525u * rng + 1013904223u;
                sc[t] = ((int)(rng >> 16) - 32768) * (j == 3 ? 0.03125f : 0.001f);
            }
            check(n, 1.0f / sqrtf((float)(16u << j)));
        }
    }
    puts("softmax: 78 rows bitwise equal to scalar BF16");
    return 0;
}
