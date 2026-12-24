/* Direct AVX attention check. Compare both stores with an ordered scalar
 * calculation on logical row-major keys, independently packed for the DUT. */
#include "ace/Runtime/ace_hetero_runtime.h"
#include "ace/Runtime/ace_addressed_pim.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float sample(size_t i) {
    unsigned x = (unsigned)i * 2654435761u + 4297u;
    return ((float)((x ^ (x >> 17)) % 101) - 50.0f) * 0.017f;
}

static void check(int dh, int hq, int hk, int pos, int rows, int reorder) {
    int stride = (pos + rows + 1) & ~1, w = hk*dh;
    assert(!(w % 32) && hq % hk == 0 && rows <= 64);
    size_t n = (size_t)rows * hq * dh;
    float *q = malloc(n*sizeof(float)), *actual = malloc(n*sizeof(float));
    float *scores = malloc(stride*sizeof(float));
    uint16_t *b = malloc(n*sizeof(uint16_t));
    uint16_t *key = calloc(stride*w, sizeof(uint16_t)), *value = calloc(stride*w, sizeof(uint16_t));
    assert(q && actual && b && key && value && scores);
    for (size_t i = 0; i < n; ++i) {
        q[i] = sample(i+919);
        actual[i] = NAN;
        b[i] = 0xffff;
    }
    for (int t = 0; t < pos+rows; ++t)
        for (int j = 0; j < w; ++j) {
            size_t ix = ace_panel32_index(stride, t, j);
            key[ix] = ace_fp32_to_bf16_rne(sample(t*w+j));
            value[ix] = ace_fp32_to_bf16_rne(sample(t*w+j+307));
        }
    float scale = 1.0f/sqrtf((float)dh);
    int order[64];
    for (int i = 0; i < rows; ++i)
        order[i] = i%2 ? rows-1-i/2 : i/2;
    int ok = ace_slice_causal_attn_avx10(q, key, value, stride, actual, b, pos,
                                          reorder ? order : NULL, rows, hq, hk, dh, scale);
    if (dh % 16 || dh > 256 || pos+rows > 16384) {
        assert(!ok && isnan(actual[0]) && b[0] == 0xffff);
    } else {
        assert(ok);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < hq; ++h) {
                int first = (r*hq+h)*dh, col = h/(hq/hk)*dh;
                float peak = -INFINITY, denom = 0;
                for (int t = 0; t <= pos+r; ++t) {
                    float dot = 0;
                    for (int j = 0; j < dh; ++j) {
                        float k = ace_bf16_to_fp32(ace_fp32_to_bf16_rne(sample(t*w+col+j)));
                        dot += q[first+j]*k;
                    }
                    scores[t] = dot*scale;
                    if (scores[t] > peak) peak = scores[t];
                }
                for (int t = 0; t <= pos+r; ++t) {
                    scores[t] = expf(scores[t]-peak);
                    denom += scores[t];
                }
                float inv = 1.0f/denom;
                for (int j = 0; j < dh; ++j) {
                    float sum = 0;
                    for (int t = 0; t <= pos+r; ++t) {
                        float v = ace_bf16_to_fp32(ace_fp32_to_bf16_rne(sample(t*w+col+j+307)));
                        sum += (scores[t]*inv)*v;
                    }
                    assert(!memcmp(&sum, actual+first+j, sizeof(float)));
                    assert(ace_fp32_to_bf16_rne(sum) == b[first+j]);
                }
            }
        }
    }
    printf("dh=%d heads=%d/%d pos=%d rows=%d %s\n", dh, hq, hk, pos, rows,
           ok ? "FP32 and BF16 exact" : "fallback");
    free(q); free(actual); free(scores); free(b); free(key); free(value);
}

int main(void) {
    check(16, 4, 2, 0, 17, 0);
    check(32, 8, 4, 3, 31, 1);
    check(48, 8, 2, 15, 5, 0);
    check(64, 4, 1, 64, 19, 1);
    check(128, 7, 1, 512, 17, 1);
    check(128, 7, 1, 960, 17, 0);
    check(32, 2, 1, 1024, 17, 0);
    check(256, 2, 1, 5, 3, 0);
    check(32, 1, 1, 8191, 1, 0);
    check(32, 1, 1, 8192, 1, 0);
    check(32, 1, 1, 16383, 1, 0);
    check(32, 1, 1, 16382, 2, 0);
    check(24, 8, 4, 0, 5, 0);
    check(288, 1, 1, 3, 2, 0);
    check(32, 1, 1, 16384, 1, 0);
    check(32, 1, 1, 16383, 2, 0);
    return 0;
}
