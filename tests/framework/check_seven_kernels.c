/* Projection-only probe. Link to host.c for the ordered pair reference,
 * or to the bundle's model.o for SDE. The input starts at the Q bias in
 * weights.bin. V has a fused BF16 store and only uses C as scratch. */
#include "model_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = ACE_MODEL_CHUNK_M, D = ACE_MODEL_HIDDEN_SIZE,
       H = ACE_MODEL_KV_DIM, F = ACE_MODEL_INTER_SIZE };
_Static_assert(M == 64 && D == 3584 && H == 512 && F == 18944 &&
               ACE_MODEL_NUM_LAYERS == 28 && ACE_MODEL_HAS_QKV_BIAS,
               "expected a 64-row Qwen2.5-7B bundle");

static void check(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "seven kernels: %s failed\n", what);
        exit(EXIT_FAILURE);
    }
}

static void *buffer(size_t bytes) {
    void *p = aligned_alloc(64, bytes);
    check(p != NULL, "aligned_alloc");
    return p;
}

static void bias(FILE *f, float *b, int n) {
    for (int j = 0; j < n; ++j) {
        uint16_t word;
        check(fread(&word, sizeof(word), 1, f) == 1, "read bias");
        b[j] = ace_bf16_to_fp32(word);
    }
}

static float sample(void) {
    static uint32_t state = 1;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return ((int)(state >> 24) - 128) / 128.0f;
}

int main(int argc, char **argv) {
    check(argc == 4, "arguments: weights.bin bias-byte-offset output.bin");
    FILE *f = fopen(argv[1], "rb"), *out = fopen(argv[3], "wb");
    check(f && out && !fseek(f, strtol(argv[2], NULL, 10), SEEK_SET), "open/seek");
    float *q = buffer(D * sizeof(float)), *k = buffer(H * sizeof(float));
    float *v = buffer(H * sizeof(float));
    bias(f, q, D);
    bias(f, k, H);
    bias(f, v, H);

    uint16_t *x = buffer(M * F * sizeof(*x)), *panel = buffer(M * H * sizeof(*panel));
    float *res = buffer(M * D * sizeof(*res)), *y = buffer(M * F * sizeof(*y));
    for (int i = 0; i < M * F; ++i) x[i] = ace_fp32_to_bf16_rne(sample());
    for (int i = 0; i < M * D; ++i) res[i] = sample();
    memset(panel, 0xff, M * H * sizeof(*panel));
    uint16_t *rm = buffer(D * F * sizeof(*rm));
#ifdef ACE_HOST_REFERENCE
    extern unsigned ace_host_rows;
    ace_host_rows = M;
    uint16_t *w = rm;
#else
    uint16_t *w = buffer(D * F * sizeof(*w));
#endif
    const int widths[] = {D, H, H, D, F, F, D};
    for (int op = 0; op < 7; ++op) {
        int in = op == 6 ? F : D, n = widths[op];
        size_t words = (size_t)in * n;
        check(fread(rm, sizeof(*rm), words, f) == words, "read matrix");
#ifndef ACE_HOST_REFERENCE
        ace_pack_weight_rm_to_vnni2(rm, w, in, n, 2);
#endif
        memset(y, 0xff, M * n * sizeof(*y));
        switch (op) {
        case 0: model_q_proj(x, x, y, w, q); break;
        case 1: model_k_proj(x, x, y, w, k); break;
        case 2: model_v_proj(x, x, y, w, v, panel); break;
        case 3: model_o_proj(x, x, y, w, res); break;
        case 4: model_gate_proj(x, x, y, w); break;
        case 5: model_up_proj(x, x, y, w); break;
        case 6: model_down_proj(x, x, y, w, res); break;
        }
        /* Keep the host V result in logical FP32 order so Python can
         * check both RNE conversion and physical indexing independently. */
#ifndef ACE_HOST_REFERENCE
        if (op == 2)
            check(fwrite(panel, sizeof(*panel), M * H, out) == M * H, "write V");
        else
#endif
            check(fwrite(y, sizeof(*y), M * n, out) == (size_t)M * n, "write FP32");
    }
    check(!fclose(out), "flush");
    fclose(f);
#ifndef ACE_HOST_REFERENCE
    free(w);
#endif
    free(rm);
    free(x);
    free(panel);
    free(res);
    free(y);
    free(q);
    free(k);
    free(v);
    return 0;
}
