/* MLIR K projection and LIBXSMM ACE1 AOT matmuls. All weights come
 * prepacked. Only the "prep" control also prepacks the input outside ROI. */
#include "model_kernels.h"
#include <libxsmm.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = 64, N = 512, K = 3584, MB = 32, NB = 64 };
_Static_assert(ACE_MODEL_CHUNK_M == M && ACE_MODEL_KV_DIM == N &&
               ACE_MODEL_HIDDEN_SIZE == K && !ACE_MODEL_HAS_QKV_BIAS,
               "expected bias-free K projection geometry");

extern void xsmm_tile(const libxsmm_gemm_param *p);
extern void xsmm_dense(const libxsmm_gemm_param *p);
static _Alignas(64) uint16_t x[M][K], w[N*K], packed[M*K];
static _Alignas(64) float y[M][N];
static volatile unsigned char scrub[2 << 20];

static void pack_block(int m) {
    for (int k = 0; k < K; k += 2)
        for (int i = 0; i < MB; ++i)
            memcpy(&packed[m*K+k*MB+2*i], &x[m+i][k], 4);
}

static void xsmm_projection(int pack, int prep) {
    for (int m = 0; m < M; m += MB) {
        if (pack) pack_block(m);
        for (int n = 0; n < N; n += NB) {
            libxsmm_gemm_param p = {0};
            p.a.primary = w+n*K;
            p.b.primary = pack || prep ? &packed[m*K] : x[m];
            p.c.primary = &y[m][n];
            if (pack || prep) xsmm_tile(&p);
            else xsmm_dense(&p);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int compiler = strcmp(argv[1], "mlir") == 0;
    int pack = strcmp(argv[1], "pack") == 0;
    int prep = strcmp(argv[1], "prep") == 0;
    if (!compiler && !pack && !prep && strcmp(argv[1], "xsmm")) return 2;
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(x, sizeof(x), 1, f) != 1 || fread(w, sizeof(w), 1, f) != 1 ||
        fgetc(f) != EOF || fclose(f)) return 3;
    memset(y, 0xff, sizeof(y));
    memset(packed, 0, sizeof(packed));
    if (prep)
        for (int m = 0; m < M; m += MB) pack_block(m);
    for (size_t i = 0; i < sizeof(scrub); i += 64) scrub[i] = (unsigned char)i;
    __asm__ volatile("mfence" ::: "memory");
    ace_m5_work_begin();
    __asm__ volatile("lfence" ::: "memory");
    if (compiler)
        model_k_proj(&x[0][0], &x[0][0], &y[0][0], w);
    else
        xsmm_projection(pack, prep);
    __asm__ volatile("mfence" ::: "memory");
    ace_m5_work_end();
    f = fopen(argv[3], "wb");
    if (!f || fwrite(y, sizeof(y), 1, f) != 1 || fclose(f)) return 4;
    return 0;
}
