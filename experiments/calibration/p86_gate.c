/* One non-PIE guest for both M16 Gate kernels, with shared input and output addresses. */
#include "tensor_kernels.h"
#include <stdio.h>
#include <string.h>

enum { M = 16, K = 3584, N = 2368 };
extern void single_tensor_m16_gate_proj(const uint16_t *, const uint16_t *, float *,
                                        const uint16_t *);
static _Alignas(64) uint16_t x[M*K], w[N*K];
static _Alignas(64) float y[M*N];
static volatile unsigned char scrub[2 << 20];

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "b") && strcmp(argv[1], "s")) ||
        (strcmp(argv[2], "sde") && strcmp(argv[2], "roi"))) return 2;
    int timed = argv[2][0] == 'r';
    ace_proj_nobias_fn_t kernel = argv[1][0] == 's' ? single_tensor_m16_gate_proj
                                                    : tensor_m16_gate_proj;
    FILE *f = fopen("gate.input", "rb");
    if (!f || fread(x, sizeof x, 1, f) != 1 || fread(w, sizeof w, 1, f) != 1 ||
        fgetc(f) != EOF || fclose(f)) return 3;
    memset(y, 0xff, sizeof y);
    ace_scheduler_reset();
    for (size_t i = 0; i < sizeof scrub; i += 64) scrub[i] = (unsigned char)i;
    __asm__ volatile("mfence" ::: "memory");
    if (timed) ace_m5_work_begin();
    __asm__ volatile("lfence" ::: "memory");
    kernel(x, NULL, y, w);
    __asm__ volatile("mfence" ::: "memory");
    if (timed) ace_m5_work_end();
    const ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    if (ctx->observed_flops != 2ULL*M*N*K || ctx->pim_submit_callbacks) return 4;
    f = fopen(argv[3], "wb");
    if (!f || fwrite(y, sizeof y, 1, f) != 1 || fclose(f)) return 5;
    return 0;
}
