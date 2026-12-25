/* One binary, one shared ABI and identical data addresses in both modes.
 * Call the actual M16 Q projection (including bias and activation packing). */
#include "tensor_kernels.h"
#include <stdio.h>
#include <string.h>

enum { M = 16, K = 3584, N = 896 };
extern void wide_tensor_m16_q_proj(const uint16_t *, const uint16_t *, float *,
                                   const uint16_t *, const float *);
static _Alignas(64) uint16_t x[M*K], w[N*K];
static _Alignas(64) float bias[N], y[M*N];
static volatile unsigned char scrub[2 << 20];

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "n") && strcmp(argv[1], "w"))) return 2;
    ace_proj_bias_fn_t kernel = argv[1][0] == 'w' ? wide_tensor_m16_q_proj : tensor_m16_q_proj;
    FILE *f = fopen("q.input", "rb");
    if (!f || fread(x, sizeof x, 1, f) != 1 || fread(w, sizeof w, 1, f) != 1 ||
        fread(bias, sizeof bias, 1, f) != 1 || fgetc(f) != EOF || fclose(f)) return 3;
    memset(y, 0xff, sizeof y);
    ace_scheduler_reset();
    for (size_t i = 0; i < sizeof scrub; i += 64) scrub[i] = (unsigned char)i;
    __asm__ volatile("mfence" ::: "memory");
    ace_m5_work_begin();
    __asm__ volatile("lfence" ::: "memory");
    kernel(x, NULL, y, w, bias);
    __asm__ volatile("mfence" ::: "memory");
    ace_m5_work_end();
    f = fopen(argv[2], "wb");
    if (!f || fwrite(y, sizeof y, 1, f) != 1 || fclose(f)) return 4;
    return 0;
}
