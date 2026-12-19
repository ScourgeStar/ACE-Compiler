/* A single ELF for SDE (--check) and gem5 (--roi). The generated kernel
 * places the two m5 markers around the register-only loop. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*probe_t)(const uint8_t *, const uint16_t *, float *, unsigned, unsigned);
extern void probe1(const uint8_t *, const uint16_t *, float *, unsigned, unsigned);
extern void probe2(const uint8_t *, const uint16_t *, float *, unsigned, unsigned);
extern void probe4(const uint8_t *, const uint16_t *, float *, unsigned, unsigned);
extern void probe8(const uint8_t *, const uint16_t *, float *, unsigned, unsigned);

static _Alignas(64) const uint8_t tilecfg[64] = {2};
static _Alignas(64) uint16_t vectors[9][32];
static _Alignas(64) float output[8][16][16];

static float input(unsigned vector, unsigned idx) {
    /* Each term is an integer of magnitude <= 7. The largest admissible
     * sum is below 2^24, so all BF16 inputs and FP32 sums are exact. */
    return (float)((int)((idx * (vector + 1) + vector * 7) % 15) - 7);
}

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "--check") && strcmp(argv[1], "--roi"))) return 2;
    const unsigned mark = strcmp(argv[1], "--check") != 0;
    char *end;
    unsigned long chains = strtoul(argv[2], &end, 10);
    if (*end) return 2;
    probe_t kernel;
    switch (chains) {
        case 1: kernel = probe1; break;
        case 2: kernel = probe2; break;
        case 4: kernel = probe4; break;
        case 8: kernel = probe8; break;
        default: return 2;
    }
    unsigned long ops = strtoul(argv[3], &end, 10);
    if (*end || !ops || ops % 32 || ops > 131072) return 2;
    for (unsigned v = 0; v <= chains; ++v) {
        for (unsigned i = 0; i < 32; ++i) {
            float value = input(v, i);
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            vectors[v][i] = (uint16_t)(bits >> 16);
        }
    }
    kernel(tilecfg, &vectors[0][0], &output[0][0][0], (unsigned)(ops / 32), mark);
    for (unsigned v = 0; v < chains; ++v) {
        for (unsigned i = 0; i < 16; ++i) {
            for (unsigned j = 0; j < 16; ++j) {
                float pair = input(0, 2*i) * input(v+1, 2*j)
                           + input(0, 2*i+1) * input(v+1, 2*j+1);
                float ref = pair * (float)(ops / chains);
                if (output[v][i][j] != ref) {
                    fprintf(stderr, "tmm%u[%u,%u] got %g expected %g\n",
                            v, i, j, output[v][i][j], ref);
                    return 1;
                }
            }
        }
    }
    printf("{\"chains\":%lu,\"ops\":%lu,\"verified\":%lu,\"max_abs_error\":0}\n",
           chains, ops, chains*256);
    return 0;
}
