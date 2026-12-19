/* One 8-byte read per 64-byte line, with and without an address dependency. */
#include "ace/Runtime/ace_hetero_runtime.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { LINES = 65536, STRIDE = 8 };
#include "rings.inc"

/* The multiplier is 1 mod 4, increment odd. The LCG visits every line
 * exactly once for any power-of-two number of lines. */
static uint64_t walk(const volatile uint64_t *data, unsigned n, int dependent) {
    uint64_t sum = 0;
    if (dependent) {
        uint64_t addr = 0;
        for (unsigned i = 0; i < n; ++i) {
            addr = data[addr];
            sum += addr;
        }
        if (addr) return UINT64_MAX;
    } else {
        uint64_t part[8] = {0};
        for (unsigned i = 0; i < n; i += 8)
            for (unsigned j = 0; j < 8; ++j)
                part[j] += data[(i + j) * STRIDE];
        for (unsigned j = 0; j < 8; ++j) sum += part[j];
    }
    return sum;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "stream") && strcmp(argv[1], "chase"))) return 1;
    int dependent = !strcmp(argv[1], "chase");
    unsigned n = (unsigned)strtoul(argv[2], NULL, 10);
    const volatile uint64_t *data;
    switch (n) {
        case 256: data = ring256; break;
        case 4096: data = ring4096; break;
        case LINES: data = ring65536; break;
        default: return 1;
    }
    uint64_t expected = (uint64_t)n * (n-1) / 2 * STRIDE;
    /* Read-only ELF data avoids any dirty initialization lines. */
    if (walk(data, n, dependent) != expected) return 2;
    uint64_t sum = 0;
    ace_m5_work_begin();
    for (unsigned i = 0; i < LINES / n; ++i)
        sum += walk(data, n, dependent);
    ace_m5_work_end();
    if (sum != expected * (LINES/n)) return 3;
    printf("ACE_RUN_JSON {\"sum\":%" PRIu64 ",\"reads\":%u}\n", sum, LINES);
    return 0;
}
