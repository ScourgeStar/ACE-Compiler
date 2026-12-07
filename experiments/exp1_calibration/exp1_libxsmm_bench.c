#define _POSIX_C_SOURCE 200809L

#include <libxsmm.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACE_GEM5_ROI
static inline void ace_m5_work_begin(uint64_t workid, uint64_t threadid) {
    register uint64_t rdi __asm__("rdi") = workid;
    register uint64_t rsi __asm__("rsi") = threadid;
    __asm__ __volatile__(".byte 0x0F, 0x04; .word 0x005a" : : "r"(rdi), "r"(rsi) : "memory");
}
static inline void ace_m5_work_end(uint64_t workid, uint64_t threadid) {
    register uint64_t rdi __asm__("rdi") = workid;
    register uint64_t rsi __asm__("rsi") = threadid;
    __asm__ __volatile__(".byte 0x0F, 0x04; .word 0x005b" : : "r"(rdi), "r"(rsi) : "memory");
}
#else
static inline void ace_m5_work_begin(uint64_t workid, uint64_t threadid) { (void)workid; (void)threadid; }
static inline void ace_m5_work_end(uint64_t workid, uint64_t threadid)   { (void)workid; (void)threadid; }
#endif

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", bytes);
        exit(EXIT_FAILURE);
    }
    memset(ptr, 0, bytes);
    return ptr;
}

static volatile uint64_t g_sink = 0;
static void cold_cache_scrub(uint8_t *buf, size_t bytes) {
    uint64_t acc = 0;
    for (size_t i = 0; i < bytes; i += 64) {
        buf[i] = (uint8_t)(buf[i] + 1u);
        acc += buf[i];
    }
    g_sink ^= acc;
}

/*
 * Industry CPU matrix baseline: LIBXSMM 2.0.0 targeting x86 ACE (`LIBXSMM_X86_AVX512_ACE1`).
 * Computes Y[M, N] = A[M, K] * W[N, K]^T in FP32 from BF16 inputs.
 */
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <op_name> <M> <N> <K>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *op_name = argv[1];
    int M = atoi(argv[2]);
    int N = atoi(argv[3]);
    int K = atoi(argv[4]);

    uint16_t *a_mk = (uint16_t *)alloc_aligned64((size_t)M * K * sizeof(uint16_t));
    uint16_t *w_packed = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
    float *c_mn = (float *)alloc_aligned64((size_t)M * N * sizeof(float));
    uint8_t *scrub = (uint8_t *)alloc_aligned64(2u * 1024u * 1024u);

    uint64_t *ap64 = (uint64_t *)a_mk;
    for (size_t i = 0; i < ((size_t)M * K) / 4u; ++i) ap64[i] = 0x3dc0bdc03d803e00ULL;
    uint64_t *wp64 = (uint64_t *)w_packed;
    for (size_t i = 0; i < ((size_t)N * K) / 4u; ++i) wp64[i] = 0x3d40bd403d003d80ULL;

    libxsmm_init();
    libxsmm_set_target_archid(LIBXSMM_X86_AVX512_ACE1);
    const libxsmm_gemm_shape shape = libxsmm_create_gemm_shape(
        N, M, K, N, K, N,
        LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16,
        LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32);
    libxsmm_gemmfunction kernel = libxsmm_dispatch_gemm(
        shape,
        LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_BETA_0,
        LIBXSMM_GEMM_PREFETCH_NONE);
    if (!kernel) {
        fprintf(stderr, "LIBXSMM ACE dispatch failed for M=%d N=%d K=%d\n", M, N, K);
        return EXIT_FAILURE;
    }

    libxsmm_gemm_param params;
    memset(&params, 0, sizeof(params));
    params.a.primary = w_packed;
    params.b.primary = a_mk;
    params.c.primary = c_mn;

    cold_cache_scrub(scrub, 2u * 1024u * 1024u);

    ace_m5_work_begin(0, 0);
    kernel(&params);
    ace_m5_work_end(0, 0);

    printf("[Exp1A-LIBXSMM] op=%s M=%d N=%d K=%d c0=%.6f\n", op_name, M, N, K, c_mn[0]);
    free(a_mk);
    free(w_packed);
    free(c_mn);
    free(scrub);
    return EXIT_SUCCESS;
}
