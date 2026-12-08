#define _POSIX_C_SOURCE 200809L

#include <libxsmm.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"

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
 * Fair outer-tiled LIBXSMM 2.0 ACE1 baseline:
 *   Computes row-major Y[M, N] = A[M, K] * W[N, K]^T via column-major C[N, M] = W * A^T
 *   with BOTH operands VNNI-2 packed (`VNNI_A | VNNI_B | TRANS_B`), outer-blocked across
 *   (M_blk, N_blk, K_blk) matching L2 residency, pre-dispatched outside ROI.
 */
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <op_name> <M> <N> <K> [verify=0|1] [k_blk=512] [n_blk=64]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *op_name = argv[1];
    uint32_t M = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t N = (uint32_t)strtoul(argv[3], NULL, 10);
    uint32_t K = (uint32_t)strtoul(argv[4], NULL, 10);
    int do_verify = (argc >= 6) ? atoi(argv[5]) : 0;
    uint32_t K_blk = (argc >= 7) ? (uint32_t)strtoul(argv[6], NULL, 10) : 512u;
    uint32_t N_blk = (argc >= 8) ? (uint32_t)strtoul(argv[7], NULL, 10) : 64u;

    /* LIBXSMM ACE1 full tiles require multiples of 16 for clean non-masked O3 execution */
    uint32_t M_pad = ((M + 15u) / 16u) * 16u;
    uint32_t M_blk = (M_pad >= 32u) ? 32u : M_pad;
    if (K_blk > K) K_blk = K;
    if (N_blk > N) N_blk = N;
    if ((N % N_blk) != 0u || (K % 2u) != 0u) {
        fprintf(stderr, "Incompatible N=%u N_blk=%u K=%u\n", N, N_blk, K);
        return EXIT_FAILURE;
    }

    uint32_t m_blocks = M_pad / M_blk;
    uint32_t n_blocks = N / N_blk;
    uint32_t k_blocks = (K + K_blk - 1u) / K_blk;

    /* Blocked VNNI buffers:
     *   a_blk_buf[kb][mb]: [K_len/2][M_blk][2] (LIBXSMM B operand with VNNI_B | TRANS_B)
     *   w_blk_buf[kb][nb]: [K_len/2][N_blk][2] (LIBXSMM A operand with VNNI_A)
     */
    uint16_t *a_vnni = (uint16_t *)alloc_aligned64((size_t)M_pad * K * sizeof(uint16_t));
    uint16_t *w_vnni = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
    float    *c_mn   = (float    *)alloc_aligned64((size_t)M_pad * N * sizeof(float));
    uint8_t  *scrub  = (uint8_t  *)alloc_aligned64(2u * 1024u * 1024u);
    uint16_t *a_dense = NULL;
    uint16_t *w_dense = NULL;

    size_t *a_kb_off = (size_t *)calloc(k_blocks, sizeof(size_t));
    size_t *w_kb_off = (size_t *)calloc(k_blocks, sizeof(size_t));
    {
        size_t ao = 0, wo = 0;
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            uint32_t k0 = kb * K_blk;
            uint32_t kl = (k0 + K_blk <= K) ? K_blk : (K - k0);
            a_kb_off[kb] = ao;
            w_kb_off[kb] = wo;
            ao += (size_t)M_pad * kl;
            wo += (size_t)N * kl;
        }
    }

    if (do_verify) {
        a_dense = (uint16_t *)alloc_aligned64((size_t)M_pad * K * sizeof(uint16_t));
        w_dense = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t k = 0; k < K; ++k)
                a_dense[(size_t)m * K + k] = ace_fp32_to_bf16_rne(0.025f * (float)((int)((m * 7u + k * 3u) % 13u) - 6));
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t k = 0; k < K; ++k)
                w_dense[(size_t)n * K + k] = ace_fp32_to_bf16_rne(0.015625f * (float)((int)((n * 5u + k * 11u) % 17u) - 8));

        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            uint32_t k0 = kb * K_blk;
            uint32_t kl = (k0 + K_blk <= K) ? K_blk : (K - k0);
            for (uint32_t mb = 0; mb < m_blocks; ++mb) {
                uint16_t *dst = a_vnni + a_kb_off[kb] + (size_t)mb * M_blk * kl;
                for (uint32_t m = 0; m < M_blk; ++m) {
                    uint32_t gm = mb * M_blk + m;
                    for (uint32_t k = 0; k < kl; ++k) {
                        dst[(size_t)(k / 2u) * (2u * M_blk) + 2u * m + (k & 1u)] =
                            (gm < M) ? a_dense[(size_t)gm * K + k0 + k] : 0;
                    }
                }
            }
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                uint16_t *dst = w_vnni + w_kb_off[kb] + (size_t)nb * N_blk * kl;
                for (uint32_t n = 0; n < N_blk; ++n) {
                    uint32_t gn = nb * N_blk + n;
                    for (uint32_t k = 0; k < kl; ++k) {
                        dst[(size_t)(k / 2u) * (2u * N_blk) + 2u * n + (k & 1u)] =
                            w_dense[(size_t)gn * K + k0 + k];
                    }
                }
            }
        }
    } else {
        uint64_t *ap64 = (uint64_t *)a_vnni;
        for (size_t i = 0; i < ((size_t)M_pad * K) / 4u; ++i)
            ap64[i] = 0x3dc0bdc03d803e00ULL ^ ((uint64_t)(i & 0x3fu));
        uint64_t *wp64 = (uint64_t *)w_vnni;
        for (size_t i = 0; i < ((size_t)N * K) / 4u; ++i)
            wp64[i] = 0x3d40bd403d003d80ULL ^ ((uint64_t)(i & 0x3fu));
    }

    libxsmm_init();
    libxsmm_set_target_archid(LIBXSMM_X86_AVX512_ACE1);

    /* Dispatch kernels for full K_blk (beta=0 and beta=1) and optional tail K_rem */
    uint32_t K_rem = K % K_blk;
    libxsmm_bitfield base_flags = LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_VNNI_B | LIBXSMM_GEMM_FLAG_TRANS_B;
    libxsmm_gemm_shape shp_full = libxsmm_create_gemm_shape(
        (libxsmm_blasint)N_blk, (libxsmm_blasint)M_blk, (libxsmm_blasint)K_blk,
        (libxsmm_blasint)N_blk, (libxsmm_blasint)M_blk, (libxsmm_blasint)N,
        LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16,
        LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32);
    libxsmm_gemmfunction kern_b0 = libxsmm_dispatch_gemm(shp_full, base_flags | LIBXSMM_GEMM_FLAG_BETA_0, LIBXSMM_GEMM_PREFETCH_NONE);
    libxsmm_gemmfunction kern_b1 = libxsmm_dispatch_gemm(shp_full, base_flags, LIBXSMM_GEMM_PREFETCH_NONE);
    libxsmm_gemmfunction kern_rem_b0 = NULL, kern_rem_b1 = NULL;
    if (K_rem > 0u) {
        libxsmm_gemm_shape shp_rem = libxsmm_create_gemm_shape(
            (libxsmm_blasint)N_blk, (libxsmm_blasint)M_blk, (libxsmm_blasint)K_rem,
            (libxsmm_blasint)N_blk, (libxsmm_blasint)M_blk, (libxsmm_blasint)N,
            LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16,
            LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32);
        kern_rem_b0 = libxsmm_dispatch_gemm(shp_rem, base_flags | LIBXSMM_GEMM_FLAG_BETA_0, LIBXSMM_GEMM_PREFETCH_NONE);
        kern_rem_b1 = libxsmm_dispatch_gemm(shp_rem, base_flags, LIBXSMM_GEMM_PREFETCH_NONE);
    }
    if (!kern_b0 || !kern_b1) {
        fprintf(stderr, "LIBXSMM tiled ACE1 dispatch failed for M_blk=%u N_blk=%u K_blk=%u\n", M_blk, N_blk, K_blk);
        return EXIT_FAILURE;
    }

    cold_cache_scrub(scrub, 2u * 1024u * 1024u);

    /* ===================== TIMED ROI START ===================== */
    ace_m5_work_begin(0, 0);

    for (uint32_t mb = 0; mb < m_blocks; ++mb) {
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            uint32_t k0 = kb * K_blk;
            uint32_t kl = (k0 + K_blk <= K) ? K_blk : (K - k0);
            int is_rem = (kl != K_blk);
            libxsmm_gemmfunction fn = is_rem ? (kb == 0u ? kern_rem_b0 : kern_rem_b1)
                                             : (kb == 0u ? kern_b0 : kern_b1);
            const uint16_t *ap = a_vnni + a_kb_off[kb] + (size_t)mb * M_blk * kl;
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                libxsmm_gemm_param p;
                memset(&p, 0, sizeof(p));
                p.a.primary = w_vnni + w_kb_off[kb] + (size_t)nb * N_blk * kl;
                p.b.primary = (void *)ap;
                p.c.primary = c_mn + (size_t)(mb * M_blk) * N + nb * N_blk;
                fn(&p);
            }
        }
    }

    ace_m5_work_end(0, 0);
    /* ====================== TIMED ROI END ====================== */

    float max_diff = 0.0f;
    if (do_verify) {
        uint32_t n_step = (N > 256u) ? (N / 64u) : 1u;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; n += n_step) {
                float acc = 0.0f;
                for (uint32_t kp = 0; kp < K / 2u; ++kp) {
                    const uint16_t *a = a_dense + (size_t)m * K + kp * 2u;
                    const uint16_t *w = w_dense + (size_t)n * K + kp * 2u;
                    acc += ace_bf16_to_fp32(a[0]) * ace_bf16_to_fp32(w[0])
                         + ace_bf16_to_fp32(a[1]) * ace_bf16_to_fp32(w[1]);
                }
                float d = fabsf(c_mn[(size_t)m * N + n] - acc);
                if (!isfinite(c_mn[(size_t)m * N + n]) || d > 1e-4f) {
                    fprintf(stderr, "[Exp1A-LIBXSMM-Tiled] FAIL at (%u,%u): got=%g exp=%g diff=%g\n",
                            m, n, c_mn[(size_t)m * N + n], acc, d);
                    return EXIT_FAILURE;
                }
                if (d > max_diff) max_diff = d;
            }
        }
    }

    printf("[Exp1A-LIBXSMM-Tiled] op=%s M=%u N=%u K=%u blk=%ux%ux%u max_diff=%.8f c0=%.6f\n",
           op_name, M, N, K, M_blk, N_blk, K_blk, max_diff, c_mn[0]);

    free(a_kb_off);
    free(w_kb_off);
    free(a_dense);
    free(w_dense);
    free(a_vnni);
    free(w_vnni);
    free(c_mn);
    free(scrub);
    return EXIT_SUCCESS;
}
