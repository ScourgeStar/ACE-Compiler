#define _POSIX_C_SOURCE 200809L

#include <libxsmm.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"

/* AOT-exported LIBXSMM 2.0.0 ACE1 (`export_gemm ace1`) VNNI_A|VNNI_B|TRANS_B microkernels:
 *   C_col[N_blk=64, M_blk] = W_vnni[64, K_blk=512] * A_vnni[M_blk, 512]^T, ldc = 512.
 *   Note: column-major C[N, M] is byte-identical to row-major Y[M, N].
 */
extern void xsmm_ace1_n64_m16_k512_b0(const libxsmm_gemm_param *p);
extern void xsmm_ace1_n64_m16_k512_b1(const libxsmm_gemm_param *p);
extern void xsmm_ace1_n64_m32_k512_b0(const libxsmm_gemm_param *p);
extern void xsmm_ace1_n64_m32_k512_b1(const libxsmm_gemm_param *p);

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

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <op_name> <M=16|32|64> <N=512> <K=512|1024|3584> [verify=0|1]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *op_name = argv[1];
    uint32_t M = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t N = (uint32_t)strtoul(argv[3], NULL, 10);
    uint32_t K = (uint32_t)strtoul(argv[4], NULL, 10);
    int do_verify = (argc >= 6) ? atoi(argv[5]) : 0;

    const uint32_t N_blk = 64u;
    const uint32_t K_blk = 512u;
    const uint32_t M_blk = (M >= 32u) ? 32u : 16u;
    if (N != 512u || (K % K_blk) != 0u || (M % M_blk) != 0u) {
        fprintf(stderr, "AOT LIBXSMM expects N=512, K%%512==0, M%%M_blk==0\n");
        return EXIT_FAILURE;
    }

    uint32_t m_blocks = M / M_blk;
    uint32_t n_blocks = N / N_blk;
    uint32_t k_blocks = K / K_blk;

    uint16_t *a_vnni = (uint16_t *)alloc_aligned64((size_t)M * K * sizeof(uint16_t));
    uint16_t *w_vnni = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
    float    *c_mn   = (float    *)alloc_aligned64((size_t)M * N * sizeof(float));
    uint8_t  *scrub  = (uint8_t  *)alloc_aligned64(2u * 1024u * 1024u);
    uint16_t *a_dense = NULL;
    uint16_t *w_dense = NULL;

    if (do_verify) {
        a_dense = (uint16_t *)alloc_aligned64((size_t)M * K * sizeof(uint16_t));
        w_dense = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t k = 0; k < K; ++k)
                a_dense[(size_t)m * K + k] = ace_fp32_to_bf16_rne(0.025f * (float)((int)((m * 7u + k * 3u) % 13u) - 6));
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t k = 0; k < K; ++k)
                w_dense[(size_t)n * K + k] = ace_fp32_to_bf16_rne(0.015625f * (float)((int)((n * 5u + k * 11u) % 17u) - 8));

        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            uint32_t k0 = kb * K_blk;
            for (uint32_t mb = 0; mb < m_blocks; ++mb) {
                uint16_t *dst = a_vnni + ((size_t)kb * m_blocks + mb) * M_blk * K_blk;
                for (uint32_t m = 0; m < M_blk; ++m)
                    for (uint32_t k = 0; k < K_blk; ++k)
                        dst[(size_t)(k / 2u) * (2u * M_blk) + 2u * m + (k & 1u)] =
                            a_dense[(size_t)(mb * M_blk + m) * K + k0 + k];
            }
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                uint16_t *dst = w_vnni + ((size_t)kb * n_blocks + nb) * N_blk * K_blk;
                for (uint32_t n = 0; n < N_blk; ++n)
                    for (uint32_t k = 0; k < K_blk; ++k)
                        dst[(size_t)(k / 2u) * (2u * N_blk) + 2u * n + (k & 1u)] =
                            w_dense[(size_t)(nb * N_blk + n) * K + k0 + k];
            }
        }
    } else {
        uint64_t *ap64 = (uint64_t *)a_vnni;
        for (size_t i = 0; i < ((size_t)M * K) / 4u; ++i)
            ap64[i] = 0x3dc0bdc03d803e00ULL ^ ((uint64_t)(i & 0x3fu));
        uint64_t *wp64 = (uint64_t *)w_vnni;
        for (size_t i = 0; i < ((size_t)N * K) / 4u; ++i)
            wp64[i] = 0x3d40bd403d003d80ULL ^ ((uint64_t)(i & 0x3fu));
    }

    typedef void (*xsmm_fn_t)(const libxsmm_gemm_param *);
    xsmm_fn_t fn_b0 = (M_blk == 32u) ? xsmm_ace1_n64_m32_k512_b0 : xsmm_ace1_n64_m16_k512_b0;
    xsmm_fn_t fn_b1 = (M_blk == 32u) ? xsmm_ace1_n64_m32_k512_b1 : xsmm_ace1_n64_m16_k512_b1;

    cold_cache_scrub(scrub, 2u * 1024u * 1024u);

    /* ===================== TIMED ROI START ===================== */
    ace_m5_work_begin(0, 0);

    for (uint32_t mb = 0; mb < m_blocks; ++mb) {
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            xsmm_fn_t fn = (kb == 0u) ? fn_b0 : fn_b1;
            const uint16_t *ap = a_vnni + ((size_t)kb * m_blocks + mb) * M_blk * K_blk;
            for (uint32_t nb = 0; nb < n_blocks; ++nb) {
                libxsmm_gemm_param p;
                memset(&p, 0, sizeof(p));
                p.a.primary = w_vnni + ((size_t)kb * n_blocks + nb) * N_blk * K_blk;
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
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; n += 8u) {
                float acc = 0.0f;
                for (uint32_t kp = 0; kp < K / 2u; ++kp) {
                    const uint16_t *a = a_dense + (size_t)m * K + kp * 2u;
                    const uint16_t *w = w_dense + (size_t)n * K + kp * 2u;
                    acc += ace_bf16_to_fp32(a[0]) * ace_bf16_to_fp32(w[0])
                         + ace_bf16_to_fp32(a[1]) * ace_bf16_to_fp32(w[1]);
                }
                float d = fabsf(c_mn[(size_t)m * N + n] - acc);
                if (!isfinite(c_mn[(size_t)m * N + n]) || d > 1e-4f) {
                    fprintf(stderr, "[Exp1A-LIBXSMM-AOT] FAIL (%u,%u): got=%g exp=%g diff=%g\n",
                            m, n, c_mn[(size_t)m * N + n], acc, d);
                    return EXIT_FAILURE;
                }
                if (d > max_diff) max_diff = d;
            }
        }
    }

    printf("[Exp1A-LIBXSMM-AOT] op=%s M=%u N=%u K=%u blk=%ux%ux%u max_diff=%.8f c0=%.6f\n",
           op_name, M, N, K, M_blk, N_blk, K_blk, max_diff, c_mn[0]);

    free(a_dense); free(w_dense);
    free(a_vnni); free(w_vnni); free(c_mn); free(scrub);
    return EXIT_SUCCESS;
}
