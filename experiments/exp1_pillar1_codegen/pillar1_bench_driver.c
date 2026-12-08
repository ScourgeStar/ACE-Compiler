#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACE_GEM5_ROI
static inline void gem5_m5_work_begin(void) {
    uint64_t workid = 0, threadid = 0;
    __asm__ __volatile__(".word 0x040f; .word 0x005a"
                         :
                         : "D"(workid), "S"(threadid)
                         : "memory");
}
static inline void gem5_m5_work_end(void) {
    uint64_t workid = 0, threadid = 0;
    __asm__ __volatile__(".word 0x040f; .word 0x005b"
                         :
                         : "D"(workid), "S"(threadid)
                         : "memory");
}
#else
static inline void gem5_m5_work_begin(void) {}
static inline void gem5_m5_work_end(void) {}
#endif

// Runtime hooks referenced by LowerACEToLLVM
void ace_runtime_kv_publish(void *kv_ptr, int32_t layer_id, int32_t head_begin,
                            int32_t head_count, int32_t tok_begin,
                            int32_t tok_count, int32_t layout_kind) {
    (void)kv_ptr; (void)layer_id; (void)head_begin; (void)head_count;
    (void)tok_begin; (void)tok_count; (void)layout_kind;
}

void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                       int64_t rd_bytes, int64_t wr_bytes,
                                       int64_t kv_bytes, int32_t ch_mask,
                                       int32_t preemptible, int32_t overlap_ok) {
    (void)chunk_id; (void)flops; (void)rd_bytes; (void)wr_bytes;
    (void)kv_bytes; (void)ch_mask; (void)preemptible; (void)overlap_ok;
}

void ace_runtime_submit_ddr_pim_gemv(void *x, void *w, void *y,
                                     int32_t m, int32_t n, int32_t k,
                                     int32_t part, int32_t ch_mask) {
    (void)x; (void)w; (void)y; (void)m; (void)n; (void)k; (void)part; (void)ch_mask;
}

// MLIR-compiled ACEv1 functions (bare-ptr C ABI)
extern void qwen_kv_serving_bf16(const uint16_t *A, const uint16_t *B_unused,
                                 float *C, const uint16_t *W_vnni, uint16_t *KV_pim);
extern void qwen_dynpack_gemm(const uint16_t *A, const uint16_t *W_nk, float *C);
extern void qwen_linear_unfused(const uint16_t *A, const uint16_t *B_unused,
                                float *C, const uint16_t *W_vnni);
extern void qwen_linear_bias_res_bf16(const uint16_t *A, const uint16_t *B_unused,
                                      float *C, const uint16_t *W_vnni,
                                      const float *Bias, const float *Res,
                                      uint16_t *Out_bf16);
extern void qwen_linear_bias_res_relu(const uint16_t *A, const uint16_t *B_unused,
                                      float *C, const uint16_t *W_vnni,
                                      const float *Bias, const float *Res);

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t exp = (bits >> 23) & 0xffu;
    if (exp == 0) return (uint16_t)((bits >> 16) & 0x8000u);
    if (exp == 0xffu) return (uint16_t)((bits >> 16) | ((bits & 0x7fffffu) ? 0x40u : 0u));
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7fffu + lsb) >> 16);
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void *aligned64_alloc(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (bytes + 63) & ~(size_t)63) != 0) {
        fprintf(stderr, "alloc failed\n");
        exit(1);
    }
    memset(p, 0, (bytes + 63) & ~(size_t)63);
    return p;
}

static void pack_w_nk_to_vnni2(const uint16_t *W_nk, uint16_t *W_vnni,
                               int N, int K, int nTile) {
    int nPanels = N / nTile;
    int nbBlocks = nTile / 16;
    int totalKPairs = K / 2;
    for (int np = 0; np < nPanels; ++np) {
        for (int kp = 0; kp < totalKPairs; ++kp) {
            for (int nb = 0; nb < nbBlocks; ++nb) {
                size_t dst_base = ((((size_t)np * totalKPairs + kp) * nbBlocks) + nb) * 32;
                for (int r = 0; r < 16; ++r) {
                    int n = np * nTile + nb * 16 + r;
                    W_vnni[dst_base + 2 * r + 0] = W_nk[(size_t)n * K + 2 * kp + 0];
                    W_vnni[dst_base + 2 * r + 1] = W_nk[(size_t)n * K + 2 * kp + 1];
                }
            }
        }
    }
}

// Host unfused post-pass: C += Bias + Residual, then convert FP32 -> VNNI-2 BF16 PIM layout
static void unfused_bias_res_to_vnni_bf16(const float *C, const float *Bias,
                                          const float *Res, uint16_t *Out_bf16,
                                          int M, int N) {
    const int nTile = 32;
    const int nbBlocks = 2;
    const int mbBlocks = 4;
    for (int np = 0; np < N / nTile; ++np) {
        for (int mp = 0; mp < M / 64; ++mp) {
            int mBase = mp * 64;
            int nBase = np * nTile;
            size_t bankBase = ((size_t)np * M + mBase) * nTile;
            for (int p = 0; p < 8; ++p) {
                for (int mbi = 0; mbi < mbBlocks; ++mbi) {
                    size_t mbZmmBase = (size_t)mbi * 8 * nbBlocks;
                    for (int nbi = 0; nbi < nbBlocks; ++nbi) {
                        size_t zmmIdx = mbZmmBase + (size_t)p * nbBlocks + nbi;
                        size_t off = bankBase + zmmIdx * 32;
                        int rowE = mBase + mbi * 16 + 2 * p;
                        int rowO = rowE + 1;
                        int col0 = nBase + nbi * 16;
                        for (int c = 0; c < 16; ++c) {
                            float ve = C[(size_t)rowE * N + col0 + c];
                            float vo = C[(size_t)rowO * N + col0 + c];
                            if (Bias) { ve += Bias[col0 + c]; vo += Bias[col0 + c]; }
                            if (Res)  { ve += Res[(size_t)rowE * N + col0 + c];
                                        vo += Res[(size_t)rowO * N + col0 + c]; }
                            Out_bf16[off + 2 * c + 0] = fp32_to_bf16_rne(ve);
                            Out_bf16[off + 2 * c + 1] = fp32_to_bf16_rne(vo);
                        }
                    }
                }
            }
        }
    }
}

static void unfused_bias_res_relu_fp32(float *C, const float *Bias,
                                       const float *Res, int M, int N) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float v = C[(size_t)m * N + n] + Bias[n] + Res[(size_t)m * N + n];
            C[(size_t)m * N + n] = (v > 0.0f) ? v : 0.0f;
        }
    }
}

static void fill_bf16(uint16_t *buf, size_t n, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        int v = (int)((x >> 24) & 7u) - 3; // small exact integers/quarters -> exact check
        buf[i] = fp32_to_bf16_rne((float)v * 0.25f);
    }
}

static void fill_fp32(float *buf, size_t n, uint32_t seed) {
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        int v = (int)((x >> 24) & 15u) - 7;
        buf[i] = (float)v * 0.5f;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <workload> <verify:0|1> [submode]\n", argv[0]);
        return 2;
    }
    const char *wl = argv[1];
    int do_verify = atoi(argv[2]);
    int submode = (argc >= 4) ? atoi(argv[3]) : 0;

    if (strcmp(wl, "kv_serving") == 0) {
        const int M = 64, N = 512, K = 3584;
        uint16_t *A = aligned64_alloc((size_t)M * K * 2);
        uint16_t *W_nk = aligned64_alloc((size_t)N * K * 2);
        uint16_t *W_vnni = aligned64_alloc((size_t)N * K * 2);
        float *C = aligned64_alloc((size_t)M * N * 4);
        uint16_t *KV = aligned64_alloc((size_t)M * N * 2);
        fill_bf16(A, (size_t)M * K, 11);
        fill_bf16(W_nk, (size_t)N * K, 29);
        pack_w_nk_to_vnni2(W_nk, W_vnni, N, K, 32);

        gem5_m5_work_begin();
        qwen_kv_serving_bf16(A, W_nk, C, W_vnni, KV);
        if (submode == 1) {
            // Unfused + repack comparison if requested
            unfused_bias_res_to_vnni_bf16(C, NULL, NULL, KV, M, N);
        }
        gem5_m5_work_end();

        if (do_verify) {
            float *ref = aligned64_alloc((size_t)M * N * 4);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k)
                        acc += bf16_to_fp32(A[(size_t)m * K + k]) * bf16_to_fp32(W_nk[(size_t)n * K + k]);
                    ref[(size_t)m * N + n] = acc;
                }
            if (submode == 2) { // Fused KV_pim verification
                uint16_t *kv_ref = aligned64_alloc((size_t)M * N * 2);
                unfused_bias_res_to_vnni_bf16(ref, NULL, NULL, kv_ref, M, N);
                int mism = 0;
                for (int i = 0; i < M * N; ++i)
                    if (KV[i] != kv_ref[i]) mism++;
                printf("VERIFY kv_serving(fused_kv): mismatches=%d\n", mism);
                if (mism != 0) return 1;
                free(kv_ref);
            } else {
                float max_d = 0.0f;
                for (int i = 0; i < M * N; ++i) {
                    float d = fabsf(C[i] - ref[i]);
                    if (d > max_d) max_d = d;
                }
                printf("VERIFY kv_serving(fp32): max_diff=%.8f\n", max_d);
                if (max_d > 1e-4f) return 1;
            }
            free(ref);
        }
        printf("DONE kv_serving submode=%d C[0]=%.2f KV[0]=0x%04x\n", submode, C[0], KV[0]);
        free(A); free(W_nk); free(W_vnni); free(C); free(KV);
        return 0;
    }

    if (strcmp(wl, "dynpack") == 0) {
        const int M = 64, N = 512, K = 512;
        uint16_t *A = aligned64_alloc((size_t)M * K * 2);
        uint16_t *W_nk = aligned64_alloc((size_t)N * K * 2);
        float *C = aligned64_alloc((size_t)M * N * 4);
        fill_bf16(A, (size_t)M * K, 37);
        fill_bf16(W_nk, (size_t)N * K, 53);

        gem5_m5_work_begin();
        qwen_dynpack_gemm(A, W_nk, C);
        gem5_m5_work_end();

        if (do_verify) {
            float max_d = 0.0f;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k)
                        acc += bf16_to_fp32(A[(size_t)m * K + k]) * bf16_to_fp32(W_nk[(size_t)n * K + k]);
                    float d = fabsf(C[(size_t)m * N + n] - acc);
                    if (d > max_d) max_d = d;
                }
            printf("VERIFY dynpack: max_diff=%.8f\n", max_d);
            if (max_d > 1e-4f) return 1;
        }
        printf("DONE dynpack C[0]=%.2f\n", C[0]);
        free(A); free(W_nk); free(C);
        return 0;
    }

    if (strcmp(wl, "linear_bf16") == 0 || strcmp(wl, "linear_relu") == 0 ||
        strcmp(wl, "relu_linear") == 0) {
        const int M = 64, N = 512, K = 1024;
        uint16_t *A = aligned64_alloc((size_t)M * K * 2);
        uint16_t *W_nk = aligned64_alloc((size_t)N * K * 2);
        uint16_t *W_vnni = aligned64_alloc((size_t)N * K * 2);
        float *C = aligned64_alloc((size_t)M * N * 4);
        float *Bias = aligned64_alloc((size_t)N * 4);
        float *Res = aligned64_alloc((size_t)M * N * 4);
        uint16_t *Out_bf16 = aligned64_alloc((size_t)M * N * 2);
        fill_bf16(A, (size_t)M * K, 71);
        fill_bf16(W_nk, (size_t)N * K, 97);
        fill_fp32(Bias, (size_t)N, 101);
        fill_fp32(Res, (size_t)M * N, 131);
        pack_w_nk_to_vnni2(W_nk, W_vnni, N, K, 32);

        // Simple byte check avoids any static-glibc SSE/AVX strcmp quirk in gem5 SE
        const int is_bf16 = (wl[0] == 'l' && wl[7] == 'b');
        // submode: 0 = unfused, 1 = ACE hardware fused
        gem5_m5_work_begin();
        if (is_bf16) {
            if (submode == 0) {
                qwen_linear_unfused(A, W_nk, C, W_vnni);
                unfused_bias_res_to_vnni_bf16(C, Bias, Res, Out_bf16, M, N);
            } else {
                qwen_linear_bias_res_bf16(A, W_nk, C, W_vnni, Bias, Res, Out_bf16);
            }
        } else {
            if (submode == 0) {
                qwen_linear_unfused(A, W_nk, C, W_vnni);
                unfused_bias_res_relu_fp32(C, Bias, Res, M, N);
            } else {
                qwen_linear_bias_res_relu(A, W_nk, C, W_vnni, Bias, Res);
            }
        }
        gem5_m5_work_end();

        if (do_verify) {
            float *ref = aligned64_alloc((size_t)M * N * 4);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    float acc = Bias[n] + Res[(size_t)m * N + n];
                    for (int k = 0; k < K; ++k)
                        acc += bf16_to_fp32(A[(size_t)m * K + k]) * bf16_to_fp32(W_nk[(size_t)n * K + k]);
                    ref[(size_t)m * N + n] = (!is_bf16 && acc < 0.0f) ? 0.0f : acc;
                }
            if (is_bf16) {
                uint16_t *bf_ref = aligned64_alloc((size_t)M * N * 2);
                unfused_bias_res_to_vnni_bf16(ref, NULL, NULL, bf_ref, M, N);
                int mism = 0;
                for (int i = 0; i < M * N; ++i)
                    if (Out_bf16[i] != bf_ref[i]) mism++;
                printf("VERIFY %s(submode=%d): mismatches=%d\n", wl, submode, mism);
                if (mism != 0) return 1;
                free(bf_ref);
            } else {
                float max_d = 0.0f;
                for (int i = 0; i < M * N; ++i) {
                    float d = fabsf(C[i] - ref[i]);
                    if (d > max_d) max_d = d;
                }
                printf("VERIFY %s(submode=%d): max_diff=%.8f\n", wl, submode, max_d);
                if (max_d > 1e-4f) return 1;
            }
            free(ref);
        }
        printf("DONE %s submode=%d C[0]=%.2f Out[0]=0x%04x\n", wl, submode, C[0], Out_bf16[0]);
        free(A); free(W_nk); free(W_vnni); free(C); free(Bias); free(Res); free(Out_bf16);
        return 0;
    }

    fprintf(stderr, "Unknown workload: %s\n", wl);
    return 2;
}
