#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <oneapi/dnnl/dnnl.h>
#include <oneapi/dnnl/dnnl_debug.h>

#include "ace/Runtime/ace_ddr_pim_abi.h"

#define CHECK(x) do { \
    dnnl_status_t _s = (x); \
    if (_s != dnnl_success) { \
        fprintf(stderr, "%s failed: %s\n", #x, dnnl_status2str(_s)); \
        return EXIT_FAILURE; \
    } \
} while (0)

static void *alloc_aligned64(size_t bytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", bytes);
        exit(EXIT_FAILURE);
    }
    memset(ptr, 0, bytes);
    return ptr;
}

/*
 * Industry CPU ACE baseline: oneDNN 3.14 (`ONEDNN_MAX_CPU_ISA=AVX10_2_ACE`).
 * Evaluates Qwen2.5-7B BF16->FP32 linear projection Y[M,N] = A[M,K] * W[N,K]^T
 * under Intel SDE `-future-ag -omix` to measure exact dynamic instruction & TOP2BF16PS mix.
 */
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <op_name> <M> <N> <K> [verify=0|1]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const char *op_name = argv[1];
    dnnl_dim_t M = (dnnl_dim_t)strtoll(argv[2], NULL, 10);
    dnnl_dim_t N = (dnnl_dim_t)strtoll(argv[3], NULL, 10);
    dnnl_dim_t K = (dnnl_dim_t)strtoll(argv[4], NULL, 10);
    int do_verify = (argc >= 6) ? atoi(argv[5]) : 0;

    uint16_t *a = (uint16_t *)alloc_aligned64((size_t)M * K * sizeof(uint16_t));
    uint16_t *w = (uint16_t *)alloc_aligned64((size_t)N * K * sizeof(uint16_t));
    float    *c = (float    *)alloc_aligned64((size_t)M * N * sizeof(float));

    for (dnnl_dim_t m = 0; m < M; ++m)
        for (dnnl_dim_t k = 0; k < K; ++k)
            a[(size_t)m * K + k] = ace_fp32_to_bf16_rne(0.025f * (float)((int)((m * 7 + k * 3) % 13) - 6));
    for (dnnl_dim_t n = 0; n < N; ++n)
        for (dnnl_dim_t k = 0; k < K; ++k)
            w[(size_t)n * K + k] = ace_fp32_to_bf16_rne(0.015625f * (float)((int)((n * 5 + k * 11) % 17) - 8));

    dnnl_engine_t engine;
    dnnl_stream_t stream;
    dnnl_memory_desc_t a_md, w_md, w_any, c_md;
    dnnl_memory_t a_mem, w_mem, c_mem, w_packed;
    dnnl_primitive_desc_t mm_pd, reorder_pd = NULL;
    dnnl_primitive_t mm, reorder = NULL;

    const dnnl_dim_t adims[DNNL_MAX_NDIMS] = {M, K};
    const dnnl_dim_t wdims[DNNL_MAX_NDIMS] = {K, N};
    const dnnl_dim_t wstrides[DNNL_MAX_NDIMS] = {1, K}; /* W[N, K] row-major == W^T[K, N] */
    const dnnl_dim_t cdims[DNNL_MAX_NDIMS] = {M, N};

    CHECK(dnnl_engine_create(&engine, dnnl_cpu, 0));
    CHECK(dnnl_stream_create(&stream, engine, dnnl_stream_default_flags));
    CHECK(dnnl_memory_desc_create_with_tag(&a_md, 2, adims, dnnl_bf16, dnnl_ab));
    CHECK(dnnl_memory_desc_create_with_strides(&w_md, 2, wdims, dnnl_bf16, wstrides));
    CHECK(dnnl_memory_desc_create_with_tag(&w_any, 2, wdims, dnnl_bf16, dnnl_format_tag_any));
    CHECK(dnnl_memory_desc_create_with_tag(&c_md, 2, cdims, dnnl_f32, dnnl_ab));
    CHECK(dnnl_matmul_primitive_desc_create(&mm_pd, engine, a_md, w_any, NULL, c_md, NULL));

    const char *impl = "unknown";
    CHECK(dnnl_primitive_desc_query(mm_pd, dnnl_query_impl_info_str, 0, &impl));
    CHECK(dnnl_primitive_create(&mm, mm_pd));

    const_dnnl_memory_desc_t req_w = dnnl_primitive_desc_query_md(mm_pd, dnnl_query_exec_arg_md, DNNL_ARG_WEIGHTS);
    CHECK(dnnl_memory_create(&a_mem, a_md, engine, a));
    CHECK(dnnl_memory_create(&w_mem, w_md, engine, w));
    CHECK(dnnl_memory_create(&c_mem, c_md, engine, c));

    int reordered = !dnnl_memory_desc_equal(w_md, req_w);
    if (reordered) {
        CHECK(dnnl_memory_create(&w_packed, req_w, engine, DNNL_MEMORY_ALLOCATE));
        CHECK(dnnl_reorder_primitive_desc_create(&reorder_pd, w_md, engine, req_w, engine, NULL));
        CHECK(dnnl_primitive_create(&reorder, reorder_pd));
        const dnnl_exec_arg_t rargs[] = {{DNNL_ARG_FROM, w_mem}, {DNNL_ARG_TO, w_packed}};
        CHECK(dnnl_primitive_execute(reorder, stream, 2, rargs));
        CHECK(dnnl_stream_wait(stream));
    } else {
        w_packed = w_mem;
    }

    const dnnl_exec_arg_t args[] = {
        {DNNL_ARG_SRC, a_mem},
        {DNNL_ARG_WEIGHTS, w_packed},
        {DNNL_ARG_DST, c_mem}
    };
    CHECK(dnnl_primitive_execute(mm, stream, 3, args));
    CHECK(dnnl_stream_wait(stream));

    float max_diff = 0.0f;
    if (do_verify) {
        dnnl_dim_t n_step = (N > 256) ? (N / 64) : 1;
        for (dnnl_dim_t m = 0; m < M; ++m) {
            for (dnnl_dim_t n = 0; n < N; n += n_step) {
                float acc = 0.0f;
                for (dnnl_dim_t k = 0; k < K; ++k) {
                    acc += ace_bf16_to_fp32(a[(size_t)m * K + k]) * ace_bf16_to_fp32(w[(size_t)n * K + k]);
                }
                float d = fabsf(c[(size_t)m * N + n] - acc);
                if (!isfinite(c[(size_t)m * N + n]) || d > 1e-3f) {
                    fprintf(stderr, "[Exp1A-oneDNN] FAIL at (%lld,%lld): got=%g exp=%g diff=%g\n",
                            (long long)m, (long long)n, c[(size_t)m * N + n], acc, d);
                    return EXIT_FAILURE;
                }
                if (d > max_diff) max_diff = d;
            }
        }
    }

    printf("[Exp1A-oneDNN] op=%s M=%lld N=%lld K=%lld isa=%s impl=%s reorder=%d max_diff=%.8f\n",
           op_name, (long long)M, (long long)N, (long long)K,
           dnnl_cpu_isa2str(dnnl_get_effective_cpu_isa()), impl, reordered, max_diff);

    if (reordered) {
        dnnl_primitive_destroy(reorder);
        dnnl_primitive_desc_destroy(reorder_pd);
        dnnl_memory_destroy(w_packed);
    }
    dnnl_memory_destroy(c_mem);
    dnnl_memory_destroy(w_mem);
    dnnl_memory_destroy(a_mem);
    dnnl_primitive_destroy(mm);
    dnnl_primitive_desc_destroy(mm_pd);
    dnnl_memory_desc_destroy(c_md);
    dnnl_memory_desc_destroy(w_any);
    dnnl_memory_desc_destroy(w_md);
    dnnl_memory_desc_destroy(a_md);
    dnnl_stream_destroy(stream);
    dnnl_engine_destroy(engine);
    free(a);
    free(w);
    free(c);
    return EXIT_SUCCESS;
}
