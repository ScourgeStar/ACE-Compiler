/* Single-thread oneDNN GEMM. SSC brackets the second execute/wait only. */
#include <oneapi/dnnl/dnnl.h>
#include <oneapi/dnnl/dnnl_debug.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { dnnl_status_t r = (expr); \
    if (r != dnnl_success) { fprintf(stderr, "%s: %s\n", #expr, dnnl_status2str(r)); return 1; } \
} while (0)
#define MARK(value) __asm__ volatile("mov $" #value ", %%ebx; .byte 0x64,0x67,0x90" ::: "ebx", "memory")

enum { M = 64, K = 3584, N = 512 };
static _Alignas(64) uint16_t x[M][K], w[K][N];
static _Alignas(64) float c[M][N];

static uint16_t exact(int numerator) {
    float v = numerator / 16.0f;
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u >> 16;
}

int main(int argc, char **argv) {
    if (argc != 2 || omp_get_max_threads() != 1) return 1;
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            x[m][k] = exact((m*7+k*3)%13 - 6);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            w[k][n] = exact((n*5+k*11)%17 - 8);

    dnnl_engine_t engine;
    dnnl_stream_t stream;
    dnnl_memory_desc_t src, weights, any, dst;
    dnnl_memory_t a, b, packed, out;
    dnnl_primitive_desc_t pd;
    dnnl_primitive_t mm;
    const dnnl_dims_t ad = {M,K}, bd = {K,N}, cd = {M,N};
    CHECK(dnnl_engine_create(&engine, dnnl_cpu, 0));
    CHECK(dnnl_stream_create(&stream, engine, dnnl_stream_default_flags));
    CHECK(dnnl_memory_desc_create_with_tag(&src, 2, ad, dnnl_bf16, dnnl_ab));
    CHECK(dnnl_memory_desc_create_with_tag(&weights, 2, bd, dnnl_bf16, dnnl_ab));
    CHECK(dnnl_memory_desc_create_with_tag(&any, 2, bd, dnnl_bf16, dnnl_format_tag_any));
    CHECK(dnnl_memory_desc_create_with_tag(&dst, 2, cd, dnnl_f32, dnnl_ab));
    CHECK(dnnl_matmul_primitive_desc_create(&pd, engine, src, any, NULL, dst, NULL));
    CHECK(dnnl_primitive_create(&mm, pd));
    const char *impl;
    CHECK(dnnl_primitive_desc_query(pd, dnnl_query_impl_info_str, 0, &impl));
    const_dnnl_memory_desc_t want = dnnl_primitive_desc_query_md(
        pd, dnnl_query_exec_arg_md, DNNL_ARG_WEIGHTS);
    CHECK(dnnl_memory_create(&a, src, engine, x));
    CHECK(dnnl_memory_create(&b, weights, engine, w));
    CHECK(dnnl_memory_create(&out, dst, engine, c));
    packed = b;
    if (!dnnl_memory_desc_equal(want, weights)) {
        dnnl_primitive_desc_t desc;
        dnnl_primitive_t reorder;
        CHECK(dnnl_memory_create(&packed, want, engine, DNNL_MEMORY_ALLOCATE));
        CHECK(dnnl_reorder_primitive_desc_create(&desc, weights, engine, want, engine, NULL));
        CHECK(dnnl_primitive_create(&reorder, desc));
        const dnnl_exec_arg_t conv[] = {{DNNL_ARG_FROM,b}, {DNNL_ARG_TO,packed}};
        CHECK(dnnl_primitive_execute(reorder, stream, 2, conv));
        CHECK(dnnl_stream_wait(stream));
        CHECK(dnnl_primitive_destroy(reorder));
        CHECK(dnnl_primitive_desc_destroy(desc));
    }
    const dnnl_exec_arg_t args[] = {
        {DNNL_ARG_SRC,a}, {DNNL_ARG_WEIGHTS,packed}, {DNNL_ARG_DST,out}
    };
    CHECK(dnnl_primitive_execute(mm, stream, 3, args));
    CHECK(dnnl_stream_wait(stream));
    memset(c, 0xff, sizeof(c));
    MARK(0x111);
    CHECK(dnnl_primitive_execute(mm, stream, 3, args));
    CHECK(dnnl_stream_wait(stream));
    MARK(0x222);
    FILE *f = fopen(argv[1], "wb");
    if (!f || fwrite(c, sizeof(c), 1, f) != 1 || fclose(f)) return 2;
    const dnnl_version_t *version = dnnl_version();
    printf("DNNL %d.%d.%d %s %s %d %d\n", version->major, version->minor, version->patch,
           dnnl_cpu_isa2str(dnnl_get_effective_cpu_isa()), impl, packed != b, omp_get_max_threads());
    if (packed != b) CHECK(dnnl_memory_destroy(packed));
    CHECK(dnnl_memory_destroy(out));
    CHECK(dnnl_memory_destroy(b));
    CHECK(dnnl_memory_destroy(a));
    CHECK(dnnl_primitive_destroy(mm));
    CHECK(dnnl_primitive_desc_destroy(pd));
    CHECK(dnnl_memory_desc_destroy(src));
    CHECK(dnnl_memory_desc_destroy(weights));
    CHECK(dnnl_memory_desc_destroy(any));
    CHECK(dnnl_memory_desc_destroy(dst));
    CHECK(dnnl_stream_destroy(stream));
    CHECK(dnnl_engine_destroy(engine));
    return 0;
}
