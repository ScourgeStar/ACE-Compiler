/* SDE projection probe for dual-concurrency CORUN4 (TP4/FFN4) + SOLO8 (TP4/FFN8) bundles. */
#include "tensor_kernels.h"
#include "corun/tensor_kernels.h"
#include "ace/Runtime/ace_addressed_pim.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef TEST_FFN_TP
#define TEST_FFN_TP TEST_TP
#endif
enum { D = TEST_D, F = TEST_F, KV = TEST_KV, TP = TEST_TP, FTP = TEST_FFN_TP, BIAS = TEST_BIAS };
enum projection { Q, K, V, O, GATE, UP, DOWN };

static int selected(int r, int k) {
    return r == 0 ? 0 : r == 1 ? k - 1 : (r * 67 + 17) % k;
}

static void check(const ace_tensor_kernels_t *ker, int m, enum projection op, int rank, int ftp) {
    const ace_layer_kernel_table_t *p = &ker->projections;
    const int widths[] = {D, KV, KV, D, F, F, D};
    int full_k = op == DOWN ? F : D, full_n = widths[op];
    int split_k = op == O || op == DOWN;
    int degree = op >= GATE ? ftp : TP;
    int k = split_k ? full_k / degree : full_k, n = split_k ? full_n : full_n / degree;
    int k0 = split_k ? rank * k : 0, n0 = split_k ? 0 : rank * n;
    uint16_t *a = calloc(m * k, sizeof(*a)), *v = malloc(m * n * sizeof(*v));
    uint16_t *w = calloc((size_t)full_k * full_n, sizeof(*w));
    float *c = malloc(m * n * sizeof(*c)), *bias = calloc(full_n, sizeof(*bias));
    assert(a && v && w && c && bias);
    memset(c, 0xff, m * n * sizeof(*c));
    memset(v, 0xff, m * n * sizeof(*v));
    for (int r = 0; r < m; ++r) {
        int start = D > 256 ? selected(r, k) : 0, end = D > 256 ? start + 1 : k;
        for (int i = start; i < end; ++i) {
            a[r * k + i] = ace_fp32_to_bf16_rne(((i + r * 9) % 15 + 1) / 8.0f);
            for (int j = 0; j < n; ++j) {
                float value = (((k0 + i) * 7 + (n0 + j) * 11) % 29 - 12) / 16.0f;
                w[ace_panel32_index(full_k, k0 + i, n0 + j)] = ace_fp32_to_bf16_rne(value);
            }
        }
    }
    for (int j = 0; j < n; ++j)
        bias[n0 + j] = ((n0 + j) % 19 - 9) / 8.0f;

    const uint16_t *wp = w + (size_t)k0 * 32 + (size_t)n0 * full_k;
    switch (op) {
    case Q:
        if (BIAS) p->q_proj_bias(a, NULL, c, wp, bias + n0);
        else p->q_proj_nobias(a, NULL, c, wp);
        break;
    case K:
        if (BIAS) p->k_proj_bias(a, NULL, c, wp, bias + n0);
        else p->k_proj_nobias(a, NULL, c, wp);
        break;
    case V:
        if (BIAS) p->v_proj_bias(a, NULL, c, wp, bias + n0, v);
        else p->v_proj_nobias(a, NULL, c, wp, v);
        break;
    case O: ker->o_partial(a, NULL, c, wp); break;
    case GATE: p->gate_proj(a, NULL, c, wp); break;
    case UP: p->up_proj(a, NULL, c, wp); break;
    case DOWN: ker->down_partial(a, NULL, c, wp); break;
    }
    for (int r = 0; r < m; ++r) {
        int start = D > 256 ? selected(r, k) : 0, end = D > 256 ? start + 1 : k;
        for (int j = 0; j < n; ++j) {
            float expected = op <= V && BIAS ? bias[n0 + j] : 0.0f;
            for (int i = start; i < end; ++i)
                expected += ace_bf16_to_fp32(a[r * k + i]) *
                            ace_bf16_to_fp32(w[ace_panel32_index(full_k, k0 + i, n0 + j)]);
            float got = op == V ? ace_bf16_to_fp32(v[ace_panel32_index(m, r, j)]) : c[r * n + j];
            if (op == V)
                expected = ace_bf16_to_fp32(ace_fp32_to_bf16_rne(expected));
            if (got != expected) {
                fprintf(stderr, "op=%d M=%d rank=%d row=%d col=%d got=%g expected=%g\n",
                        op, m, rank, r, j, got, expected);
                exit(EXIT_FAILURE);
            }
        }
    }
    free(a);
    free(w);
    free(c);
    free(v);
    free(bias);
}

static float activation(int r, int i) {
    return ((r * 3 + i * 5) % 15 + 1) / 16.0f;
}

static float weight(int sibling, int i, int j) {
    return ((sibling * 13 + i * 7 + j * 11) % 31 - 15) / 32.0f;
}

static float seed(int sibling, int j) {
    return ((sibling * 7 + j) % 19 - 9) / 8.0f;
}

static void siblings(const ace_tensor_kernels_t *ker, int m, int rank, int qkv, int ftp) {
    const int ways = qkv ? 3 : 2;
    const int n[] = {qkv ? D / TP : F / ftp, qkv ? KV / TP : F / ftp, KV / TP};
    const int rows[] = {0, D/2-1, D/2, D-1};
    uint16_t *a = calloc((size_t)m * D, sizeof(*a)), *w[3], *v = NULL;
    float *c[3], *b[3];
    assert(a);
    if (qkv) {
        v = malloc((size_t)m*n[2]*sizeof(*v));
        assert(v && ker->qkv_fused_bias);
        memset(v, 0xff, (size_t)m*n[2]*sizeof(*v));
    } else {
        assert(ker->gate_up_fused);
    }
    for (int r = 0; r < m; ++r)
        for (int t = 0; t < 4; ++t)
            a[r*D+rows[t]] = ace_fp32_to_bf16_rne(activation(r, rows[t]));
    for (int s = 0; s < ways; ++s) {
        w[s] = calloc((size_t)D*n[s], sizeof(*w[s]));
        c[s] = malloc((size_t)m*n[s]*sizeof(*c[s]));
        b[s] = malloc(n[s]*sizeof(*b[s]));
        assert(w[s] && c[s] && b[s]);
        memset(c[s], 0xff, (size_t)m*n[s]*sizeof(*c[s]));
        for (int j = 0; j < n[s]; ++j) {
            const int col = rank*n[s]+j;
            b[s][j] = seed(s, col);
            for (int t = 0; t < 4; ++t) {
                int i = rows[t];
                w[s][ace_panel32_index(D, i, j)] = ace_fp32_to_bf16_rne(weight(s, i, col));
            }
        }
    }
    if (qkv)
        ker->qkv_fused_bias(a, c[0], w[0], b[0], c[1], w[1], b[1], c[2], w[2], b[2], v);
    else
        ker->gate_up_fused(a, c[0], w[0], c[1], w[1]);
    for (int s = 0; s < ways; ++s) {
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < n[s]; ++j) {
                const int col = rank*n[s]+j;
                float expected = qkv ? seed(s, col) : 0.0f;
                for (int t = 0; t < 4; ++t)
                    expected += activation(r, rows[t]) * weight(s, rows[t], col);
                float got;
                if (s == 2) {
                    expected = ace_bf16_to_fp32(ace_fp32_to_bf16_rne(expected));
                    got = ace_bf16_to_fp32(v[ace_panel32_index(m, r, j)]);
                } else {
                    got = c[s][r*n[s]+j];
                }
                if (expected != got) {
                    fprintf(stderr, "sibling=%d qkv=%d M=%d rank=%d row=%d col=%d got=%g expected=%g\n",
                            s, qkv, m, rank, r, col, got, expected);
                    exit(EXIT_FAILURE);
                }
            }
        }
        free(w[s]);
        free(c[s]);
        free(b[s]);
    }
    free(v);
    free(a);
}

static void check_table(const ace_tensor_kernels_t *ker, int m, int ftp) {
    ace_scheduler_reset();
    for (int rank = 0; rank < (TP > ftp ? TP : ftp); ++rank) {
        ace_tls_subworker = rank != 0;
        for (int op = Q; op <= DOWN; ++op)
            if (rank < (op >= GATE ? ftp : TP)) check(ker, m, op, rank, ftp);
        if (rank < TP) siblings(ker, m, rank, 1, ftp);
        if (rank < ftp) siblings(ker, m, rank, 0, ftp);
    }
    const ace_scheduler_ctx_t *s = ace_scheduler_global();
    assert(s->plan_callbacks == 12 && s->profile_callbacks == 12 && s->kv_publish_callbacks == 2);
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--m16-only"))) return 2;
    const int last = argc == 2 ? 16 : 64;
    for (int m = 16; m <= last; m *= 2) {
        check_table(m == 16 ? &ace_tensor_m16 : m == 32 ? &ace_tensor_m32 : &ace_tensor_m64, m, FTP);
        check_table(m == 16 ? &ace_tensor_m16_corun : m == 32 ? &ace_tensor_m32_corun : &ace_tensor_m64_corun, m, 4);
        printf("D=%d F=%d TP=%d FFN=%d M=%d CORUN4+SOLO8 seven projections and QKV/GateUp exact on every shard\n",
               D, F, TP, FTP, m);
        fflush(stdout);
    }
    return 0;
}
