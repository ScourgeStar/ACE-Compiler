/* Direct Qwen2.5-7B Full-Vocabulary lm_head (V=152,064, H=3,584 = 1,039.5 MiB BF16)
 * + Final RMSNorm + Embedding + Argmax O3 Profiler.
 *
 * Usage:
 *   qwen7b_lmhead_driver MODE BATCH THREADS WINDOW_BYTES [last|tie]
 *   MODE: cpu_1c | cpu_4c | cpu_8c | pim_4ch
 *
 * Zero-weight timing fixture or sparse, nonzero functional check. Measures
 * AVX-512F BF16 matvec+argmax, or 4-channel DDR5-PIM GEMV inside WORKBEGIN..WORKEND.
 */
#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_addressed_pim.h"
#include "ace/Runtime/ace_hetero_runtime.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef QWEN7B_VOCAB
#define QWEN7B_VOCAB 152064u
#endif
#ifndef QWEN7B_D
#define QWEN7B_D     3584u
#endif
_Static_assert(QWEN7B_VOCAB >= 64 && QWEN7B_VOCAB % 32 == 0 && QWEN7B_D >= 16 &&
               QWEN7B_D % 2 == 0, "invalid panel dimensions");

static void *alloc_lazy64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz ? sz : 64u) != 0) abort();
    return p;
}

typedef struct {
    const uint16_t *x_bf16;
    const uint16_t *lm_head;
    unsigned v_start;
    unsigned v_count;
    unsigned batch;
    unsigned best_tok[16];
    float best_val[16];
} lm_slice_t;

static void *lm_worker(void *arg) {
    lm_slice_t *s = (lm_slice_t *)arg;
    int nf = 0;
    for (unsigned b = 0; b < s->batch; ++b) {
        const uint16_t *x = s->x_bf16 + (size_t)b * QWEN7B_D;
        unsigned rel = ace_lm_head_bf16_avx10(
            x, s->lm_head + (size_t)s->v_start * QWEN7B_D,
            NULL, s->v_count, QWEN7B_D, &nf);
        if (nf) abort();
        s->best_tok[b] = s->v_start + rel;
        /* Re-evaluate only the winning row with the same reduction order
         * to avoid a full vocabulary of FP32 stores. Include this in ROI. */
        ace_lm_head_bf16_avx10(x, s->lm_head + (size_t)s->best_tok[b] * QWEN7B_D,
                               &s->best_val[b], 1, QWEN7B_D, &nf);
        if (nf) abort();
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "Usage: qwen7b_lmhead_driver MODE BATCH THREADS WINDOW_BYTES [last|tie]\n");
        return 1;
    }
    const char *mode = argv[1];
    unsigned batch = (unsigned)strtoul(argv[2], NULL, 10);
    unsigned threads = (unsigned)strtoul(argv[3], NULL, 10);
    size_t win_bytes = (size_t)strtoull(argv[4], NULL, 10);
    int check = argc == 6, tie = check && !strcmp(argv[5], "tie");
    if (!batch || batch > 16 || !threads || threads > 8 ||
        (check && !tie && strcmp(argv[5], "last"))) return 2;

    const size_t w_bytes = (size_t)QWEN7B_VOCAB * QWEN7B_D * sizeof(uint16_t);
    float *x_fp32 = (float *)alloc_lazy64((size_t)batch * QWEN7B_D * sizeof(float));
    float *gamma = (float *)alloc_lazy64(QWEN7B_D * sizeof(float));
    uint16_t *x_bf16 = (uint16_t *)alloc_lazy64((size_t)batch * QWEN7B_D * sizeof(uint16_t));
    for (unsigned j = 0; j < QWEN7B_D; ++j) gamma[j] = 1.0f;
    for (unsigned b = 0; b < batch; ++b)
        for (unsigned j = 0; j < QWEN7B_D; ++j)
            x_fp32[(size_t)b * QWEN7B_D + j] = (j == b) ? 1.0f : 0.01f;

    uint32_t out_tok = 0, tokens[16] = {0};
    uint64_t t_embed = 0, t_norm = 0, t_lm = 0, t_argmax = 0;
    int is_pim = !strcmp(mode, "pim_4ch");
    if (!((is_pim && threads == 1) || (!strcmp(mode, "cpu_1c") && threads == 1) ||
          (!strcmp(mode, "cpu_4c") && threads == 4) || (!strcmp(mode, "cpu_8c") && threads == 8)))
        return 2;

    ace_pim_device_t dev = {0};
    uint16_t *w_ptr = NULL;
    float *y_slot = NULL;
    if (is_pim) {
        ace_addressed_init_window(&dev, 15u, QWEN7B_VOCAB > QWEN7B_D ? QWEN7B_VOCAB : QWEN7B_D,
                                  win_bytes);
        ace_ring_init_buffers(&dev, (size_t)batch * QWEN7B_D, (size_t)batch * QWEN7B_VOCAB);
        w_ptr = (uint16_t *)ace_addressed_alloc(&dev, w_bytes);
#ifndef ACE_GEM5_DOORBELL
        memset(w_ptr, 0, w_bytes);
#endif
    } else {
        w_ptr = calloc(1, w_bytes);
        if (!w_ptr) abort();
    }
    /* Embedding is a separate row-major table even for panelized PIM heads. */
    uint16_t *embedding = calloc((size_t)batch * QWEN7B_D, sizeof(*embedding));
    if (!embedding) abort();
    if (check) {
        for (unsigned b = 0; b < batch; ++b) {
            for (unsigned i = 0; i <= (unsigned)tie; ++i) {
                unsigned token = (i ? QWEN7B_VOCAB / 4u : QWEN7B_VOCAB) - 1u - b;
                size_t idx = is_pim ? ace_panel32_index(QWEN7B_D, b, token)
                                    : (size_t)token * QWEN7B_D + b;
                w_ptr[idx] = ace_fp32_to_bf16_rne(1.0f);
            }
        }
    }

    ace_m5_work_begin();
    uint64_t t0 = ace_hw_cur_tick();
    /* Simulate 1 token embedding lookup per batch item (B * 3584 BF16 -> FP32) */
    for (unsigned b = 0; b < batch; ++b) {
        const uint16_t *row = embedding + (size_t)b * QWEN7B_D;
        for (unsigned j = 0; j < QWEN7B_D; ++j)
            x_fp32[(size_t)b * QWEN7B_D + j] += ace_bf16_to_fp32(row[j]);
    }
    uint64_t t1 = ace_hw_cur_tick();
    t_embed = t1 - t0;

    /* Final RMSNorm for all B sequences */
    ace_rmsnorm_fp32_to_bf16_avx10(x_fp32, gamma, x_bf16, (int)batch, (int)QWEN7B_D, 1e-6f);
    uint64_t t2 = ace_hw_cur_tick();
    t_norm = t2 - t1;

    if (is_pim) {
        /* Batched 4-channel DDR5-PIM GEMV over full V=152,064 (divisible by 32!) */
        ace_ring_reset_y(&dev);
        uint64_t tk = ace_ring_submit(&dev, 1ULL, ACE_PANEL_GEMV, batch, x_bf16, w_ptr,
                                      QWEN7B_D, QWEN7B_VOCAB, NULL, 0u, &y_slot);
        ace_ring_wait(&dev, tk);
        uint64_t t3 = ace_hw_cur_tick();
        t_lm = t3 - t2;
        for (unsigned b = 0; b < batch; ++b) {
            const float *lg = y_slot + (size_t)b * QWEN7B_VOCAB;
#ifdef ACE_ENABLE_AVX10_OPS
            int nf = 0;
            uint32_t tok = ace_argmax_fp32_avx10(lg, QWEN7B_VOCAB, &nf);
            if (nf) abort();
#else
            float best = -INFINITY;
            uint32_t tok = 0;
            for (unsigned v = 0; v < QWEN7B_VOCAB; ++v) {
                if (!isfinite(lg[v])) abort();
                if (lg[v] > best) { best = lg[v]; tok = v; }
            }
#endif
            tokens[b] = tok;
        }
        uint64_t t4 = ace_hw_cur_tick();
        t_argmax = t4 - t3;
    } else if (threads == 1u) {
        for (unsigned b = 0; b < batch; ++b) {
            int nf = 0;
            tokens[b] = ace_lm_head_bf16_avx10(x_bf16 + (size_t)b * QWEN7B_D, w_ptr,
                                               NULL, QWEN7B_VOCAB, QWEN7B_D, &nf);
            if (nf) abort();
        }
        uint64_t t3 = ace_hw_cur_tick();
        t_lm = t3 - t2;
    } else {
        pthread_t th[7];
        lm_slice_t sl[8];
        const unsigned chunk = QWEN7B_VOCAB / threads;
        for (unsigned t = 0; t < threads; ++t) {
            sl[t] = (lm_slice_t){
                .x_bf16 = x_bf16, .lm_head = w_ptr, .batch = batch,
                .v_start = t * chunk,
                .v_count = (t + 1u == threads) ? (QWEN7B_VOCAB - t * chunk) : chunk,
            };
        }
        for (unsigned t = 1; t < threads; ++t)
            if (pthread_create(&th[t - 1], NULL, lm_worker, &sl[t]) != 0) abort();
        lm_worker(&sl[0]);
        for (unsigned t = 1; t < threads; ++t)
            if (pthread_join(th[t - 1], NULL) != 0) abort();
        for (unsigned b = 0; b < batch; ++b) {
            /* Rank order and strict comparison preserve first-index ties. */
            unsigned best = 0;
            for (unsigned t = 1; t < threads; ++t)
                if (sl[t].best_val[b] > sl[best].best_val[b]) best = t;
            tokens[b] = sl[best].best_tok[b];
        }
        uint64_t t3 = ace_hw_cur_tick();
        t_lm = t3 - t2;
    }
    ace_m5_work_end();
    for (unsigned b = 0; b < batch; ++b) {
        unsigned expected = check ? (tie ? QWEN7B_VOCAB / 4u : QWEN7B_VOCAB) - 1u - b : 0;
        if (tokens[b] != expected) {
            fprintf(stderr, "argmax mismatch at batch %u: %u != %u\n", b, tokens[b], expected);
            return 3;
        }
        out_tok ^= tokens[b];
    }

    printf("ACE_LMHEAD_JSON {\"mode\":\"%s\",\"vocab\":%u,\"d\":%u,\"batch\":%u,\"threads\":%u,"
           "\"embed_us\":%.3f,\"norm_us\":%.3f,\"lm_head_us\":%.3f,\"argmax_us\":%.3f,"
           "\"total_us\":%.3f,\"sink\":%u,\"tokens\":[",
           mode, QWEN7B_VOCAB, QWEN7B_D, batch, threads,
           t_embed / 1e6, t_norm / 1e6, t_lm / 1e6, t_argmax / 1e6,
           (t_embed + t_norm + t_lm + t_argmax) / 1e6, out_tok);
    for (unsigned b = 0; b < batch; ++b) printf("%s%u", b ? "," : "", tokens[b]);
    printf("]}\n");
    fflush(stdout);
    return 0;
}
