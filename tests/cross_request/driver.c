/* Functional cross-request regression. Only the projection windows overlap.
 * Both serial and concurrent runs execute the same addressed commands. */
#include "ace/Runtime/ace_addressed_pim.h"
#include "cross_kernels.h"
#include "plan.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D=128, H=64, I=384, V=2048, L=2, M=64, CAP=128, GEN=3, COUNT=3 };
_Static_assert(ACE_MODEL_HIDDEN_SIZE == D && ACE_MODEL_KV_DIM == H &&
               ACE_MODEL_INTER_SIZE == I && ACE_MODEL_NUM_LAYERS == L &&
               ACE_MODEL_CHUNK_M == M && !ACE_MODEL_HAS_QKV_BIAS &&
               ACE_PLAN_BATCH == 1 && ACE_PLAN_CHANNELS == 4 &&
               ACE_PLAN_LAYERS == L && ACE_PLAN_CHUNK_M == M,
               "wrong model or schedule");

typedef struct {
    uint32_t id, length, prompt[CAP], tokens[GEN], produced;
    float logits[GEN][V];
    uint16_t observed[L][2][CAP][H];
} request_t;

typedef struct {
    ace_prefill_prefix_t host[L];
    ace_pim_cache_t device[L];
} slot_t;

static ace_model_config_t cfg;
static ace_layer_kernel_table_t kernels;
static ace_layer_weights_t weights[L];
static ace_layer_workspace_t pre_ws, dec_ws;
static ace_pim_device_t dev;
static ace_kv_pool_t scratch;
static uint16_t embedding[V][D];
static float gamma[D];
static request_t req[COUNT];
static slot_t slots[2];
static unsigned paired, chunks, publications;
static uint64_t in_flight, handoff_ticks, snapshot_ticks;
static int concurrent, timing_only;
static uint64_t arrival, token_ticks[COUNT][GEN];
static _Alignas(64) float pre[2][M][D], dec[2][D];
static float scores[CAP];
static uint16_t prob[CAP];

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "cross check failed line %d: %s\n", __LINE__, #test); \
    exit(1); } } while (0)

static uint64_t owner(const request_t *r, unsigned layer) {
    return ((uint64_t)r->id << 32) | layer;
}

static void norm_weights(FILE *f, float *out) {
    uint16_t values[D];
    CHECK(fread(values, sizeof(values), 1, f) == 1);
    for (int i = 0; i < D; ++i) out[i] = ace_bf16_to_fp32(values[i]);
}

static void matrix(FILE *f, uint16_t **rm, uint16_t **packed, int k, int n) {
    const size_t size = (size_t)k * n * 2;
    uint16_t *host = ace_aligned64_alloc(size, 0);
    CHECK(fread(host, size, 1, f) == 1);
    *packed = ace_aligned64_alloc(size, 0);
    ace_pack_weight_rm_to_vnni2(host, *packed, k, n, 2);
    *rm = ace_addressed_alloc(&dev, size);
    memcpy(*rm, host, size);
    free(host);
}

static void setup(const char *path) {
    FILE *f = fopen(path, "rb");
    CHECK(f && fread(embedding, sizeof(embedding), 1, f) == 1);
    norm_weights(f, gamma);
    for (int l = 0; l < L; ++l) {
        ace_layer_weights_t *w = weights + l;
        w->rms_attn_w = ace_aligned64_alloc(D*4, 0);
        w->rms_ffn_w = ace_aligned64_alloc(D*4, 0);
        norm_weights(f, w->rms_attn_w);
        norm_weights(f, w->rms_ffn_w);
        matrix(f, &w->w_q_rm, &w->w_q_vnni, D, D);
        matrix(f, &w->w_k_rm, &w->w_k_vnni, D, H);
        matrix(f, &w->w_v_rm, &w->w_v_vnni, D, H);
        matrix(f, &w->w_o_rm, &w->w_o_vnni, D, D);
        matrix(f, &w->w_gate_rm, &w->w_gate_vnni, D, I);
        matrix(f, &w->w_up_rm, &w->w_up_vnni, D, I);
        matrix(f, &w->w_down_rm, &w->w_down_vnni, I, D);
    }
    CHECK(fgetc(f) == EOF && !ferror(f) && fclose(f) == 0);
    ace_workspace_init(&pre_ws, &cfg);
    ace_model_config_t one = cfg;
    one.chunk_m = 1;
    ace_workspace_init(&dec_ws, &one);
    ace_kv_pool_init(&scratch, ACE_KV_POOL_SHARED, L, M, H, 0);
    const size_t bytes = CAP*H*2;
    for (int i = 0; i < 2; ++i)
        for (int l = 0; l < L; ++l) {
            slots[i].host[l] = (ace_prefill_prefix_t){
                .k=ace_aligned64_alloc(bytes, 0), .v=ace_aligned64_alloc(bytes, 0),
                .capacity=CAP};
            slots[i].device[l] = (ace_pim_cache_t){
                .k=ace_addressed_alloc(&dev, bytes), .v=ace_addressed_alloc(&dev, bytes),
                .stride=CAP, .width=H};
        }
    /* Distinct token streams, with two partial tails and reuse of slot 0. */
    const unsigned lengths[] = {69, 69, 83};
    for (unsigned i = 0; i < COUNT; ++i) {
        req[i].id = i+1;
        req[i].length = lengths[i];
        CHECK(lengths[i] > M && lengths[i]+GEN-1 <= CAP);
        for (unsigned j = 0; j < lengths[i]; ++j)
            req[i].prompt[j] = j ? (17*j + i*131 + j*j*3 + 7) % V : 1;
    }
}

static void embed(float *x, unsigned token) {
    CHECK(token < V);
    for (int d = 0; d < D; ++d) x[d] = ace_bf16_to_fp32(embedding[token][d]);
}

static void sample(request_t *r, const float *x) {
    uint16_t z[D];
    CHECK(r->produced < GEN);
    ace_rmsnorm_fp32_to_bf16(x, gamma, z, 1, D, cfg.rms_norm_eps);
    float *logits = r->logits[r->produced];
    unsigned best = 0;
    for (int t = 0; t < V; ++t) {
        float acc = 0;
        for (int i = 0; i < D; ++i)
            acc += ace_bf16_to_fp32(z[i]) * ace_bf16_to_fp32(embedding[t][i]);
        CHECK(isfinite(acc));
        logits[t] = acc;
        if (acc > logits[best]) best = t;
    }
    token_ticks[r->id-1][r->produced] = ace_hw_cur_tick() - arrival;
    r->tokens[r->produced++] = best;
}

/* Publish only valid pairs, zero the unused lane at an odd end. */
static void publish(request_t *r) {
    uint64_t begin = ace_hw_cur_tick();
    slot_t *s = &slots[(r->id-1)%2];
    for (int l = 0; l < L; ++l) {
        ace_pim_cache_t *p = &s->device[l];
        ace_prefill_prefix_t *a = &s->host[l];
        CHECK(!p->owner && (unsigned)a->rows == r->length);
        if (r->length % 2)
            for (int j = 0; j < H; ++j) {
                size_t index = ace_panel32_index(CAP, r->length, j);
                a->k[index] = a->v[index] = 0;
            }
        for (int col = 0; col < H; col += 32) {
            size_t index = ace_panel32_index(CAP, 0, col);
            size_t bytes = (r->length + r->length % 2)*32*2;
            memcpy(p->k + index, a->k + index, bytes);
            memcpy(p->v + index, a->v + index, bytes);
        }
        ace_addressed_publish(&dev, p, owner(r,l), r->length);
        ++publications;
    }
    handoff_ticks += ace_hw_cur_tick() - begin;
}

static void retire(request_t *r) {
    slot_t *s = &slots[(r->id-1)%2];
    CHECK(r->produced == GEN);
    for (int l = 0; l < L; ++l) {
        ace_pim_cache_t *p = &s->device[l];
        CHECK(p->owner == owner(r,l) && p->rows == r->length+GEN-1);
        if (!timing_only) {
            uint64_t begin = ace_hw_cur_tick();
            for (unsigned row = 0; row < p->rows; ++row)
                for (unsigned col = 0; col < H; ++col) {
                    size_t index = ace_panel32_index(CAP, row, col);
                    r->observed[l][0][row][col] = p->k[index];
                    r->observed[l][1][row][col] = p->v[index];
                }
            snapshot_ticks += ace_hw_cur_tick() - begin;
        }
        ace_addressed_release(&dev, p);
        s->host[l].rows = 0;
    }
}

/* One epoch consists of at most one Prefill chunk and one independent
 * autoregressive step. The two stages never alias a request or a KV slot. */
static void epoch(request_t *pref, unsigned start, request_t *old) {
    CHECK(pref || old);
    CHECK(!pref || !old || (pref->id % 2 != old->id % 2 && concurrent));
    unsigned valid = 0;
    if (pref) {
        CHECK(start < pref->length && !pref->produced);
        valid = pref->length - start;
        if (valid > M) valid = M;
        memset(pre[0], 0, sizeof(pre[0]));
        for (unsigned i = 0; i < valid; ++i) embed(pre[0][i], pref->prompt[start+i]);
        ++chunks;
    }
    if (old) {
        CHECK(old->produced && old->produced < GEN);
        embed(dec[0], old->tokens[old->produced-1]);
        if (pref) ++paired;
    }
    for (unsigned l = 0; l < L; ++l) {
        ace_decode_progress_t step = {0};
        if (old) {
            step = (ace_decode_progress_t){
                .cfg=&cfg, .weights=&weights[l], .ws=&dec_ws, .dev=&dev,
                .kv=&slots[(old->id-1)%2].device[l], .owner=owner(old,l),
                .pos=old->length+old->produced-1, .input=dec[l%2],
                .output=dec[1-l%2], .scores=scores, .prob=prob};
        }
        if (pref) {
            ace_prefill_prefix_t *prefix = &slots[(pref->id-1)%2].host[l];
            prefix->advance = old ? ace_advance_decode : NULL;
            prefix->state = old ? &step : NULL;
            ace_run_transformer_layer_chunk(&cfg, &kernels, &weights[l], &pre_ws,
                &scratch, l, start, pre[l%2][0], pre[1-l%2][0], NULL, prefix, valid);
            prefix->advance = NULL;
            prefix->state = NULL;
            in_flight += step.in_flight_ticks;
        } else {
            for (int i = ACE_Q; i <= ACE_FINISH; ++i) ace_advance_decode(&step, i);
        }
        if (old) CHECK(step.next == ACE_FINISH+1 && !dev.pending);
    }
    if (old) sample(old, dec[L%2]);
    if (pref && start + valid == pref->length) {
        publish(pref);
        sample(pref, pre[L%2][valid-1]);
    }
}

static void write_results(const char *path) {
    FILE *out = fopen(path, "wb");
    CHECK(out);
    for (int i = 0; i < COUNT; ++i) {
        request_t *r = req+i;
        uint32_t t = r->length+GEN-1, header[] = {r->id,r->length,GEN,t};
        CHECK(fwrite(header, sizeof(header), 1, out) == 1);
        CHECK(fwrite(r->prompt, 4, r->length, out) == r->length);
        CHECK(fwrite(r->tokens, sizeof(r->tokens), 1, out) == 1);
        CHECK(fwrite(r->logits, sizeof(r->logits), 1, out) == 1);
        if (timing_only) continue;
        for (int l = 0; l < L; ++l)
            for (int v = 0; v < 2; ++v)
                CHECK(fwrite(r->observed[l][v], H*2, t, out) == t);
    }
    CHECK(fclose(out) == 0);
}

int main(int argc, char **argv) {
    CHECK(argc == 4 || (argc == 5 && !strcmp(argv[4], "--timing")));
    timing_only = argc == 5;
    int serial_control = !strcmp(argv[3], "serial");
    CHECK(serial_control || !strcmp(argv[3], "plan"));
    cfg = cross_get_model_config();
    kernels = cross_get_kernel_table();
    concurrent = !serial_control && ACE_PLAN_PIPELINE_MODE == ACE_PIPE_CROSS_REQUEST;
    CHECK((ACE_PLAN_PIPELINE_MODE == ACE_PIPE_SERIAL && ACE_PLAN_PIM_CHANNEL_MASK == 15) ||
          (ACE_PLAN_PIPELINE_MODE == ACE_PIPE_CROSS_REQUEST && ACE_PLAN_EPOCH_STAGED_KV &&
           ACE_PLAN_PIM_CHANNEL_MASK == 12 && ACE_PLAN_PREFILL_CHANNEL_MASK == 3));
    ace_addressed_init(&dev, ACE_PLAN_PIM_CHANNEL_MASK, I);
    setup(argv[1]);
    ace_scheduler_reset();
    ace_m5_work_begin();
    arrival = ace_hw_cur_tick(); /* Three requests ready at the same time. */
    request_t *old = NULL;
    for (unsigned i = 0; i < COUNT; ++i) {
        for (unsigned start = 0; start < req[i].length; start += M) {
            request_t *ready = old && old->produced < GEN ? old : NULL;
            if (ready && !concurrent) epoch(NULL, 0, ready);
            epoch(&req[i], start, concurrent ? ready : NULL);
        }
        if (old) {
            while (old->produced < GEN) epoch(NULL, 0, old);
            retire(old);
        }
        old = &req[i];
    }
    while (old->produced < GEN) epoch(NULL, 0, old);
    retire(old);
    ace_m5_work_end();
    const ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    CHECK(ctx->has_plan && ctx->plan_callbacks == chunks*L*7 &&
          ctx->profile_callbacks == ctx->plan_callbacks &&
          ctx->active_plan.pipeline_mode == ACE_PLAN_PIPELINE_MODE &&
          ctx->active_plan.pim_ch_mask == dev.mask &&
          ctx->active_plan.prefill_ch_mask == ACE_PLAN_PREFILL_CHANNEL_MASK &&
          ctx->active_plan.epoch_staged_kv == ACE_PLAN_EPOCH_STAGED_KV);
    CHECK(dev.completed == COUNT*(GEN-1)*L*(7+2*ACE_MODEL_NUM_Q_HEADS));
    CHECK(paired == (concurrent ? 4u : 0u) && publications == L*COUNT);
    write_results(argv[2]);
    printf("CROSS_JSON {\"policy\":\"%s\",\"requests\":%d,\"chunks\":%u,"
           "\"paired_steps\":%u,\"prefill_publications\":%u,\"plan_callbacks\":%llu,"
           "\"pim_ch_mask\":%u,\"gemv_completed\":%llu,\"in_flight_ticks\":%llu,"
           "\"publish_ticks\":%llu,\"validation_readback_ticks\":%llu,\"arena_bytes\":%zu,"
           "\"timing_only\":%d,\"token_ticks\":[",
           argv[3], COUNT, chunks, paired, publications,
           (unsigned long long)ctx->plan_callbacks, dev.mask,
           (unsigned long long)dev.completed, (unsigned long long)in_flight,
           (unsigned long long)handoff_ticks, (unsigned long long)snapshot_ticks,
           dev.used, timing_only);
    for (int i = 0; i < COUNT; ++i) {
        printf("%s[", i ? "," : "");
        for (int j = 0; j < GEN; ++j)
            printf("%s%llu", j ? "," : "", (unsigned long long)token_ticks[i][j]);
        printf("]");
    }
    puts("]}");
    ace_addressed_destroy(&dev);
    return 0;
}
