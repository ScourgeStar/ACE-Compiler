/* Run a physical-time trace in the same process as the inference engine.
 * Both arrival and cancellation deadlines are relative to the first poll. */
#define _POSIX_C_SOURCE 200809L
#include "ace/Runtime/ace_inference.h"
#include "ace/Runtime/ace_stage_profile.h"
#include "cadence.h"
#ifdef ACE_JOINT_PREFILL
#include "ace/Runtime/ace_joint_report.h"
#endif
#ifdef ACE_CORUN_PREFILL
#include "ace/Runtime/ace_corun_report.h"
#endif

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    ace_queue_request_t request;
    uint32_t *prompt, *tokens;
    uint64_t *token_ns;
    uint64_t arrival, cancel, admitted, finish;
    uint32_t slot, produced, done, cancelled;
} request_t;

typedef struct {
    uint64_t epoch, start, end;
    uint32_t prefill, chunk, ndecode, layer_begin, layer_end;
} event_t;

typedef struct {
    ace_batch_t options;
    uint32_t count;
    request_t *rows, **by_id, **by_cancel;
    event_t *events;
#ifdef ACE_JOINT_PREFILL
    ace_joint_record_t *joint;
#endif
#ifdef ACE_CORUN_PREFILL
    ace_corun_record_t *corun;
#endif
    uint32_t *decodes;
    size_t nevents, ndecodes, max_events, max_decodes;
    int emit_ranges;
    uint64_t elapsed;
    uint64_t sched_decisions;
    uint64_t sched_k_hist[4]; /* [0]=k<=2, [1]=k<=4, [2]=k<=8, [3]=k>8 */
} trace_t;

static int compare_id(const void *x, const void *y) {
    uint32_t a = (*(request_t *const *)x)->request.id;
    uint32_t b = (*(request_t *const *)y)->request.id;
    return (a > b) - (a < b);
}

static int compare_cancel(const void *x, const void *y) {
    uint64_t a = (*(request_t *const *)x)->cancel;
    uint64_t b = (*(request_t *const *)y)->cancel;
    return (a > b) - (a < b);
}

/* Wire records use fixed-width little-endian words without C padding. */
static int read_trace(FILE *in, const ace_program_t *p, trace_t *t) {
    uint32_t h[7];
    uint64_t window;
    uint32_t min_slice = p->prefill_slice_layers;
    if (ace_scheduler_policy != ACE_SCHED_CADENCE) {
        if (!p->stage_profile || !ace_tpot_slo_ns || !min_slice) {
            fprintf(stderr, "ace-run: compiler replay requires a stage profile, positive "
                    "--tpot-slo-ns and --prefill-slice-layers\n");
            return -1;
        }
        /* The compiler selector can choose K=2 even with a wider initial
         * slice. Only the final slice of each chunk can be shorter. */
        if (min_slice > 2u) min_slice = 2u;
    }
    if (fread(h, sizeof(h), 1, in) != 1 || fread(&window, sizeof(window), 1, in) != 1 ||
        h[0] != 0x41434554 || h[1] != 1 || !h[2] || h[2] > h[3] || h[3] > 65536 ||
        !h[4] || h[4] % 2 || h[4] > INT32_MAX || h[4]-1 > p->max_positions ||
        h[5] > 2 || !h[6] || h[6] > h[2] || !window || window % 4096 ||
        window > ACE_MAX_OPERAND_BYTES || p->cfg.chunk_m <= 0) return -1;
    t->options = (ace_batch_t){.slots=h[2], .capacity=h[4], .serial=h[5],
                              .decode_batch=h[6], .window_bytes=window};
    if (ace_scheduler_policy != ACE_SCHED_CADENCE && t->options.serial != 0) {
        fprintf(stderr, "ace-run: scheduler policy requires cross mode\n");
        return -1;
    }
    t->count = h[3];
    t->emit_ranges = p->prefill_slice_layers != 0;
    size_t slices = t->emit_ranges ? 1 + (p->cfg.num_layers-1)/min_slice : 1;
    t->rows = calloc(t->count, sizeof(*t->rows));
    t->by_id = calloc(t->count, sizeof(*t->by_id));
    t->by_cancel = calloc(t->count, sizeof(*t->by_cancel));
    if (!t->rows || !t->by_id || !t->by_cancel) return -1;
    for (uint32_t i = 0; i < t->count; ++i) {
        uint32_t r[4];
        uint64_t ns[2];
        if (fread(r, sizeof(r), 1, in) != 1 || fread(ns, sizeof(ns), 1, in) != 1 ||
            !r[0] || !r[1] || !r[2] || (r[3] != ACE_QUEUE_NONE && r[3] >= p->vocab_size) ||
            (uint64_t)r[1]+r[2]-1 > h[4] || (uint64_t)r[1]+r[2]-1 > p->max_positions ||
            ns[0] == UINT64_MAX || ns[0] > ns[1] || (i && ns[0] < t->rows[i-1].arrival))
            return -1;
        request_t *q = t->rows+i;
        t->by_id[i] = t->by_cancel[i] = q;
        q->request = (ace_queue_request_t){.id=r[0], .prompt_len=r[1],
                                         .max_new_tokens=r[2], .eos_token=r[3]};
        q->arrival = ns[0];
        q->cancel = ns[1];
        q->slot = ACE_QUEUE_NONE;
        q->admitted = UINT64_MAX;
        q->prompt = calloc(r[1], sizeof(*q->prompt));
        q->tokens = calloc(r[2], sizeof(*q->tokens));
        q->token_ns = calloc(r[2], sizeof(*q->token_ns));
        if (!q->prompt || !q->tokens || !q->token_ns ||
            fread(q->prompt, sizeof(*q->prompt), r[1], in) != r[1]) return -1;
        for (uint32_t j = 0; j < r[1]; ++j)
            if (q->prompt[j] >= p->vocab_size) return -1;
        size_t chunks = 1 + (r[1]-1)/p->cfg.chunk_m;
        if (chunks > (SIZE_MAX - t->max_events)/slices) return -1;
        t->max_events += chunks * slices;
        if (r[2]-1 > SIZE_MAX - t->max_events) return -1;
        t->max_events += r[2]-1;
        t->max_decodes += r[2]-1;
    }
    if (fgetc(in) != EOF || ferror(in)) return -1;
    qsort(t->by_id, t->count, sizeof(*t->by_id), compare_id);
    for (uint32_t i = 1; i < t->count; ++i)
        if (compare_id(t->by_id+i-1, t->by_id+i) == 0) return -1;
    qsort(t->by_cancel, t->count, sizeof(*t->by_cancel), compare_cancel);
    t->events = calloc(t->max_events, sizeof(*t->events));
#ifdef ACE_JOINT_PREFILL
    if (p->joint_policy) {
        t->joint = calloc(t->max_events, sizeof(*t->joint));
        if (!t->joint) return -1;
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (p->corun_policy) {
        t->corun = calloc(t->max_events, sizeof(*t->corun));
        if (!t->corun) return -1;
    }
#endif
    t->decodes = calloc(t->max_decodes, sizeof(*t->decodes));
    return !t->events || (t->max_decodes && !t->decodes) ? -1 : 0;
}

#ifdef ACE_GEM5_DOORBELL
#define TICKS_PER_NS 1000
static uint64_t ticks(void) { return ace_hw_cur_tick(); }
#else
#define TICKS_PER_NS 1
static uint64_t ticks(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return UINT64_MAX;
    return now.tv_sec * 1000000000ULL + now.tv_nsec;
}
#endif

static int record_step(trace_t *t, const ace_step_t *s, uint64_t start, uint64_t end,
                       uint32_t *remaining) {
    if (t->nevents >= t->max_events || s->epoch != t->nevents ||
        s->ndecode > t->max_decodes - t->ndecodes ||
        s->ndecode > t->options.decode_batch || s->nsamples > s->ndecode+1)
        return -1;
#ifdef ACE_JOINT_PREFILL
    if (!!t->joint != !!s->joint) return -1;
    if (t->joint) t->joint[t->nevents] = *s->joint;
#endif
#ifdef ACE_CORUN_PREFILL
    if (!!t->corun != !!s->corun) return -1;
    if (t->corun) t->corun[t->nevents] = *s->corun;
#endif
    t->events[t->nevents++] = (event_t){s->epoch, start, end, s->prefill, s->chunk, s->ndecode,
                                      s->layer_begin, s->layer_end};
    if (s->ndecode) {
        memcpy(t->decodes+t->ndecodes, s->decodes, s->ndecode*sizeof(*s->decodes));
        t->ndecodes += s->ndecode;
    }
    for (uint32_t i = 0; i < s->nsamples; ++i) {
        ace_sample_t sample = s->samples[i];
        request_t key = {.request.id=sample.id}, *ptr = &key;
        request_t **found = bsearch(&ptr, t->by_id, t->count, sizeof(ptr), compare_id);
        if (!found) return -1;
        request_t *q = *found;
        if (q->done || q->slot == ACE_QUEUE_NONE || q->produced >= q->request.max_new_tokens)
            return -1;
        q->tokens[q->produced] = sample.token;
        q->token_ns[q->produced++] = end;
        if (sample.done) {
            q->done = 1;
            q->finish = end;
            --*remaining;
        }
    }
    return 0;
}

/* Exactly one clock snapshot decides all work at a boundary. An in-flight
 * epoch commits before a new cancellation can release any of its slots. */
static int run_trace(ace_stream_t *stream, const ace_program_t *p, trace_t *t) {
    uint32_t next = 0, cancel = 0, remaining = t->count;
    uint64_t origin = ticks(), now = origin;
    ace_cadence_t cadence = {0};
    if (origin == UINT64_MAX) return -1;
    if (ace_scheduler_policy != ACE_SCHED_CADENCE && p->stage_profile != NULL) {
        uint32_t exp_threads = ace_profile_expected_prefill_threads(p->stage_profile);
        if (ace_prefill_threads != exp_threads) {
            fprintf(stderr, "ace-run: scheduler policy requires --prefill-threads %u\n", exp_threads);
            return -1;
        }
    }
    while (remaining) {
        uint64_t start = (now-origin)/TICKS_PER_NS;
        while (cancel < t->count && t->by_cancel[cancel]->cancel <= start) {
            request_t *q = t->by_cancel[cancel++];
            if (q->done) continue;
            if (q->slot != ACE_QUEUE_NONE && ace_stream_cancel(stream, q->request.id) != 1)
                return -1;
            q->cancelled = q->done = 1;
            q->finish = start;
            --remaining;
        }
        if (!remaining) break;
        while (next < t->count && t->rows[next].done) ++next;
        if (next < t->count && t->rows[next].arrival <= start && ace_stream_ready(stream)) {
            request_t *q = t->rows+next;
            int offered = ace_stream_offer(stream, &q->request, q->prompt, &q->slot);
            if (offered < 0) return -1;
            if (offered) {
                q->admitted = start;
                ++next;
            }
        }
        if (ace_tpot_slo_ns > 0 && p->prefill_slice_layers > 0) {
            uint32_t n_dec = 0;
            uint64_t max_itl_ns = 0, pre_wait_ns = 0;
            for (uint32_t i = 0; i < t->count; ++i) {
                const request_t *q = t->rows + i;
                if (q->done || q->slot == ACE_QUEUE_NONE) continue;
                if (q->produced > 0) {
                    ++n_dec;
                    uint64_t last_ns = q->token_ns[q->produced - 1u];
                    uint64_t age = (start > last_ns) ? (start - last_ns) : 0ULL;
                    if (age > max_itl_ns) max_itl_ns = age;
                } else {
                    uint64_t w = (start > q->arrival) ? (start - q->arrival) : 0ULL;
                    if (w > pre_wait_ns) pre_wait_ns = w;
                }
            }
            uint32_t k_eff = 0u;
            if (ace_scheduler_policy != ACE_SCHED_CADENCE) {
                uint32_t v_rows = 0u, p_off = 0u, rem_p = 0u, b_cnt = 0u;
                uint64_t kv_tot = 0ULL;
                if (ace_stream_inspect_next_shape(stream, &v_rows, &p_off, &rem_p, &b_cnt, &kv_tot) != 0)
                    return -1;
                if (rem_p > 0u) {
                    uint32_t is_rgrid = (ace_scheduler_policy == ACE_SCHED_R_GRID) ? 1u : 0u;
                    ace_hw_stage_calib_t hw_cal = is_rgrid
                        ? ace_default_r_grid_calib()
                        : ace_default_hw_stage_calib();
                    uint32_t pshift = (ace_scheduler_policy == ACE_SCHED_COMPILER_PERMUTED)
                                          ? ace_scheduler_perm_shift : 0u;
                    ace_joint_action_t act = ace_profile_select_k_runtime(
                        p->stage_profile, &hw_cal, v_rows, p_off, rem_p,
                        b_cnt ? (uint32_t)p->cfg.num_layers : 0u, b_cnt, kv_tot,
                        (double)max_itl_ns / 1000.0, (double)pre_wait_ns / 1000.0,
                        (double)ace_tpot_slo_ns / 1000.0, (double)ace_ttft_slo_ns / 1000.0,
                        pshift, (uint32_t)(ace_pim_phase_aware != 0), is_rgrid);
                    k_eff = act.k_slice_layers ? act.k_slice_layers : p->prefill_slice_layers;
                    ++t->sched_decisions;
                    uint32_t hbin = k_eff <= 2u ? 0u : (k_eff <= 4u ? 1u : (k_eff <= 8u ? 2u : 3u));
                    ++t->sched_k_hist[hbin];
                } else {
                    k_eff = p->prefill_slice_layers;
                }
            } else {
                k_eff = ace_cadence_width(&cadence, p->cfg.num_layers,
                    p->prefill_slice_layers, ace_slice_coarse, n_dec, max_itl_ns, pre_wait_ns,
                    ace_tpot_slo_ns, ace_ttft_slo_ns);
            }
            if (ace_stream_set_slice_layers(stream, k_eff) != 0) return -1;
        }
        ace_step_t step;
        int busy = ace_stream_step(stream, &step);
        if (busy < 0) return -1;
        if (busy) {
            uint64_t end = ticks();
            uint64_t end_ns = (end - origin) / TICKS_PER_NS;
            if (end == UINT64_MAX || end < now ||
                record_step(t, &step, start, end_ns, &remaining)) return -1;
            if (ace_tpot_slo_ns > 0 && end_ns >= start) {
                ace_cadence_observe(&cadence, end_ns - start,
                    step.prefill ? step.layer_end - step.layer_begin : 0, step.ndecode);
            }
        } else {
            if (next >= t->count || t->rows[next].arrival <= start) return -1;
            /* gem5 advances as the guest polls MMIO. On a real host use an
             * absolute deadline so delayed wakeups never shift later arrivals. */
#ifndef ACE_GEM5_DOORBELL
            if (t->rows[next].arrival > UINT64_MAX-origin) return -1;
            uint64_t wake = origin + t->rows[next].arrival;
            struct timespec deadline = {wake/1000000000, wake%1000000000};
            int rc;
            do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
            while (rc == EINTR);
            if (rc) return -1;
#endif
        }
        if (!remaining) break;
        now = ticks();
        if (now == UINT64_MAX || now < origin) return -1;
    }
    /* Include retirement work even when cancellation drained the last slot. */
    uint64_t finish = ticks();
    if (finish == UINT64_MAX || finish < now) return -1;
    t->elapsed = (finish-origin)/TICKS_PER_NS;
    return 0;
}

static int write_trace(FILE *out, const trace_t *t) {
    for (uint32_t i = 0; i < t->count; ++i) {
        const request_t *q = t->rows+i;
        uint32_t row[] = {q->request.id, q->slot, q->cancelled, q->produced};
        uint64_t ns[] = {q->admitted, q->finish};
        if (fwrite(row, sizeof(row), 1, out) != 1 || fwrite(ns, sizeof(ns), 1, out) != 1 ||
            fwrite(q->tokens, sizeof(*q->tokens), q->produced, out) != q->produced ||
            fwrite(q->token_ns, sizeof(*q->token_ns), q->produced, out) != q->produced)
            return -1;
    }
    size_t offset = 0;
    for (size_t i = 0; i < t->nevents; ++i) {
        const event_t *e = t->events+i;
        uint64_t ns[] = {e->epoch, e->start, e->end};
        uint32_t row[] = {e->prefill, e->chunk, e->ndecode};
        uint32_t range[] = {e->layer_begin, e->layer_end};
        if (fwrite(ns, sizeof(ns), 1, out) != 1 || fwrite(row, sizeof(row), 1, out) != 1 ||
            (t->emit_ranges && fwrite(range, sizeof(range), 1, out) != 1) ||
            (e->ndecode && fwrite(t->decodes+offset, sizeof(*t->decodes), e->ndecode, out)
                           != e->ndecode)) return -1;
        offset += e->ndecode;
    }
    return 0;
}

int ace_replay(const ace_program_t *program, const char *weights,
               const char *input, const char *output) {
    trace_t t = {0};
    ace_result_t s = {0};
    ace_stream_t *stream = NULL;
    int rc = EXIT_FAILURE;
    FILE *in = fopen(input, "rb");
    if (!in) goto done;
    int failed = read_trace(in, program, &t);
    if (fclose(in) || failed) goto done;
    stream = ace_stream_open(program, weights, &t.options);
    if (!stream) goto done;
    ace_m5_work_begin();
    failed = run_trace(stream, program, &t);
    ace_m5_work_end();
    if (failed || ace_stream_finish(stream, &s) ||
        s.epochs != t.nevents || s.decode_steps != t.ndecodes) goto done;
    FILE *out = fopen(output, "wb");
    if (!out) goto done;
    failed = write_trace(out, &t);
    if (fclose(out) || failed) goto done;
    printf("ACE_RUN_JSON {\"epochs\":%zu,\"chunks\":%zu,\"decode_steps\":%zu,"
           "\"paired_steps\":%zu,\"paired_in_flight_ticks\":%" PRIu64
           ",\"graph_events\":%" PRIu64 ",\"arena_bytes\":%zu,\"commands\":%" PRIu64
           ",\"plan_callbacks\":%" PRIu64 ",\"publications\":%" PRIu64
           ",\"prefill_layers\":%zu,\"elapsed_ns\":%" PRIu64
           ",\"dispatch_windows\":%" PRIu64 ",\"dispatch_checksum\":%" PRIu64
           ",\"sched_policy\":%u,\"sched_decisions\":%" PRIu64
           ",\"sched_k_hist\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
           s.epochs, s.chunks, s.decode_steps,
           s.paired_steps, s.paired_in_flight_ticks, s.graph_events, s.arena_bytes,
           s.commands, s.plan_callbacks, s.publications, s.prefill_layers, t.elapsed,
           s.dispatch_windows, s.dispatch_checksum,
           (unsigned)ace_scheduler_policy, t.sched_decisions,
           t.sched_k_hist[0], t.sched_k_hist[1], t.sched_k_hist[2], t.sched_k_hist[3]);
#ifdef ACE_JOINT_PREFILL
    if (t.joint) {
        printf(",\"joint\":[");
        for (size_t i = 0; i < t.nevents; ++i) {
            if (i) putchar(',');
            ace_joint_report(t.joint+i);
        }
        putchar(']');
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (t.corun) {
        printf(",\"corun\":[");
        for (size_t i = 0; i < t.nevents; ++i) {
            if (i) putchar(',');
            ace_corun_report(t.corun+i);
        }
        putchar(']');
    }
#endif
#ifdef ACE_PAIRED_GQA_TP8
    extern void ace_report_paired_gqa(const ace_result_t *);
    ace_report_paired_gqa(&s);
#endif
    puts("}");
    if (!fflush(stdout) && !ferror(stdout)) rc = EXIT_SUCCESS;
done:
    if (rc) fprintf(stderr, "ace-run: replay failed for %s\n", input);
    if (stream) ace_stream_destroy(stream);
    for (uint32_t i = 0; t.rows && i < t.count; ++i) {
        free(t.rows[i].prompt);
        free(t.rows[i].tokens);
        free(t.rows[i].token_ns);
    }
    free(t.rows);
    free(t.by_id);
    free(t.by_cancel);
    free(t.events);
#ifdef ACE_JOINT_PREFILL
    free(t.joint);
#endif
#ifdef ACE_CORUN_PREFILL
    free(t.corun);
#endif
    free(t.decodes);
    return rc;
}
