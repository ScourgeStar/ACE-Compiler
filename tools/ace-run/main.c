#include "ace/Runtime/ace_inference.h"
#include "model_kernels.h"
#ifdef ACE_JOINT_PREFILL
#include "ace/Runtime/ace_joint_report.h"
#endif
#ifdef ACE_CORUN_PREFILL
#include "ace/Runtime/ace_corun_report.h"
#endif
#ifdef ACE_TENSOR_PARALLEL
#include "tensor_kernels.h"
#if !defined(ACE_HOST_REFERENCE) && defined(__has_include)
#if __has_include("stage_profile.h")
#include "stage_profile.h"
#define ACE_HAS_COMPILED_STAGE_PROFILE 1
#endif
#endif
#endif
#ifdef ACE_TAIL_KERNELS
#include "tail_kernels.h"
#endif
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
#include "decode_ace_m16.h"
#endif
#include "metadata.h"
#include "plan.h"

#include <inttypes.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The x86 guest and the host adapter use the same little-endian wire format.
 * Read fixed-size word arrays, never native structs with implicit padding. */
_Static_assert(sizeof(float) == 4 && sizeof(size_t) >= 8, "requires FP32 and 64-bit host");
_Static_assert(sizeof(ace_program_commands) / sizeof(ace_program_commands[0]) ==
               ACE_PLAN_DECODE_COMMANDS_PER_LAYER, "invalid generated Decode plan");

static int read_batch(FILE *in, const ace_program_t *program, ace_batch_t *batch) {
    uint32_t header[7];
    if (fread(header, sizeof(uint32_t), 7, in) != 7 ||
        header[0] != 0x41434531 || (header[1] != 1 && header[1] != 2))
        return -1;
    const uint32_t slots = header[2], count = header[3], capacity = header[4];
    if (!count || count > 65536 || !slots || slots > count ||
        !capacity || capacity % 2 || capacity > INT32_MAX ||
        capacity - 1 > program->max_positions || header[5] > 1 || header[6] > 2)
        return -1;

    /* Zero selects the legacy 64 MiB mapping. Version 2 carries an explicit
     * page-aligned window as two little-endian words and a Decode limit. */
    uint32_t decode_batch = 1;
    size_t window_bytes = 0;
    if (header[1] == 2) {
        uint32_t extension[3];
        if (fread(extension, sizeof(uint32_t), 3, in) != 3) return -1;
        decode_batch = extension[0];
        window_bytes = extension[1] | ((uint64_t)extension[2] << 32);
        if (!decode_batch || decode_batch > slots || !window_bytes ||
            window_bytes % 4096 || window_bytes > ACE_MAX_OPERAND_BYTES)
            return -1;
    }
    ace_queue_request_t *requests = calloc(count, sizeof(*requests));
    const uint32_t **prompts = calloc(count, sizeof(*prompts));
    *batch = (ace_batch_t){.requests=requests, .prompts=prompts, .count=count,
        .slots=slots, .capacity=capacity, .capture=(int)header[5], .serial=(int)header[6],
        .decode_batch=decode_batch, .window_bytes=window_bytes};
    if (!requests || !prompts) return -1;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t row[5];
        if (fread(row, sizeof(uint32_t), 5, in) != 5) return -1;
        ace_queue_request_t *r = requests + i;
        *r = (ace_queue_request_t){.id=row[0], .arrival_epoch=row[1],
            .prompt_len=row[2], .max_new_tokens=row[3], .eos_token=row[4]};
        if (!r->id || !r->prompt_len || !r->max_new_tokens ||
            (i && r->arrival_epoch < requests[i-1].arrival_epoch) ||
            (r->eos_token != ACE_QUEUE_NONE && r->eos_token >= program->vocab_size))
            return -1;
        /* The first sample uses the final prompt row. Only subsequent
         * samples require additional positions in the KV cache. */
        uint64_t rows = (uint64_t)r->prompt_len + r->max_new_tokens - 1;
        if (rows > capacity || rows > program->max_positions) return -1;
        uint32_t *ids = malloc((size_t)r->prompt_len * sizeof(*ids));
        prompts[i] = ids;
        if (!ids || fread(ids, sizeof(*ids), r->prompt_len, in) != r->prompt_len)
            return -1;
        for (uint32_t j = 0; j < r->prompt_len; ++j)
            if (ids[j] >= program->vocab_size) return -1;
    }
    return fgetc(in) == EOF && !ferror(in) ? 0 : -1;
}

static int write_outputs(FILE *out, const ace_program_t *program,
                         const ace_batch_t *batch, const ace_result_t *result) {
    const ace_model_config_t *cfg = &program->cfg;
    const size_t width = (size_t)cfg->num_kv_heads * cfg->head_dim;
    for (uint32_t i = 0; i < batch->count; ++i) {
        const ace_queue_request_t *r = batch->requests + i;
        const ace_output_t *o = result->outputs + i;
        if (!o->tokens || o->slot >= batch->slots || !o->produced ||
            o->produced > r->max_new_tokens || o->rows != r->prompt_len + o->produced - 1)
            return -1;
        const uint32_t header[] = {r->id, r->prompt_len, o->produced, o->rows};
        if (fwrite(header, sizeof(uint32_t), 4, out) != 4 ||
            fwrite(batch->prompts[i], sizeof(uint32_t), r->prompt_len, out) != r->prompt_len ||
            fwrite(o->tokens, sizeof(uint32_t), o->produced, out) != o->produced)
            return -1;
        if (batch->capture) {
            const size_t logits = (size_t)o->produced * program->vocab_size;
            const size_t planes = (size_t)cfg->num_layers * 2 * o->rows;
            if (!o->logits || !o->kv || !planes || logits > SIZE_MAX / sizeof(float) ||
                width > SIZE_MAX / sizeof(uint16_t) / planes)
                return -1;
            const size_t kv = planes * width;
            if (fwrite(o->logits, sizeof(float), logits, out) != logits ||
                fwrite(o->kv, sizeof(uint16_t), kv, out) != kv)
                return -1;
        }
    }
    return 0;
}

#ifdef ACE_PAIRED_GQA_TP8
void ace_report_paired_gqa(const ace_result_t *r) {
    printf(",\"tp8_stolen\":%u,\"tp8_buckets\":[", r->tp8_stolen);
    for (unsigned b = 0; b < 3; ++b) {
        printf("%s{\"padded_m\":%u,\"split\":%" PRIu64 ",\"tail_calls\":[",
               b ? "," : "", 16u << b, r->tp8_split[b]);
        for (unsigned i = 0; i < 8; ++i)
            printf("%s%" PRIu64, i ? "," : "", r->tp8_tail_calls[b][i]);
        printf("]}");
    }
    putchar(']');
}
#endif

static int report(const ace_batch_t *batch, const ace_result_t *r) {
    uint32_t peak_decode_batch = 0;
    for (size_t i = 0; i < r->epochs; ++i) {
        const ace_queue_plan_t *e = r->events + i;
        if ((e->prefill != ACE_QUEUE_NONE && e->prefill >= batch->count) ||
            e->decode_count > batch->decode_batch || (e->decode_count && !e->decodes))
            return -1;
        for (uint32_t j = 0; j < e->decode_count; ++j)
            if (e->decodes[j] >= batch->count) return -1;
        if (e->decode_count > peak_decode_batch) peak_decode_batch = e->decode_count;
    }
    printf("ACE_RUN_JSON {\"epochs\":%zu,\"chunks\":%zu,\"decode_steps\":%zu,"
           "\"paired_steps\":%zu,\"peak_decode_batch\":%" PRIu32
           ",\"paired_decode_steps\":%zu,\"paired_in_flight_ticks\":%" PRIu64
           ",\"graph_events\":%" PRIu64 ",\"arena_bytes\":%zu,\"commands\":%" PRIu64
           ",\"plan_callbacks\":%" PRIu64 ",\"publications\":%" PRIu64 ",\"slots\":[",
           r->epochs, r->chunks, r->decode_steps, r->paired_steps, peak_decode_batch,
           r->paired_decode_steps, r->paired_in_flight_ticks, r->graph_events, r->arena_bytes,
           r->commands, r->plan_callbacks, r->publications);
    for (uint32_t i = 0; i < r->count; ++i)
        printf("%s%" PRIu32, i ? "," : "", r->outputs[i].slot);
    printf("],\"events\":[");
    for (size_t i = 0; i < r->epochs; ++i) {
        const ace_queue_plan_t *e = r->events + i;
        uint32_t a = e->prefill == ACE_QUEUE_NONE ? 0 : batch->requests[e->prefill].id;
        uint32_t b = e->decode_count ? batch->requests[e->decodes[0]].id : 0;
        printf("%s[%" PRIu64 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "]",
               i ? "," : "", e->epoch, a, b, e->chunk);
    }
    printf("],\"decode_batches\":[");
    for (size_t i = 0; i < r->epochs; ++i) {
        const ace_queue_plan_t *e = r->events + i;
        printf("%s[", i ? "," : "");
        for (uint32_t j = 0; j < e->decode_count; ++j)
            printf("%s%" PRIu32, j ? "," : "", batch->requests[e->decodes[j]].id);
        putchar(']');
    }
    printf("],\"prefill_layers\":%zu,\"layer_ranges\":[", r->prefill_layers);
    for (size_t i = 0; i < r->epochs; ++i)
        printf("%s[%u,%u]", i ? "," : "", r->events[i].layer_begin, r->events[i].layer_end);
#ifdef ACE_JOINT_PREFILL
    if (r->joint) {
        printf("],\"joint\":[");
        for (size_t i = 0; i < r->epochs; ++i) {
            if (i) putchar(',');
            ace_joint_report(&r->joint[i]);
        }
    }
#endif
#ifdef ACE_CORUN_PREFILL
    if (r->corun) {
        printf("],\"corun\":[");
        for (size_t i = 0; i < r->epochs; ++i) {
            if (i) putchar(',');
            ace_corun_report(&r->corun[i]);
        }
    }
#endif
    putchar(']');
#ifdef ACE_PAIRED_GQA_TP8
    ace_report_paired_gqa(r);
#endif
    printf(",\"dispatch_windows\":%" PRIu64 ",\"dispatch_checksum\":%" PRIu64
           ",\"pim_gate_windows\":%" PRIu64 ",\"pim_gate_wait_ticks\":%" PRIu64
           ",\"selected_pipeline_mode\":%" PRIu32 ",\"schedule_fallback_reason\":%" PRIu32 "}\n",
           r->dispatch_windows, r->dispatch_checksum, r->pim_gate_windows, r->pim_gate_wait_ticks,
           r->selected_pipeline_mode, r->schedule_fallback_reason);
    return fflush(stdout) || ferror(stdout) ? -1 : 0;
}

int ace_replay(const ace_program_t *, const char *, const char *, const char *);
int ace_live(const ace_program_t *, const char *);

/* Keep the P6 replay controller and its frozen output schema unchanged. */
static void replay_phase_report(const ace_result_t *s) {
    printf("ACE_PHASE_JSON {\"pim_gate_windows\":%" PRIu64 ",\"pim_gate_wait_ticks\":%" PRIu64 "}\n",
           s->pim_gate_windows, s->pim_gate_wait_ticks);
}

int main(int argc, char **argv) {
    const uint32_t one = 1;
    int argi = 1;
    int phase_requested = 0;
#ifdef ACE_JOINT_PREFILL
    unsigned joint_policy = ACE_JOINT_OFF;
#endif
#ifdef ACE_CORUN_PREFILL
    unsigned corun_policy = ACE_CORUN_OFF;
#endif
#if defined(ACE_JOINT_PREFILL) || defined(ACE_CORUN_PREFILL)
    unsigned decode_budget = 0, budget_set = 0;
#endif
    uint32_t slice_layers = 0;
    while (argi < argc) {
        if (!strcmp(argv[argi], "--prefill-threads") && argi + 1 < argc) {
            char *end;
            errno = 0;
            unsigned long pt = strtoul(argv[argi + 1], &end, 10);
            if (errno || *end || (pt != 1 && pt != 2 && pt != 4 && pt != 8)) {
                fprintf(stderr, "ace-run: invalid Prefill thread count\n");
                return EXIT_FAILURE;
            }
            ace_prefill_threads = pt;
            argi += 2;
        } else if (!strcmp(argv[argi], "--attention-order") && argi + 1 < argc) {
            const char *order = argv[argi+1];
            if (!strcmp(order, "zigzag")) ace_attention_order = ACE_ATTN_ZIGZAG;
            else if (!strcmp(order, "contiguous")) ace_attention_order = ACE_ATTN_CONTIGUOUS;
            else if (!strcmp(order, "fused")) ace_attention_order = ACE_ATTN_FUSED;
            else return EXIT_FAILURE;
            argi += 2;
        } else if (!strcmp(argv[argi], "--prefill-slice-layers") && argi + 1 < argc) {
            const char *arg = argv[argi+1];
            char *end;
            errno = 0;
            unsigned long k = strtoul(arg, &end, 10);
            if (errno || arg == end || *end || *arg == '-' || k > UINT32_MAX)
                return EXIT_FAILURE;
            slice_layers = (uint32_t)k;
            argi += 2;
        } else if (!strcmp(argv[argi], "--decode-thread")) {
            ace_decode_thread = 1;
            argi += 1;
        } else if (!strcmp(argv[argi], "--fast-zero-weights")) {
            ace_fast_zero_weights = 1;
            argi += 1;
        } else if (!strcmp(argv[argi], "--tpot-slo-ns") && argi + 1 < argc) {
            char *end;
            errno = 0;
            unsigned long long v = strtoull(argv[argi + 1], &end, 10);
            if (errno || *end || argv[argi + 1][0] == '-') return EXIT_FAILURE;
            ace_tpot_slo_ns = (uint64_t)v;
            argi += 2;
        } else if (!strcmp(argv[argi], "--ttft-slo-ns") && argi + 1 < argc) {
            char *end;
            errno = 0;
            unsigned long long v = strtoull(argv[argi + 1], &end, 10);
            if (errno || *end || argv[argi + 1][0] == '-') return EXIT_FAILURE;
            ace_ttft_slo_ns = (uint64_t)v;
            argi += 2;
        } else if (!strcmp(argv[argi], "--slice-coarse") && argi + 1 < argc) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(argv[argi + 1], &end, 10);
            if (errno || *end || argv[argi + 1][0] == '-' || v > UINT32_MAX) return EXIT_FAILURE;
            ace_slice_coarse = (uint32_t)v;
            argi += 2;
        } else if (!strcmp(argv[argi], "--scheduler-policy") && argi + 1 < argc) {
            const char *sp = argv[argi + 1];
            if (!strcmp(sp, "cadence")) ace_scheduler_policy = ACE_SCHED_CADENCE;
            else if (!strcmp(sp, "compiler-profile")) ace_scheduler_policy = ACE_SCHED_COMPILER_PROFILE;
            else if (!strcmp(sp, "compiler-permuted")) ace_scheduler_policy = ACE_SCHED_COMPILER_PERMUTED;
            else if (!strcmp(sp, "r-grid")) ace_scheduler_policy = ACE_SCHED_R_GRID;
            else return EXIT_FAILURE;
            argi += 2;
        } else if (!strcmp(argv[argi], "--scheduler-perm-shift") && argi + 1 < argc) {
            char *end;
            errno = 0;
            unsigned long sh = strtoul(argv[argi + 1], &end, 10);
            if (errno || *end || sh < 1UL || sh > 3UL) return EXIT_FAILURE;
            ace_scheduler_perm_shift = (uint32_t)sh;
            argi += 2;
#ifdef ACE_JOINT_PREFILL
        } else if (!strcmp(argv[argi], "--joint-policy") && argi + 1 < argc) {
            const char *name = argv[argi+1];
            if (joint_policy) return EXIT_FAILURE;
            if (!strcmp(name, "joint")) joint_policy = ACE_JOINT_SEARCH;
            else if (!strcmp(name, "sequential")) joint_policy = ACE_JOINT_SEQUENTIAL;
            else if (!strcmp(name, "tf")) joint_policy = ACE_JOINT_TF_ONLY;
            else if (!strcmp(name, "tfp")) joint_policy = ACE_JOINT_TFP_ONLY;
            else return EXIT_FAILURE;
            argi += 2;
#endif
#ifdef ACE_CORUN_PREFILL
        } else if (!strcmp(argv[argi], "--corun-policy") && argi + 1 < argc) {
            const char *name = argv[argi+1];
            if (corun_policy) return EXIT_FAILURE;
            if (!strcmp(name, "joint")) corun_policy = ACE_CORUN_JOINT;
            else if (!strcmp(name, "sequential")) corun_policy = ACE_CORUN_SEQUENTIAL;
            else if (!strcmp(name, "joint_2a")) corun_policy = ACE_CORUN_2A_ONLY;
            else if (!strcmp(name, "joint_2b")) corun_policy = ACE_CORUN_2B_ONLY;
            else if (!strcmp(name, "corun4")) corun_policy = ACE_CORUN_FIXED_CORUN4;
            else if (!strcmp(name, "solo8")) corun_policy = ACE_CORUN_FIXED_SOLO8;
            else return EXIT_FAILURE;
            argi += 2;
#endif
#if defined(ACE_JOINT_PREFILL) || defined(ACE_CORUN_PREFILL)
        } else if (!strcmp(argv[argi], "--decode-budget-us") && argi + 1 < argc) {
            const char *value = argv[argi+1];
            char *end;
            errno = 0;
            unsigned long v = strtoul(value, &end, 10);
            if (budget_set || errno || *value < '0' || *value > '9' || *end ||
                v > UINT32_MAX) return EXIT_FAILURE;
            decode_budget = (unsigned)v;
            budget_set = 1;
            argi += 2;
#endif
        } else if (!strcmp(argv[argi], "--pim-phase-aware") || !strcmp(argv[argi], "--pim-phase-basic")) {
            /* Equal-length control for gem5 SE argv layout. */
            if (phase_requested) return EXIT_FAILURE;
            phase_requested = 1;
            ace_pim_phase_aware = !strcmp(argv[argi], "--pim-phase-aware");
            argi += 1;
        } else {
            break;
        }
    }
    int rem = argc - argi;
    char **rargv = argv + argi;
    int replay = rem == 4 && !strcmp(rargv[0], "--replay");
    int live = rem == 2 && !strcmp(rargv[0], "--live");
    if (!live && !replay && (rem != 3 || !strcmp(rargv[0], rargv[2]) || !strcmp(rargv[1], rargv[2]))) {
        fprintf(stderr, "Usage: ace-run [--prefill-slice-layers K] [--prefill-threads 1|2|4|8] [--attention-order fused|contiguous|zigzag] [--decode-thread] [--pim-phase-aware|--pim-phase-basic] WEIGHTS REQUESTS OUTPUT\n");
        return EXIT_FAILURE;
    }
    if (*(const unsigned char *)&one != 1) {
        fprintf(stderr, "ace-run requires a little-endian host\n");
        return EXIT_FAILURE;
    }
#if defined(ACE_JOINT_PREFILL) || defined(ACE_CORUN_PREFILL)
    {
        unsigned any_dual = 0
#ifdef ACE_JOINT_PREFILL
            | joint_policy
#endif
#ifdef ACE_CORUN_PREFILL
            | corun_policy
#endif
            ;
        if ((!any_dual && budget_set) || (any_dual && (live || phase_requested)))
            return EXIT_FAILURE;
        if (any_dual) phase_requested = 1;
    }
#endif
    const ace_program_t program = {
#ifdef ACE_JOINT_PREFILL
        .joint_policy=joint_policy,
#endif
#ifdef ACE_CORUN_PREFILL
        .corun_policy=corun_policy,
#endif
#if defined(ACE_JOINT_PREFILL) || defined(ACE_CORUN_PREFILL)
        .decode_budget_us=decode_budget,
#endif
        .on_stream_finish=replay && phase_requested ? replay_phase_report : NULL,
        .cfg=model_get_model_config(), .kernels=model_get_kernel_table(),
#ifdef ACE_TENSOR_PARALLEL
        .tensor_m16=&ace_tensor_m16, .tensor_m32=&ace_tensor_m32, .tensor_m64=&ace_tensor_m64,
#endif
#if defined(ACE_TAIL_KERNELS) && !defined(ACE_HOST_REFERENCE)
        .kernels_m16=model_m16_get_kernel_table(),
        .kernels_m32=model_m32_get_kernel_table(),
#endif
#if ACE_CPU_ACE_DECODE && !defined(ACE_HOST_REFERENCE)
        .dec_m16={
            &model_dec16_q_proj, &model_dec16_k_proj, &model_dec16_v_proj,
            &model_dec16_o_proj, &model_dec16_gate_proj, &model_dec16_up_proj,
            &model_dec16_down_proj
        },
#endif
        .vocab_size=ACE_VOCAB_SIZE, .max_positions=ACE_MAX_POSITIONS, .tied=ACE_TIED,
        .prefill_mask=ACE_PLAN_PREFILL_CHANNEL_MASK, .pim_mask=ACE_PLAN_PIM_CHANNEL_MASK,
        .pipeline_mode=ACE_PLAN_PIPELINE_MODE, .staged=ACE_PLAN_EPOCH_STAGED_KV,
        .adaptive_min_kv=ace_adaptive_min_kv,
        .adaptive_min_kv_dedicated=ace_adaptive_min_kv_dedicated,
        .commands=ace_program_commands, .command_count=ACE_PLAN_DECODE_COMMANDS_PER_LAYER,
        .graph=&ace_program_graph, .prefill_slice_layers=slice_layers
#ifdef ACE_HAS_COMPILED_STAGE_PROFILE
        , .stage_profile=&ace_compiled_stage_profile
#endif
    };
    if (program.cfg.num_layers <= 0 || slice_layers > (uint32_t)program.cfg.num_layers)
        return EXIT_FAILURE;
    if (live) return ace_live(&program, rargv[1]);
    if (replay) {
        if (!strcmp(rargv[1], rargv[3]) || !strcmp(rargv[2], rargv[3])) return EXIT_FAILURE;
        return ace_replay(&program, rargv[1], rargv[2], rargv[3]);
    }
    ace_batch_t batch = {0};
    ace_result_t result = {0};
    int status = EXIT_FAILURE;
    FILE *in = fopen(rargv[1], "rb");
    if (!in) {
        perror(rargv[1]);
        goto done;
    }
    int failed = read_batch(in, &program, &batch);
    if (fclose(in) || failed) {
        fprintf(stderr, "ace-run: invalid request file %s\n", rargv[1]);
        goto done;
    }
    if (ace_execute(&program, rargv[0], &batch, &result) || result.count != batch.count) {
        fprintf(stderr, "ace-run: inference failed\n");
        goto done;
    }
    FILE *out = fopen(rargv[2], "wb");
    if (!out) {
        perror(rargv[2]);
        goto done;
    }
    failed = write_outputs(out, &program, &batch, &result);
    if (fclose(out) || failed || report(&batch, &result)) {
        fprintf(stderr, "ace-run: output failed\n");
        goto done;
    }
    status = EXIT_SUCCESS;
done:
    ace_result_destroy(&result);
    for (uint32_t i = 0; batch.prompts && i < batch.count; ++i)
        free((void *)batch.prompts[i]);
    free((void *)batch.prompts);
    free((void *)batch.requests);
    return status;
}
