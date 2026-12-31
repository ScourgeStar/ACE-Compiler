/* One resident worker with a synchronous, length-bounded binary control
 * channel. JSON validation, waiting FIFO and wall time belong to the caller. */
#include "ace/Runtime/ace_inference.h"
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>

static int words(uint32_t *out, size_t count) {
    return fread(out, sizeof(*out), count, stdin) == count;
}

int ace_live(const ace_program_t *program, const char *weights) {
    uint32_t h[7];
    if (!words(h,7) || h[0]!=0x41434553 || !h[1] || h[1]>65536 || !h[2] ||
        !h[3] || h[4]>2) return 1;
    ace_batch_t opts = {.slots=h[1],.capacity=h[2],.decode_batch=h[3],.serial=h[4],
                        .window_bytes=h[5] | ((uint64_t)h[6]<<32)};
    if (!opts.window_bytes) return 1;
    ace_stream_t *s = ace_stream_open(program,weights,&opts);
    if (!s) return 1;
    int rc = EXIT_FAILURE;
    puts("{\"ready\":true}");
    while (!fflush(stdout)) {
        uint32_t op;
        if (!words(&op,1)) break;
        if (op == 1) {
            uint32_t row[4], slot;
            if (!words(row,4) || !row[1] || row[1]>opts.capacity) break;
            ace_queue_request_t r = {.id=row[0],.prompt_len=row[1],
                .max_new_tokens=row[2],.eos_token=row[3]};
            uint32_t *prompt = malloc((size_t)r.prompt_len*sizeof(*prompt));
            if (!prompt) break;
            int ok = words(prompt,r.prompt_len) && ace_stream_offer(s,&r,prompt,&slot)==1;
            free(prompt);
            if (!ok) break;
            printf("{\"slot\":%u,\"ready\":false}\n",slot);
        } else if (op == 2) {
            uint32_t id;
            if (!words(&id,1) || ace_stream_cancel(s,id)!=1) break;
            printf("{\"cancelled\":%u,\"ready\":%d}\n",id,!!ace_stream_ready(s));
        } else if (op == 3) {
            ace_step_t e;
            if (ace_stream_step(s,&e)!=1) break;
            printf("{\"epoch\":%" PRIu64 ",\"prefill\":%u,\"chunk\":%u,"
                   "\"layer_begin\":%u,\"layer_end\":%u,\"decodes\":[",
                   e.epoch,e.prefill,e.chunk,e.layer_begin,e.layer_end);
            for (unsigned i=0;i<e.ndecode;++i) printf("%s%u",i?",":"",e.decodes[i]);
            printf("],\"samples\":[");
            for (unsigned i=0;i<e.nsamples;++i)
                printf("%s[%u,%u,%u]",i?",":"",e.samples[i].id,e.samples[i].token,e.samples[i].done);
            printf("],\"ready\":%d}\n",!!ace_stream_ready(s));
        } else if (op == 4) {
            ace_result_t r = {0};
            if (ace_stream_finish(s,&r)) break;
            printf("{\"epochs\":%zu,\"chunks\":%zu,\"prefill_layers\":%zu,"
                   "\"decode_steps\":%zu,\"paired_steps\":%zu,"
                   "\"graph_events\":%" PRIu64 ",\"commands\":%" PRIu64 ",\"publications\":%" PRIu64
                   ",\"arena_bytes\":%zu,\"plan_callbacks\":%" PRIu64 ",\"paired_in_flight_ticks\":%" PRIu64
                   ",\"dispatch_windows\":%" PRIu64 ",\"dispatch_checksum\":%" PRIu64
                   ",\"pim_gate_windows\":%" PRIu64 ",\"pim_gate_wait_ticks\":%" PRIu64
                   ",\"selected_pipeline_mode\":%" PRIu32 ",\"schedule_fallback_reason\":%" PRIu32,
                   r.epochs,r.chunks,r.prefill_layers,r.decode_steps,r.paired_steps,
                   r.graph_events,r.commands,r.publications,
                   r.arena_bytes,r.plan_callbacks,r.paired_in_flight_ticks,
                   r.dispatch_windows,r.dispatch_checksum,r.pim_gate_windows,r.pim_gate_wait_ticks,
                   r.selected_pipeline_mode,r.schedule_fallback_reason);
#ifdef ACE_PAIRED_GQA_TP8
            extern void ace_report_paired_gqa(const ace_result_t *);
            ace_report_paired_gqa(&r);
#endif
            puts("}");
            rc = fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
            break;
        } else break;
    }
    ace_stream_destroy(s);
    return rc;
}
