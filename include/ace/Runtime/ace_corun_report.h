#ifndef ACE_RUNTIME_CORUN_REPORT_H
#define ACE_RUNTIME_CORUN_REPORT_H
#include <stdio.h>
#include <inttypes.h>
#include "ace/Runtime/ace_corun_policy.h"

/* Call only outside the measured interval. */
static inline void ace_corun_report(const ace_corun_record_t *r) {
    const ace_corun_window_t *w = &r->window;
    const ace_corun_point_t *p = &r->selected;
    printf("{\"catalog\":\"%s\",\"profile\":\"%s\",\"policy\":%u,\"solo_kernel\":%u,"
           "\"count\":%u,\"fallback\":%u,\"dispatched\":%u,\"bound_layers\":%u,"
           "\"corun4_layers\":%u,\"solo8_layers\":%u,"
           "\"actual_mode\":%u,\"actual_k_ovlp\":%u,"
           "\"selector_ticks\":%" PRIu64 ",\"decode_end_ticks\":%" PRIu64
           ",\"host_gate_wait_ticks\":%" PRIu64
           ",\"window\":{\"rows\":%u,\"pos\":%u,\"p_layers\":%u,\"d_layers\":%u,"
           "\"batch\":%u,\"kv_sum\":%" PRIu64 ",\"budget_us\":%u},"
           "\"selected\":{\"kernel\":%u,\"mode\":%u,\"k_ovlp\":%u,\"handover\":%u,"
           "\"feasible\":%u,\"roi_us\":%.12g,\"decode_us\":%.12g,"
           "\"host_gate_wait_us\":%.12g}}",
           r->catalog, r->profile, r->policy, r->solo_kernel, r->count, r->fallback,
           r->dispatched, r->bound_layers, r->corun4_layers, r->solo8_layers,
           r->actual_mode, r->actual_k_ovlp, r->selector_ticks, r->decode_end_ticks,
           r->host_gate_wait_ticks,
           w->rows, w->pos, w->p_layers, w->d_layers, w->batch, w->kv_sum, w->budget_us,
           p->kernel, p->mode, p->k_ovlp, p->handover, p->feasible,
           p->roi_us, p->decode_us, p->host_gate_wait_us);
}
#endif
