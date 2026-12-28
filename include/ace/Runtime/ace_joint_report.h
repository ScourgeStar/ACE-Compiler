#ifndef ACE_RUNTIME_JOINT_REPORT_H
#define ACE_RUNTIME_JOINT_REPORT_H
#include <stdio.h>
#include <inttypes.h>
#include "ace/Runtime/ace_joint_policy.h"

/* Call only outside the measured interval. */
static inline void ace_joint_report(const ace_joint_record_t *r) {
    const ace_joint_window_t *w = &r->window;
    const ace_joint_point_t *p = &r->selected;
    printf("{\"catalog\":\"%s\",\"profile\":\"%s\",\"policy\":%u,\"solo_kernel\":%u,"
           "\"count\":%u,\"fallback\":%u,\"dispatched\":%u,\"bound_layers\":%u,"
           "\"actual_mode\":%u,\"selector_ticks\":%" PRIu64 ",\"decode_end_ticks\":%" PRIu64
           ",\"window\":{\"rows\":%u,\"pos\":%u,\"p_layers\":%u,\"d_layers\":%u,"
           "\"batch\":%u,\"kv_sum\":%" PRIu64 ",\"budget_us\":%u},"
           "\"selected\":{\"kernel\":%u,\"mode\":%u,\"feasible\":%u,"
           "\"roi_us\":%.12g,\"decode_us\":%.12g}}",
           r->catalog, r->profile, r->policy, r->solo_kernel, r->count, r->fallback,
           r->dispatched, r->bound_layers, r->actual_mode, r->selector_ticks, r->decode_end_ticks,
           w->rows, w->pos, w->p_layers, w->d_layers, w->batch, w->kv_sum, w->budget_us,
           p->kernel, p->mode, p->feasible, p->roi_us, p->decode_us);
}
#endif
