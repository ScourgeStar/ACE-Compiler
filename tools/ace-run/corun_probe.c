/* Query one compiled 2A+2B corun catalog without requiring an ACE host. */
#include <inttypes.h>
#include <stdio.h>
#include "corun_catalog.h"

static void point(const ace_corun_point_t *p) {
    printf("{\"kernel\":%u,\"mode\":%u,\"k_ovlp\":%u,\"handover\":%u,"
           "\"feasible\":%u,\"roi_us\":%.17g,\"decode_us\":%.17g,"
           "\"host_gate_wait_us\":%.17g}",
           p->kernel, p->mode, p->k_ovlp, p->handover, p->feasible,
           p->roi_us, p->decode_us, p->host_gate_wait_us);
}

int main(void) {
    ace_corun_window_t w;
    uint32_t policy;
    int rc;
    while ((rc = scanf("%u %u %u %u %u %u %" SCNu64 " %u", &policy, &w.rows, &w.pos,
                       &w.p_layers, &w.d_layers, &w.batch, &w.kv_sum, &w.budget_us)) != EOF) {
        ace_corun_decision_t out;
        if (rc != 8 || ace_corun_decide(&ace_corun_catalog, policy, &w, &out)) return 2;
        printf("{\"catalog\":\"%s\",\"policy\":%u,\"fallback\":%u,\"solo_kernel\":%u,"
               "\"profile\":\"%s\",\"selected\":", ace_corun_catalog.id, policy, out.fallback,
               out.solo_kernel, ace_corun_catalog.variants[out.selected.kernel].id);
        point(&out.selected);
        printf(",\"options\":[");
        for (uint32_t i = 0; i < out.count; ++i) {
            if (i) putchar(',');
            point(&out.options[i]);
        }
        puts("]}");
    }
    return ferror(stdin) || ferror(stdout);
}
