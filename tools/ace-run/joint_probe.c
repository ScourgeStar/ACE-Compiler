/* Query one compiled catalog without requiring an ACE host or a second predictor. */
#include <inttypes.h>
#include <stdio.h>
#include "joint_catalog.h"

static void point(const ace_joint_point_t *p) {
    printf("{\"kernel\":%u,\"mode\":%u,\"feasible\":%u,\"roi_us\":%.17g,"
           "\"decode_us\":%.17g}", p->kernel, p->mode, p->feasible, p->roi_us, p->decode_us);
}

int main(void) {
    ace_joint_window_t w;
    uint32_t policy;
    int rc;
    while ((rc = scanf("%u %u %u %u %u %u %" SCNu64 " %u", &policy, &w.rows, &w.pos,
                       &w.p_layers, &w.d_layers, &w.batch, &w.kv_sum, &w.budget_us)) != EOF) {
        ace_joint_decision_t out;
        if (rc != 8 || ace_joint_decide(&ace_joint_catalog, policy, &w, &out)) return 2;
        printf("{\"catalog\":\"%s\",\"policy\":%u,\"fallback\":%u,\"solo_kernel\":%u,"
               "\"profile\":\"%s\",\"selected\":", ace_joint_catalog.id, policy, out.fallback,
               out.solo_kernel, ace_joint_catalog.variants[out.selected.kernel].id);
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
