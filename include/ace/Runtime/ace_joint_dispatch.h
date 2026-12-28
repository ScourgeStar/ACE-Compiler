#ifndef ACE_RUNTIME_JOINT_DISPATCH_H
#define ACE_RUNTIME_JOINT_DISPATCH_H

#ifdef ACE_JOINT_PREFILL
/* Bundle-local bindings. Include only in a dual-kernel translation unit. */
#include "joint_catalog.h"
#include "tensor_kernels.h"
#include "tf/tensor_kernels.h"

static inline const ace_tensor_kernels_t *ace_joint_table(unsigned kernel, unsigned m) {
    if (kernel == ACE_KERNEL_TF)
        return m == 16 ? &ace_tensor_m16_tf : m == 32 ? &ace_tensor_m32_tf :
               m == 64 ? &ace_tensor_m64_tf : NULL;
    if (kernel == ACE_KERNEL_TFP)
        return m == 16 ? &ace_tensor_m16 : m == 32 ? &ace_tensor_m32 :
               m == 64 ? &ace_tensor_m64 : NULL;
    return NULL;
}

/* Observe both tables installed on a job, including different local M for
 * attention and FFN. Reject mixed, missing or changed bindings within a slice. */
static inline int ace_joint_observe(ace_joint_record_t *r, const ace_tensor_job_t *job,
                                    unsigned local_m, unsigned ffn_local_m) {
    for (unsigned k = 0; k < 2; ++k) {
        if (job->kernels && job->ffn_kernels &&
            job->kernels == ace_joint_table(k, local_m) &&
            job->ffn_kernels == ace_joint_table(k, ffn_local_m)) {
            if (k != r->selected.kernel) return -1;
            r->dispatched = k;
            ++r->bound_layers;
            return 0;
        }
    }
    return -1;
}

static inline int ace_joint_select(ace_joint_record_t *r, unsigned policy, ace_joint_window_t w) {
    ace_joint_decision_t d;
    if (ace_joint_decide(&ace_joint_catalog, policy, &w, &d)) return -1;
    r->window = w;
    r->policy = policy;
    r->selected = d.selected;
    r->fallback = d.fallback;
    r->solo_kernel = d.solo_kernel;
    r->count = d.count;
    r->dispatched = 2; /* No Prefill binding on a Decode-only epoch. */
    r->bound_layers = 0;
    r->actual_mode = ACE_EXEC_SERIAL;
    r->selector_ticks = r->decode_end_ticks = 0;
    r->catalog = ace_joint_catalog.id;
    r->profile = ace_joint_catalog.variants[d.selected.kernel].id;
    return 0;
}
#endif /* ACE_JOINT_PREFILL */
#endif
