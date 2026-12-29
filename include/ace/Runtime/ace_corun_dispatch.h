#ifndef ACE_RUNTIME_CORUN_DISPATCH_H
#define ACE_RUNTIME_CORUN_DISPATCH_H

#ifdef ACE_CORUN_PREFILL
/* Bundle-local dual-concurrency bindings (CORUN4 TP4/FFN4 + SOLO8 TP4/FFN8). */
#include "corun_catalog.h"
#include "tensor_kernels.h"
#include "corun/tensor_kernels.h"

static inline const ace_tensor_kernels_t *ace_corun_table(unsigned kernel, unsigned m) {
    if (kernel == ACE_CORUN_KERNEL_CORUN4)
        return m == 16 ? &ace_tensor_m16_corun : m == 32 ? &ace_tensor_m32_corun :
               m == 64 ? &ace_tensor_m64_corun : NULL;
    if (kernel == ACE_CORUN_KERNEL_SOLO8)
        return m == 16 ? &ace_tensor_m16 : m == 32 ? &ace_tensor_m32 :
               m == 64 ? &ace_tensor_m64 : NULL;
    return NULL;
}

static inline unsigned ace_corun_layer_kernel(const ace_corun_record_t *r,
                                              unsigned layer_idx, int dec_finished) {
    if (!r->selected.handover)
        return r->selected.kernel;
    if (r->selected.mode == ACE_CORUN_MODE_SERIAL || r->selected.k_ovlp == 0u ||
        layer_idx >= r->selected.k_ovlp || dec_finished)
        return ACE_CORUN_KERNEL_SOLO8;
    return r->selected.kernel;
}

/* Verify per-layer kernel & grid consistency and log CORUN4/SOLO8 layer counts. */
static inline int ace_corun_observe(ace_corun_record_t *r, const ace_tensor_job_t *job,
                                    unsigned local_m, unsigned ffn_local_m,
                                    int dec_finished) {
    unsigned idx = r->bound_layers;
    if (idx >= r->window.p_layers) return -1;
    unsigned exp_k = ace_corun_layer_kernel(r, idx, dec_finished);
    if (!job->kernels || !job->ffn_kernels ||
        job->kernels != ace_corun_table(exp_k, local_m) ||
        job->ffn_kernels != ace_corun_table(exp_k, ffn_local_m))
        return -1;
    if (exp_k == ACE_CORUN_KERNEL_CORUN4) {
        if (job->tp != 4 || job->ffn_tp != 4 || job->groups != 1 || job->ffn_groups != 1)
            return -1;
        ++r->corun4_layers;
    } else if (exp_k == ACE_CORUN_KERNEL_SOLO8) {
        if (job->tp != 4 || job->ffn_tp != 8 || job->ffn_groups != 1)
            return -1;
        ++r->solo8_layers;
    } else {
        return -1;
    }
    ++r->bound_layers;
    if (r->corun4_layers && r->solo8_layers)
        r->dispatched = 3u; /* Dynamic CORUN4 -> SOLO8 handover occurred */
    else
        r->dispatched = exp_k;
    return 0;
}

static inline int ace_corun_select(ace_corun_record_t *r, unsigned policy, ace_corun_window_t w) {
    ace_corun_decision_t d;
    if (ace_corun_decide(&ace_corun_catalog, policy, &w, &d)) return -1;
    r->window = w;
    r->policy = policy;
    r->selected = d.selected;
    r->fallback = d.fallback;
    r->solo_kernel = d.solo_kernel;
    r->count = d.count;
    r->dispatched = 2u; /* No Prefill binding on a Decode-only epoch. */
    r->bound_layers = 0u;
    r->corun4_layers = 0u;
    r->solo8_layers = 0u;
    r->actual_mode = ACE_CORUN_MODE_SERIAL;
    r->actual_k_ovlp = 0u;
    r->selector_ticks = 0ULL;
    r->decode_end_ticks = 0ULL;
    r->host_gate_wait_ticks = 0ULL;
    r->catalog = ace_corun_catalog.id;
    r->profile = ace_corun_catalog.variants[d.selected.kernel].id;
    return 0;
}
#endif /* ACE_CORUN_PREFILL */
#endif /* ACE_RUNTIME_CORUN_DISPATCH_H */
