#include "ace/Runtime/ace_hetero_runtime.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static ace_scheduler_ctx_t g_sched_ctx;
_Thread_local int ace_tls_subworker = 0;

ace_scheduler_ctx_t *ace_scheduler_global(void) { return &g_sched_ctx; }

void ace_scheduler_reset(void) { memset(&g_sched_ctx, 0, sizeof(g_sched_ctx)); }

/* ---- Compiler-Lowered MLIR ABI Callbacks ---- */
void ace_runtime_apply_schedule_plan(int32_t pipeline_mode, int32_t prefill_ch_mask,
                                     int32_t pim_ch_mask, int32_t epoch_staged_kv,
                                     int32_t kv_epilogue_fused, int64_t est_ace_ns,
                                     int64_t est_pim_ns, int64_t est_makespan_ns) {
    if (ace_tls_subworker) return;
    g_sched_ctx.plan_callbacks++;
    g_sched_ctx.has_plan = 1;
    g_sched_ctx.active_plan.pipeline_mode = (uint32_t)pipeline_mode;
    g_sched_ctx.active_plan.prefill_ch_mask = (uint32_t)prefill_ch_mask;
    g_sched_ctx.active_plan.pim_ch_mask = (uint32_t)pim_ch_mask;
    g_sched_ctx.active_plan.epoch_staged_kv = (uint32_t)epoch_staged_kv;
    if (kv_epilogue_fused)
        g_sched_ctx.active_plan.kv_epilogue_fused = 1;
    g_sched_ctx.active_plan.est_ace_ns = (uint64_t)est_ace_ns;
    g_sched_ctx.active_plan.est_pim_ns = (uint64_t)est_pim_ns;
    g_sched_ctx.active_plan.est_makespan_ns = (uint64_t)est_makespan_ns;
    // The compiler callback is the runtime's selected action.  Keep an
    // explicit decision record so replay and production runs expose whether
    // the critical-path plan was accepted or had to fall back.
    g_sched_ctx.selected_pipeline_mode = (uint32_t)(pipeline_mode >= 0 ? pipeline_mode : 0);
    g_sched_ctx.schedule_fallback_reason = 0;
    if (!prefill_ch_mask || !pim_ch_mask || !epoch_staged_kv)
        g_sched_ctx.schedule_fallback_reason = 1; /* invalid overlap contract */
}

void ace_runtime_record_access_profile(int32_t chunk_id, int64_t flops,
                                       int64_t rd_bytes, int64_t wr_bytes,
                                       int64_t kv_bytes, int32_t ch_mask,
                                       int32_t preemptible, int32_t overlap_ok) {
    if (ace_tls_subworker) return;
    g_sched_ctx.profile_callbacks++;
    if (flops > 0) g_sched_ctx.observed_flops += (uint64_t)flops;
    if (rd_bytes > 0) g_sched_ctx.observed_rd_bytes += (uint64_t)rd_bytes;
    if (wr_bytes > 0) g_sched_ctx.observed_wr_bytes += (uint64_t)wr_bytes;
    if (kv_bytes > 0) g_sched_ctx.observed_kv_bytes += (uint64_t)kv_bytes;
    g_sched_ctx.last_chunk_id = chunk_id;
    g_sched_ctx.last_ch_mask = (uint32_t)ch_mask;
    if (preemptible) g_sched_ctx.preemptible_callbacks++;
    if (overlap_ok) g_sched_ctx.overlap_ok_callbacks++;
}

void ace_runtime_kv_publish(void *kv_ptr, int32_t layer_id, int32_t head_begin,
                            int32_t head_count, int32_t tok_begin,
                            int32_t tok_count, int32_t layout_kind) {
    (void)kv_ptr; (void)head_begin; (void)head_count; (void)layout_kind;
    if (!ace_tls_subworker) g_sched_ctx.kv_publish_callbacks++;
#ifdef ACE_ADDRESSED_PIM
    /* Only the V projection is complete. K, prefix and request generation
     * become visible together via ace_addressed_publish after the copy. */
    (void)layer_id; (void)tok_begin; (void)tok_count;
#else
    ace_kv_publish_fence(((uint64_t)(uint32_t)layer_id << 32) |
                         (uint64_t)(uint64_t)(uint32_t)(tok_begin + tok_count));
#endif
}

void ace_runtime_submit_ddr_pim_gemv(void *x, void *w, void *y,
                                     int32_t m, int32_t n, int32_t k,
                                     int32_t part, int32_t ch_mask) {
    (void)x; (void)w; (void)y;
    g_sched_ctx.pim_submit_callbacks++;
    // Preserve the compiler partition granularity in the doorbell descriptor.
    // The old path silently discarded `part` and always used a rank/16-chunk
    // descriptor, making channel/rank plans observationally identical.
    uint32_t rank_mask = 0x3u, num_chunks = 16u, gap_ns = 200u;
    switch (part) {
    case 0: rank_mask = 0x1u; num_chunks = 4u;  gap_ns = 100u; break; /* channel */
    case 1: rank_mask = 0x3u; num_chunks = 16u; gap_ns = 200u; break; /* rank */
    case 2: rank_mask = 0xFu; num_chunks = 32u; gap_ns = 100u; break; /* bank group */
    default:
        g_sched_ctx.schedule_fallback_reason = 2; /* unknown partition */
        break;
    }
    ace_pim_submit_async((uint32_t)m, (uint32_t)n, (uint32_t)k,
                         (uint32_t)ch_mask, rank_mask, num_chunks, gap_ns);
}

/* The NPU/LPDDR extension has an IR and ABI shape but no hardware backend in
 * the current ACEv1 runtime.  Define the symbols so experimental bundles fail
 * at the execution boundary with an explicit diagnostic instead of a linker
 * error or a silent no-op. */
void ace_runtime_submit_npu_gemm(void *lhs, void *rhs, void *out,
                                 int32_t m, int32_t n, int32_t k,
                                 int32_t engine, int32_t ch_mask,
                                 int32_t sram_bytes, int32_t fused_kv_dma) {
    (void)lhs; (void)rhs; (void)out; (void)m; (void)n; (void)k;
    (void)engine; (void)ch_mask; (void)sram_bytes; (void)fused_kv_dma;
    g_sched_ctx.npu_submit_callbacks++;
    g_sched_ctx.schedule_fallback_reason = 3;
    fputs("ACE runtime: NPU backend is not executable on this target\n", stderr);
    abort();
}

void ace_runtime_dma_barrier(int32_t engine_mask, int32_t dma_policy,
                             int32_t layer_id, int64_t kv_bytes) {
    (void)engine_mask; (void)dma_policy; (void)layer_id; (void)kv_bytes;
    g_sched_ctx.dma_barrier_callbacks++;
    g_sched_ctx.schedule_fallback_reason = 3;
    fputs("ACE runtime: NPU DMA backend is not executable on this target\n", stderr);
    abort();
}

void ace_runtime_apply_device_plan(int32_t host_engine, int32_t dram_kind,
                                   int32_t pipeline_mode, int32_t prefill_mask,
                                   int32_t pim_mask, int32_t sram_bytes,
                                   int32_t dma_policy, int32_t link_gbps,
                                   int64_t cpu_ns, int64_t npu_ns,
                                   int64_t pim_ns, int64_t makespan_ns) {
    (void)host_engine; (void)dram_kind; (void)pipeline_mode;
    (void)prefill_mask; (void)pim_mask; (void)sram_bytes;
    (void)dma_policy; (void)link_gbps; (void)cpu_ns; (void)npu_ns;
    (void)pim_ns; (void)makespan_ns;
    g_sched_ctx.device_plan_callbacks++;
    g_sched_ctx.schedule_fallback_reason = 3;
    fputs("ACE runtime: heterogeneous NPU device plan is not executable on this target\n", stderr);
    abort();
}
