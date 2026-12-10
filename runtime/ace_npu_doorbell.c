#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <stdint.h>

/*
 * Uncacheable MMIO Control BAR for gem5 `AceNpuAccelerator` (DmaDevice at PA=VA=0x80001000).
 *
 * Register Map (64-bit LE):
 *   0x00 (W): REG_MN           = low32(m_dim) | (high32(n_dim) << 32)
 *   0x08 (W): REG_K_FLAGS      = low32(k_dim) | (high32(flags) << 32)
 *               flags bit0 = fused_pim_kv_dma (writeback KV via DMA)
 *               flags bit1 = is_pcie_link (discrete PCIe/CXL NPU link KV mode)
 *               flags bit2 = dma_copy_only (pure KV DMA copy, 0 systolic MACs)
 *   0x10 (W): REG_DMA_RD_PA    = physical address for NPU weight/act DMA read stream
 *   0x18 (W): REG_DMA_WR_PA    = physical address for NPU output / KV DMA writeback
 *   0x20 (W): REG_DMA_RD_BYTES = weight/act DRAM read bytes to model & stream
 *   0x28 (W): REG_DMA_WR_BYTES = output/KV DRAM write bytes to stream via real DMA
 *   0x30 (W): REG_SUBMIT       = launch async NPU GEMM / DMA job
 *   0x38 (R): REG_STATUS       = 0 idle, 1 busy (in-flight DMA or systolic compute)
 *   0x40 (R): REG_DONE_TICK    = completion tick (ps) of most recent job
 *   0x48 (R): REG_BUSY_TICKS   = cumulative NPU active ticks (ps)
 *   0x50 (R): REG_STALL_TICKS  = cumulative NPU DMA stall/backpressure ticks (ps)
 *   0x58 (R): REG_RD_BYTES_TOT = cumulative real DMA read bytes issued to membus
 *   0x60 (R): REG_WR_BYTES_TOT = cumulative real DMA write bytes issued to membus
 *   0x68 (R): REG_POOL0_PA     = physical base address of Pool 0 (NPU/Prefill channels)
 *   0x70 (R): REG_POOL1_PA     = physical base address of Pool 1 (PIM/Decode channels)
 */

#define ACE_NPU_BAR_VA    0x80001000ULL
#define NPU_REG_MN        0x00ULL
#define NPU_REG_K_FLAGS   0x08ULL
#define NPU_REG_RD_PA     0x10ULL
#define NPU_REG_WR_PA     0x18ULL
#define NPU_REG_RD_BYTES  0x20ULL
#define NPU_REG_WR_BYTES  0x28ULL
#define NPU_REG_SUBMIT    0x30ULL
#define NPU_REG_STATUS    0x38ULL
#define NPU_REG_DONE_TICK 0x40ULL
#define NPU_REG_BUSY_TK   0x48ULL
#define NPU_REG_STALL_TK  0x50ULL
#define NPU_REG_RD_TOT    0x58ULL
#define NPU_REG_WR_TOT    0x60ULL
#define NPU_REG_POOL0_PA  0x68ULL
#define NPU_REG_POOL1_PA  0x70ULL

static uint64_t g_npu_submit_cnt = 0;

#ifdef ACE_GEM5_DOORBELL
static inline void npu_mmio_write64(uint64_t off, uint64_t val) {
    volatile uint64_t *reg = (volatile uint64_t *)(uintptr_t)(ACE_NPU_BAR_VA + off);
    __asm__ __volatile__("sfence" ::: "memory");
    *reg = val;
    __asm__ __volatile__("mfence" ::: "memory");
}

static inline uint64_t npu_mmio_read64(uint64_t off) {
    volatile uint64_t *reg = (volatile uint64_t *)(uintptr_t)(ACE_NPU_BAR_VA + off);
    __asm__ __volatile__("lfence" ::: "memory");
    uint64_t v = *reg;
    __asm__ __volatile__("lfence" ::: "memory");
    return v;
}
#else
static uint64_t g_stub_npu_rd = 0;
static uint64_t g_stub_npu_wr = 0;
static uint64_t g_stub_npu_busy = 0;
static uint64_t g_stub_cur_rd_bytes = 0;
static uint64_t g_stub_cur_wr_bytes = 0;

static inline void npu_mmio_write64(uint64_t off, uint64_t val) {
    if (off == NPU_REG_RD_BYTES) g_stub_cur_rd_bytes = val;
    else if (off == NPU_REG_WR_BYTES) g_stub_cur_wr_bytes = val;
    else if (off == NPU_REG_SUBMIT) {
        g_stub_npu_rd += g_stub_cur_rd_bytes;
        g_stub_npu_wr += g_stub_cur_wr_bytes;
        g_stub_npu_busy += 50000ULL;
    }
}

static inline uint64_t npu_mmio_read64(uint64_t off) {
    switch (off) {
        case NPU_REG_STATUS:    return 0ULL;
        case NPU_REG_DONE_TICK: return ace_hw_cur_tick();
        case NPU_REG_BUSY_TK:   return g_stub_npu_busy;
        case NPU_REG_STALL_TK:  return 0ULL;
        case NPU_REG_RD_TOT:    return g_stub_npu_rd;
        case NPU_REG_WR_TOT:    return g_stub_npu_wr;
        case NPU_REG_POOL0_PA:  return 0x10000000ULL;
        case NPU_REG_POOL1_PA:  return 0x60000000ULL;
        default:                return 0ULL;
    }
}
#endif

uint64_t ace_npu_get_pool0_pa(void)       { return npu_mmio_read64(NPU_REG_POOL0_PA); }
uint64_t ace_npu_get_pool1_pa(void)       { return npu_mmio_read64(NPU_REG_POOL1_PA); }
uint64_t ace_npu_get_done_tick(void)      { return npu_mmio_read64(NPU_REG_DONE_TICK); }
uint64_t ace_npu_get_busy_ticks(void)     { return npu_mmio_read64(NPU_REG_BUSY_TK); }
uint64_t ace_npu_get_dma_stall_ticks(void){ return npu_mmio_read64(NPU_REG_STALL_TK); }
uint64_t ace_npu_get_dma_read_bytes(void) { return npu_mmio_read64(NPU_REG_RD_TOT); }
uint64_t ace_npu_get_dma_write_bytes(void){ return npu_mmio_read64(NPU_REG_WR_TOT); }
int      ace_npu_is_busy(void)            { return npu_mmio_read64(NPU_REG_STATUS) != 0ULL; }
uint64_t ace_npu_get_submit_count(void)   { return g_npu_submit_cnt; }
void     ace_npu_reset_counters(void)     { g_npu_submit_cnt = 0; }

void ace_npu_submit_gemm_async(uint32_t m_dim, uint32_t n_dim, uint32_t k_dim,
                               uint64_t dma_read_pa, uint64_t dma_write_pa,
                               uint64_t dma_read_bytes, uint32_t kv_write_bytes,
                               uint32_t flags) {
    npu_mmio_write64(NPU_REG_MN, ((uint64_t)n_dim << 32) | (uint64_t)m_dim);
    npu_mmio_write64(NPU_REG_K_FLAGS, ((uint64_t)flags << 32) | (uint64_t)k_dim);
    npu_mmio_write64(NPU_REG_RD_PA, dma_read_pa);
    npu_mmio_write64(NPU_REG_WR_PA, dma_write_pa);
    npu_mmio_write64(NPU_REG_RD_BYTES, dma_read_bytes);
    npu_mmio_write64(NPU_REG_WR_BYTES, (uint64_t)kv_write_bytes);
    npu_mmio_write64(NPU_REG_SUBMIT, ++g_npu_submit_cnt);
}

void ace_npu_dma_kv_transfer_async(uint64_t src_pa, uint64_t dst_pa,
                                   uint32_t kv_bytes, uint32_t is_pcie_link) {
    uint32_t flags = (1u << 2) | (is_pcie_link ? (1u << 1) : 0u);
    ace_npu_submit_gemm_async(1u, 1u, 1u, src_pa, dst_pa,
                              (uint64_t)kv_bytes, kv_bytes, flags);
}

uint64_t ace_npu_wait_idle(void) {
    uint64_t t0 = ace_hw_cur_tick();
    while (ace_npu_is_busy()) {
        for (volatile int k = 0; k < 128; ++k) {
            __asm__ __volatile__("pause");
        }
    }
    uint64_t t1 = ace_hw_cur_tick();
    return (t1 > t0) ? (t1 - t0) : 0ULL;
}

/* ---- MLIR-Lowered Multi-Backend ABI Callbacks (`ace.npu_gemm`, `ace.dma_barrier`, `ace.hetero_device_plan`) ---- */
void ace_runtime_submit_npu_gemm(void *lhs, void *rhs, void *out,
                                 int32_t m_dim, int32_t n_dim, int32_t k_dim,
                                 int32_t host_engine_kind, int32_t channel_mask,
                                 int32_t sram_bytes, int32_t fused_pim_kv_dma) {
    (void)lhs; (void)rhs; (void)out; (void)channel_mask; (void)sram_bytes;
    ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    ctx->npu_submit_callbacks++;
    uint64_t rd_bytes = 2ULL * (uint64_t)n_dim * (uint64_t)k_dim +
                        2ULL * (uint64_t)m_dim * (uint64_t)k_dim;
    uint32_t wr_bytes = fused_pim_kv_dma ? (uint32_t)(2ULL * (uint64_t)m_dim * (uint64_t)n_dim) : 0u;
    uint32_t flags = (fused_pim_kv_dma ? 1u : 0u) | ((host_engine_kind == 2) ? 2u : 0u);
    uint64_t p0 = ace_npu_get_pool0_pa();
    uint64_t p1 = ace_npu_get_pool1_pa();
    uint64_t wr_pa = (ctx->active_device_plan.dma_kv_policy == ACE_DMA_KV_DIRECT) ? p1 : (p0 + 0x01000000ULL);
    ace_npu_submit_gemm_async((uint32_t)m_dim, (uint32_t)n_dim, (uint32_t)k_dim,
                              p0, wr_pa, rd_bytes, wr_bytes, flags);
}

void ace_runtime_dma_barrier(int32_t engine_mask, int32_t dma_kv_policy,
                             int32_t layer_id, int64_t kv_bytes) {
    (void)engine_mask;
    ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    ctx->dma_barrier_callbacks++;
    ace_npu_wait_idle();
    if (dma_kv_policy == ACE_DMA_KV_EPOCH_STAGED && kv_bytes > 0) {
        uint64_t p0 = ace_npu_get_pool0_pa();
        uint64_t p1 = ace_npu_get_pool1_pa();
        uint32_t is_pcie = (ctx->active_device_plan.host_engine_kind == ACE_ENGINE_PCIE_NPU) ? 1u : 0u;
        ace_npu_dma_kv_transfer_async(p0 + 0x01000000ULL, p1, (uint32_t)kv_bytes, is_pcie);
        ace_npu_wait_idle();
    }
    ace_kv_publish_fence(((uint64_t)(uint32_t)layer_id << 32) | (uint64_t)kv_bytes);
}

void ace_runtime_apply_device_plan(int32_t host_engine_kind, int32_t dram_kind,
                                   int32_t pipeline_mode, int32_t prefill_ch_mask,
                                   int32_t pim_ch_mask, int32_t sram_double_buf_bytes,
                                   int32_t dma_kv_policy, int32_t pcie_link_gbps,
                                   int64_t est_cpu_ns, int64_t est_npu_ns,
                                   int64_t est_pim_ns, int64_t est_makespan_ns) {
    ace_scheduler_ctx_t *ctx = ace_scheduler_global();
    ctx->device_plan_callbacks++;
    ctx->has_device_plan = 1;
    ctx->active_device_plan.host_engine_kind = (uint32_t)host_engine_kind;
    ctx->active_device_plan.dram_kind = (uint32_t)dram_kind;
    ctx->active_device_plan.pipeline_mode = (uint32_t)pipeline_mode;
    ctx->active_device_plan.prefill_ch_mask = (uint32_t)prefill_ch_mask;
    ctx->active_device_plan.pim_ch_mask = (uint32_t)pim_ch_mask;
    ctx->active_device_plan.sram_double_buf_bytes = (uint32_t)sram_double_buf_bytes;
    ctx->active_device_plan.dma_kv_policy = (uint32_t)dma_kv_policy;
    ctx->active_device_plan.pcie_link_gbps = (uint32_t)pcie_link_gbps;
    ctx->active_device_plan.est_cpu_ns = (uint64_t)est_cpu_ns;
    ctx->active_device_plan.est_npu_ns = (uint64_t)est_npu_ns;
    ctx->active_device_plan.est_pim_ns = (uint64_t)est_pim_ns;
    ctx->active_device_plan.est_makespan_ns = (uint64_t)est_makespan_ns;
}
