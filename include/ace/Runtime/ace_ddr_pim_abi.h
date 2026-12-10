#ifndef ACE_RUNTIME_DDR_PIM_ABI_H
#define ACE_RUNTIME_DDR_PIM_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Shared Compiler <-> Runtime ABI for Heterogeneous x86 ACE Prefill + DDR DIMM-PIM Decode
 *
 * Architectural assumptions (matching DDR4/DDR5 x86 server platform):
 *   - Prefill GEMM executes on host CPU ACE v1.15 Palette 2 outer-product engine
 *     (T0..T7, ZMM inputs, TILEMOVROW / TCVTROWPS2BF16 epilogues).
 *   - Decode GEMV executes on DDR DIMM-level PIM units (channel / rank / bank-group
 *     granularity) sharing host DDR memory controllers and physical address space.
 *   - Pipeline parallelism mode is parameterized for controlled experimental selection.
 */

typedef enum ace_pipeline_mode {
    ACE_PIPE_SERIAL                = 0, /* Serial heterogeneous baseline (no overlap) */
    ACE_PIPE_CROSS_REQUEST         = 1, /* Mode A: Req A PIM-Decode || Req B ACE-Prefill */
    ACE_PIPE_SUBBATCH_INTERLEAVE   = 2, /* Mode B: Sub-batch 1 PIM || Sub-batch 2 ACE */
    ACE_PIPE_SINGLE_PROMPT_CHUNKED = 3  /* Mode C: Chunked single-prompt + online KV handoff */
} ace_pipeline_mode_t;

typedef enum ace_ddr_pim_granularity {
    ACE_PIM_GRAN_CHANNEL    = 0,
    ACE_PIM_GRAN_RANK       = 1,
    ACE_PIM_GRAN_BANK_GROUP = 2,
    ACE_PIM_GRAN_ALL_BANK   = 3
} ace_ddr_pim_granularity_t;

typedef enum ace_kv_layout_kind {
    ACE_KV_LAYOUT_ROW_MAJOR_CPU      = 0, /* Standard CPU layout (requires host repack for PIM) */
    ACE_KV_LAYOUT_DDR_PIM_BALANCED   = 1, /* Fused epilogue write in PIM bank-balanced layout */
    ACE_KV_LAYOUT_DDR_PIM_EPOCH_STAGED = 2 /* Fused PIM-native KV staged in Pool 0 during active PIM, published post-barrier */
} ace_kv_layout_kind_t;

typedef enum ace_dtype_kind {
    ACE_DTYPE_BF16 = 0,
    ACE_DTYPE_FP16 = 1,
    ACE_DTYPE_INT8 = 2
} ace_dtype_kind_t;

/* Generalized CPU/NPU + DDR/LPDDR-PIM Multi-Backend Enums (Exp 5 Additive Extension) */
typedef enum ace_host_engine_kind {
    ACE_ENGINE_X86_ACE        = 0, /* Host x86 CPU ACE v1.15 Palette 2 matrix engine */
    ACE_ENGINE_INTEGRATED_NPU = 1, /* On-die Integrated NPU sharing DDR/LPDDR channels with PIM */
    ACE_ENGINE_PCIE_NPU       = 2  /* Discrete PCIe Gen5 / CXL 3.0 NPU (private mem + link KV DMA) */
} ace_host_engine_kind_t;

typedef enum ace_dram_kind {
    ACE_DRAM_DDR5    = 0, /* Server DDR5 32-bit sub-channels */
    ACE_DRAM_DDR4    = 1, /* Server DDR4 64-bit channels */
    ACE_DRAM_LPDDR5X = 2  /* AI PC / SoC narrow 16-bit LPDDR5X channels (e.g. 8x16-bit) */
} ace_dram_kind_t;

typedef enum ace_dma_kv_policy {
    ACE_DMA_KV_DIRECT       = 0, /* Direct DMA write into Pool 1 (contends with active PIM!) */
    ACE_DMA_KV_EPOCH_STAGED = 1, /* Stage in Pool 0 / SRAM, DMA copy to Pool 1 post-PIM barrier */
    ACE_DMA_KV_PINGPONG     = 2  /* Zero-copy Ping-Pong pool rotation (0 cross-pool DMA traffic) */
} ace_dma_kv_policy_t;

/*
 * Generalized 3-Engine Schedule Plan emitted by `ace.hetero_device_plan`.
 * Coordinates CPU (Control/Non-GEMM/Router) + Host Matrix Engine (ACE/NPU) + DDR/LPDDR-PIM.
 */
typedef struct __attribute__((aligned(64))) ace_hetero_device_plan {
    uint32_t host_engine_kind;       /* enum ace_host_engine_kind */
    uint32_t dram_kind;              /* enum ace_dram_kind */
    uint32_t pipeline_mode;          /* enum ace_pipeline_mode */
    uint32_t prefill_ch_mask;        /* Physical DRAM channels for Host ACE / Integrated NPU */
    uint32_t pim_ch_mask;            /* Complementary physical DRAM channels for PIM Decode */
    uint32_t sram_double_buf_bytes;  /* On-chip NPU double-buffered SRAM capacity (bytes) */
    uint32_t dma_kv_policy;          /* enum ace_dma_kv_policy */
    uint32_t pcie_link_gbps;         /* Discrete NPU interconnect BW (GB/s), 0 if integrated */
    uint64_t est_cpu_ns;             /* Predicted CPU AVX10.2 Non-GEMM / Router latency (ns) */
    uint64_t est_npu_ns;             /* Predicted Host ACE / NPU Prefill GEMM + DMA latency (ns) */
    uint64_t est_pim_ns;             /* Predicted DDR/LPDDR-PIM Decode latency (ns) */
    uint64_t est_makespan_ns;        /* Predicted 3-engine end-to-end makespan (ns) */
} ace_hetero_device_plan_t;

/*
 * NPU Systolic GEMM + Non-Coherent DMA Descriptor (`ace.npu_gemm` -> MMIO BAR).
 */
typedef struct __attribute__((aligned(64))) ace_npu_gemm_desc {
    uint32_t m_dim;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t host_engine_kind;       /* 1=integrated_npu, 2=pcie_npu */
    uint32_t channel_mask;           /* Physical channels for DMA weight/act reads */
    uint32_t sram_bytes;             /* Double-buffered SRAM tile budget */
    uint32_t flags;                  /* bit0=fused_pim_kv_dma, bit1=is_pcie_link, bit2=kv_to_pool1 */
    uint32_t kv_bytes;               /* Fused KV DMA writeback volume (bytes) */
    uint64_t dma_read_addr;          /* Physical base address for DMA weight/act read bursts */
    uint64_t dma_write_addr;         /* Physical base address for DMA output / KV writeback */
    uint64_t dma_read_bytes;         /* Total DRAM read bytes streamed into NPU SRAM */
} ace_npu_gemm_desc_t;

/*
 * Compiler-emitted memory access profile for a candidate Prefill chunk.
 * Used by the heterogeneous scheduler to estimate shared-DDR contention before
 * admitting a Prefill chunk concurrently with ready DDR DIMM-PIM Decode ops.
 */
typedef struct __attribute__((aligned(64))) ace_chunk_profile {
    uint32_t request_id;
    uint32_t layer_id;
    uint32_t chunk_id;
    uint32_t token_count;         /* Effective M for Prefill chunk */
    uint64_t flops;               /* Total FLOPs (2 * M * K * N) */
    uint64_t dram_read_bytes;     /* Estimated host DRAM read volume */
    uint64_t dram_write_bytes;    /* Estimated host DRAM write volume */
    uint64_t kv_publish_bytes;    /* Bytes of K+V published by this chunk */
    uint64_t est_cpu_cycles;      /* Calibrated ACE kernel cycle estimate */
    uint64_t weight_base_va;      /* Virtual base of weight tensor slice */
    uint64_t kv_base_va;          /* Virtual base of KV target slice */
    uint32_t preemptible_boundary;/* 1 if chunk boundary is safe to pause/yield */
    uint32_t reserved;
} ace_chunk_profile_t;

/*
 * Compiler-solved heterogeneous pipeline mode, adaptive DDR channel split,
 * and Epoch-Staged KV publishing plan emitted by ACEDDRPIMPartition +
 * ACEAccessProfileEmission (`ace.schedule_plan`).
 */
typedef struct __attribute__((aligned(64))) ace_schedule_plan {
    uint32_t pipeline_mode;       /* enum ace_pipeline_mode (0=Serial, 1=ModeA, 3=ModeC) */
    uint32_t prefill_ch_mask;     /* Physical DDR channels allocated to ACE Prefill */
    uint32_t pim_ch_mask;         /* Complementary physical DDR channels allocated to PIM */
    uint32_t epoch_staged_kv;     /* 1 = stage fused KV in Pool 0 during PIM, publish post-barrier */
    uint32_t kv_epilogue_fused;   /* 1 = TCVTROWPS2BF16L/H+VORPS fused (0 = host repack required) */
    uint32_t reserved;
    uint64_t est_ace_ns;          /* Compiler predicted ACE Prefill latency (ns) */
    uint64_t est_pim_ns;          /* Compiler predicted DDR DIMM-PIM Decode latency (ns) */
    uint64_t est_makespan_ns;     /* Compiler predicted end-to-end makespan (ns) */
} ace_schedule_plan_t;

/*
 * KV cache handoff descriptor tracking ownership and visibility between
 * CPU ACE Prefill producer and DDR DIMM-PIM Decode consumer.
 */
typedef struct __attribute__((aligned(64))) ace_kv_handoff_desc {
    uint32_t request_id;
    uint32_t layer_id;
    uint32_t kv_head_begin;
    uint32_t kv_head_count;
    uint32_t token_begin;
    uint32_t token_count;
    uint32_t layout_kind;         /* enum ace_kv_layout_kind */
    uint32_t dtype;               /* enum ace_dtype_kind */
    uint64_t k_base_va;
    uint64_t v_base_va;
    uint64_t version;             /* Monotonic publication sequence number */
    uint32_t ddr_channel_mask;    /* Bitmask of touched DDR channels */
    uint32_t ddr_rank_mask;       /* Bitmask of touched DDR ranks */
} ace_kv_handoff_desc_t;

/*
 * DDR DIMM-PIM Decode GEMV offload command descriptor.
 */
typedef struct __attribute__((aligned(64))) ace_ddr_pim_gemv_desc {
    uint32_t request_id;
    uint32_t layer_id;
    uint32_t m_eff;               /* Effective token rows (typically 1..8) */
    uint32_t n_dim;               /* Output dimension (or sequence length S for QK^T) */
    uint32_t k_dim;               /* Reduction dimension */
    uint32_t dtype;               /* enum ace_dtype_kind */
    uint32_t granularity;         /* enum ace_ddr_pim_granularity */
    uint32_t ddr_channel_mask;    /* Target DDR channels */
    uint32_t ddr_rank_mask;       /* Target DDR ranks */
    uint32_t non_preempt_ns;      /* Non-preemptible PIM command window (ns) */
    uint64_t input_va;
    uint64_t matrix_or_kv_va;
    uint64_t output_va;
    uint64_t dep_kv_version;      /* Required KV publication version before launch */
} ace_ddr_pim_gemv_desc_t;

static inline float ace_bf16_to_fp32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

static inline uint16_t ace_fp32_to_bf16_rne(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    uint32_t rounding_bias = 0x00007FFFu + ((v.u >> 16) & 1u);
    return (uint16_t)((v.u + rounding_bias) >> 16);
}

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_DDR_PIM_ABI_H */
