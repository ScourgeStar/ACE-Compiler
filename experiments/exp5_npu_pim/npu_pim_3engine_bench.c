#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_hetero_runtime.h"

/*
 * Exp 5 Full-Scale 3-Engine Benchmark:
 *   Host CPU O3 (AVX10.2 Non-GEMM/Router) || NPU (Integrated / PCIe-CXL DmaDevice) || DDR5 / LPDDR5X-8ch PIM
 *
 * Usage:
 *   npu_pim_3engine_bench <model: qwen7b|mixtral> <mode: serial|direct|staged|pingpong|pcie>
 *                         <b_dec> <s_dec> <pim_ch_mask_hex>
 */

static void fill_f32_det(float *p, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        int v = (int)((i * 37u + 11u) % 23u) - 11;
        p[i] = (float)v * scale;
    }
}

static void fill_bf16_det(uint16_t *p, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        int v = (int)((i * 19u + 7u) % 17u) - 8;
        p[i] = ace_fp32_to_bf16_rne((float)v * scale);
    }
}

#ifdef ACE_GEM5_DOORBELL
static uintptr_t g_pool0_bump = 0x40000000ULL;
static void *pool0_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = (void *)g_pool0_bump;
    g_pool0_bump += sz;
    return p;
}
#else
static void *pool0_alloc64(size_t bytes) {
    return ace_aligned64_alloc(bytes, 0);
}
#endif

int main(int argc, char **argv) {
    const char *model_str = (argc > 1) ? argv[1] : "qwen7b";
    const char *mode_str  = (argc > 2) ? argv[2] : "pingpong";
    const int b_dec       = (argc > 3) ? atoi(argv[3]) : 32;
    const int s_dec       = (argc > 4) ? atoi(argv[4]) : 16384;
    const uint32_t pim_mask = (argc > 5) ? (uint32_t)strtoul(argv[5], NULL, 0) : 0xFCu;

    ace_model_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    int is_moe = 0, num_experts = 1, top_k = 1;
    if (strcmp(model_str, "mixtral") == 0) {
        cfg.hidden_size = 4096;
        cfg.num_q_heads = 32;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.intermediate_size = 14336;
        cfg.num_layers = 32;
        cfg.chunk_m = 64;
        cfg.rms_norm_eps = 1e-5f;
        cfg.rope_theta = 1000000.0f;
        is_moe = 1; num_experts = 8; top_k = 2;
    } else {
        cfg.hidden_size = 3584;
        cfg.num_q_heads = 28;
        cfg.num_kv_heads = 4;
        cfg.head_dim = 128;
        cfg.intermediate_size = 18944;
        cfg.num_layers = 28;
        cfg.chunk_m = 64;
        cfg.rms_norm_eps = 1e-6f;
        cfg.rope_theta = 1000000.0f;
    }

    int serial_mode = (strcmp(mode_str, "serial") == 0);
    ace_host_engine_kind_t eng = (strcmp(mode_str, "pcie") == 0)
        ? ACE_ENGINE_PCIE_NPU : ACE_ENGINE_INTEGRATED_NPU;
    ace_dma_kv_policy_t kv_pol = ACE_DMA_KV_PINGPONG;
    ace_kv_pool_policy_t pool_pol = ACE_KV_POOL_PINGPONG;
    if (strcmp(mode_str, "direct") == 0) {
        kv_pol = ACE_DMA_KV_DIRECT;
        pool_pol = ACE_KV_POOL_SHARED;
    } else if (strcmp(mode_str, "staged") == 0 || strcmp(mode_str, "pcie") == 0) {
        kv_pol = ACE_DMA_KV_EPOCH_STAGED;
        pool_pol = ACE_KV_POOL_EPOCH_STAGED;
    }

    const int M = cfg.chunk_m;
    const int D = cfg.hidden_size;
    const int Qdim = cfg.num_q_heads * cfg.head_dim;
    const int KVdim = cfg.num_kv_heads * cfg.head_dim;
    const int I = cfg.intermediate_size;

    ace_layer_weights_t w;
    memset(&w, 0, sizeof(w));
    w.rms_attn_w = (float *)pool0_alloc64((size_t)D * sizeof(float));
    w.rms_ffn_w  = (float *)pool0_alloc64((size_t)D * sizeof(float));
    fill_f32_det(w.rms_attn_w, (size_t)D, 0.05f);
    fill_f32_det(w.rms_ffn_w,  (size_t)D, 0.05f);

    ace_layer_workspace_t ws;
    memset(&ws, 0, sizeof(ws));
    ws.x_norm_bf16    = (uint16_t *)pool0_alloc64((size_t)M * D * sizeof(uint16_t));
    ws.q_fp32         = (float    *)pool0_alloc64((size_t)M * Qdim * sizeof(float));
    ws.k_fp32         = (float    *)pool0_alloc64((size_t)M * KVdim * sizeof(float));
    ws.v_scratch_fp32 = (float    *)pool0_alloc64((size_t)M * KVdim * sizeof(float));
    ws.attn_fp32      = (float    *)pool0_alloc64((size_t)M * Qdim * sizeof(float));
    ws.attn_bf16      = (uint16_t *)pool0_alloc64((size_t)M * Qdim * sizeof(uint16_t));
    ws.h_mid_fp32     = (float    *)pool0_alloc64((size_t)M * D * sizeof(float));
    ws.gate_fp32      = (float    *)pool0_alloc64((size_t)M * I * sizeof(float));
    ws.up_fp32        = (float    *)pool0_alloc64((size_t)M * I * sizeof(float));
    ws.swiglu_bf16    = (uint16_t *)pool0_alloc64((size_t)M * I * sizeof(uint16_t));
    fill_f32_det(ws.q_fp32, (size_t)M * Qdim, 0.02f);
    fill_f32_det(ws.k_fp32, (size_t)M * KVdim, 0.02f);
    fill_f32_det(ws.h_mid_fp32, (size_t)M * D, 0.02f);
    fill_f32_det(ws.gate_fp32, (size_t)M * I, 0.03f);
    fill_f32_det(ws.up_fp32, (size_t)M * I, 0.03f);

    float *h_in  = (float *)pool0_alloc64((size_t)M * D * sizeof(float));
    float *h_out = (float *)pool0_alloc64((size_t)M * D * sizeof(float));
    fill_f32_det(h_in, (size_t)M * D, 0.02f);

    ace_kv_pool_t kv_pool;
    memset(&kv_pool, 0, sizeof(kv_pool));
    kv_pool.policy = pool_pol;
    kv_pool.num_layers = 1;
    kv_pool.elems_per_layer_kv = (size_t)M * KVdim;
    kv_pool.pool0_k = (uint16_t *)pool0_alloc64((size_t)M * KVdim * sizeof(uint16_t));
    kv_pool.pool0_v = (uint16_t *)pool0_alloc64((size_t)M * KVdim * sizeof(uint16_t));
    kv_pool.pool1_k = (uint16_t *)pool0_alloc64((size_t)M * KVdim * sizeof(uint16_t));
    kv_pool.pool1_v = (uint16_t *)pool0_alloc64((size_t)M * KVdim * sizeof(uint16_t));
    fill_bf16_det(ace_kv_pool_prefill_v_ptr(&kv_pool, 0), (size_t)M * KVdim, 0.02f);

    ace_async_dag_stats_t st;
    ace_pim_reset_counters();
    ace_npu_reset_counters();

    printf("ENTERING_WORKBEGIN\n");
    fflush(stdout);
    ace_m5_work_begin();

    ace_run_3engine_layer_epoch(&cfg, &w, &ws, &kv_pool,
                                is_moe, num_experts, top_k,
                                b_dec, s_dec, pim_mask,
                                eng, kv_pol, serial_mode,
                                h_in, h_out, &st);

    ace_m5_work_end();

    printf("EXP5_JSON {\"model\":\"%s\",\"mode\":\"%s\",\"b_dec\":%d,\"s_dec\":%d,"
           "\"pim_ch_mask\":%u,\"makespan_us\":%.2f,\"prefill_done_us\":%.2f,"
           "\"decode_done_us\":%.2f,\"cpu_nongemm_us\":%.2f,\"npu_busy_us\":%.2f,"
           "\"npu_wait_us\":%.2f,\"npu_dma_stall_us\":%.2f,\"pim_wait_us\":%.2f,"
           "\"kv_publish_us\":%.2f,\"npu_dma_rd_kb\":%.1f,\"npu_dma_wr_kb\":%.1f,"
           "\"npu_submits\":%llu,\"pim_submits\":%llu,\"h0\":%.4f}\n",
           model_str, mode_str, b_dec, s_dec, pim_mask,
           st.makespan_ticks / 1e6, st.prefill_done_ticks / 1e6,
           st.decode_done_ticks / 1e6, st.cpu_nongemm_ticks / 1e6,
           st.npu_busy_ticks / 1e6, st.npu_wait_ticks / 1e6,
           st.npu_dma_stall_ticks / 1e6, st.pim_wait_ticks / 1e6,
           st.kv_publish_ticks / 1e6,
           st.npu_dma_read_bytes / 1024.0, st.npu_dma_write_bytes / 1024.0,
           (unsigned long long)st.npu_submits, (unsigned long long)st.pim_submits,
           (double)st.h0_checksum);
    fflush(stdout);

#ifndef ACE_GEM5_DOORBELL
    free(kv_pool.pool0_k); free(kv_pool.pool0_v); free(kv_pool.pool1_k); free(kv_pool.pool1_v);
    ace_workspace_destroy(&ws);
    free(w.rms_attn_w);
    free(w.rms_ffn_w);
    free(h_in);
    free(h_out);
#endif
    return 0;
}
