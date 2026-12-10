#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_hetero_runtime.h"

#include <string.h>

/*
 * 3-Engine Asynchronous DAG Orchestrator:
 *   Engine 1: DDR5 / LPDDR5X PIM (`AcePimDoorbell`) -> Asynchronous Decode GEMV + KV Attention
 *   Engine 2: Integrated or PCIe/CXL NPU (`AceNpuAccelerator` DmaDevice) -> Prefill Systolic GEMM + DMA
 *   Engine 3: Host CPU O3 + AVX10.2 (`ace_nn_ops_avx10.c`) -> RMSNorm, NeoX RoPE, GQA Causal Attn, SwiGLU, Router
 *
 * Uses causally legal 2-microchunk pipelining (C0 = [0..M/2), C1 = [M/2..M)):
 *   - While PIM runs Decode across the full epoch, CPU AVX10.2 executes Non-GEMM operators on C0/C1
 *     CONCURRENTLY with NPU executing systolic GEMM + DMA bursts on C1/C0!
 */

static inline uint64_t u64_diff(uint64_t b, uint64_t a) { return (b > a) ? (b - a) : 0ULL; }

void ace_run_3engine_layer_epoch(const ace_model_config_t *cfg,
                                 const ace_layer_weights_t *w,
                                 ace_layer_workspace_t *ws,
                                 ace_kv_pool_t *kv_pool,
                                 int is_moe, int num_experts, int top_k,
                                 int b_dec, int s_dec,
                                 uint32_t pim_ch_mask,
                                 ace_host_engine_kind_t host_engine,
                                 ace_dma_kv_policy_t dma_kv_policy,
                                 int serial_mode,
                                 const float *h_in_fp32, float *h_out_fp32,
                                 ace_async_dag_stats_t *st) {
    memset(st, 0, sizeof(*st));
    const int M = cfg->chunk_m;
    const int Mh = M / 2; /* Causally independent micro-chunks C0 and C1 */
    const int D = cfg->hidden_size;
    const int Hq = cfg->num_q_heads;
    const int Hkv = cfg->num_kv_heads;
    const int dh = cfg->head_dim;
    const int Qdim = Hq * dh;
    const int KVdim = Hkv * dh;
    const int I = cfg->intermediate_size;
    const int ffn_mult = is_moe ? top_k : 1;

    const uint64_t pool0_pa = ace_npu_get_pool0_pa();
    const uint64_t pool1_pa = ace_npu_get_pool1_pa();
    const uint32_t is_pcie = (host_engine == ACE_ENGINE_PCIE_NPU) ? 1u : 0u;
    const uint32_t base_flags = is_pcie ? 2u : 0u;

    /* Where does the NPU DMA write fused PIM-native KV during Prefill?
     *   - DIRECT: writes straight into Pool 1 (active PIM channels -> causes real DMA contention!)
     *   - EPOCH_STAGED: stages in Pool 0, DMA copies to Pool 1 post-PIM barrier
     *   - PINGPONG: writes into inactive Pool 0, zero-copy role flip at epoch end (~0.2 us) */
    const uint64_t kv_wr_pa =
        (dma_kv_policy == ACE_DMA_KV_DIRECT && !is_pcie) ? pool1_pa : (pool0_pa + 0x01000000ULL);
    const uint64_t w_rd_pa = pool0_pa;
    const uint32_t kv_half_bytes = (uint32_t)(2ULL * (uint64_t)Mh * (uint64_t)KVdim * 2ULL); /* K+V BF16 */

    const uint64_t rd0_base = ace_npu_get_dma_read_bytes();
    const uint64_t wr0_base = ace_npu_get_dma_write_bytes();
    const uint64_t busy0_base = ace_npu_get_busy_ticks();
    const uint64_t stall0_base = ace_npu_get_dma_stall_ticks();
    const uint64_t sub0_npu = ace_npu_get_submit_count();
    const uint64_t sub0_pim = ace_pim_get_submit_count();

    const uint64_t t_start = ace_hw_cur_tick();

    /* ---- Engine 1: Async DDR5 / LPDDR5X PIM Decode submission (if overlapped mode) ---- */
    if (!serial_mode && b_dec > 0 && pim_ch_mask != 0) {
        if (is_moe) {
            ace_pim_submit_moe_decode_layer(cfg, num_experts, top_k, b_dec, s_dec, pim_ch_mask);
        } else {
            ace_pim_submit_full_decode_layer(cfg, b_dec, s_dec, pim_ch_mask);
        }
    }

    uint64_t t_cpu_acc = 0;
    uint64_t t_npu_wait_acc = 0;

    /* Helper: submit NPU micro-chunk GEMM (N-split/SRAM-reused across C0+C1 -> exact 1.0x layer weights!) */
    #define SUBMIT_NPU_OP(m_, n_, k_, wr_bytes_, f_) do { \
        uint64_t _rd = (uint64_t)(n_) * (uint64_t)(k_) + 2ULL * (uint64_t)(m_) * (uint64_t)(k_); \
        ace_npu_submit_gemm_async((uint32_t)(m_), (uint32_t)(n_), (uint32_t)(k_), \
                                  w_rd_pa, kv_wr_pa, _rd, (uint32_t)(wr_bytes_), (f_)); \
    } while (0)

    uint16_t *k_dst = ace_kv_pool_prefill_k_ptr(kv_pool, 0);
    uint16_t *v_dst = ace_kv_pool_prefill_v_ptr(kv_pool, 0);
    const int kv_nb = KVdim / 32;

    /* ---- Stage 1: CPU RMSNorm1(C0) -> Launch NPU QKV(C0) || CPU RMSNorm1(C1) ---- */
    uint64_t tc0 = ace_hw_cur_tick();
    ace_rmsnorm_fp32_to_bf16_avx10(h_in_fp32, w->rms_attn_w, ws->x_norm_bf16, Mh, D, cfg->rms_norm_eps);
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);

    SUBMIT_NPU_OP(Mh, Qdim + 2 * KVdim, D, kv_half_bytes, base_flags | 1u);

    if (!serial_mode) {
        /* 3-Engine Overlap: CPU RMSNorm1(C1) || NPU QKV(C0) || PIM Decode */
        tc0 = ace_hw_cur_tick();
        ace_rmsnorm_fp32_to_bf16_avx10(h_in_fp32 + (size_t)Mh * D, w->rms_attn_w,
                                       ws->x_norm_bf16 + (size_t)Mh * D, Mh, D, cfg->rms_norm_eps);
        t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
        t_npu_wait_acc += ace_npu_wait_idle();
    } else {
        t_npu_wait_acc += ace_npu_wait_idle();
        tc0 = ace_hw_cur_tick();
        ace_rmsnorm_fp32_to_bf16_avx10(h_in_fp32 + (size_t)Mh * D, w->rms_attn_w,
                                       ws->x_norm_bf16 + (size_t)Mh * D, Mh, D, cfg->rms_norm_eps);
        t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    }

    /* ---- Stage 2: Launch NPU QKV(C1) || CPU RoPE + K-pack + Flash GQA Causal Attn(C0) ---- */
    SUBMIT_NPU_OP(Mh, Qdim + 2 * KVdim, D, kv_half_bytes, base_flags | 1u);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    ace_rope_qk_inplace_fp32_avx10(ws->q_fp32, ws->k_fp32, Mh, Hq, Hkv, dh, 0, cfg->rope_theta);
    ace_pack_fp32_to_pim_vnni2_avx10(ws->k_fp32, k_dst, Mh, KVdim, kv_nb);
    ace_prefill_gqa_causal_attn_avx10(ws->q_fp32, ws->k_fp32, v_dst,
                                      ws->attn_fp32, ws->attn_bf16, Mh, Hq, Hkv, dh, kv_nb);
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 3: Launch NPU O_proj(C0) || CPU RoPE + K-pack + Flash GQA Causal Attn(C1) ---- */
    SUBMIT_NPU_OP(Mh, D, Qdim, 0u, base_flags);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    ace_rope_qk_inplace_fp32_avx10(ws->q_fp32 + (size_t)Mh * Qdim, ws->k_fp32 + (size_t)Mh * KVdim,
                                   Mh, Hq, Hkv, dh, Mh, cfg->rope_theta);
    ace_pack_fp32_to_pim_vnni2_avx10(ws->k_fp32 + (size_t)Mh * KVdim,
                                     k_dst + (size_t)Mh * KVdim, Mh, KVdim, kv_nb);
    ace_prefill_gqa_causal_attn_avx10(ws->q_fp32 + (size_t)Mh * Qdim, ws->k_fp32 + (size_t)Mh * KVdim,
                                      v_dst, ws->attn_fp32 + (size_t)Mh * Qdim,
                                      ws->attn_bf16 + (size_t)Mh * Qdim, Mh, Hq, Hkv, dh, kv_nb);
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 4: Launch NPU O_proj(C1) || CPU RMSNorm2(C0) ---- */
    SUBMIT_NPU_OP(Mh, D, Qdim, 0u, base_flags);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    ace_rmsnorm_fp32_to_bf16_avx10(ws->h_mid_fp32, w->rms_ffn_w, ws->x_norm_bf16, Mh, D, cfg->rms_norm_eps);
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 5: Launch NPU Gate+Up(C0) || CPU RMSNorm2(C1) ---- */
    SUBMIT_NPU_OP(Mh, 2 * I * ffn_mult, D, 0u, base_flags);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    ace_rmsnorm_fp32_to_bf16_avx10(ws->h_mid_fp32 + (size_t)Mh * D, w->rms_ffn_w,
                                   ws->x_norm_bf16 + (size_t)Mh * D, Mh, D, cfg->rms_norm_eps);
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 6: Launch NPU Gate+Up(C1) || CPU SwiGLU(C0) ---- */
    SUBMIT_NPU_OP(Mh, 2 * I * ffn_mult, D, 0u, base_flags);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    for (int e = 0; e < ffn_mult; ++e) {
        ace_swiglu_fp32_to_bf16_avx10(ws->gate_fp32, ws->up_fp32, ws->swiglu_bf16, Mh, I);
    }
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 7: Launch NPU Down(C0) || CPU SwiGLU(C1) ---- */
    SUBMIT_NPU_OP(Mh, D * ffn_mult, I, 0u, base_flags);
    if (serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    tc0 = ace_hw_cur_tick();
    for (int e = 0; e < ffn_mult; ++e) {
        ace_swiglu_fp32_to_bf16_avx10(ws->gate_fp32 + (size_t)Mh * I, ws->up_fp32 + (size_t)Mh * I,
                                      ws->swiglu_bf16 + (size_t)Mh * I, Mh, I);
    }
    t_cpu_acc += u64_diff(ace_hw_cur_tick(), tc0);
    if (!serial_mode) t_npu_wait_acc += ace_npu_wait_idle();

    /* ---- Stage 8: Launch NPU Down(C1) & Drain ---- */
    SUBMIT_NPU_OP(Mh, D * ffn_mult, I, 0u, base_flags);
    t_npu_wait_acc += ace_npu_wait_idle();

    const uint64_t t_pre_done = ace_hw_cur_tick();

    /* ---- Serial mode runs PIM Decode strictly after Prefill completes ---- */
    uint64_t t_pim_wait = 0;
    if (serial_mode && b_dec > 0 && pim_ch_mask != 0) {
        if (is_moe) {
            ace_pim_submit_moe_decode_layer(cfg, num_experts, top_k, b_dec, s_dec, pim_ch_mask);
        } else {
            ace_pim_submit_full_decode_layer(cfg, b_dec, s_dec, pim_ch_mask);
        }
        t_pim_wait = ace_pim_wait_channels(pim_ch_mask);
    } else if (!serial_mode && b_dec > 0 && pim_ch_mask != 0) {
        t_pim_wait = ace_pim_wait_channels(pim_ch_mask);
    }

    /* ---- Post-Barrier KV Publication (Ping-Pong vs Epoch-Staged DMA vs PCIe/CXL Link DMA) ---- */
    uint64_t t_kv0 = ace_hw_cur_tick();
    const uint32_t kv_total_bytes = kv_half_bytes * 2u;
    if (is_pcie) {
        /* Discrete PCIe/CXL NPU MUST copy newly generated KV across PCIe/CXL link to Host PIM Pool 1! */
        ace_npu_dma_kv_transfer_async(pool0_pa + 0x01000000ULL, pool1_pa, kv_total_bytes, 1u);
        ace_npu_wait_idle();
        ace_kv_publish_fence(0xCAFE0001ULL);
    } else if (dma_kv_policy == ACE_DMA_KV_EPOCH_STAGED) {
        ace_npu_dma_kv_transfer_async(pool0_pa + 0x01000000ULL, pool1_pa, kv_total_bytes, 0u);
        ace_npu_wait_idle();
        ace_kv_publish_fence(0xCAFE0002ULL);
    } else if (dma_kv_policy == ACE_DMA_KV_PINGPONG) {
        /* Zero-Copy Ping-Pong pool rotation: flip active_prefill_pool without moving a single byte! */
        kv_pool->active_prefill_pool ^= 1;
        ace_kv_publish_fence(0xCAFE0003ULL);
    } else {
        ace_kv_publish_fence(0xCAFE0004ULL);
    }
    uint64_t t_kv_pub = u64_diff(ace_hw_cur_tick(), t_kv0);

    const uint64_t t_end = ace_hw_cur_tick();
    const uint64_t pim_done = ace_pim_get_done_tick();

    /* Deterministic checksum across AVX10.2 CPU outputs to verify numerical parity across all modes */
    float chk = ws->attn_fp32[0] + ace_bf16_to_fp32(ws->swiglu_bf16[0]) +
                ace_bf16_to_fp32(ws->x_norm_bf16[0]) + ace_bf16_to_fp32(k_dst[0]);
    if (h_out_fp32) h_out_fp32[0] = chk;

    st->makespan_ticks = u64_diff(t_end, t_start);
    st->prefill_done_ticks = u64_diff(t_pre_done, t_start);
    st->decode_done_ticks = (pim_done > t_start) ? u64_diff(pim_done, t_start) : 0ULL;
    st->cpu_nongemm_ticks = t_cpu_acc;
    st->npu_wait_ticks = t_npu_wait_acc;
    st->npu_busy_ticks = u64_diff(ace_npu_get_busy_ticks(), busy0_base);
    st->npu_dma_stall_ticks = u64_diff(ace_npu_get_dma_stall_ticks(), stall0_base);
    st->pim_wait_ticks = t_pim_wait;
    st->kv_publish_ticks = t_kv_pub;
    st->npu_dma_read_bytes = u64_diff(ace_npu_get_dma_read_bytes(), rd0_base);
    st->npu_dma_write_bytes = u64_diff(ace_npu_get_dma_write_bytes(), wr0_base);
    st->npu_submits = ace_npu_get_submit_count() - sub0_npu;
    st->pim_submits = ace_pim_get_submit_count() - sub0_pim;
    st->h0_checksum = chk;

    #undef SUBMIT_NPU_OP
}
