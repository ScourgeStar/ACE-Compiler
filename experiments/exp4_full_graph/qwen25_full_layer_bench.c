#define _POSIX_C_SOURCE 200112L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace/Runtime/ace_hetero_runtime.h"
#include "qwen25_7b_kernels.h"

/* ============================================================================
 * Real Unscaled Qwen2.5-7B Full-Layer Heterogeneous Benchmark & 28-Layer Runner
 *
 * Links `libqwen25_ace_kernels.a` (ALL 7 real Qwen2.5-7B projections compiled
 * from `models/qwen2.5-7b.json` via `emit_model_mlir.py -> ace-opt -> llc`)
 * with `libace_hetero_rt.a`:
 *   - Q_proj    : 64 x 3584  x 3584 (+fused Q bias)
 *   - K_proj    : 64 x 512   x 3584 (+fused K bias -> NeoX RoPE -> VNNI-2 K)
 *   - V_proj    : 64 x 512   x 3584 (+fused V bias + TCVTROWPS2BF16L/H+VORPS!)
 *   - O_proj    : 64 x 3584  x 3584 (+in-tile fused Residual)
 *   - Gate_proj : 64 x 18944 x 3584
 *   - Up_proj   : 64 x 18944 x 3584
 *   - Down_proj : 64 x 3584  x 18944 (+in-tile fused Residual)
 * Plus real RMSNorm x2, NeoX RoPE, Prefill GQA Causal Attention (28:4), SwiGLU,
 * and full-layer DDR DIMM-PIM Decode (Q/K/V/O + GQA KV-Attention + Gate/Up/Down)!
 * ============================================================================ */

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr,
                "Usage: %s <mode:serial|mode_a_shared|mode_a_staged|mode_a_pingpong> "
                "<b_dec> <s_dec> <pim_ch_mask_hex> <num_layers> [use_pim_va:0|1]\n",
                argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const int b_dec = atoi(argv[2]);
    const int s_dec = atoi(argv[3]);
    const uint32_t pim_ch_mask = (uint32_t)strtoul(argv[4], NULL, 0);
    const int num_layers = atoi(argv[5]);
    const int use_pim_va = (argc >= 7) ? atoi(argv[6]) : 1;

    ace_model_config_t cfg = qwen25_7b_get_model_config();
    ace_layer_kernel_table_t kt = qwen25_7b_get_kernel_table();
    const int M = cfg.chunk_m;
    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_q_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int I = cfg.intermediate_size;

    /* Allocate 1 complete unscaled Qwen2.5-7B layer weight set (233.05M BF16 params = 466.1 MB)
     * via zero-instruction calloc/mmap (fill_pat=0) + sparse non-zero seeding to avoid 20-min
     * pre-ROI memset warmup in gem5 O3 while preserving 100% authentic cold DRAM streaming! */
    ace_layer_weights_t w;
    memset(&w, 0, sizeof(w));
    w.w_q_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * q_dim * 2u, 0);
    w.w_k_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * kv_dim * 2u, 0);
    w.w_v_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)D * kv_dim * 2u, 0);
    w.w_o_vnni    = (uint16_t *)ace_aligned64_alloc((size_t)q_dim * D * 2u, 0);
    w.w_gate_vnni = (uint16_t *)ace_aligned64_alloc((size_t)D * I * 2u, 0);
    w.w_up_vnni   = (uint16_t *)ace_aligned64_alloc((size_t)D * I * 2u, 0);
    w.w_down_vnni = (uint16_t *)ace_aligned64_alloc((size_t)I * D * 2u, 0);
    w.w_q_vnni[0] = 0x3c00u; w.w_k_vnni[0] = 0x3c00u; w.w_v_vnni[0] = 0x3c00u;
    w.w_o_vnni[0] = 0x3c00u; w.w_gate_vnni[0] = 0x3c00u; w.w_up_vnni[0] = 0x3c00u;
    w.w_down_vnni[0] = 0x3c00u;

    w.b_q        = (float *)ace_aligned64_alloc((size_t)q_dim * 4u, 0);
    w.b_k        = (float *)ace_aligned64_alloc((size_t)kv_dim * 4u, 0);
    w.b_v        = (float *)ace_aligned64_alloc((size_t)kv_dim * 4u, 0);
    w.rms_attn_w = (float *)ace_aligned64_alloc((size_t)D * 4u, 0);
    w.rms_ffn_w  = (float *)ace_aligned64_alloc((size_t)D * 4u, 0);
    for (int i = 0; i < D; ++i) { w.rms_attn_w[i] = 1.0f; w.rms_ffn_w[i] = 1.0f; }

    ace_layer_workspace_t ws;
    ace_workspace_init(&ws, &cfg);

    ace_kv_pool_policy_t kv_pol = ACE_KV_POOL_SHARED;
    if (strcmp(mode, "mode_a_staged") == 0)
        kv_pol = ACE_KV_POOL_EPOCH_STAGED;
    else if (strcmp(mode, "mode_a_pingpong") == 0)
        kv_pol = ACE_KV_POOL_PINGPONG;

    ace_kv_pool_t kv_pool;
    ace_kv_pool_init(&kv_pool, kv_pol, num_layers, M, kv_dim, use_pim_va);

    float *h_a = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    float *h_b = (float *)ace_aligned64_alloc((size_t)M * D * 4u, 0);
    for (int i = 0; i < M * D; ++i) h_a[i] = 0.02f * (float)((i % 13) - 6);

    ace_layer_breakdown_t bd;
    memset(&bd, 0, sizeof(bd));
    ace_pim_reset_counters();
    ace_scheduler_reset();

    fprintf(stderr, "ENTERING_WORKBEGIN\n");
    fflush(stderr);
    ace_m5_work_begin();
    uint64_t t_start = ace_hw_cur_tick();
    uint64_t t_prefill_end = 0, t_decode_end = 0;

    if (strcmp(mode, "serial") == 0) {
        for (int l = 0; l < num_layers; ++l) {
            ace_run_transformer_layer_prefill(&cfg, &kt, &w, &ws, &kv_pool, l, 0, h_a, h_b, &bd);
            float *tmp = h_a; h_a = h_b; h_b = tmp;
        }
        bd.kv_publish_ticks += ace_kv_pool_epoch_commit(&kv_pool, num_layers);
        t_prefill_end = ace_hw_cur_tick();

        for (int l = 0; l < num_layers; ++l) {
            ace_pim_submit_full_decode_layer(&cfg, b_dec, s_dec, pim_ch_mask);
            bd.pim_wait_ticks += ace_pim_wait_channels(pim_ch_mask);
        }
        t_decode_end = ace_hw_cur_tick();
    } else {
        /* Mode A: Concurrent Full-Layer PIM Decode || Full-Layer ACE Prefill! */
        for (int l = 0; l < num_layers; ++l) {
            ace_pim_submit_full_decode_layer(&cfg, b_dec, s_dec, pim_ch_mask);
        }
        for (int l = 0; l < num_layers; ++l) {
            ace_run_transformer_layer_prefill(&cfg, &kt, &w, &ws, &kv_pool, l, 0, h_a, h_b, &bd);
            float *tmp = h_a; h_a = h_b; h_b = tmp;
        }
        t_prefill_end = ace_hw_cur_tick();

        bd.pim_wait_ticks += ace_pim_wait_channels(pim_ch_mask);
        uint64_t hw_pim_done = ace_pim_get_done_tick();
        t_decode_end = (hw_pim_done > t_start) ? hw_pim_done : ace_hw_cur_tick();

        /* Epoch commit: 0-copy Ping-Pong flip OR post-barrier Epoch-Staged publish */
        bd.kv_publish_ticks += ace_kv_pool_epoch_commit(&kv_pool, num_layers);
    }

    uint64_t t_end = ace_hw_cur_tick();
    ace_m5_work_end();

    if (t_end <= t_start) {
        uint64_t best = (t_prefill_end > t_decode_end) ? t_prefill_end : t_decode_end;
        t_end = (best > t_start) ? best : t_start;
    }

    ace_scheduler_ctx_t *sc = ace_scheduler_global();
    printf("EXP3_JSON {\"mode\":\"%s\",\"model\":\"%s\",\"layers\":%d,\"b_dec\":%d,\"s_dec\":%d,"
           "\"pim_ch_mask\":%u,\"makespan_us\":%.2f,\"prefill_ttft_us\":%.2f,\"decode_complete_us\":%.2f,"
           "\"rmsnorm1_us\":%.2f,\"q_proj_us\":%.2f,\"k_proj_us\":%.2f,\"v_proj_fused_us\":%.2f,"
           "\"rope_kpack_us\":%.2f,\"prefill_attn_us\":%.2f,\"o_proj_res_us\":%.2f,"
           "\"rmsnorm2_us\":%.2f,\"gate_proj_us\":%.2f,\"up_proj_us\":%.2f,"
           "\"swiglu_us\":%.2f,\"down_proj_res_us\":%.2f,\"kv_publish_us\":%.2f,\"pim_wait_us\":%.2f,"
           "\"pim_submits\":%llu,\"plan_calls\":%llu,\"profile_calls\":%llu,\"kv_pub_calls\":%llu,\"h0\":%.4f}\n",
           mode, ACE_MODEL_NAME, num_layers, b_dec, s_dec, pim_ch_mask,
           (double)(t_end - t_start) / 1e6,
           (t_prefill_end > t_start) ? ((double)(t_prefill_end - t_start) / 1e6) : 0.0,
           (t_decode_end > t_start) ? ((double)(t_decode_end - t_start) / 1e6) : 0.0,
           (double)bd.rmsnorm1_ticks / 1e6,
           (double)bd.q_proj_ticks / 1e6,
           (double)bd.k_proj_ticks / 1e6,
           (double)bd.v_proj_fused_ticks / 1e6,
           (double)bd.rope_and_kpack_ticks / 1e6,
           (double)bd.prefill_attn_ticks / 1e6,
           (double)bd.o_proj_res_ticks / 1e6,
           (double)bd.rmsnorm2_ticks / 1e6,
           (double)bd.gate_proj_ticks / 1e6,
           (double)bd.up_proj_ticks / 1e6,
           (double)bd.swiglu_ticks / 1e6,
           (double)bd.down_proj_res_ticks / 1e6,
           (double)bd.kv_publish_ticks / 1e6,
           (double)bd.pim_wait_ticks / 1e6,
           (unsigned long long)ace_pim_get_submit_count(),
           (unsigned long long)sc->plan_callbacks,
           (unsigned long long)sc->profile_callbacks,
           (unsigned long long)sc->kv_publish_callbacks,
           h_a[0]);

    ace_kv_pool_destroy(&kv_pool);
    ace_workspace_destroy(&ws);
    free(h_a); free(h_b);
    free(w.w_q_vnni); free(w.w_k_vnni); free(w.w_v_vnni); free(w.w_o_vnni);
    free(w.w_gate_vnni); free(w.w_up_vnni); free(w.w_down_vnni);
    free(w.b_q); free(w.b_k); free(w.b_v); free(w.rms_attn_w); free(w.rms_ffn_w);
    return 0;
}
