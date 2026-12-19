/* Portable functional backend for the bundle's seven projections. No ACE
 * instructions or simulated timing. Reuse the PIM row-major weights instead
 * of retaining a second packed copy. Preserve the BF16 pair addition order. */
#include "model_kernels.h"
#include "ace/Runtime/ace_addressed_pim.h"
#include <string.h>

unsigned ace_host_rows;

static void project(const uint16_t *x, float *y, const uint16_t *w,
                    const float *seed, int residual, unsigned k, unsigned n) {
    for (unsigned m = 0; m < ace_host_rows; ++m) {
        float *dst = y+(size_t)m*n;
        if (seed) memcpy(dst, seed+(residual ? (size_t)m*n : 0), n*sizeof(*dst));
        else memset(dst, 0, n*sizeof(*dst));
        for (unsigned t = 0; t < k; t += 2) {
            const uint16_t *b = w+(size_t)t*n;
            float a0 = ace_bf16_to_fp32(x[m*k+t]), a1 = ace_bf16_to_fp32(x[m*k+t+1]);
            for (unsigned j = 0; j < n; ++j)
                dst[j] += a0*ace_bf16_to_fp32(b[j]) + a1*ace_bf16_to_fp32(b[n+j]);
        }
    }
    memset(y+(size_t)ace_host_rows*n, 0, (size_t)(ACE_MODEL_CHUNK_M-ace_host_rows)*n*sizeof(*y));
}

#define ARGS const uint16_t *x, const uint16_t *unused, float *y, const uint16_t *w
#define D ACE_MODEL_HIDDEN_SIZE
#define H ACE_MODEL_KV_DIM
#define F ACE_MODEL_INTER_SIZE
#if ACE_MODEL_HAS_QKV_BIAS
#define BIAS , const float *bias
#else
#define BIAS
#define bias NULL
#endif
void model_q_proj(ARGS BIAS) { (void)unused; project(x,y,w,bias,0,D,D); }
void model_k_proj(ARGS BIAS) { (void)unused; project(x,y,w,bias,0,D,H); }
void model_v_proj(ARGS BIAS, uint16_t *v) {
    (void)unused;
    project(x,y,w,bias,0,D,H);
    for (unsigned m = 0; m < ace_host_rows; ++m)
        for (unsigned j = 0; j < H; ++j)
            v[ace_panel32_index(ACE_MODEL_CHUNK_M,m,j)] = ace_fp32_to_bf16_rne(y[m*H+j]);
}
void model_o_proj(ARGS, const float *r) { (void)unused; project(x,y,w,r,1,D,D); }
void model_gate_proj(ARGS) { (void)unused; project(x,y,w,NULL,0,D,F); }
void model_up_proj(ARGS) { (void)unused; project(x,y,w,NULL,0,D,F); }
void model_down_proj(ARGS, const float *r) { (void)unused; project(x,y,w,r,1,F,D); }
