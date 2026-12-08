// Pillar 1 Controlled Ablation Suite (Real Qwen2.5-7B Prefill Shapes)
// Exercises:
//   1. qwen_kv_serving_bf16   : M=64, N=512, K=3584 (Qwen2.5-7B kv_proj, offline VNNI-2 W + dynamic A)
//                               5-step ablation: scalar pack -> TILEMOVCOL+pad+snake -> SWP+interleave
//                               -> +PREFETCH_T0 -> +TCVTROWPS2BF16L/H+VORPS KV-PIM epilogue fusion
//   2. qwen_dynpack_gemm      : M=64, N=512, K=512 (both A & W dynamically packed row-major N x K)
//                               isolates ACE hardware TILEMOVCOL+TILEMOVROW 16x16 transpose speedup
//   3. qwen_linear_unfused    : M=64, N=512, K=1024 (offline VNNI-2 W, plain FP32 output for unfused baseline)
//   4. qwen_linear_bias_res_bf16 : M=64, N=512, K=1024 (TILEMOVROW insert Bias+Res pre-seed + TCVTROWPS2BF16 BF16)
//   5. qwen_linear_bias_res_relu : M=64, N=512, K=1024 (TILEMOVROW insert Bias+Res pre-seed + VMAXPS ReLU)

module {
  func.func @qwen_kv_serving_bf16(
      %A: memref<64x3584xbf16>,
      %B_unused: memref<3584x512xbf16>,
      %C: memref<64x512xf32>,
      %W_vnni: memref<16x1792x2x32xbf16> {ace.weights_vnni2},
      %KV_pim: memref<32768xbf16> {ace.kv_out}) {
    linalg.matmul {ace.kv_proj = true, ace.layer_id = 0 : i32}
      ins(%A, %B_unused : memref<64x3584xbf16>, memref<3584x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  func.func @qwen_dynpack_gemm(
      %A: memref<64x512xbf16>,
      %W_nk: memref<512x512xbf16>,
      %C: memref<64x512xf32>) {
    linalg.matmul {ace.rhs_nk = true}
      ins(%A, %W_nk : memref<64x512xbf16>, memref<512x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  func.func @qwen_linear_unfused(
      %A: memref<64x1024xbf16>,
      %B_unused: memref<1024x512xbf16>,
      %C: memref<64x512xf32>,
      %W_vnni: memref<16x512x2x32xbf16> {ace.weights_vnni2}) {
    linalg.matmul
      ins(%A, %B_unused : memref<64x1024xbf16>, memref<1024x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  func.func @qwen_linear_bias_res_bf16(
      %A: memref<64x1024xbf16>,
      %B_unused: memref<1024x512xbf16>,
      %C: memref<64x512xf32>,
      %W_vnni: memref<16x512x2x32xbf16> {ace.weights_vnni2},
      %Bias: memref<512xf32> {ace.bias},
      %Res: memref<64x512xf32> {ace.residual},
      %Out_bf16: memref<32768xbf16> {ace.bf16_out}) {
    linalg.matmul {ace.bf16_out = true}
      ins(%A, %B_unused : memref<64x1024xbf16>, memref<1024x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  func.func @qwen_linear_bias_res_relu(
      %A: memref<64x1024xbf16>,
      %B_unused: memref<1024x512xbf16>,
      %C: memref<64x512xf32>,
      %W_vnni: memref<16x512x2x32xbf16> {ace.weights_vnni2},
      %Bias: memref<512xf32> {ace.bias},
      %Res: memref<64x512xf32> {ace.residual}) {
    linalg.matmul {ace.relu_epilogue = true}
      ins(%A, %B_unused : memref<64x1024xbf16>, memref<1024x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }
}
