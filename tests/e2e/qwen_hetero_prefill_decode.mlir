// End-to-End Heterogeneous ACE Prefill + DDR DIMM-PIM Decode MLIR Test Input
// Exercises all 4 passes + LLVM 24 ACEv1 lowering:
//   1. qwen_kv_prefill_fused: M=64, N=512, K=1024 -> 4x2 (T0..T7) + K_blk=512 reload
//      + TileFlow on-demand packing + TCVTROWPS2BF16L/H fused PIM KV epilogue + kv_publish
//   2. qwen_prefill_fp32:     M=32, N=128, K=512  -> 2x4 (T0..T7) + TILEMOVROW FP32 output
//   3. qwen_decode_gemv:      M=1,  N=512, K=1024 -> Partitioned to ace.ddr_pim_gemv on ch mask 0xC

module {
  func.func @qwen_kv_prefill_fused(
      %A: memref<64x1024xbf16>,
      %B: memref<1024x512xbf16>,
      %C: memref<64x512xf32>,
      %KV_pim: memref<32768xbf16> {ace.kv_out}) {
    linalg.matmul {ace.kv_proj = true, ace.layer_id = 0 : i32}
      ins(%A, %B : memref<64x1024xbf16>, memref<1024x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  func.func @qwen_prefill_fp32(
      %A: memref<32x512xbf16>,
      %B: memref<512x128xbf16>,
      %C: memref<32x128xf32>) {
    linalg.matmul
      ins(%A, %B : memref<32x512xbf16>, memref<512x128xbf16>)
      outs(%C : memref<32x128xf32>)
    return
  }

  func.func @qwen_decode_gemv(
      %x: memref<1x1024xbf16>,
      %B: memref<1024x512xbf16>,
      %y: memref<1x512xf32>) {
    linalg.matmul
      ins(%x, %B : memref<1x1024xbf16>, memref<1024x512xbf16>)
      outs(%y : memref<1x512xf32>)
    return
  }
}
