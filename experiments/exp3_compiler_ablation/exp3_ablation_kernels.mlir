// Exp 3: Qwen2.5-7B Prefill Kernels Compiled Through the Full 5-Pass MLIR Stack
// (`ace-ddr-pim-partition` -> `ace-prefill-tile-blocking` -> `ace-kv-layout-fusion`
//  -> `ace-schedule-prefetch` -> `ace-emit-access-profile`).
//
// The EXACT SAME MLIR file is compiled under 4 real compiler configurations (C0..C3)
// simply by toggling MLIR pass flags:
//   - C0: channel-isolation=false, adaptive-channel-split=false, epoch-staged-kv=false, fuse-kv-epilogue=false
//   - C1: channel-isolation=false, adaptive-channel-split=false, epoch-staged-kv=false, fuse-kv-epilogue=true
//   - C2: channel-isolation=true,  adaptive-channel-split=true,  epoch-staged-kv=false, fuse-kv-epilogue=false
//   - C3: channel-isolation=true,  adaptive-channel-split=true,  epoch-staged-kv=true,  fuse-kv-epilogue=true

module {
  // 1) Prefill KV projection (M=64, N=512, K=3584, 4x2 T0..T7):
  //    - With fuse-kv-epilogue=true : TCVTROWPS2BF16L/H + VORPS direct VNNI-2 BF16 -> %KV_pim
  //    - With fuse-kv-epilogue=false: FP32 TILEMOVROW -> %C + kv_publish(layout=0) -> runtime host repack
  func.func @ace_prefill_kv_m64(
      %A: memref<64x3584xbf16>,
      %B_unused: memref<3584x512xbf16>,
      %C: memref<64x512xf32>,
      %W_vnni: memref<16x1792x2x32xbf16> {ace.weights_vnni2},
      %KV_pim: memref<32768xbf16> {ace.kv_out}) {
    linalg.matmul {ace.kv_proj, ace.layer_id = 0 : i32, ace.force_cpu_ace,
                   ace.tile_m_blocks = 4 : i32, ace.tile_n_blocks = 2 : i32}
      ins(%A, %B_unused : memref<64x3584xbf16>, memref<3584x512xbf16>)
      outs(%C : memref<64x512xf32>)
    return
  }

  // 2) Prefill KV projection (M=32, N=512, K=3584, 2x4 T0..T7) for Mode C single-user chunking
  func.func @ace_prefill_kv_m32(
      %A: memref<32x3584xbf16>,
      %B_unused: memref<3584x512xbf16>,
      %C: memref<32x512xf32>,
      %W_vnni: memref<8x1792x4x32xbf16> {ace.weights_vnni2},
      %KV_pim: memref<16384xbf16> {ace.kv_out}) {
    linalg.matmul {ace.kv_proj, ace.layer_id = 0 : i32, ace.force_cpu_ace,
                   ace.tile_m_blocks = 2 : i32, ace.tile_n_blocks = 4 : i32}
      ins(%A, %B_unused : memref<32x3584xbf16>, memref<3584x512xbf16>)
      outs(%C : memref<32x512xf32>)
    return
  }

  // 3) Prefill dense projection (M=64, N=1024, K=3584, 4x2 T0..T7) -> fused BF16 output
  func.func @ace_prefill_proj_m64(
      %A: memref<64x3584xbf16>,
      %B_unused: memref<3584x1024xbf16>,
      %C: memref<64x1024xf32>,
      %W_vnni: memref<32x1792x2x32xbf16> {ace.weights_vnni2},
      %Out_bf16: memref<65536xbf16> {ace.bf16_out}) {
    linalg.matmul {ace.bf16_out, ace.layer_id = 0 : i32, ace.force_cpu_ace,
                   ace.tile_m_blocks = 4 : i32, ace.tile_n_blocks = 2 : i32}
      ins(%A, %B_unused : memref<64x3584xbf16>, memref<3584x1024xbf16>)
      outs(%C : memref<64x1024xf32>)
    return
  }

  // 4) Prefill dense projection (M=32, N=1024, K=3584, 2x4 T0..T7) -> fused BF16 output
  func.func @ace_prefill_proj_m32(
      %A: memref<32x3584xbf16>,
      %B_unused: memref<3584x1024xbf16>,
      %C: memref<32x1024xf32>,
      %W_vnni: memref<16x1792x4x32xbf16> {ace.weights_vnni2},
      %Out_bf16: memref<32768xbf16> {ace.bf16_out}) {
    linalg.matmul {ace.bf16_out, ace.layer_id = 0 : i32, ace.force_cpu_ace,
                   ace.tile_m_blocks = 2 : i32, ace.tile_n_blocks = 4 : i32}
      ins(%A, %B_unused : memref<32x3584xbf16>, memref<3584x1024xbf16>)
      outs(%C : memref<32x1024xf32>)
    return
  }
}
