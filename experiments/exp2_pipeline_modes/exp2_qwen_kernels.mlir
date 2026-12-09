// Exp 2 Real Qwen2.5-7B Heterogeneous Pipeline Kernels
// Compiled through ACE-Compiler full 5-Pass Pillar-1+2 stack (V4_full_fused):
//   - ACE hardware TILEMOVCOL+TILEMOVROW 16x16 transpose A-packing
//   - Anti-aliasing scratchpad padding & snake N-panel traversal
//   - 2x K-unroll double-buffered SWP + Load/TOP2BF16PS interleaving + PREFETCH_T0
//   - Hardware-fused TCVTROWPS2BF16L/H + VORPS direct VNNI-2 PIM KV / BF16 epilogues
//
// Shapes match Qwen2.5-7B (d_model=3584, kv_dim=512, GQA 28:4):
//   1. ace_prefill_kv_m64   : 64x512x3584  (4x2 tiles, K_blk=512, fused PIM KV write)
//   2. ace_prefill_kv_m32   : 32x512x3584  (2x4 tiles, K_blk=512, Mode B split sub-batch)
//   3. ace_prefill_proj_m64 : 64x1024x3584 (4x2 tiles, K_blk=512, Q/O/FFN dense slice -> BF16)
//   4. ace_prefill_proj_m32 : 32x1024x3584 (2x4 tiles, K_blk=512, Mode B split sub-batch -> BF16)
//   5. ace_decode_cpu_m16   : 16x512x3584  (1x8 tiles, K_blk=512, CPU-only M=1 padded Decode baseline)

module {
  func.func @ace_prefill_kv_m64(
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

  func.func @ace_prefill_kv_m32(
      %A: memref<32x3584xbf16>,
      %B_unused: memref<3584x512xbf16>,
      %C: memref<32x512xf32>,
      %W_vnni: memref<8x1792x4x32xbf16> {ace.weights_vnni2},
      %KV_pim: memref<16384xbf16> {ace.kv_out}) {
    linalg.matmul {ace.kv_proj = true, ace.layer_id = 0 : i32, ace.tile_m_blocks = 2 : i32, ace.tile_n_blocks = 4 : i32}
      ins(%A, %B_unused : memref<32x3584xbf16>, memref<3584x512xbf16>)
      outs(%C : memref<32x512xf32>)
    return
  }

  func.func @ace_prefill_proj_m64(
      %A: memref<64x3584xbf16>,
      %B_unused: memref<3584x1024xbf16>,
      %C: memref<64x1024xf32>,
      %W_vnni: memref<32x1792x2x32xbf16> {ace.weights_vnni2},
      %Out_bf16: memref<65536xbf16> {ace.bf16_out}) {
    linalg.matmul {ace.bf16_out = true}
      ins(%A, %B_unused : memref<64x3584xbf16>, memref<3584x1024xbf16>)
      outs(%C : memref<64x1024xf32>)
    return
  }

  func.func @ace_prefill_proj_m32(
      %A: memref<32x3584xbf16>,
      %B_unused: memref<3584x1024xbf16>,
      %C: memref<32x1024xf32>,
      %W_vnni: memref<16x1792x4x32xbf16> {ace.weights_vnni2},
      %Out_bf16: memref<32768xbf16> {ace.bf16_out}) {
    linalg.matmul {ace.bf16_out = true, ace.tile_m_blocks = 2 : i32, ace.tile_n_blocks = 4 : i32}
      ins(%A, %B_unused : memref<32x3584xbf16>, memref<3584x1024xbf16>)
      outs(%C : memref<32x1024xf32>)
    return
  }

  func.func @ace_decode_cpu_m16(
      %A: memref<16x3584xbf16>,
      %B_unused: memref<3584x512xbf16>,
      %C: memref<16x512xf32>,
      %W_vnni: memref<4x1792x8x32xbf16> {ace.weights_vnni2}) {
    linalg.matmul {ace.tile_m_blocks = 1 : i32, ace.tile_n_blocks = 8 : i32}
      ins(%A, %B_unused : memref<16x3584xbf16>, memref<3584x512xbf16>)
      outs(%C : memref<16x512xf32>)
    return
  }
}
