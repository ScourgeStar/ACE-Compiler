// RUN: ace-opt %s --ace-ddr-pim-partition="host-engine=1 dram-kind=2 ddr-channels=8 layer-prefill-n=62000 decode-batch=64 decode-seq-len=16384 num-layers=1 npu-tops=16.0 npu-sram-bytes=4194304" --ace-emit-access-profile="ddr-channels=8 emit-device-plan=true" | FileCheck %s --check-prefix=NPU_INT
// RUN: ace-opt %s --ace-ddr-pim-partition="host-engine=2 dram-kind=0 ddr-channels=4 layer-prefill-n=62000 decode-batch=64 decode-seq-len=16384 num-layers=1 npu-tops=64.0 pcie-link-gbps=32.0" --ace-emit-access-profile="ddr-channels=4 emit-device-plan=true" | FileCheck %s --check-prefix=NPU_PCIE
// RUN: ace-opt %s --ace-ddr-pim-partition="host-engine=1 dram-kind=2 ddr-channels=8 layer-prefill-n=62000 decode-batch=64 decode-seq-len=16384" --ace-emit-access-profile="ddr-channels=8 emit-device-plan=true" --convert-ace-to-llvm | FileCheck %s --check-prefix=LLVM_LOWER

module {
  func.func @qwen7b_3engine_step(
      %A_pre: memref<64x3584xbf16>,
      %W_kv: memref<3584x512xbf16>,
      %Y_kv: memref<64x512xf32>,
      %X_dec: memref<1x3584xbf16>,
      %W_dec: memref<3584x3584xbf16>,
      %Y_dec: memref<1x3584xf32>) {
    // Compute-bound Prefill KV projection -> offloaded to NPU systolic engine + DMA barrier
    linalg.matmul {ace.kv_proj, ace.layer_id = 0 : i32}
      ins(%A_pre, %W_kv : memref<64x3584xbf16>, memref<3584x512xbf16>)
      outs(%Y_kv : memref<64x512xf32>)
    // Memory-bound Decode GEMV -> offloaded to DDR/LPDDR-PIM
    linalg.matmul {ace.layer_id = 0 : i32}
      ins(%X_dec, %W_dec : memref<1x3584xbf16>, memref<3584x3584xbf16>)
      outs(%Y_dec : memref<1x3584xf32>)
    return
  }
}

// NPU_INT: ace.hetero_device_plan
// NPU_INT-SAME: dram_kind = 2 : i32
// NPU_INT-SAME: host_engine_kind = 1 : i32
// NPU_INT: ace.npu_gemm
// NPU_INT-SAME: fused_pim_kv_dma = true
// NPU_INT: ace.dma_barrier
// NPU_INT: ace.ddr_pim_gemv

// NPU_PCIE: ace.hetero_device_plan
// NPU_PCIE-SAME: host_engine_kind = 2 : i32
// NPU_PCIE-SAME: pcie_link_gbps = 32 : i32
// NPU_PCIE-SAME: pim_channel_mask = 15 : i32
// NPU_PCIE-SAME: prefill_channel_mask = 0 : i32
// NPU_PCIE: ace.npu_gemm
// NPU_PCIE: ace.dma_barrier
// NPU_PCIE: ace.ddr_pim_gemv

// LLVM_LOWER: llvm.call @ace_runtime_apply_device_plan
// LLVM_LOWER: llvm.call @ace_runtime_submit_npu_gemm
// LLVM_LOWER: llvm.call @ace_runtime_dma_barrier
// LLVM_LOWER: llvm.call @ace_runtime_submit_ddr_pim_gemv
