#ifndef ACE_DIALECT_TD
#define ACE_DIALECT_TD

include "mlir/IR/OpBase.td"

def ACE_Dialect : Dialect {
  let name = "ace";
  let summary = "x86 ACE v1.15 Prefill and DDR DIMM-PIM Decode heterogeneous co-design dialect";
  let description = [{
    Models heterogeneous LLM inference across an x86 CPU with ACE v1.15 Palette 2
    matrix extensions (Prefill GEMM) and shared DDR DIMM-level PIM units (Decode GEMV):
    - 8 architectural Tile registers (T0..T7), each 16x16xFP32/INT32 (1 KiB).
    - ZMM-fed outer-product compute (NO TILELOADD / TILESTORED under Palette 2).
    - Fused KV-cache epilogue layout emission for DDR DIMM-PIM consumption.
    - First-class DDR DIMM-PIM GEMV offload ops and chunk memory access profiles
      for latency-aware heterogeneous pipeline scheduling.
  }];
  let cppNamespace = "::mlir::ace";
  let useDefaultTypePrinterParser = 1;
}

#endif // ACE_DIALECT_TD
