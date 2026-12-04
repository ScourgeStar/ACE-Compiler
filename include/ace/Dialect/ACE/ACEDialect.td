#ifndef ACE_DIALECT_TD
#define ACE_DIALECT_TD

include "mlir/IR/OpBase.td"

def ACE_Dialect : Dialect {
  let name = "ace";
  let summary = "x86 AI Compute Extensions (ACE v1.15) compiler & microarchitecture co-design dialect";
  let description = [{
    Models x86 ACE v1.15 Palette 2 outer-product hardware semantics:
    - 8 architectural Tile registers (T0..T7), each 16x16xFP32/INT32 (1 KiB).
    - ZMM-fed outer-product compute (NO TILELOADD / TILESTORED under Palette 2).
    - 64-Byte (16x2 BF16 or 16x4 INT8) structured non-zero sub-blocks (ACE-BSR).
    - Compiler-emitted Scatter-Gather Cache Prefetcher descriptors (SG-Prefetcher).
    - Optional heterogeneous DRAM-PIM offload region attributes.
  }];
  let cppNamespace = "::mlir::ace";
  let useDefaultTypePrinterParser = 1;
}

#endif // ACE_DIALECT_TD
