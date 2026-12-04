#ifndef ACE_OPS_TD
#define ACE_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "ace/Dialect/ACE/ACEDialect.td"
include "ace/Dialect/ACE/ACETypes.td"

class ACE_Op<string mnemonic, list<Trait> traits = []>
    : Op<ACE_Dialect, mnemonic, traits>;

def ACE_TileZeroOp : ACE_Op<"tilezero", [Pure]> {
  let summary = "Zero-initialize an ACE 16x16 tile register (Palette 2)";
  let arguments = (ins I16Attr:$rows, I16Attr:$col_bytes);
  let results = (outs ACE_TileType:$res);
  let assemblyFormat = "$rows `,` $col_bytes attr-dict `:` type($res)";
}

def ACE_Top2BF16PSOp : ACE_Op<"top2bf16ps", [Pure]> {
  let summary = "BF16 16x2 outer-product accumulate into FP32 tile (TOP2BF16PS)";
  let description = [{
    Computes C[16x16xf32] += OuterProduct(A_zmm[32xbf16], B_zmm[32xbf16]),
    where each 512-bit ZMM operand holds 16 pairs of BF16 values (64 Bytes = 1 cache line).
    Lowers directly to `@llvm.x86.acev1.top2bf16ps.internal`.
  }];
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$acc,
    VectorOfLengthAndType<[32], [BF16]>:$lhs_zmm,
    VectorOfLengthAndType<[32], [BF16]>:$rhs_zmm
  );
  let results = (outs ACE_TileType:$res);
}

def ACE_Top4BSSDOp : ACE_Op<"top4bssd", [Pure]> {
  let summary = "Signed INT8 16x4 outer-product accumulate into INT32 tile (TOP4BSSD)";
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$acc,
    VectorOfLengthAndType<[64], [I8]>:$lhs_zmm,
    VectorOfLengthAndType<[64], [I8]>:$rhs_zmm
  );
  let results = (outs ACE_TileType:$res);
}

def ACE_TileMovRowOp : ACE_Op<"tilemovrow", [Pure]> {
  let summary = "Extract one 64-byte row from an ACE tile into a 512-bit ZMM vector (TILEMOVROW)";
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$tile,
    I32:$row_idx
  );
  let results = (outs VectorOfLengthAndType<[16], [F32]>:$row_vec);
}

def ACE_TCvtRowPS2BF16Op : ACE_Op<"tcvtrowps2bf16", [Pure]> {
  let summary = "Convert two FP32 tile rows or high/low halves into packed BF16 ZMM (TCVTROWPS2BF16[H,L])";
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$tile,
    I32:$row_idx,
    BoolAttr:$high_half
  );
  let results = (outs VectorOfLengthAndType<[32], [BF16]>:$bf16_vec);
}

def ACE_SGPrefetchConfigOp : ACE_Op<"sg_prefetch_config", []> {
  let summary = "Configure microarchitectural Scatter-Gather Cache Prefetcher stream descriptor";
  let description = [{
    Emitted by `ACESGPrefetchInsertionPass` prior to a sparse BSR k-reduction loop
    or MoE token-gather loop. Lowers to the lightweight `ace_sg_desc_t` descriptor
    write recognized by `AceSGPrefetcher` in gem5.
  }];
  let arguments = (ins
    I32Attr:$stream_id,
    AnyMemRef:$data_base,
    AnyMemRef:$index_base,
    I32:$num_entries,
    I32Attr:$subblock_bytes,
    I32Attr:$lead_distance,
    I32Attr:$mshr_watermark
  );
}

def ACE_PIMOffloadRegionOp : ACE_Op<"pim_offload_region", [SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Optional extension hook marking memory-bound cold-expert GEMV for DRAM-PIM";
  let arguments = (ins I32Attr:$min_batch_threshold);
  let regions = (region SizedRegion<1>:$body);
}

def YieldOp : ACE_Op<"yield", [Pure, ReturnLike, Terminator]> {
  let summary = "Region terminator for ACE structured ops";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

#endif // ACE_OPS_TD
