#ifndef ACE_OPS_TD
#define ACE_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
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

def ACE_TileMovRowInsertOp : ACE_Op<"tilemovrow_insert", [Pure]> {
  let summary = "Insert one 64-byte FP32 row vector into an ACE tile for K-blocked accumulation (TILEMOVROW write)";
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$tile,
    VectorOfLengthAndType<[16], [F32]>:$row_vec,
    I32:$row_idx
  );
  let results = (outs ACE_TileType:$res);
}

def ACE_TileMovColInsertOp : ACE_Op<"tilemovcol_insert", [Pure]> {
  let summary = "Insert one 64-byte ZMM vector into a column of an ACE tile (TILEMOVCOL write)";
  let description = [{
    Writes 16 32-bit lanes (16 BF16 pairs = 32 BF16 elements) from a 512-bit ZMM
    into column `col_idx` of a 16x16 ACE tile. Combined with `ace.tilemovrow`,
    repurposes the ACE tile register file as a hardware 16x16 32-bit transpose
    engine for TileFlow-style fine-grained on-demand VNNI-2 packing (~47x fewer
    instructions than scalar packing). Lowers to `@llvm.x86.acev1.tilemovcolinsert.internal`.
  }];
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$tile,
    VectorOfLengthAndType<[16], [I32]>:$col_vec,
    I32:$col_idx
  );
  let results = (outs ACE_TileType:$res);
}

def ACE_PrefetchOp : ACE_Op<"prefetch", []> {
  let summary = "Distance-aware cache line prefetch for ACE K-loop streaming (PREFETCH_T0)";
  let description = [{
    Emits `@llvm.prefetch.p0(ptr, rw, locality, 1)` (locality=3 -> x86 `prefetcht0`,
    natively supported in gem5 O3 and x86 CPUs) at `memref[indices]` to hide L1D/L2
    latency for upcoming A/W ZMM loads inside scheduled K-reduction loops.
  }];
  let arguments = (ins
    AnyMemRef:$memref,
    Variadic<Index>:$indices,
    I32Attr:$rw,
    I32Attr:$locality
  );
}

def ACE_TCvtRowPS2BF16Op : ACE_Op<"tcvtrowps2bf16", [Pure]> {
  let summary = "Convert FP32 tile rows into packed BF16 ZMM vector (TCVTROWPS2BF16[H,L])";
  let arguments = (ins
    I16Attr:$rows,
    I16Attr:$col_bytes,
    ACE_TileType:$tile,
    I32:$row_idx,
    BoolAttr:$high_half
  );
  let results = (outs VectorOfLengthAndType<[32], [BF16]>:$bf16_vec);
}

def ACE_KVPublishOp : ACE_Op<"kv_publish", []> {
  let summary = "Publish a completed Prefill chunk KV block into DDR DIMM-PIM layout";
  let description = [{
    Marks the completion and visibility boundary of a Prefill chunk's K/V cache
    written directly in a DDR DIMM-PIM bank-balanced layout by the fused ACE
    TILEMOVROW/TCVTROWPS2BF16 epilogue.
  }];
  let arguments = (ins
    AnyMemRef:$kv_buffer,
    I32Attr:$layer_id,
    I32Attr:$kv_head_begin,
    I32Attr:$kv_head_count,
    I32:$token_begin,
    I32:$token_count,
    I32Attr:$pim_layout_kind
  );
}

def ACE_DDRPIMGEMVOp : ACE_Op<"ddr_pim_gemv", []> {
  let summary = "Offload a memory-bound Decode GEMV operator to DDR DIMM-level PIM";
  let description = [{
    Represents a bank-group or rank-local GEMV executed in DDR DIMM-PIM
    (e.g., Decode KV-cache Attention QK^T / SV or low-M linear projection).
    Lowers to a runtime `ace_ddr_pim_gemv_desc_t` submission descriptor.
  }];
  let arguments = (ins
    AnyMemRef:$input_vec,
    AnyMemRef:$weight_or_kv,
    AnyMemRef:$output_vec,
    I32Attr:$m_eff,
    I32Attr:$n_dim,
    I32Attr:$k_dim,
    I32Attr:$partition_mode
  );
}

def ACE_AccessProfileOp : ACE_Op<"access_profile", []> {
  let summary = "Attach compiler-extracted chunk memory access profile and DDR channel isolation metadata";
  let arguments = (ins
    I32Attr:$chunk_id,
    I64Attr:$flops,
    I64Attr:$dram_read_bytes,
    I64Attr:$dram_write_bytes,
    I64Attr:$kv_publish_bytes,
    I32Attr:$ddr_channel_mask,
    BoolAttr:$preemptible_boundary,
    BoolAttr:$overlap_beneficial
  );
}

def ACE_SchedulePlanOp : ACE_Op<"schedule_plan", []> {
  let summary = "Compiler-solved heterogeneous pipeline mode, adaptive DDR channel split, and Epoch-Staged KV plan";
  let description = [{
    Emitted by `ACEAccessProfileEmission` from the Exp-2 calibrated cost solver in
    `ACEDDRPIMPartition`. Communicates the exact pipeline mode (`0=Serial`,
    `1=Mode A`, `3=Mode C`), complementary physical DDR channel masks (`2+2`,
    `1+3`, `1+1`, or full-channel), Epoch-Staged KV publishing flag, KV fusion
    status, and predicted ACE/PIM/makespan latencies (ns) to the runtime scheduler.
  }];
  let arguments = (ins
    I32Attr:$pipeline_mode,
    I32Attr:$prefill_channel_mask,
    I32Attr:$pim_channel_mask,
    BoolAttr:$epoch_staged_kv,
    BoolAttr:$kv_epilogue_fused,
    I64Attr:$est_ace_ns,
    I64Attr:$est_pim_ns,
    I64Attr:$est_makespan_ns
  );
}

def ACE_NPUGEMMOp : ACE_Op<"npu_gemm", []> {
  let summary = "Offload a compute-bound Prefill GEMM to an Integrated or PCIe/CXL NPU systolic engine";
  let description = [{
    Generalizes ACE-Compiler's Prefill compute target beyond x86 ACE to on-die
    Integrated NPUs (sharing DDR/LPDDR channels with PIM) and discrete PCIe/CXL
    NPUs (private memory + explicit link KV transfer). Carries on-chip SRAM
    double-buffering budget, channel mask, interconnect mode, and fused PIM-KV
    DMA scatter-gather metadata. Lowers to `ace_runtime_submit_npu_gemm`.
  }];
  let arguments = (ins
    AnyMemRef:$lhs,
    AnyMemRef:$rhs,
    AnyMemRef:$out,
    I32Attr:$m_dim,
    I32Attr:$n_dim,
    I32Attr:$k_dim,
    I32Attr:$host_engine_kind,
    I32Attr:$channel_mask,
    I32Attr:$sram_bytes,
    BoolAttr:$fused_pim_kv_dma
  );
}

def ACE_DMABarrierOp : ACE_Op<"dma_barrier", []> {
  let summary = "Non-coherent NPU SRAM/DMA synchronization fence and cross-pool KV visibility barrier";
  let description = [{
    Generalizes host CLWB/SFENCE KV publication to software-managed NPU SRAM and
    non-coherent DMA engines. Enforces DMA completion before flipping Ping-Pong
    pools or triggering Epoch-Staged KV DMA transfer across DRAM pools / PCIe/CXL.
  }];
  let arguments = (ins
    I32Attr:$engine_mask,
    I32Attr:$dma_kv_policy,
    I32Attr:$layer_id,
    I64Attr:$kv_bytes
  );
}

def ACE_HeteroDevicePlanOp : ACE_Op<"hetero_device_plan", []> {
  let summary = "Generalized 3-engine (CPU Control/Non-GEMM + Host ACE/NPU + DDR/LPDDR-PIM) schedule plan";
  let description = [{
    Additive extension of `ace.schedule_plan` for multi-backend CPU/NPU + PIM
    parallelism. Encodes host matrix engine (`0=x86_ace`, `1=integrated_npu`,
    `2=pcie_npu`), DRAM topology (`0=ddr5`, `1=ddr4`, `2=lpddr5x`), adaptive
    channel split masks, on-chip SRAM double-buffer budget, non-coherent DMA KV
    policy (`0=direct`, `1=epoch_staged`, `2=pingpong`), link bandwidth, and
    3-engine latency predictions (CPU Non-GEMM, Host Matrix/NPU, PIM Decode).
  }];
  let arguments = (ins
    I32Attr:$host_engine_kind,
    I32Attr:$dram_kind,
    I32Attr:$pipeline_mode,
    I32Attr:$prefill_channel_mask,
    I32Attr:$pim_channel_mask,
    I32Attr:$sram_double_buf_bytes,
    I32Attr:$dma_kv_policy,
    I32Attr:$pcie_link_gbps,
    I64Attr:$est_cpu_ns,
    I64Attr:$est_npu_ns,
    I64Attr:$est_pim_ns,
    I64Attr:$est_makespan_ns
  );
}

def ACE_SwiGLUMicroTileOp : ACE_Op<"swiglu_microtile", []> {
  let summary = "Fused L1-hot micro-tile SwiGLU(Gate, Up) -> BF16 direct epilogue (zero FP32 DRAM spill)";
  let arguments = (ins
    AnyMemRef:$gate_tile,
    AnyMemRef:$up_tile,
    AnyMemRef:$out_bf16,
    Index:$m_base,
    Index:$n_base,
    I32Attr:$n_stride,
    I32Attr:$m_rows,
    I32Attr:$n_cols
  );
}

def ACE_HeteroStageOp : ACE_Op<"hetero_stage", [SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Structured region marking a Prefill or Decode stage in the ACE/DDR-PIM pipeline";
  let arguments = (ins
    I32Attr:$stage_kind,
    I32Attr:$pipeline_mode
  );
  let regions = (region SizedRegion<1>:$body);
}

def YieldOp : ACE_Op<"yield", [Pure, ReturnLike, Terminator]> {
  let summary = "Region terminator for ACE structured ops";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

#endif // ACE_OPS_TD
