#ifndef ACE_TRANSFORMS_PASSES_TD
#define ACE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ACEPrefillTileBlocking : Pass<"ace-prefill-tile-blocking", "mlir::func::FuncOp"> {
  let summary = "AMX-inspired multi-tile (4x2/2x4) register blocking across T0..T7 and tilecfg hoisting";
  let options = [
    Option<"maxTiles", "max-tiles", "unsigned", "8", "Maximum architectural TMM registers (1..8)">,
    Option<"tileMBlocks", "tile-m-blocks", "unsigned", "4", "Number of 16-row M blocks in register tile">,
    Option<"tileNBlocks", "tile-n-blocks", "unsigned", "2", "Number of 16-col N blocks in register tile">
  ];
}

def ACEKVLayoutEpilogueFusion : Pass<"ace-kv-layout-fusion", "mlir::func::FuncOp"> {
  let summary = "Fuse DDR DIMM-PIM bank-balanced KV layout formatting into ACE TILEMOVROW epilogues";
  let options = [
    Option<"numChannels", "num-channels", "unsigned", "2", "Number of host DDR channels">,
    Option<"pimGranularity", "pim-granularity", "unsigned", "1", "0=channel, 1=rank, 2=bank-group">
  ];
}

def ACEDDRPIMPartition : Pass<"ace-ddr-pim-partition", "mlir::func::FuncOp"> {
  let summary = "Cost-model-driven operator partitioning between CPU ACE Prefill and DDR DIMM-PIM Decode";
  let options = [
    Option<"effectiveMBreakeven", "m-breakeven", "unsigned", "8", "Effective token rows threshold below which GEMV prefers DDR-PIM">,
    Option<"pipelineMode", "pipeline-mode", "unsigned", "0", "0=auto, 1=cross-request, 2=subbatch, 3=single-prompt-chunked">
  ];
}

def ACEAccessProfileEmission : Pass<"ace-emit-access-profile", "mlir::func::FuncOp"> {
  let summary = "Emit per-chunk memory access profiles, KV publication boundaries, and preemption points";
  let options = [
    Option<"chunkTokens", "chunk-tokens", "unsigned", "64", "Target Prefill chunk size in tokens">
  ];
}

#endif // ACE_TRANSFORMS_PASSES_TD
