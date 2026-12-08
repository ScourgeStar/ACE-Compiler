#ifndef ACE_TRANSFORMS_PASSES_TD
#define ACE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ACEPrefillTileBlocking : Pass<"ace-prefill-tile-blocking", "mlir::func::FuncOp"> {
  let summary = "AMX/TileFlow-inspired multi-tile (4x2/2x4/1x8) T0..T7 register blocking and L2 K-blocking";
  let dependentDialects = [
    "mlir::ace::ACEDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect",
    "mlir::scf::SCFDialect",
    "mlir::vector::VectorDialect"
  ];
  let options = [
    Option<"maxTiles", "max-tiles", "unsigned", "8", "Maximum architectural TMM registers (1..8)">,
    Option<"tileMBlocks", "tile-m-blocks", "unsigned", "4", "Default number of 16-row M blocks in register tile">,
    Option<"tileNBlocks", "tile-n-blocks", "unsigned", "2", "Default number of 16-col N blocks in register tile">,
    Option<"kBlock", "k-block", "unsigned", "512", "L2-resident K blocking factor (elements, must be even)">,
    Option<"enableOnDemandPack", "on-demand-pack", "bool", "true", "Enable TileFlow-style fine-grained K-block A packing metadata">
  ];
}

def ACEKVLayoutEpilogueFusion : Pass<"ace-kv-layout-fusion", "mlir::func::FuncOp"> {
  let summary = "Fuse DDR DIMM-PIM bank-balanced VNNI-2 BF16 KV layout into ACE TCVTROWPS2BF16 epilogues";
  let dependentDialects = [
    "mlir::ace::ACEDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect",
    "mlir::scf::SCFDialect",
    "mlir::vector::VectorDialect"
  ];
  let options = [
    Option<"numChannels", "num-channels", "unsigned", "4", "Number of host DDR channels / sub-channels">,
    Option<"numBanks", "num-banks", "unsigned", "16", "Number of PIM bank-balanced stripes">,
    Option<"pimGranularity", "pim-granularity", "unsigned", "1", "0=channel, 1=rank, 2=bank-group">,
    Option<"useTcvtRowBf16", "use-tcvtrow", "bool", "true", "Use hardware TCVTROWPS2BF16L/H + VPORD epilogue fusion">
  ];
}

def ACEDDRPIMPartition : Pass<"ace-ddr-pim-partition", "mlir::func::FuncOp"> {
  let summary = "Calibrated cost-model operator partitioning & physical DDR channel isolation between ACE and DDR-PIM";
  let dependentDialects = [
    "mlir::ace::ACEDialect"
  ];
  let options = [
    Option<"effectiveMBreakeven", "m-breakeven", "unsigned", "8", "Effective token rows threshold below which GEMV prefers DDR-PIM">,
    Option<"pipelineMode", "pipeline-mode", "unsigned", "0", "0=auto, 1=cross-request, 2=subbatch, 3=single-prompt-chunked">,
    Option<"ddrChannels", "ddr-channels", "unsigned", "4", "Total host DDR channels/sub-channels (used for complementary isolation masks)">,
    Option<"pimBwMult", "pim-bw-mult", "unsigned", "4", "DDR DIMM-PIM internal-to-external bandwidth multiplier">
  ];
}

def ACEAccessProfileEmission : Pass<"ace-emit-access-profile", "mlir::func::FuncOp"> {
  let summary = "Emit per-chunk memory access profiles, DDR channel isolation masks, and overlap admissibility";
  let dependentDialects = [
    "mlir::ace::ACEDialect"
  ];
  let options = [
    Option<"chunkTokens", "chunk-tokens", "unsigned", "64", "Target Prefill chunk size in tokens">,
    Option<"ddrChannels", "ddr-channels", "unsigned", "4", "Total host DDR channels/sub-channels">,
    Option<"l2Bytes", "l2-bytes", "unsigned", "524288", "Private L2 cache size in bytes for K-blocking DRAM traffic estimation">
  ];
}

#endif // ACE_TRANSFORMS_PASSES_TD
