#ifndef ACE_TRANSFORMS_PASSES_TD
#define ACE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ACEPrefillTileBlocking : Pass<"ace-prefill-tile-blocking", "mlir::func::FuncOp"> {
  let summary = "AMX/TileFlow-inspired multi-tile (4x2/2x4/1x8) blocking, L2 K-blocking, ACE TILEMOVCOL transpose pack & cache padding";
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
    Option<"enableOnDemandPack", "on-demand-pack", "bool", "true", "Enable TileFlow-style fine-grained K-block A/W packing">,
    Option<"enableTileTransposePack", "tile-transpose-pack", "bool", "true", "Use ACE hardware TILEMOVCOL+TILEMOVROW 16x16 transpose for on-demand VNNI-2 packing">,
    Option<"enableAntiAliasPad", "anti-alias-pad", "bool", "true", "Pad L2-hot packed scratch buffers away from 4KiB power-of-2 L1D/L2 set aliasing">,
    Option<"enableSnakeOrder", "snake-order", "bool", "true", "Use snake (boustrophedon) N-panel traversal across K-blocks to boost L2 reuse">
  ];
}

def ACEKVLayoutEpilogueFusion : Pass<"ace-kv-layout-fusion", "mlir::func::FuncOp"> {
  let summary = "ACE-specific fused epilogues: TCVTROWPS2BF16L/H+VORPS KV-PIM layout & Linear Bias/Residual/ReLU/BF16 fusion";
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
    Option<"useTcvtRowBf16", "use-tcvtrow", "bool", "true", "Use hardware TCVTROWPS2BF16L/H + VORPS epilogue fusion">,
    Option<"enableLinearFusion", "fuse-linear-epilogue", "bool", "true", "Fuse Bias/Residual/ReLU and direct BF16 conversion into ACE tile epilogues">
  ];
}

def ACEScheduleAndPrefetch : Pass<"ace-schedule-prefetch", "mlir::func::FuncOp"> {
  let summary = "ACE K-loop software pipelining, load/TOP2BF16PS port interleaving, ZMM live-range minimization & distance-aware prefetch";
  let dependentDialects = [
    "mlir::ace::ACEDialect",
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect",
    "mlir::scf::SCFDialect",
    "mlir::vector::VectorDialect"
  ];
  let options = [
    Option<"enableSoftwarePipeline", "sw-pipeline", "bool", "true", "Enable double-buffered ZMM software pipelining across K-pairs">,
    Option<"enableLoadComputeInterleave", "interleave", "bool", "true", "Interleave A/W ZMM loads with TOP2BF16PS to minimize ZMM live ranges & port stalls">,
    Option<"kUnroll", "k-unroll", "unsigned", "2", "Inner K-pair loop unroll factor (1 or 2)">,
    Option<"prefetchDistance", "prefetch-dist", "unsigned", "8", "Software prefetch lookahead distance in K-pairs (0 disables prefetch)">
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
