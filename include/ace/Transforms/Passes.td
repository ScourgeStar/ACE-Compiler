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
    Option<"nBlock", "n-block", "unsigned", "256", "L2-resident output-stationary N blocking factor (elements, 0 disables)">,
    Option<"enableOnDemandPack", "on-demand-pack", "bool", "true", "Enable TileFlow-style fine-grained K-block A/W packing">,
    Option<"enableTileTransposePack", "tile-transpose-pack", "bool", "true", "Use ACE hardware TILEMOVCOL+TILEMOVROW 16x16 transpose for on-demand VNNI-2 packing">,
    Option<"alignAPack", "align-apack", "bool", "false", "Align the BF16 activation scratch buffer to 64 bytes">,
    Option<"enableAntiAliasPad", "anti-alias-pad", "bool", "true", "Pad L2-hot packed scratch buffers away from 4KiB power-of-2 L1D/L2 set aliasing">,
    Option<"enableSnakeOrder", "snake-order", "bool", "true", "Use snake (boustrophedon) N-panel traversal across K-blocks to boost L2 reuse">,
    Option<"enableBiasResPreseed", "preseed-bias-residual", "bool", "true", "Pre-seed Bias and Residual directly into ACE tiles via TILEMOVROW">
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
    Option<"enableKvFusion", "fuse-kv-epilogue", "bool", "true", "Fuse KV projection epilogue directly into PIM-native BF16 layout (false keeps FP32 output for host repack ablation)">,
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
    Option<"prefetchDistance", "prefetch-dist", "unsigned", "8", "Software prefetch lookahead distance in K-pairs (0 disables prefetch)">,
    Option<"prefetchLocality", "prefetch-locality", "unsigned", "3", "Prefetch locality hint (3=T0, 0=NTA non-temporal)">,
    Option<"enableKAccumSplit", "k-accum-split", "bool", "false", "Split <=2-tile K reductions across even/odd TMM accumulator pairs to hide opLat=8 RAW hazards">,
    Option<"enablePrefetchLoopSplit", "split-prefetch-loop", "bool", "false", "Split SWP loop into clamp-free prefetch zone and prefetch-free drain tail">
  ];
}

def ACEDDRPIMPartition : Pass<"ace-ddr-pim-partition", "mlir::ModuleOp"> {
  let summary = "Calibrated cost-model operator partitioning & physical DDR/LPDDR channel isolation across CPU/ACE, NPU, and PIM";
  let dependentDialects = [
    "mlir::ace::ACEDialect"
  ];
  let options = [
    Option<"effectiveMBreakeven", "m-breakeven", "unsigned", "8", "Effective token rows threshold below which GEMV prefers DDR/LPDDR-PIM">,
    Option<"pipelineMode", "pipeline-mode", "unsigned", "0", "0=auto (cost-model solver), 1=cross-request, 2=subbatch, 3=single-prompt-chunked">,
    Option<"ddrChannels", "ddr-channels", "unsigned", "4", "Total host DDR/LPDDR channels/sub-channels (used for complementary isolation masks)">,
    Option<"pimBwMult", "pim-bw-mult", "unsigned", "4", "DDR/LPDDR PIM internal-to-external bandwidth multiplier">,
    Option<"decodeBatch", "decode-batch", "unsigned", "2", "Concurrent ready Decode batch size B_dec (0 selects single-user Mode C dynamic full-channel)">,
    Option<"decodeSeqLen", "decode-seq-len", "unsigned", "4096", "Concurrent Decode KV-cache sequence length S_dec">,
    Option<"numLayers", "num-layers", "unsigned", "2", "Number of Transformer layers per scheduling epoch">,
    Option<"layerPrefillN", "layer-prefill-n", "unsigned", "0", "Explicit reduced-kernel width (Exp3), disables dense layer inference">,
    Option<"fullLayer", "full-layer", "bool", "false", "Require a dense seven-projection layer from emit_model_mlir.py, use all projection and GQA shapes for cross-request planning">,
    Option<"addressedHeadDim", "addressed-head-dim", "unsigned", "0", "Emit the exact single-request addressed Decode command stream with this GQA head dimension">,
    Option<"hostExtraNs", "host-extra-ns", "unsigned", "0", "Optional measured per-layer non-GEMM Prefill time in ns for dense planning">,
    Option<"enableChannelIsolation", "channel-isolation", "bool", "true", "Enable compiler physical DDR/LPDDR channel isolation (false = unisolated shared memory)">,
    Option<"adaptiveChannelSplit", "adaptive-channel-split", "bool", "true", "Search asymmetric splits (e.g. 1ch+3ch, 2ch+6ch) & Serial/Host fallback vs fixed symmetric C/2 split">,
    Option<"epochStagedKv", "epoch-staged-kv", "bool", "true", "Stage fused Prefill KV in Pool 0 during active PIM and publish post-barrier (zero cross-pool writeback stall)">,
    Option<"hostEngine", "host-engine", "unsigned", "0", "Host Prefill matrix engine: 0=x86_ace (default), 1=integrated_npu (unified DDR/LPDDR), 2=pcie_npu (discrete PCIe/CXL)">,
    Option<"dramKind", "dram-kind", "unsigned", "0", "Memory subsystem: 0=ddr5 (default), 1=ddr4, 2=lpddr5x (narrow 16-bit channels)">,
    Option<"npuTops", "npu-tops", "double", "16.0", "Sustained BF16 NPU systolic throughput (TFLOP/s) when host-engine != 0">,
    Option<"npuSramBytes", "npu-sram-bytes", "unsigned", "4194304", "On-chip NPU double-buffered SRAM capacity (bytes) for DMA tile residency">,
    Option<"pcieLinkGbps", "pcie-link-gbps", "double", "32.0", "Effective PCIe Gen5 / CXL 3.0 KV transfer bandwidth (GB/s) when host-engine == 2">,
    Option<"pcieLatencyNs", "pcie-lat-ns", "unsigned", "1500", "Discrete NPU command queue + PCIe/CXL sync latency (ns)">
  ];
}

def ACEAccessProfileEmission : Pass<"ace-emit-access-profile", "mlir::func::FuncOp"> {
  let summary = "Emit per-chunk memory access profiles, DDR/LPDDR channel isolation masks, and 3-engine device plans";
  let dependentDialects = [
    "mlir::ace::ACEDialect"
  ];
  let options = [
    Option<"chunkTokens", "chunk-tokens", "unsigned", "64", "Target Prefill chunk size in tokens">,
    Option<"ddrChannels", "ddr-channels", "unsigned", "4", "Total host DDR/LPDDR channels/sub-channels">,
    Option<"l2Bytes", "l2-bytes", "unsigned", "524288", "Private L2 cache size in bytes for K-blocking DRAM traffic estimation">,
    Option<"emitSchedulePlan", "emit-schedule-plan", "bool", "false", "Emit ace.schedule_plan runtime call carrying solved mode, adaptive channel masks, and Epoch-Staged KV flag">,
    Option<"emitDevicePlan", "emit-device-plan", "bool", "false", "Emit generalized ace.hetero_device_plan runtime call for 3-engine CPU/NPU + PIM orchestration">
  ];
}

#endif // ACE_TRANSFORMS_PASSES_TD
