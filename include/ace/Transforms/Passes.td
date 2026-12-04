#ifndef ACE_TRANSFORMS_PASSES_TD
#define ACE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ACELinalgFusion : Pass<"ace-linalg-fusion", "mlir::func::FuncOp"> {
  let summary = "Fuse RMSNorm/RoPE/SwiGLU/Residual epilogues into ACE tile register lifespans";
}

def ACEBSRSparsifyAndPack : Pass<"ace-bsr-pack", "mlir::ModuleOp"> {
  let summary = "Convert structured block-sparse weights into 64-Byte (16x2 BF16) ACE-BSR sub-blocks";
}

def ACEMultiTileBlocking : Pass<"ace-multi-tile-blocking", "mlir::func::FuncOp"> {
  let summary = "Dynamic M-aware register blocking across architectural tiles T0..T7";
  let options = [
    Option<"maxTiles", "max-tiles", "unsigned", "8", "Maximum architectural TMM registers (1..8)">
  ];
}

def ACESwingModuloPipelining : Pass<"ace-sms-pipelining", "mlir::func::FuncOp"> {
  let summary = "4-stage Swing Modulo Scheduling (ACE-SMS) over non-zero 64B sub-blocks";
  let options = [
    Option<"topLatency", "top-latency", "unsigned", "8", "TOP2BF16PS execution latency in cycles">,
    Option<"topIssueInterval", "top-issue-interval", "unsigned", "2", "Minimum cycles between TOP issues">
  ];
}

def ACESGPrefetchInsertion : Pass<"ace-sg-prefetch", "mlir::func::FuncOp"> {
  let summary = "Insert descriptor-driven Scatter-Gather Cache Prefetcher configurations";
  let options = [
    Option<"dramLatencyCycles", "dram-latency", "unsigned", "160", "Target memory latency in core cycles">,
    Option<"l1dMshrWatermark", "l1d-mshr-watermark", "unsigned", "10", "L1D MSHR occupancy threshold out of 16">
  ];
}

def ACEOptionalPIMPartition : Pass<"ace-optional-pim-partition", "mlir::func::FuncOp"> {
  let summary = "Optional extension: partition low-batch MoE cold experts to DRAM-PIM regions";
}

#endif // ACE_TRANSFORMS_PASSES_TD
