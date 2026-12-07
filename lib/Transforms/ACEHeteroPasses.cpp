#include "ace/Transforms/Passes.h"
#include "ace/Dialect/ACE/ACEDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::ace {
#define GEN_PASS_DEF_ACEPREFILLTILEBLOCKING
#define GEN_PASS_DEF_ACEKVLAYOUTEPILOGUEFUSION
#define GEN_PASS_DEF_ACEDDRPIMPARTITION
#define GEN_PASS_DEF_ACEACCESSPROFILEEMISSION
#include "ace/Transforms/Passes.h.inc"

namespace {

struct ACEPrefillTileBlockingPass
    : public impl::ACEPrefillTileBlockingBase<ACEPrefillTileBlockingPass> {
  using impl::ACEPrefillTileBlockingBase<
      ACEPrefillTileBlockingPass>::ACEPrefillTileBlockingBase;
  void runOnOperation() override {
    // TODO: Tile linalg.matmul into 4x2 / 2x4 ACE T0..T7 register blocks and hoist tilecfg.
  }
};

struct ACEKVLayoutEpilogueFusionPass
    : public impl::ACEKVLayoutEpilogueFusionBase<ACEKVLayoutEpilogueFusionPass> {
  using impl::ACEKVLayoutEpilogueFusionBase<
      ACEKVLayoutEpilogueFusionPass>::ACEKVLayoutEpilogueFusionBase;
  void runOnOperation() override {
    // TODO: Fuse DDR DIMM-PIM bank-balanced KV layout scatter into TILEMOVROW/TCVTROWPS2BF16 epilogues.
  }
};

struct ACEDDRPIMPartitionPass
    : public impl::ACEDDRPIMPartitionBase<ACEDDRPIMPartitionPass> {
  using impl::ACEDDRPIMPartitionBase<
      ACEDDRPIMPartitionPass>::ACEDDRPIMPartitionBase;
  void runOnOperation() override {
    // TODO: Partition Prefill GEMM (ACE) vs Decode GEMV (DDR DIMM-PIM) using calibrated cost model.
  }
};

struct ACEAccessProfileEmissionPass
    : public impl::ACEAccessProfileEmissionBase<ACEAccessProfileEmissionPass> {
  using impl::ACEAccessProfileEmissionBase<
      ACEAccessProfileEmissionPass>::ACEAccessProfileEmissionBase;
  void runOnOperation() override {
    // TODO: Emit ace.access_profile and ace.kv_publish metadata for runtime DDR co-scheduling.
  }
};

} // namespace

std::unique_ptr<Pass> createACEPrefillTileBlockingPass() {
  return std::make_unique<ACEPrefillTileBlockingPass>();
}

std::unique_ptr<Pass> createACEKVLayoutEpilogueFusionPass() {
  return std::make_unique<ACEKVLayoutEpilogueFusionPass>();
}

std::unique_ptr<Pass> createACEDDRPIMPartitionPass() {
  return std::make_unique<ACEDDRPIMPartitionPass>();
}

std::unique_ptr<Pass> createACEAccessProfileEmissionPass() {
  return std::make_unique<ACEAccessProfileEmissionPass>();
}

} // namespace mlir::ace
