#pragma once

#include <memory>
#include "mlir/Pass/Pass.h"

namespace mlir::ace {

std::unique_ptr<Pass> createACEPrefillTileBlockingPass();
std::unique_ptr<Pass> createACEKVLayoutEpilogueFusionPass();
std::unique_ptr<Pass> createACEDDRPIMPartitionPass();
std::unique_ptr<Pass> createACEAccessProfileEmissionPass();

#define GEN_PASS_REGISTRATION
#include "ace/Transforms/Passes.h.inc"

} // namespace mlir::ace
