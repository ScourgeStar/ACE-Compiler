#pragma once

#include <memory>
#include "mlir/Pass/Pass.h"

namespace mlir::ace {

std::unique_ptr<Pass> createACELinalgFusionPass();
std::unique_ptr<Pass> createACEBSRSparsifyAndPackPass();
std::unique_ptr<Pass> createACEMultiTileBlockingPass();
std::unique_ptr<Pass> createACESwingModuloPipeliningPass();
std::unique_ptr<Pass> createACESGPrefetchInsertionPass();
std::unique_ptr<Pass> createACEOptionalPIMPartitionPass();

#define GEN_PASS_REGISTRATION
#include "ace/Transforms/Passes.h.inc"

} // namespace mlir::ace
