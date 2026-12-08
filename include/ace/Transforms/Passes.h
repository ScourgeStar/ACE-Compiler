#pragma once

#include <memory>
#include "mlir/Pass/Pass.h"

namespace mlir::ace {

#define GEN_PASS_DECL
#include "ace/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "ace/Transforms/Passes.h.inc"

} // namespace mlir::ace
