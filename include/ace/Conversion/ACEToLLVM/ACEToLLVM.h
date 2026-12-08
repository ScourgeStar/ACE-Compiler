#pragma once

#include <memory>
#include "mlir/Pass/Pass.h"

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;

namespace ace {
void populateACEToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
std::unique_ptr<Pass> createLowerACEToLLVMPass();
void registerACEToLLVMPass();
} // namespace ace
} // namespace mlir
