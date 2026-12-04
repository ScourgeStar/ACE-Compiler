#include "ace/Conversion/ACEToLLVM/ACEToLLVM.h"
#include "ace/Dialect/ACE/ACEDialect.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/Pass.h"

/*
 * Verified LLVM 24.0.0git (PR #208408) ACEv1 Intrinsic Target Mapping:
 *
 *   ace.tilezero          -> call x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
 *   ace.top2bf16ps        -> call x86_amx @llvm.x86.acev1.top2bf16ps.internal(
 *                              i16, i16, x86_amx, <32 x bfloat>, <32 x bfloat>)
 *   ace.top4bssd          -> call x86_amx @llvm.x86.acev1.top4bssd.internal(
 *                              i16, i16, x86_amx, <64 x i8>, <64 x i8>)
 *   ace.tilemovrow        -> call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(
 *                              i16, i16, x86_amx, i32) + bitcast to <16 x float>
 *   ace.tcvtrowps2bf16(H) -> call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(
 *                              i16, i16, x86_amx, i32)
 *   ace.tcvtrowps2bf16(L) -> call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(
 *                              i16, i16, x86_amx, i32)
 *
 * Target compilation flags for `llc`:
 *   -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 -verify-machineinstrs
 *
 * TODO(Agent-M1): Implement `OpConversionPattern` classes mapping `!ace.tile` to
 *                 LLVM `x86_amx` and emitting `LLVM::CallIntrinsicOp`.
 */
namespace mlir::ace {

void populateACEToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  (void)converter;
  (void)patterns;
}

namespace {
struct LowerACEToLLVMPass
    : public PassWrapper<LowerACEToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerACEToLLVMPass)
  StringRef getArgument() const final { return "convert-ace-to-llvm"; }
  StringRef getDescription() const final {
    return "Lower ACE dialect operations to LLVM 24 x86 ACEv1 intrinsics";
  }
  void runOnOperation() override {}
};
} // namespace

std::unique_ptr<Pass> createLowerACEToLLVMPass() {
  return std::make_unique<LowerACEToLLVMPass>();
}

} // namespace mlir::ace
