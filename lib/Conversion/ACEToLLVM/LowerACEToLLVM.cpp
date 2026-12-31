#include "ace/Conversion/ACEToLLVM/ACEToLLVM.h"
#include "ace/Dialect/ACE/ACEDialect.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::ace {

namespace {

static LLVM::LLVMFuncOp getOrInsertLLVMFunc(ModuleOp mod, OpBuilder &b,
                                            Location loc, StringRef name,
                                            Type resultTy,
                                            ArrayRef<Type> argTys) {
  if (auto fn = mod.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return fn;
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(mod.getBody());
  Type ret = resultTy ? resultTy : LLVM::LLVMVoidType::get(b.getContext());
  auto fnTy = LLVM::LLVMFunctionType::get(ret, argTys, /*isVarArg=*/false);
  return b.create<LLVM::LLVMFuncOp>(loc, name, fnTy, LLVM::Linkage::External);
}

static Value extractAlignedPtr(ConversionPatternRewriter &rewriter,
                               Location loc, Value convertedMemref) {
  if (isa<LLVM::LLVMPointerType>(convertedMemref.getType()))
    return convertedMemref;
  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
  return rewriter.create<LLVM::ExtractValueOp>(loc, ptrTy, convertedMemref,
                                               ArrayRef<int64_t>{1});
}

struct TileZeroLowering : public ConvertOpToLLVMPattern<ace::TileZeroOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::TileZeroOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.tilezero.internal",
                                  amxTy, {i16Ty, i16Ty});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(loc, fn, ValueRange{rows, cols});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct Top2BF16PSLowering : public ConvertOpToLLVMPattern<ace::Top2BF16PSOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::Top2BF16PSOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec32Bf16 = VectorType::get({32}, rewriter.getBF16Type());
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.top2bf16ps.internal",
                                  amxTy, {i16Ty, i16Ty, amxTy, vec32Bf16, vec32Bf16});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getAcc(), adaptor.getLhsZmm(), adaptor.getRhsZmm()});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct Top4BSSDLowering : public ConvertOpToLLVMPattern<ace::Top4BSSDOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::Top4BSSDOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec64I8 = VectorType::get({64}, rewriter.getI8Type());
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.top4bssd.internal",
                                  amxTy, {i16Ty, i16Ty, amxTy, vec64I8, vec64I8});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getAcc(), adaptor.getLhsZmm(), adaptor.getRhsZmm()});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct TileMovRowLowering : public ConvertOpToLLVMPattern<ace::TileMovRowOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::TileMovRowOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type i32Ty = rewriter.getI32Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec16I32 = VectorType::get({16}, i32Ty);
    Type vec16F32 = VectorType::get({16}, rewriter.getF32Type());
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.tilemovrowextract.internal",
                                  vec16I32, {i16Ty, i16Ty, amxTy, i32Ty});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getTile(), adaptor.getRowIdx()});
    Value f32Vec = rewriter.create<LLVM::BitcastOp>(loc, vec16F32, call.getResult());
    rewriter.replaceOp(op, f32Vec);
    return success();
  }
};

struct TileMovRowInsertLowering : public ConvertOpToLLVMPattern<ace::TileMovRowInsertOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::TileMovRowInsertOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type i32Ty = rewriter.getI32Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec16I32 = VectorType::get({16}, i32Ty);
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.tilemovrowinsert.internal",
                                  amxTy, {i16Ty, i16Ty, amxTy, vec16I32, i32Ty});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    Value i32Vec = rewriter.create<LLVM::BitcastOp>(loc, vec16I32, adaptor.getRowVec());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getTile(), i32Vec, adaptor.getRowIdx()});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct TileMovColInsertLowering : public ConvertOpToLLVMPattern<ace::TileMovColInsertOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::TileMovColInsertOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type i32Ty = rewriter.getI32Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec16I32 = VectorType::get({16}, i32Ty);
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "llvm.x86.acev1.tilemovcolinsert.internal",
                                  amxTy, {i16Ty, i16Ty, amxTy, vec16I32, i32Ty});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getTile(), adaptor.getColVec(), adaptor.getColIdx()});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct PrefetchLowering : public ConvertOpToLLVMPattern<ace::PrefetchOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::PrefetchOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    auto memRefTy = dyn_cast<MemRefType>(op.getMemref().getType());
    if (!memRefTy)
      return failure();

    Type ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    Type elemTy = getTypeConverter()->convertType(memRefTy.getElementType());
    if (!elemTy)
      return failure();

    Value basePtr = extractAlignedPtr(rewriter, loc, adaptor.getMemref());

    // Compute exact linear element offset from static strides (version-proof across MLIR releases)
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (failed(memRefTy.getStridesAndOffset(strides, offset)))
      return failure();

    Value linearIdx = rewriter.create<LLVM::ConstantOp>(
        loc, i64Ty, rewriter.getI64IntegerAttr(ShapedType::isDynamic(offset) ? 0 : offset));
    auto indices = adaptor.getIndices();
    for (size_t d = 0; d < indices.size() && d < strides.size(); ++d) {
      Value idx64 = indices[d];
      if (idx64.getType() != i64Ty)
        idx64 = rewriter.create<LLVM::SExtOp>(loc, i64Ty, idx64);
      Value strideV = rewriter.create<LLVM::ConstantOp>(
          loc, i64Ty, rewriter.getI64IntegerAttr(strides[d]));
      Value term = rewriter.create<LLVM::MulOp>(loc, idx64, strideV);
      linearIdx = rewriter.create<LLVM::AddOp>(loc, linearIdx, term);
    }

    Value addr = rewriter.create<LLVM::GEPOp>(loc, ptrTy, elemTy, basePtr, ValueRange{linearIdx});
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc, "llvm.prefetch.p0", nullptr,
                                  {ptrTy, i32Ty, i32Ty, i32Ty});
    Value rwV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getRwAttr());
    Value locV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getLocalityAttr());
    Value cacheTy = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, rewriter.getI32IntegerAttr(1));
    rewriter.create<LLVM::CallOp>(loc, fn, ValueRange{addr, rwV, locV, cacheTy});
    rewriter.eraseOp(op);
    return success();
  }
};

struct TCvtRowPS2BF16Lowering : public ConvertOpToLLVMPattern<ace::TCvtRowPS2BF16Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::TCvtRowPS2BF16Op op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i16Ty = rewriter.getI16Type();
    Type i32Ty = rewriter.getI32Type();
    Type amxTy = LLVM::LLVMX86AMXType::get(rewriter.getContext());
    Type vec32Bf16 = VectorType::get({32}, rewriter.getBF16Type());
    StringRef intrName = op.getHighHalf()
                             ? "llvm.x86.acev1.tcvtrowps2bf16h.internal"
                             : "llvm.x86.acev1.tcvtrowps2bf16l.internal";
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc, intrName,
                                  vec32Bf16, {i16Ty, i16Ty, amxTy, i32Ty});
    Value rows = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getRowsAttr());
    Value cols = rewriter.create<LLVM::ConstantOp>(loc, i16Ty, op.getColBytesAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{rows, cols, adaptor.getTile(), adaptor.getRowIdx()});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct DDRPIMGEMVLowering : public ConvertOpToLLVMPattern<ace::DDRPIMGEMVOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::DDRPIMGEMVOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type i32Ty = rewriter.getI32Type();
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "ace_runtime_submit_ddr_pim_gemv",
                                  nullptr,
                                  {ptrTy, ptrTy, ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty});
    Value inPtr = extractAlignedPtr(rewriter, loc, adaptor.getInputVec());
    Value wPtr = extractAlignedPtr(rewriter, loc, adaptor.getWeightOrKv());
    Value outPtr = extractAlignedPtr(rewriter, loc, adaptor.getOutputVec());
    int32_t chMask = op->hasAttr("ace.ddr_channel_mask")
                         ? static_cast<int32_t>(
                               op->getAttrOfType<IntegerAttr>("ace.ddr_channel_mask").getInt())
                         : 0x3;
    Value mV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getMEffAttr());
    Value nV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getNDimAttr());
    Value kV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getKDimAttr());
    Value pV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPartitionModeAttr());
    Value chV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, rewriter.getI32IntegerAttr(chMask));
    rewriter.create<LLVM::CallOp>(loc, fn, ValueRange{inPtr, wPtr, outPtr, mV, nV, kV, pV, chV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct KVPublishLowering : public ConvertOpToLLVMPattern<ace::KVPublishOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::KVPublishOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type i32Ty = rewriter.getI32Type();
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "ace_runtime_kv_publish",
                                  nullptr,
                                  {ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty});
    Value kvPtr = extractAlignedPtr(rewriter, loc, adaptor.getKvBuffer());
    Value layerV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getLayerIdAttr());
    Value hBegV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getKvHeadBeginAttr());
    Value hCntV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getKvHeadCountAttr());
    Value layoutV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPimLayoutKindAttr());
    rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{kvPtr, layerV, hBegV, hCntV, adaptor.getTokenBegin(), adaptor.getTokenCount(), layoutV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct AccessProfileLowering : public ConvertOpToLLVMPattern<ace::AccessProfileOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::AccessProfileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    auto fn = getOrInsertLLVMFunc(mod, rewriter, loc,
                                  "ace_runtime_record_access_profile",
                                  nullptr,
                                  {i32Ty, i64Ty, i64Ty, i64Ty, i64Ty, i32Ty, i32Ty, i32Ty});
    Value cid = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getChunkIdAttr());
    Value flops = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getFlopsAttr());
    Value rd = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getDramReadBytesAttr());
    Value wr = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getDramWriteBytesAttr());
    Value kv = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getKvPublishBytesAttr());
    Value ch = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getDdrChannelMaskAttr());
    Value pre = rewriter.create<LLVM::ConstantOp>(
        loc, i32Ty, rewriter.getI32IntegerAttr(op.getPreemptibleBoundary() ? 1 : 0));
    Value ovl = rewriter.create<LLVM::ConstantOp>(
        loc, i32Ty, rewriter.getI32IntegerAttr(op.getOverlapBeneficial() ? 1 : 0));
    rewriter.create<LLVM::CallOp>(loc, fn, ValueRange{cid, flops, rd, wr, kv, ch, pre, ovl});
    rewriter.eraseOp(op);
    return success();
  }
};

struct SchedulePlanLowering : public ConvertOpToLLVMPattern<ace::SchedulePlanOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::SchedulePlanOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    auto fn = getOrInsertLLVMFunc(
        mod, rewriter, loc, "ace_runtime_apply_schedule_plan", nullptr,
        {i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i64Ty, i64Ty, i64Ty});
    Value modeV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPipelineModeAttr());
    Value preV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPrefillChannelMaskAttr());
    Value pimV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPimChannelMaskAttr());
    Value stgV = rewriter.create<LLVM::ConstantOp>(
        loc, i32Ty, rewriter.getI32IntegerAttr(op.getEpochStagedKv() ? 1 : 0));
    Value fusV = rewriter.create<LLVM::ConstantOp>(
        loc, i32Ty, rewriter.getI32IntegerAttr(op.getKvEpilogueFused() ? 1 : 0));
    Value aceV = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstAceNsAttr());
    Value dpV = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstPimNsAttr());
    Value msV = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstMakespanNsAttr());
    rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{modeV, preV, pimV, stgV, fusV, aceV, dpV, msV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUGEMMLowering : public ConvertOpToLLVMPattern<ace::NPUGEMMOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::NPUGEMMOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type i32Ty = rewriter.getI32Type();
    auto fn = getOrInsertLLVMFunc(
        mod, rewriter, loc, "ace_runtime_submit_npu_gemm", nullptr,
        {ptrTy, ptrTy, ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty});
    Value lhsPtr = extractAlignedPtr(rewriter, loc, adaptor.getLhs());
    Value rhsPtr = extractAlignedPtr(rewriter, loc, adaptor.getRhs());
    Value outPtr = extractAlignedPtr(rewriter, loc, adaptor.getOut());
    Value mV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getMDimAttr());
    Value nV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getNDimAttr());
    Value kV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getKDimAttr());
    Value engV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getHostEngineKindAttr());
    Value chV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getChannelMaskAttr());
    Value srV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getSramBytesAttr());
    Value kvV = rewriter.create<LLVM::ConstantOp>(
        loc, i32Ty, rewriter.getI32IntegerAttr(op.getFusedPimKvDma() ? 1 : 0));
    rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{lhsPtr, rhsPtr, outPtr, mV, nV, kV, engV, chV, srV, kvV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct DMABarrierLowering : public ConvertOpToLLVMPattern<ace::DMABarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::DMABarrierOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    auto fn = getOrInsertLLVMFunc(
        mod, rewriter, loc, "ace_runtime_dma_barrier", nullptr,
        {i32Ty, i32Ty, i32Ty, i64Ty});
    Value engV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getEngineMaskAttr());
    Value polV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getDmaKvPolicyAttr());
    Value layV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getLayerIdAttr());
    Value kvV = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getKvBytesAttr());
    rewriter.create<LLVM::CallOp>(loc, fn, ValueRange{engV, polV, layV, kvV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct HeteroDevicePlanLowering : public ConvertOpToLLVMPattern<ace::HeteroDevicePlanOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::HeteroDevicePlanOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    auto fn = getOrInsertLLVMFunc(
        mod, rewriter, loc, "ace_runtime_apply_device_plan", nullptr,
        {i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i64Ty, i64Ty, i64Ty, i64Ty});
    Value hEng = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getHostEngineKindAttr());
    Value dKind = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getDramKindAttr());
    Value modeV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPipelineModeAttr());
    Value preV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPrefillChannelMaskAttr());
    Value pimV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPimChannelMaskAttr());
    Value sramV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getSramDoubleBufBytesAttr());
    Value kvPol = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getDmaKvPolicyAttr());
    Value linkV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getPcieLinkGbpsAttr());
    Value cpuNs = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstCpuNsAttr());
    Value npuNs = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstNpuNsAttr());
    Value pimNs = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstPimNsAttr());
    Value msNs = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, op.getEstMakespanNsAttr());
    rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{hEng, dKind, modeV, preV, pimV, sramV, kvPol, linkV, cpuNs, npuNs, pimNs, msNs});
    rewriter.eraseOp(op);
    return success();
  }
};

struct SwiGLUMicroTileLowering : public ConvertOpToLLVMPattern<ace::SwiGLUMicroTileOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(ace::SwiGLUMicroTileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Type ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
    Type i32Ty = rewriter.getI32Type();
    auto fn = getOrInsertLLVMFunc(
        mod, rewriter, loc, "ace_runtime_swiglu_microtile_bf16", nullptr,
        {ptrTy, ptrTy, ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty});
    Value gPtr = extractAlignedPtr(rewriter, loc, adaptor.getGateTile());
    Value uPtr = extractAlignedPtr(rewriter, loc, adaptor.getUpTile());
    Value oPtr = extractAlignedPtr(rewriter, loc, adaptor.getOutBf16());
    Value mBase32 = adaptor.getMBase();
    if (mBase32.getType() != i32Ty)
      mBase32 = rewriter.create<LLVM::TruncOp>(loc, i32Ty, mBase32);
    Value nBase32 = adaptor.getNBase();
    if (nBase32.getType() != i32Ty)
      nBase32 = rewriter.create<LLVM::TruncOp>(loc, i32Ty, nBase32);
    Value nStrV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getNStrideAttr());
    Value mRowsV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getMRowsAttr());
    Value nColsV = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, op.getNColsAttr());
    rewriter.create<LLVM::CallOp>(
        loc, fn, ValueRange{gPtr, uPtr, oPtr, mBase32, nBase32, nStrV, mRowsV, nColsV});
    rewriter.eraseOp(op);
    return success();
  }
};

struct LowerACEToLLVMPass
    : public PassWrapper<LowerACEToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerACEToLLVMPass)

  StringRef getArgument() const final { return "convert-ace-to-llvm"; }
  StringRef getDescription() const final {
    return "Lower ACE, SCF, Vector, MemRef, Arith, and Func dialects to LLVM 24 ACEv1 intrinsics & C ABI";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, cf::ControlFlowDialect>();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // 1. Inline all ace.hetero_stage regions into parent blocks before CFG lowering
    SmallVector<ace::HeteroStageOp> stages;
    mod.walk([&](ace::HeteroStageOp st) { stages.push_back(st); });
    for (ace::HeteroStageOp st : stages) {
      Block &body = st.getBody().front();
      if (auto y = dyn_cast<ace::YieldOp>(body.getTerminator()))
        y.erase();
      Block *parent = st->getBlock();
      parent->getOperations().splice(st->getIterator(), body.getOperations());
      st.erase();
    }

    // 2. Lower SCF structured control flow to CF (preserving !ace.tile block args)
    {
      RewritePatternSet scfPatterns(&getContext());
      populateSCFToControlFlowConversionPatterns(scfPatterns);
      ConversionTarget scfTarget(getContext());
      scfTarget.addIllegalDialect<scf::SCFDialect>();
      scfTarget.addLegalDialect<cf::ControlFlowDialect, arith::ArithDialect,
                                func::FuncDialect, memref::MemRefDialect,
                                vector::VectorDialect, ace::ACEDialect,
                                LLVM::LLVMDialect>();
      if (failed(applyPartialConversion(mod, scfTarget, std::move(scfPatterns)))) {
        signalPassFailure();
        return;
      }
    }

    // 3. Unified full conversion to MLIR LLVM dialect with !ace.tile -> !llvm.x86_amx
    //    and bare-pointer C ABI on func.func boundaries.
    LowerToLLVMOptions options(&getContext());
    options.useBarePtrCallConv = true;
    LLVMTypeConverter converter(&getContext(), options);
    converter.addConversion([](ace::TileType tileTy) -> Type {
      return LLVM::LLVMX86AMXType::get(tileTy.getContext());
    });

    RewritePatternSet patterns(&getContext());
    populateACEToLLVMConversionPatterns(converter, patterns);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    populateVectorToLLVMConversionPatterns(converter, patterns);
    populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
    populateFuncToLLVMConversionPatterns(converter, patterns);

    LLVMConversionTarget target(getContext());
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<ace::ACEDialect, arith::ArithDialect,
                             cf::ControlFlowDialect, func::FuncDialect,
                             memref::MemRefDialect, vector::VectorDialect>();

    if (failed(applyFullConversion(mod, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

void populateACEToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  patterns.add<TileZeroLowering, Top2BF16PSLowering, Top4BSSDLowering,
               TileMovRowLowering, TileMovRowInsertLowering,
               TileMovColInsertLowering, PrefetchLowering,
               TCvtRowPS2BF16Lowering, DDRPIMGEMVLowering, KVPublishLowering,
               AccessProfileLowering, SchedulePlanLowering,
               NPUGEMMLowering, DMABarrierLowering,
               HeteroDevicePlanLowering, SwiGLUMicroTileLowering>(converter);
}

std::unique_ptr<Pass> createLowerACEToLLVMPass() {
  return std::make_unique<LowerACEToLLVMPass>();
}

void registerACEToLLVMPass() {
  PassRegistration<LowerACEToLLVMPass>();
}

} // namespace mlir::ace
