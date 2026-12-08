#include "ace/Transforms/Passes.h"
#include "ace/Dialect/ACE/ACEDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

namespace mlir::ace {
#define GEN_PASS_DEF_ACEPREFILLTILEBLOCKING
#define GEN_PASS_DEF_ACEKVLAYOUTEPILOGUEFUSION
#define GEN_PASS_DEF_ACEDDRPIMPARTITION
#define GEN_PASS_DEF_ACEACCESSPROFILEEMISSION
#include "ace/Transforms/Passes.h.inc"

namespace {

struct MatmulShape {
  int64_t M = 0;
  int64_t N = 0;
  int64_t K = 0;
  bool transposeB = false;
  Value lhs;
  Value rhs;
  Value out;
};

static std::optional<MatmulShape> extractStaticMatmul(Operation *op) {
  MatmulShape s;
  if (auto mt = dyn_cast<linalg::MatmulTransposeBOp>(op)) {
    s.transposeB = true;
    s.lhs = mt.getInputs()[0];
    s.rhs = mt.getInputs()[1];
    s.out = mt.getOutputs()[0];
  } else if (auto mm = dyn_cast<linalg::MatmulOp>(op)) {
    s.transposeB = false;
    s.lhs = mm.getInputs()[0];
    s.rhs = mm.getInputs()[1];
    s.out = mm.getOutputs()[0];
  } else {
    return std::nullopt;
  }

  auto aTy = dyn_cast<MemRefType>(s.lhs.getType());
  auto bTy = dyn_cast<MemRefType>(s.rhs.getType());
  auto cTy = dyn_cast<MemRefType>(s.out.getType());
  if (!aTy || !bTy || !cTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
      !cTy.hasStaticShape() || aTy.getRank() != 2 || bTy.getRank() != 2 ||
      cTy.getRank() != 2) {
    return std::nullopt;
  }
  s.M = aTy.getDimSize(0);
  s.K = aTy.getDimSize(1);
  s.N = cTy.getDimSize(1);
  return s;
}

static double estimateAceNs(int64_t M, int64_t N, int64_t K,
                            unsigned ddrChannels) {
  const double flops = 2.0 * double(M) * double(N) * double(K);
  const int64_t paddedM = ((M + 15) / 16) * 16;
  const double rowUtil = double(M) / double(std::max<int64_t>(paddedM, 1));
  // Calibrated from Exp 1A (2 GHz O3, 1 ACE unit, issue interval 2 -> 1024 GFLOP/s peak)
  const double effGflops = std::max(1024.0 * rowUtil, 1e-6);
  const double dramBytes = 2.0 * (double(K) * double(N) + double(M) * double(K)) +
                           4.0 * double(M) * double(N);
  const double perChBw = (ddrChannels >= 4) ? 17.6 : 19.2;
  const double effBw = std::max(double(ddrChannels) * perChBw * 0.75, 1e-6);
  return 200.0 + std::max(flops / effGflops, dramBytes / effBw);
}

static double estimateDdrPimNs(int64_t M, int64_t N, int64_t K,
                               unsigned ddrChannels, unsigned pimBwMult) {
  const double flops = 2.0 * double(M) * double(N) * double(K);
  const double matBytes = 2.0 * double(K) * double(N);
  const double ioBytes = 2.0 * (double(M) * double(K) + double(M) * double(N));
  const double perChBw = (ddrChannels >= 4) ? 17.6 : 19.2;
  const double extBw = std::max(double(ddrChannels) * perChBw * 0.75, 1e-6);
  const double pimBw = std::max(double(ddrChannels) * perChBw * double(pimBwMult), 1e-6);
  const double pimComp = std::max(double(ddrChannels) * 2.0 * 128.0, 1e-6);
  return 150.0 + std::max(matBytes / pimBw, flops / pimComp) + ioBytes / extBw + 120.0;
}

// ============================================================================
// Pass 1: ACEDDRPIMPartitionPass
//   - Exp-1 calibrated roofline partitioning between CPU ACE Prefill & DDR-PIM Decode
//   - TileFlow-generalized complementary physical DDR channel masks (zero row conflict)
// ============================================================================
struct ACEDDRPIMPartitionPass
    : public impl::ACEDDRPIMPartitionBase<ACEDDRPIMPartitionPass> {
  using impl::ACEDDRPIMPartitionBase<
      ACEDDRPIMPartitionPass>::ACEDDRPIMPartitionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    SmallVector<Operation *> candidates;
    func.walk([&](Operation *op) {
      if (isa<linalg::MatmulOp, linalg::MatmulTransposeBOp>(op) &&
          !op->getParentOfType<ace::HeteroStageOp>()) {
        candidates.push_back(op);
      }
    });

    const unsigned halfCh = std::max<unsigned>(1u, ddrChannels / 2u);
    const int32_t prefillChMask = static_cast<int32_t>((1u << halfCh) - 1u);
    const int32_t fullMask = static_cast<int32_t>((1u << std::min<unsigned>(ddrChannels, 30u)) - 1u);
    const int32_t decodeChMask =
        (ddrChannels >= 2u) ? (fullMask ^ prefillChMask) : prefillChMask;

    for (Operation *op : candidates) {
      auto maybeShape = extractStaticMatmul(op);
      if (!maybeShape)
        continue;
      const MatmulShape &s = *maybeShape;
      const double tAceNs = estimateAceNs(s.M, s.N, s.K, ddrChannels);
      const double tPimNs = estimateDdrPimNs(s.M, s.N, s.K, ddrChannels, pimBwMult);
      const bool offloadToPim =
          (s.M <= static_cast<int64_t>(effectiveMBreakeven)) || (tPimNs < tAceNs);

      OpBuilder builder(op);
      Location loc = op->getLoc();
      auto stage = builder.create<ace::HeteroStageOp>(
          loc,
          builder.getI32IntegerAttr(offloadToPim ? 1 : 0),
          builder.getI32IntegerAttr(static_cast<int32_t>(pipelineMode)));
      Block *stageBlock = new Block();
      stage.getBody().push_back(stageBlock);
      OpBuilder stageBuilder = OpBuilder::atBlockBegin(stageBlock);

      stage->setAttr("ace.shape_m", builder.getI64IntegerAttr(s.M));
      stage->setAttr("ace.shape_n", builder.getI64IntegerAttr(s.N));
      stage->setAttr("ace.shape_k", builder.getI64IntegerAttr(s.K));
      stage->setAttr("ace.est_ace_ns", builder.getF64FloatAttr(tAceNs));
      stage->setAttr("ace.est_pim_ns", builder.getF64FloatAttr(tPimNs));
      if (auto kvAttr = op->getAttr("ace.kv_proj"))
        stage->setAttr("ace.kv_proj", kvAttr);
      if (auto layerAttr = op->getAttr("ace.layer_id"))
        stage->setAttr("ace.layer_id", layerAttr);

      if (offloadToPim) {
        stage->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(decodeChMask));
        auto pimOp = stageBuilder.create<ace::DDRPIMGEMVOp>(
            loc, s.lhs, s.rhs, s.out,
            builder.getI32IntegerAttr(static_cast<int32_t>(s.M)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.N)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.K)),
            builder.getI32IntegerAttr(1)); // rank-level DDR DIMM-PIM
        pimOp->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(decodeChMask));
        stageBuilder.create<ace::YieldOp>(loc, ValueRange{});
        op->erase();
      } else {
        // M-aware 8-tile geometry selection (T0..T7)
        int32_t mb = 4, nb = 2;
        if (s.M <= 16 && (s.N % 128 == 0)) {
          mb = 1; nb = 8;
        } else if (s.M <= 32 && (s.N % 64 == 0)) {
          mb = 2; nb = 4;
        }
        int64_t chosenKBlk = std::min<int64_t>(s.K, 512);
        if ((chosenKBlk % 2) != 0)
          chosenKBlk = s.K;

        stage->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(prefillChMask));
        stage->setAttr("ace.tile_m_blocks", builder.getI32IntegerAttr(mb));
        stage->setAttr("ace.tile_n_blocks", builder.getI32IntegerAttr(nb));
        stage->setAttr("ace.k_block", builder.getI64IntegerAttr(chosenKBlk));

        op->setAttr("ace.tile_m_blocks", builder.getI32IntegerAttr(mb));
        op->setAttr("ace.tile_n_blocks", builder.getI32IntegerAttr(nb));
        op->setAttr("ace.k_block", builder.getI64IntegerAttr(chosenKBlk));
        op->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(prefillChMask));

        op->moveBefore(stageBlock, stageBlock->end());
        stageBuilder.setInsertionPointToEnd(stageBlock);
        stageBuilder.create<ace::YieldOp>(loc, ValueRange{});
      }
    }
  }
};

// ============================================================================
// Pass 2: ACEPrefillTileBlockingPass
//   - Lowers BF16->FP32 Prefill linalg.matmul_transpose_b / linalg.matmul into
//     an executable 8-tile (T0..T7) L2 K-blocked ACE outer-product loop nest
//   - Performs TileFlow-inspired fine-grained on-demand K-block packing into
//     L2-resident stack buffers when inputs are plain row-major tensors
// ============================================================================
struct ACEPrefillTileBlockingPass
    : public impl::ACEPrefillTileBlockingBase<ACEPrefillTileBlockingPass> {
  using impl::ACEPrefillTileBlockingBase<
      ACEPrefillTileBlockingPass>::ACEPrefillTileBlockingBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    SmallVector<Operation *> matmuls;
    func.walk([&](Operation *op) {
      if (isa<linalg::MatmulTransposeBOp, linalg::MatmulOp>(op))
        matmuls.push_back(op);
    });

    for (Operation *op : matmuls) {
      auto maybeShape = extractStaticMatmul(op);
      if (!maybeShape)
        continue;
      const MatmulShape &s = *maybeShape;

      auto aTy = cast<MemRefType>(s.lhs.getType());
      auto bTy = cast<MemRefType>(s.rhs.getType());
      auto cTy = cast<MemRefType>(s.out.getType());
      if (!aTy.getElementType().isBF16() || !bTy.getElementType().isBF16() ||
          !cTy.getElementType().isF32()) {
        continue;
      }

      unsigned mbBlocks = tileMBlocks;
      unsigned nbBlocks = tileNBlocks;
      if (auto aMb = op->getAttrOfType<IntegerAttr>("ace.tile_m_blocks"))
        mbBlocks = static_cast<unsigned>(aMb.getInt());
      if (auto aNb = op->getAttrOfType<IntegerAttr>("ace.tile_n_blocks"))
        nbBlocks = static_cast<unsigned>(aNb.getInt());
      if (mbBlocks * nbBlocks > maxTiles || mbBlocks == 0 || nbBlocks == 0) {
        mbBlocks = 4;
        nbBlocks = 2;
      }

      // Fall back to shape-compatible 8-tile geometry if M/N doesn't divide evenly
      int64_t mTile = static_cast<int64_t>(mbBlocks) * 16;
      int64_t nTile = static_cast<int64_t>(nbBlocks) * 16;
      if ((s.M % mTile) != 0 || (s.N % nTile) != 0) {
        if ((s.M % 16) == 0 && (s.N % 128) == 0) {
          mbBlocks = 1; nbBlocks = 8; mTile = 16; nTile = 128;
        } else if ((s.M % 32) == 0 && (s.N % 64) == 0) {
          mbBlocks = 2; nbBlocks = 4; mTile = 32; nTile = 64;
        } else if ((s.M % 64) == 0 && (s.N % 32) == 0) {
          mbBlocks = 4; nbBlocks = 2; mTile = 64; nTile = 32;
        } else if ((s.M % 16) == 0 && (s.N % 16) == 0) {
          mbBlocks = 1; nbBlocks = 1; mTile = 16; nTile = 16;
        } else {
          continue;
        }
      }
      if ((s.K % 2) != 0)
        continue;

      int64_t kBlk = static_cast<int64_t>(kBlock);
      if (auto aKb = op->getAttrOfType<IntegerAttr>("ace.k_block"))
        kBlk = aKb.getInt();
      if (kBlk <= 0 || kBlk > s.K || (s.K % kBlk) != 0 || (kBlk % 2) != 0)
        kBlk = s.K;

      const int64_t kPairsBlk = kBlk / 2;
      const int64_t numTiles = static_cast<int64_t>(mbBlocks * nbBlocks);
      const bool isKvProj = op->hasAttr("ace.kv_proj");
      const int32_t layerId = op->hasAttr("ace.layer_id")
                                  ? static_cast<int32_t>(
                                        op->getAttrOfType<IntegerAttr>("ace.layer_id").getInt())
                                  : 0;

      OpBuilder b(op);
      Location loc = op->getLoc();

      Type bf16Ty = b.getBF16Type();
      Type f32Ty = b.getF32Type();
      Type i32Ty = b.getI32Type();
      auto tileTy = ace::TileType::get(b.getContext(), 16, 64, f32Ty);
      auto vec32Bf16Ty = VectorType::get({32}, bf16Ty);
      auto vec16F32Ty = VectorType::get({16}, f32Ty);
      auto i16Rows = b.getI16IntegerAttr(16);
      auto i16ColBytes = b.getI16IntegerAttr(64);

      Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
      Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
      Value c2 = b.create<arith::ConstantIndexOp>(loc, 2);
      Value c16 = b.create<arith::ConstantIndexOp>(loc, 16);
      Value cM = b.create<arith::ConstantIndexOp>(loc, s.M);
      Value cN = b.create<arith::ConstantIndexOp>(loc, s.N);
      Value cK = b.create<arith::ConstantIndexOp>(loc, s.K);
      Value cMTile = b.create<arith::ConstantIndexOp>(loc, mTile);
      Value cNTile = b.create<arith::ConstantIndexOp>(loc, nTile);
      Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
      Value cKPairs = b.create<arith::ConstantIndexOp>(loc, kPairsBlk);
      Value cKLastStart = b.create<arith::ConstantIndexOp>(loc, s.K - kBlk);
      Value cMbCnt = b.create<arith::ConstantIndexOp>(loc, mbBlocks);
      Value cNbCnt = b.create<arith::ConstantIndexOp>(loc, nbBlocks);

      // L2-resident on-demand packed scratchpads (TileFlow fine-grained packing):
      //   aPack[kp, mb, 32], wPack[kp, nb, 32]
      auto aPackTy = MemRefType::get({kPairsBlk, static_cast<int64_t>(mbBlocks), 32}, bf16Ty);
      auto wPackTy = MemRefType::get({kPairsBlk, static_cast<int64_t>(nbBlocks), 32}, bf16Ty);
      Value aPack = b.create<memref::AllocaOp>(loc, aPackTy);
      Value wPack = b.create<memref::AllocaOp>(loc, wPackTy);

      // Loop 1: mp over M in steps of mTile
      auto mpLoop = b.create<scf::ForOp>(loc, c0, cM, cMTile);
      OpBuilder mbB = OpBuilder::atBlockBegin(mpLoop.getBody());
      Value mBase = mpLoop.getInductionVar();

      // Loop 2: kb over K in steps of kBlk (L2-resident K-blocking)
      auto kbLoop = mbB.create<scf::ForOp>(loc, c0, cK, cKBlk);
      OpBuilder kbB = OpBuilder::atBlockBegin(kbLoop.getBody());
      Value kBase = kbLoop.getInductionVar();
      Value isFirstKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, c0);
      Value isLastKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, cKLastStart);

      // TileFlow fine-grained on-demand A-slice packing into L2-hot aPack:
      //   for mb in 0..mbBlocks: for mr in 0..16: for kp in 0..kPairsBlk:
      auto paMb = kbB.create<scf::ForOp>(loc, c0, cMbCnt, c1);
      {
        OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
        Value mbIdx = paMb.getInductionVar();
        Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
        auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
        OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
        Value mrIdx = paMr.getInductionVar();
        Value rowOff = pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx);
        Value mIdx = pMrB.create<arith::AddIOp>(loc, mBase, rowOff);
        Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
        Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
        auto paKp = pMrB.create<scf::ForOp>(loc, c0, cKPairs, c1);
        OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
        Value kpIdx = paKp.getInductionVar();
        Value kRel0 = pKpB.create<arith::MulIOp>(loc, kpIdx, c2);
        Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, kRel0);
        Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
        Value v0 = pKpB.create<memref::LoadOp>(loc, s.lhs, ValueRange{mIdx, k0});
        Value v1 = pKpB.create<memref::LoadOp>(loc, s.lhs, ValueRange{mIdx, k1});
        pKpB.create<memref::StoreOp>(loc, v0, aPack, ValueRange{kpIdx, mbIdx, lane0});
        pKpB.create<memref::StoreOp>(loc, v1, aPack, ValueRange{kpIdx, mbIdx, lane1});
      }

      // Loop 3: np over N in steps of nTile
      auto npLoop = kbB.create<scf::ForOp>(loc, c0, cN, cNTile);
      OpBuilder npB = OpBuilder::atBlockBegin(npLoop.getBody());
      Value nBase = npLoop.getInductionVar();

      // Fine-grained on-demand W-slice packing into L1/L2-hot wPack
      auto pwNb = npB.create<scf::ForOp>(loc, c0, cNbCnt, c1);
      {
        OpBuilder pB = OpBuilder::atBlockBegin(pwNb.getBody());
        Value nbIdx = pwNb.getInductionVar();
        Value nbColOff = pB.create<arith::MulIOp>(loc, nbIdx, c16);
        auto pwNr = pB.create<scf::ForOp>(loc, c0, c16, c1);
        OpBuilder pNrB = OpBuilder::atBlockBegin(pwNr.getBody());
        Value nrIdx = pwNr.getInductionVar();
        Value colOff = pNrB.create<arith::AddIOp>(loc, nbColOff, nrIdx);
        Value nIdx = pNrB.create<arith::AddIOp>(loc, nBase, colOff);
        Value lane0 = pNrB.create<arith::MulIOp>(loc, nrIdx, c2);
        Value lane1 = pNrB.create<arith::AddIOp>(loc, lane0, c1);
        auto pwKp = pNrB.create<scf::ForOp>(loc, c0, cKPairs, c1);
        OpBuilder pKpB = OpBuilder::atBlockBegin(pwKp.getBody());
        Value kpIdx = pwKp.getInductionVar();
        Value kRel0 = pKpB.create<arith::MulIOp>(loc, kpIdx, c2);
        Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, kRel0);
        Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
        Value v0 = s.transposeB
                       ? pKpB.create<memref::LoadOp>(loc, s.rhs, ValueRange{nIdx, k0})
                       : pKpB.create<memref::LoadOp>(loc, s.rhs, ValueRange{k0, nIdx});
        Value v1 = s.transposeB
                       ? pKpB.create<memref::LoadOp>(loc, s.rhs, ValueRange{nIdx, k1})
                       : pKpB.create<memref::LoadOp>(loc, s.rhs, ValueRange{k1, nIdx});
        pKpB.create<memref::StoreOp>(loc, v0, wPack, ValueRange{kpIdx, nbIdx, lane0});
        pKpB.create<memref::StoreOp>(loc, v1, wPack, ValueRange{kpIdx, nbIdx, lane1});
      }

      // Initialize all T0..T(numTiles-1) with tilezero, then reload partial C if kb > 0
      SmallVector<Value> zeroTiles;
      zeroTiles.reserve(numTiles);
      for (int64_t t = 0; t < numTiles; ++t) {
        zeroTiles.push_back(
            npB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));
      }

      SmallVector<Value> initTiles;
      if (kBlk < s.K) {
        SmallVector<Type> tileResultTys(numTiles, tileTy);
        auto reloadIf = npB.create<scf::IfOp>(loc, tileResultTys, isFirstKb, /*withElseRegion=*/true);
        {
          OpBuilder thenB = reloadIf.getThenBodyBuilder();
          thenB.create<scf::YieldOp>(loc, zeroTiles);
        }
        {
          OpBuilder elseB = reloadIf.getElseBodyBuilder();
          auto loadLoop = elseB.create<scf::ForOp>(loc, c0, c16, c1, zeroTiles);
          OpBuilder lB = OpBuilder::atBlockBegin(loadLoop.getBody());
          Value r = loadLoop.getInductionVar();
          Value r32 = lB.create<arith::IndexCastOp>(loc, i32Ty, r);
          SmallVector<Value> nextTiles;
          nextTiles.reserve(numTiles);
          for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
            Value rowM = lB.create<arith::AddIOp>(
                loc, mBase,
                lB.create<arith::AddIOp>(
                    loc, lB.create<arith::ConstantIndexOp>(loc, mbi * 16), r));
            for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
              unsigned tidx = mbi * nbBlocks + nbi;
              Value colN = lB.create<arith::AddIOp>(
                  loc, nBase, lB.create<arith::ConstantIndexOp>(loc, nbi * 16));
              Value rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, s.out, ValueRange{rowM, colN});
              Value upd = lB.create<ace::TileMovRowInsertOp>(
                  loc, tileTy, i16Rows, i16ColBytes,
                  loadLoop.getRegionIterArg(tidx), rowVec, r32);
              nextTiles.push_back(upd);
            }
          }
          lB.create<scf::YieldOp>(loc, nextTiles);
          elseB.create<scf::YieldOp>(loc, loadLoop.getResults());
        }
        initTiles.assign(reloadIf.getResults().begin(), reloadIf.getResults().end());
      } else {
        initTiles = zeroTiles;
      }

      // Innermost K-reduction loop over kPairsBlk: 8-tile TOP2BF16PS outer products
      auto kLoop = npB.create<scf::ForOp>(loc, c0, cKPairs, c1, initTiles);
      {
        OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
        Value kp = kLoop.getInductionVar();

        SmallVector<Value> aVecs;
        aVecs.reserve(mbBlocks);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
          aVecs.push_back(kB.create<vector::LoadOp>(
              loc, vec32Bf16Ty, aPack, ValueRange{kp, mbC, c0}));
        }

        SmallVector<Value> wVecs;
        wVecs.reserve(nbBlocks);
        for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
          Value nbC = kB.create<arith::ConstantIndexOp>(loc, nbi);
          wVecs.push_back(kB.create<vector::LoadOp>(
              loc, vec32Bf16Ty, wPack, ValueRange{kp, nbC, c0}));
        }

        SmallVector<Value> accNext;
        accNext.reserve(numTiles);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            Value curT = kLoop.getRegionIterArg(tidx);
            Value nxtT = kB.create<ace::Top2BF16PSOp>(
                loc, tileTy, i16Rows, i16ColBytes, curT, aVecs[mbi], wVecs[nbi]);
            accNext.push_back(nxtT);
          }
        }
        kB.create<scf::YieldOp>(loc, accNext);
      }

      // Epilogue: store all tiles back to C[mBase..mBase+mTile, nBase..nBase+nTile]
      auto emitFp32Store = [&](OpBuilder &eb, ValueRange finalTiles) -> scf::ForOp {
        auto rLoop = eb.create<scf::ForOp>(loc, c0, c16, c1);
        OpBuilder rB = OpBuilder::atBlockBegin(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value r32 = rB.create<arith::IndexCastOp>(loc, i32Ty, r);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value rowM = rB.create<arith::AddIOp>(
              loc, mBase,
              rB.create<arith::AddIOp>(
                  loc, rB.create<arith::ConstantIndexOp>(loc, mbi * 16), r));
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            Value colN = rB.create<arith::AddIOp>(
                loc, nBase, rB.create<arith::ConstantIndexOp>(loc, nbi * 16));
            Value rowVec = rB.create<ace::TileMovRowOp>(
                loc, vec16F32Ty, i16Rows, i16ColBytes, finalTiles[tidx], r32);
            rB.create<vector::StoreOp>(loc, rowVec, s.out, ValueRange{rowM, colN});
          }
        }
        return rLoop;
      };

      if (isKvProj && kBlk < s.K) {
        auto epiIf = npB.create<scf::IfOp>(loc, isLastKb, /*withElseRegion=*/true);
        OpBuilder lastB = epiIf.getThenBodyBuilder();
        auto lastStore = emitFp32Store(lastB, kLoop.getResults());
        lastStore->setAttr("ace.kv_epilogue_candidate", b.getUnitAttr());
        lastStore->setAttr("ace.shape_m", b.getI64IntegerAttr(s.M));
        lastStore->setAttr("ace.shape_n", b.getI64IntegerAttr(s.N));
        lastStore->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
        lastStore->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
        lastStore->setAttr("ace.layer_id", b.getI32IntegerAttr(layerId));

        OpBuilder midB = epiIf.getElseBodyBuilder();
        emitFp32Store(midB, kLoop.getResults());
      } else {
        auto storeLoop = emitFp32Store(npB, kLoop.getResults());
        if (isKvProj) {
          storeLoop->setAttr("ace.kv_epilogue_candidate", b.getUnitAttr());
          storeLoop->setAttr("ace.shape_m", b.getI64IntegerAttr(s.M));
          storeLoop->setAttr("ace.shape_n", b.getI64IntegerAttr(s.N));
          storeLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
          storeLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
          storeLoop->setAttr("ace.layer_id", b.getI32IntegerAttr(layerId));
        }
      }

      if (auto stage = op->getParentOfType<ace::HeteroStageOp>()) {
        stage->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
        stage->setAttr("ace.on_demand_pack", b.getBoolAttr(enableOnDemandPack));
      }
      op->erase();
    }
  }
};

// ============================================================================
// Pass 3: ACEKVLayoutEpilogueFusionPass
//   - Fuses hardware TCVTROWPS2BF16L/H + VPORD VNNI-2 PIM bank-balanced BF16
//     KV layout directly into the ACE tile epilogue, eliminating intermediate
//     FP32 writes and host repack passes, and appends `ace.kv_publish`.
// ============================================================================
struct ACEKVLayoutEpilogueFusionPass
    : public impl::ACEKVLayoutEpilogueFusionBase<ACEKVLayoutEpilogueFusionPass> {
  using impl::ACEKVLayoutEpilogueFusionBase<
      ACEKVLayoutEpilogueFusionPass>::ACEKVLayoutEpilogueFusionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // Locate dedicated KV PIM output memref argument (tagged {ace.kv_out} or 1D/3D bf16 output)
    Value kvOutMemref;
    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      if (func.getArgAttr(i, "ace.kv_out")) {
        kvOutMemref = func.getArgument(i);
        break;
      }
    }
    if (!kvOutMemref)
      return;
    auto kvTy = dyn_cast<MemRefType>(kvOutMemref.getType());
    if (!kvTy || !kvTy.getElementType().isBF16() || kvTy.getRank() != 1)
      return;

    SmallVector<scf::ForOp> candidates;
    func.walk([&](scf::ForOp loop) {
      if (loop->hasAttr("ace.kv_epilogue_candidate"))
        candidates.push_back(loop);
    });

    for (scf::ForOp storeLoop : candidates) {
      int64_t M = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_m").getInt();
      int64_t N = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_n").getInt();
      unsigned mbBlocks = static_cast<unsigned>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.tile_m_blocks").getInt());
      unsigned nbBlocks = static_cast<unsigned>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.tile_n_blocks").getInt());
      int32_t layerId = static_cast<int32_t>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.layer_id").getInt());

      // Recover the final tile SSA values from the ace.tilemovrow ops inside storeLoop
      SmallVector<Value> finalTiles;
      storeLoop.getBody()->walk([&](ace::TileMovRowOp movOp) {
        finalTiles.push_back(movOp.getTile());
      });
      if (finalTiles.size() != static_cast<size_t>(mbBlocks * nbBlocks))
        continue;

      // Recover enclosing npLoop & mpLoop induction variables
      auto npLoop = storeLoop->getParentOfType<scf::ForOp>();
      if (!npLoop)
        continue;
      auto kbLoop = npLoop->getParentOfType<scf::ForOp>();
      auto mpLoop = kbLoop ? kbLoop->getParentOfType<scf::ForOp>() : nullptr;
      if (!mpLoop)
        continue;

      Value mBase = mpLoop.getInductionVar();
      Value nBase = npLoop.getInductionVar();
      int64_t nTile = static_cast<int64_t>(nbBlocks) * 16;

      OpBuilder b(storeLoop);
      Location loc = storeLoop.getLoc();
      Type bf16Ty = b.getBF16Type();
      Type i32Ty = b.getI32Type();
      auto vec32Bf16Ty = VectorType::get({32}, bf16Ty);
      auto vec16I32Ty = VectorType::get({16}, i32Ty);
      auto i16Rows = b.getI16IntegerAttr(16);
      auto i16ColBytes = b.getI16IntegerAttr(64);

      Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
      Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
      Value c2 = b.create<arith::ConstantIndexOp>(loc, 2);
      Value c8 = b.create<arith::ConstantIndexOp>(loc, 8);
      Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
      Value cNTile = b.create<arith::ConstantIndexOp>(loc, nTile);
      Value cMPad = b.create<arith::ConstantIndexOp>(loc, M);

      // Bank panel index = nBase / nTile; bank_base_elem = (np * M + mBase) * nTile
      Value npIdx = b.create<arith::DivUIOp>(loc, nBase, cNTile);
      Value bankOffsetRows = b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, npIdx, cMPad), mBase);
      Value bankBaseElem = b.create<arith::MulIOp>(loc, bankOffsetRows, cNTile);

      // 8 token-pair loop (p = 0..7): TCVTROWPS2BF16L(2p) | TCVTROWPS2BF16H(2p+1) -> direct 64B store!
      auto pLoop = b.create<scf::ForOp>(loc, c0, c8, c1);
      {
        OpBuilder pB = OpBuilder::atBlockBegin(pLoop.getBody());
        Value p = pLoop.getInductionVar();
        Value reIdx = pB.create<arith::MulIOp>(loc, p, c2);
        Value roIdx = pB.create<arith::AddIOp>(loc, reIdx, c1);
        Value re32 = pB.create<arith::IndexCastOp>(loc, i32Ty, reIdx);
        Value ro32 = pB.create<arith::IndexCastOp>(loc, i32Ty, roIdx);

        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          // Each mb block owns 8 token pairs * nbBlocks ZMMs (each ZMM = 32 BF16)
          Value mbZmmBase = pB.create<arith::ConstantIndexOp>(
              loc, static_cast<int64_t>(mbi) * 8 * static_cast<int64_t>(nbBlocks));
          Value pZmmOff = pB.create<arith::MulIOp>(
              loc, p, pB.create<arith::ConstantIndexOp>(loc, nbBlocks));
          Value zmmRowBase = pB.create<arith::AddIOp>(loc, mbZmmBase, pZmmOff);

          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            Value lo = pB.create<ace::TCvtRowPS2BF16Op>(
                loc, vec32Bf16Ty, i16Rows, i16ColBytes, finalTiles[tidx], re32,
                b.getBoolAttr(false));
            Value hi = pB.create<ace::TCvtRowPS2BF16Op>(
                loc, vec32Bf16Ty, i16Rows, i16ColBytes, finalTiles[tidx], ro32,
                b.getBoolAttr(true));
            Value loI32 = pB.create<vector::BitCastOp>(loc, vec16I32Ty, lo);
            Value hiI32 = pB.create<vector::BitCastOp>(loc, vec16I32Ty, hi);
            Value vnniI32 = pB.create<arith::OrIOp>(loc, loI32, hiI32);
            Value vnniBf16 = pB.create<vector::BitCastOp>(loc, vec32Bf16Ty, vnniI32);

            Value zmmIdx = pB.create<arith::AddIOp>(
                loc, zmmRowBase, pB.create<arith::ConstantIndexOp>(loc, nbi));
            Value elemOff = pB.create<arith::AddIOp>(
                loc, bankBaseElem, pB.create<arith::MulIOp>(loc, zmmIdx, c32));
            pB.create<vector::StoreOp>(loc, vnniBf16, kvOutMemref, ValueRange{elemOff});
          }
        }
      }

      // Emit ace.kv_publish right after outer mpLoop so runtime knows KV chunk is visible in PIM layout
      OpBuilder pubB(mpLoop);
      pubB.setInsertionPointAfter(mpLoop);
      Value tokBegin = pubB.create<arith::ConstantIntOp>(loc, 0, 32);
      Value tokCount = pubB.create<arith::ConstantIntOp>(loc, static_cast<int32_t>(M), 32);
      int32_t kvHeads = static_cast<int32_t>(std::max<int64_t>(1, N / 128));
      pubB.create<ace::KVPublishOp>(
          loc, kvOutMemref,
          pubB.getI32IntegerAttr(layerId),
          pubB.getI32IntegerAttr(0),
          pubB.getI32IntegerAttr(kvHeads),
          tokBegin, tokCount,
          pubB.getI32IntegerAttr(1)); // ACE_KV_LAYOUT_DDR_PIM_BALANCED

      if (auto stage = storeLoop->getParentOfType<ace::HeteroStageOp>()) {
        stage->setAttr("ace.kv_fused", b.getBoolAttr(true));
        stage->setAttr("ace.kv_pim_banks", b.getI32IntegerAttr(static_cast<int32_t>(numBanks)));
      }
      storeLoop.erase();
    }
  }
};

// ============================================================================
// Pass 4: ACEAccessProfileEmissionPass
//   - Computes exact K-blocked DRAM footprint & Exp-1B overlap admissibility
//   - Emits `ace.access_profile` at the entry of each `ace.hetero_stage`
// ============================================================================
struct ACEAccessProfileEmissionPass
    : public impl::ACEAccessProfileEmissionBase<ACEAccessProfileEmissionPass> {
  using impl::ACEAccessProfileEmissionBase<
      ACEAccessProfileEmissionPass>::ACEAccessProfileEmissionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    int32_t nextChunkId = 0;

    func.walk([&](ace::HeteroStageOp stage) {
      // Avoid duplicating if pass runs twice
      bool hasProfile = false;
      for (Operation &op : stage.getBody().front()) {
        if (isa<ace::AccessProfileOp>(op)) {
          hasProfile = true;
          break;
        }
      }
      if (hasProfile)
        return;

      int64_t M = stage->hasAttr("ace.shape_m")
                      ? stage->getAttrOfType<IntegerAttr>("ace.shape_m").getInt()
                      : static_cast<int64_t>(chunkTokens);
      int64_t N = stage->hasAttr("ace.shape_n")
                      ? stage->getAttrOfType<IntegerAttr>("ace.shape_n").getInt()
                      : 512;
      int64_t K = stage->hasAttr("ace.shape_k")
                      ? stage->getAttrOfType<IntegerAttr>("ace.shape_k").getInt()
                      : 3584;
      int64_t kBlk = stage->hasAttr("ace.k_block")
                         ? stage->getAttrOfType<IntegerAttr>("ace.k_block").getInt()
                         : K;
      bool kvFused = stage->hasAttr("ace.kv_fused") &&
                     stage->getAttrOfType<BoolAttr>("ace.kv_fused").getValue();
      bool isKvProj = stage->hasAttr("ace.kv_proj");
      int32_t chMask = stage->hasAttr("ace.ddr_channel_mask")
                           ? static_cast<int32_t>(
                                 stage->getAttrOfType<IntegerAttr>("ace.ddr_channel_mask").getInt())
                           : static_cast<int32_t>((1u << ddrChannels) - 1u);

      const int64_t flops = 2 * M * N * K;
      // L2-resident K-blocking traffic model calibrated against Exp 1A:
      //   If A_blk (64*kBlk*2) + C_panel (64*N*4) + W_blk (32*kBlk*2) <= l2Bytes, A is read once;
      //   otherwise A is re-streamed across N/32 panels (matching Exp 1A's 2.6x unblocked bloat!).
      const int64_t mTile = std::min<int64_t>(M, 64);
      const int64_t workingSet = mTile * kBlk * 2 + mTile * N * 4 + 32 * kBlk * 2;
      int64_t dramReadBytes = N * K * 2 + M * K * 2;
      if (workingSet > static_cast<int64_t>(l2Bytes) && N > 32) {
        dramReadBytes = N * K * 2 + (N / 32) * M * K * 2;
      }
      // Hardware-fused TCVTROWPS2BF16 halves write traffic (2B BF16 vs 4B FP32)
      const int64_t dramWriteBytes = kvFused ? (M * N * 2) : (M * N * 4);
      const int64_t kvPubBytes = isKvProj ? (M * N * 2) : 0;

      // Overlap admissibility from Exp 1B fallback boundary:
      //   channel isolation halves Prefill BW (~12% overhead on DDR5-4ch K-blocked),
      //   so overlap is beneficial whenever paired PIM Decode exceeds fallback threshold.
      const bool isDecode = (stage.getStageKind() == 1);
      const double estAce = stage->hasAttr("ace.est_ace_ns")
                                ? stage->getAttrOfType<FloatAttr>("ace.est_ace_ns").getValueAsDouble()
                                : estimateAceNs(M, N, K, ddrChannels);
      const double estPim = stage->hasAttr("ace.est_pim_ns")
                                ? stage->getAttrOfType<FloatAttr>("ace.est_pim_ns").getValueAsDouble()
                                : estimateDdrPimNs(M, N, K, ddrChannels, 4);
      const bool overlapBeneficial =
          (ddrChannels >= 2) && (isDecode ? (estPim >= 100000.0) : (estAce >= 100000.0));

      OpBuilder b = OpBuilder::atBlockBegin(&stage.getBody().front());
      b.create<ace::AccessProfileOp>(
          stage.getLoc(),
          b.getI32IntegerAttr(nextChunkId++),
          b.getI64IntegerAttr(flops),
          b.getI64IntegerAttr(dramReadBytes),
          b.getI64IntegerAttr(dramWriteBytes),
          b.getI64IntegerAttr(kvPubBytes),
          b.getI32IntegerAttr(chMask),
          b.getBoolAttr(true),
          b.getBoolAttr(overlapBeneficial));
    });
  }
};

} // namespace

} // namespace mlir::ace
