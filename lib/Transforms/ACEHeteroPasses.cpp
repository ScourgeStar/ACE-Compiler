#include "ace/Transforms/Passes.h"
#include "ace/Dialect/ACE/ACEDialect.h"
#include "ace/Runtime/ace_graph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

namespace mlir::ace {
#define GEN_PASS_DEF_ACEPREFILLTILEBLOCKING
#define GEN_PASS_DEF_ACEKVLAYOUTEPILOGUEFUSION
#define GEN_PASS_DEF_ACESCHEDULEANDPREFETCH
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
    s.transposeB = op->hasAttr("ace.rhs_nk");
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

static Value findTaggedFuncArg(func::FuncOp func, StringRef attrName) {
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (func.getArgAttr(i, attrName))
      return func.getArgument(i);
  }
  return Value();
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

static bool isPowerOfTwo(unsigned v) { return v != 0 && (v & (v - 1)) == 0; }

struct HeteroScheduleSolution {
  int32_t pipelineMode = 1;       // 0=Serial, 1=ModeA, 2=ModeB, 3=ModeC
  int32_t prefillChMask = 0x3;
  int32_t pimChMask = 0xC;
  bool useEpochStagedKv = true;
  int32_t hostEngineKind = 0;     // 0=x86_ace, 1=integrated_npu, 2=pcie_npu
  int32_t dramKind = 0;           // 0=ddr5, 1=ddr4, 2=lpddr5x
  int32_t dmaKvPolicy = 1;        // 0=direct, 1=epoch_staged, 2=pingpong
  double estCpuNs = 0.0;
  double estAceNs = 0.0;          // Host ACE or NPU Prefill latency (ns)
  double estPimNs = 0.0;
  double estMakespanNs = 0.0;
  double estSerialNs = 0.0;
};

static double dramPerChExtBwGbps(unsigned dramKind, unsigned totalCh) {
  if (dramKind == 2) return 12.8; // LPDDR5X-6400 16-bit narrow channel (8ch = 102.4 GB/s)
  if (dramKind == 1) return 19.2; // DDR4-2400 64-bit channel
  return (totalCh >= 4) ? 17.6 : 19.2; // DDR5-4400 32-bit sub-channel
}

static double estimateLayerNpuGemmNs(int64_t M, int64_t NLayer, int64_t K,
                                     unsigned prefillCh, unsigned dramKind,
                                     unsigned totalCh, unsigned hostEngineKind,
                                     double npuTops, unsigned sramBytes,
                                     double pcieLinkGbps, unsigned pcieLatNs) {
  const double flops = 2.0 * double(M) * double(NLayer) * double(K);
  const double effGflops = std::max(npuTops * 1000.0 * 0.65, 100.0); // 65% sustained systolic util
  const double tCompNs = flops / effGflops;
  const double wBytes = 2.0 * double(NLayer) * double(K);
  const double actBytes = 2.0 * double(M) * double(K);
  // On-chip double-buffered SRAM residency factor: larger SRAM avoids re-fetching activations
  const double sramSpillFactor = (double(sramBytes) >= double(M * K * 4)) ? 1.05 : 1.25;
  const double dmaBytes = wBytes + actBytes * sramSpillFactor;

  if (hostEngineKind == 2) {
    // Discrete PCIe/CXL NPU: private high-BW HBM/LPDDR (~400 GB/s) for weights + explicit link KV DMA!
    const double tPrivMemNs = dmaBytes / 400.0;
    const double kvBytes = 2.0 * double(M) * 512.0 * 2.0; // K+V BF16
    const double tLinkNs = double(pcieLatNs) + kvBytes / std::max(pcieLinkGbps, 4.0);
    return std::cbrt(tCompNs * tCompNs * tCompNs + tPrivMemNs * tPrivMemNs * tPrivMemNs) + tLinkNs;
  }

  // Integrated NPU sharing host DDR/LPDDR channels (non-coherent DMA bursts)
  const double perChSustBw = dramPerChExtBwGbps(dramKind, totalCh) * 0.78;
  const double tMemNs = dmaBytes / std::max(double(prefillCh) * perChSustBw, 1.0);
  // NPU command queue launch overhead (~5 us per epoch amortized across layers)
  return 2500.0 + std::cbrt(tCompNs * tCompNs * tCompNs + tMemNs * tMemNs * tMemNs);
}

static double estimateLayerPimDecodeGenNs(unsigned bDec, unsigned sDec,
                                          unsigned pimCh, unsigned dramKind,
                                          unsigned totalCh, unsigned pimBwMult) {
  if (bDec == 0 || pimCh == 0)
    return 0.0;
  const double ranksPerCh = (dramKind == 2) ? 1.0 : 2.0; // LPDDR5X: 1 rank/16-bit ch, 16 banks (BG)
  const double perChExtBw = dramPerChExtBwGbps(dramKind, totalCh);
  const double pimBw =
      std::max(double(pimCh) * perChExtBw * double(pimBwMult) * 0.75, 1e-6);
  const double pimComp = std::max(double(pimCh) * ranksPerCh * 128.0, 1e-6);

  const double linBytes = 2.0 * 2048.0 * 3584.0;
  const double linFlops = 2.0 * double(bDec) * 2048.0 * 3584.0;
  const double tLinNs =
      150.0 + std::max(linBytes / pimBw, linFlops / pimComp) + 16.0 * 200.0 + 120.0;

  const double kvRows = 2.0 * double(bDec) * double(sDec);
  const double attBytes = 2.0 * kvRows * 512.0;
  const double attFlops = 2.0 * 7.0 * kvRows * 512.0;
  const double attChunks = (kvRows >= 8192.0) ? 32.0 : 16.0;
  const double tAttNs =
      150.0 + std::max(attBytes / pimBw, attFlops / pimComp) + attChunks * 200.0 + 120.0;
  return tLinNs + tAttNs;
}

static HeteroScheduleSolution solveThreeEngineSchedule(
    int64_t MPre, int64_t NLayerPre, int64_t KPre, unsigned bDec, unsigned sDec,
    unsigned numLayers, unsigned totalCh, unsigned pimBwMult,
    unsigned requestedMode, bool enableIsolation, bool adaptiveSplit,
    bool epochStaged, unsigned hostEngineKind, unsigned dramKind,
    double npuTops, unsigned npuSramBytes, double pcieLinkGbps,
    unsigned pcieLatNs) {
  HeteroScheduleSolution sol;
  sol.hostEngineKind = static_cast<int32_t>(hostEngineKind);
  sol.dramKind = static_cast<int32_t>(dramKind);
  const unsigned clampedCh = std::max<unsigned>(1u, std::min<unsigned>(totalCh, 30u));
  const int32_t fullMask = static_cast<int32_t>((1u << clampedCh) - 1u);
  const double layers = double(std::max<unsigned>(1u, numLayers));

  // CPU AVX10.2 Non-GEMM / Router work per layer (calibrated from Exp 4 Phase-2: ~5.6ms @ full 7B layer;
  // scaled proportionally by NLayerPre / 62000 for partial-layer MLIR modules)
  const double layerFrac = std::min(1.0, std::max(0.05, double(NLayerPre) / 62000.0));
  const double tCpuNonGemm = layers * 5588900.0 * layerFrac * (double(MPre) / 64.0);
  sol.estCpuNs = tCpuNonGemm;

  // Discrete PCIe/CXL NPU: weights live in private NPU memory -> PIM gets ALL host DRAM channels!
  if (hostEngineKind == 2) {
    const double tNpu = layers * estimateLayerNpuGemmNs(
        MPre, NLayerPre, KPre, clampedCh, dramKind, clampedCh, 2u,
        npuTops, npuSramBytes, pcieLinkGbps, pcieLatNs);
    const double tPim = layers * estimateLayerPimDecodeGenNs(
        bDec, sDec, clampedCh, dramKind, clampedCh, pimBwMult);
    sol.pipelineMode = (bDec == 0) ? 3 : 1;
    sol.prefillChMask = 0; // Private NPU HBM/LPDDR
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = epochStaged;
    sol.dmaKvPolicy = epochStaged ? 1 : 0; // PCIe/CXL explicit KV DMA staged post-PIM barrier
    sol.estAceNs = tNpu;
    sol.estPimNs = tPim;
    sol.estSerialNs = tCpuNonGemm + tNpu + tPim;
    // 3-Engine overlap: CPU AVX10.2 Non-GEMM || Discrete NPU GEMM || Host DDR-PIM Decode!
    sol.estMakespanNs = std::max({tNpu + 0.15 * tCpuNonGemm, tPim, tCpuNonGemm});
    return sol;
  }

  // Unified-Memory Integrated NPU sharing DDR/LPDDR channels with PIM
  if (bDec == 0 || requestedMode == 3) {
    const double tNpuC = layers * estimateLayerNpuGemmNs(
        MPre, NLayerPre, KPre, clampedCh, dramKind, clampedCh, 1u,
        npuTops, npuSramBytes, pcieLinkGbps, pcieLatNs);
    const double tPimC = layers * estimateLayerPimDecodeGenNs(
        1u, std::max<unsigned>(1024u, sDec), clampedCh, dramKind, clampedCh, pimBwMult);
    sol.pipelineMode = 3;
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.dmaKvPolicy = 0;
    sol.estAceNs = tNpuC;
    sol.estPimNs = tPimC;
    sol.estSerialNs = tCpuNonGemm + tNpuC + tPimC;
    sol.estMakespanNs = std::max(tNpuC, tCpuNonGemm) + tPimC;
    return sol;
  }

  const double tSerNpu = layers * estimateLayerNpuGemmNs(
      MPre, NLayerPre, KPre, clampedCh, dramKind, clampedCh, 1u,
      npuTops, npuSramBytes, pcieLinkGbps, pcieLatNs);
  const double tSerPim = layers * estimateLayerPimDecodeGenNs(
      bDec, sDec, clampedCh, dramKind, clampedCh, pimBwMult);
  const double tSerial = std::max(tSerNpu, tCpuNonGemm) + tSerPim;
  sol.estSerialNs = tSerial;

  if (!enableIsolation || clampedCh < 2u) {
    sol.pipelineMode = 1;
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.dmaKvPolicy = 0;
    sol.estAceNs = tSerNpu;
    sol.estPimNs = tSerPim;
    // Unisolated NPU DMA bursts suffer heavier DRAM conflict/starvation than CPU O3
    sol.estMakespanNs = tSerial + 180000.0;
    return sol;
  }

  unsigned cStart = adaptiveSplit ? 1u : std::max<unsigned>(1u, clampedCh / 2u);
  unsigned cEnd = adaptiveSplit ? (clampedCh - 1u) : cStart;
  unsigned bestCPre = std::max<unsigned>(1u, clampedCh / 2u);
  double bestMs = 1e30, bestNpu = tSerNpu, bestPim = tSerPim;
  int32_t bestKvPol = 2;

  for (unsigned cPre = cStart; cPre <= cEnd; ++cPre) {
    if (!isPowerOfTwo(cPre))
      continue;
    const unsigned cPim = clampedCh - cPre;
    const double tNpu = layers * estimateLayerNpuGemmNs(
        MPre, NLayerPre, KPre, cPre, dramKind, clampedCh, 1u,
        npuTops, npuSramBytes, pcieLinkGbps, pcieLatNs);
    const double tPim = layers * estimateLayerPimDecodeGenNs(
        bDec, sDec, cPim, dramKind, clampedCh, pimBwMult);
    // Non-coherent NPU DMA has no L2 writeback buffer delay -> direct writes hit Pool 1 immediately!
    const bool usePingPong = epochStaged;
    const double tDmaBackpressure = usePingPong ? 0.0 : (0.30 * tPim);
    const double tPubNs = usePingPong ? 200.0 : 0.0; // Zero-Copy Ping-Pong pool rotation (~0.2 us)
    const double tCand = std::max({tNpu + tDmaBackpressure, tPim, tCpuNonGemm}) + tPubNs;
    if (tCand < bestMs) {
      bestMs = tCand;
      bestCPre = cPre;
      bestNpu = tNpu;
      bestPim = tPim;
      bestKvPol = usePingPong ? 2 : 0;
    }
  }

  if (adaptiveSplit && requestedMode == 0 && bestMs >= tSerial) {
    sol.pipelineMode = 0;
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.dmaKvPolicy = 0;
    sol.estAceNs = tSerNpu;
    sol.estPimNs = tSerPim;
    sol.estMakespanNs = tSerial;
    return sol;
  }

  const int32_t preMask = static_cast<int32_t>((1u << bestCPre) - 1u);
  sol.pipelineMode = 1;
  sol.prefillChMask = preMask;
  sol.pimChMask = fullMask ^ preMask;
  sol.useEpochStagedKv = (bestKvPol != 0);
  sol.dmaKvPolicy = bestKvPol;
  sol.estAceNs = bestNpu;
  sol.estPimNs = bestPim;
  sol.estMakespanNs = bestMs;
  return sol;
}

static double estimateLayerAceNs(int64_t M, int64_t NLayer, int64_t K,
                                 unsigned prefillCh, unsigned totalCh,
                                 double measuredGflops = 0.0) {
  const double flops = 2.0 * double(M) * double(NLayer) * double(K);
  const int64_t paddedM = ((M + 15) / 16) * 16;
  const double rowUtil = double(M) / double(std::max<int64_t>(paddedM, 1));
  // Exp-2 calibrated sustained O3 ACEv1 V4_full_fused throughput (2 GHz O3, 1 ACE unit)
  const double rate = measuredGflops > 0.0 ? measuredGflops :
                      ((totalCh >= 4) ? 398.0 : 410.0);
  const double sustainedGflops = std::max(rate * rowUtil, 1e-6);
  const double tCompNs = flops / sustainedGflops;
  const double dramBytes =
      1.5 * (2.0 * double(NLayer) * double(K) + 2.0 * double(M) * double(K));
  const double perChBw = (totalCh >= 4) ? 11.5 : 12.0; // sustained O3 GB/s per DDR ch
  const double tMemNs = dramBytes / std::max(double(prefillCh) * perChBw, 1e-6);
  // Power-mean O3 roofline (p=3) capturing MSHR queueing under reduced channel count
  return std::cbrt(tCompNs * tCompNs * tCompNs + tMemNs * tMemNs * tMemNs);
}

// The frontend emits one set of seven kernels reused across layers. Keep each
// reduction extent: down_proj has K=intermediate_size, unlike the other six.
struct DenseLayer {
  int64_t m, hidden, q, kv, ffn;

  double weightElements() const {
    return double(hidden) * (2.0 * q + 2.0 * kv + 3.0 * ffn);
  }

  double kvBytes(double tokens) const { return 4.0 * tokens * kv; }

  double decodeFlops(unsigned batch, unsigned seq) const {
    return 2.0 * batch * weightElements() + 4.0 * batch * seq * q;
  }

  double prefillNs(unsigned channels, unsigned total) const {
    // Exp4 gem5, one 2GHz O3 core, M=64: 29.83 GFLOP / 89.27ms
    // across seven Qwen projections. This is a reference throughput, not
    // a measurement for other models. Non-GEMM time is supplied separately.
    auto projection = [&](int64_t n, int64_t k) {
      return estimateLayerAceNs(m, n, k, channels, total, 334.2);
    };
    return projection(q, hidden) + 2 * projection(kv, hidden) +
           projection(hidden, q) + 2 * projection(ffn, hidden) +
           projection(hidden, ffn);
  }

  double pimNs(unsigned batch, unsigned seq, unsigned channels,
               unsigned bwMult, bool ddr4) const {
    // Mirror the four BF16 submissions in ace_pim_submit_full_decode_layer.
    // Two ranks/channel, 128 GFLOP/s per rank, 64-byte bursts, 32 KiB
    // across bank groups. Model the idle-controller service time. Queue
    // stalls, refresh and host interference still require gem5 validation.
    const double ranks = 2.0 * channels;
    const double burstNs = ddr4 ? 3.332 : 3.632;
    const double rowNs = ddr4 ? 28.32 : 29.09;
    auto gemv = [&](double rows, double n, double k, unsigned chunks) {
      const double matrix = std::ceil(2.0 * n * k / ranks);
      const double macs = std::ceil(rows * n * k / ranks);
      const double internal = matrix * burstNs / (64.0 * bwMult) +
                              std::ceil(matrix / 32768.0) * rowNs;
      const double dqBytes = 2.0 * rows * k + std::ceil(2.0 * rows * n / ranks);
      const double dq = std::ceil(dqBytes / 64.0) * burstNs;
      const double work = 150.0 + dq + std::max(internal, 2.0 * macs / 128.0) + 120.0;
      return std::max(work, chunks * (rowNs + burstNs)) + chunks * 200.0;
    };
    const double kvRows = 2.0 * batch * seq;
    return gemv(batch, q + 2 * kv + hidden, hidden, 16) +
           gemv(q / kv, kvRows, kv, kvRows >= 8192.0 ? 32 : 16) +
           gemv(batch, 2 * ffn, hidden, 32) +
           gemv(batch, hidden, ffn, 16) - 200.0; // No trailing FIFO gap.
  }
};

static std::optional<DenseLayer> inferDenseLayer(ModuleOp mod) {
  constexpr StringLiteral suffixes[] = {"_q_proj", "_k_proj", "_v_proj", "_o_proj",
                                       "_gate_proj", "_up_proj", "_down_proj"};
  std::array<MatmulShape, 7> ops{};
  std::optional<StringRef> prefix;
  unsigned count = 0;
  for (func::FuncOp fn : mod.getOps<func::FuncOp>()) {
    auto result = fn.walk([&](Operation *op) -> WalkResult {
      if (!isa<linalg::MatmulOp, linalg::MatmulTransposeBOp>(op))
        return WalkResult::advance();
      auto shape = extractStaticMatmul(op);
      if (!shape || !op->hasAttr("ace.force_cpu_ace") ||
          !cast<MemRefType>(shape->lhs.getType()).getElementType().isBF16() ||
          !cast<MemRefType>(shape->rhs.getType()).getElementType().isBF16() ||
          !cast<MemRefType>(shape->out.getType()).getElementType().isF32())
        return WalkResult::interrupt();
      for (unsigned i = 0; i < ops.size(); ++i) {
        StringRef name = fn.getSymName();
        if (!name.consume_back(suffixes[i]))
          continue;
        if (ops[i].lhs || (prefix && name != *prefix))
          return WalkResult::interrupt();
        prefix = name;
        ops[i] = *shape;
        ++count;
        return WalkResult::advance();
      }
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      return std::nullopt;
  }
  if (count != ops.size())
    return std::nullopt;
  const auto &[q, k, v, o, gate, up, down] = ops;
  const DenseLayer l{q.M, q.K, q.N, k.N, gate.N};
  auto matches = [&](const MatmulShape &s, int64_t n, int64_t reduction) {
    return s.M == l.m && s.N == n && s.K == reduction;
  };
  // The current four-command doorbell folds QKVO into a common K=hidden.
  if (l.m <= 0 || l.hidden <= 0 || l.kv <= 0 || l.ffn <= 0 ||
      l.q != l.hidden || l.q % l.kv || !matches(k, l.kv, l.hidden) ||
      !matches(v, l.kv, l.hidden) || !matches(o, l.hidden, l.q) ||
      !matches(gate, l.ffn, l.hidden) || !matches(up, l.ffn, l.hidden) ||
      !matches(down, l.hidden, l.ffn))
    return std::nullopt;
  return l;
}

static HeteroScheduleSolution solveDenseSchedule(
    const DenseLayer &layer, unsigned batch, unsigned seq, unsigned numLayers,
    unsigned channels, unsigned bwMult, unsigned extraNs, bool ddr4,
    bool forceCross, bool adaptive, bool staged) {
  HeteroScheduleSolution sol;
  sol.dramKind = ddr4 ? 1 : 0;
  auto hostNs = [&](unsigned c) {
    return numLayers * (layer.prefillNs(c, channels) + extraNs);
  };
  auto pimNs = [&](unsigned c) {
    return numLayers * layer.pimNs(batch, seq, c, bwMult, ddr4);
  };
  const int32_t all = static_cast<int32_t>((1u << channels) - 1u);
  sol.pipelineMode = 0;
  sol.prefillChMask = sol.pimChMask = all;
  sol.useEpochStagedKv = false;
  sol.dmaKvPolicy = 0;
  sol.estAceNs = hostNs(channels);
  sol.estPimNs = pimNs(channels);
  sol.estSerialNs = sol.estMakespanNs = sol.estAceNs + sol.estPimNs;

  // Exp4 staged K+V memcpy: ~125 us for 128 KiB, scaled by actual bytes.
  const double copyNs = staged ? numLayers * layer.kvBytes(layer.m) *
                                     (125000.0 / 131072.0) : 0.0;
  for (unsigned pre = 1; pre < channels; pre *= 2) {
    if (!adaptive && pre != channels / 2)
      continue;
    const double ace = hostNs(pre);
    const double pim = pimNs(channels - pre);
    const double makespan = std::max(ace, pim) + copyNs;
    if ((!forceCross || sol.pipelineMode == 1) && makespan >= sol.estMakespanNs)
      continue;
    sol.pipelineMode = 1;
    sol.prefillChMask = static_cast<int32_t>((1u << pre) - 1u);
    sol.pimChMask = all ^ sol.prefillChMask;
    sol.useEpochStagedKv = staged;
    sol.dmaKvPolicy = staged ? 1 : 0;
    sol.estAceNs = ace;
    sol.estPimNs = pim;
    sol.estMakespanNs = makespan;
  }
  return sol;
}

static double estimateLayerPimDecodeNs(unsigned bDec, unsigned sDec,
                                       unsigned pimCh, unsigned totalCh,
                                       unsigned pimBwMult) {
  if (bDec == 0 || pimCh == 0)
    return 0.0;
  const double ranksPerCh = 2.0;
  const double perChExtBw = (totalCh >= 4) ? 17.6 : 19.2;
  const double pimBw =
      std::max(double(pimCh) * ranksPerCh * perChExtBw * double(pimBwMult) * 0.625, 1e-6);
  const double pimComp = std::max(double(pimCh) * ranksPerCh * 128.0, 1e-6);

  // 1) Shared linear projections (Q/K/V/O representative: N=2048, K=3584, M=B_dec)
  const double linBytes = 2.0 * 2048.0 * 3584.0;
  const double linFlops = 2.0 * double(bDec) * 2048.0 * 3584.0;
  const double tLinNs =
      150.0 + std::max(linBytes / pimBw, linFlops / pimComp) + 16.0 * 200.0 + 120.0;

  // 2) Per-request GQA KV-Cache Attention (28:4 -> M_eff=7, 2*B_dec*S_dec x 512)
  const double kvRows = 2.0 * double(bDec) * double(sDec);
  const double attBytes = 2.0 * kvRows * 512.0;
  const double attFlops = 2.0 * 7.0 * kvRows * 512.0;
  const double attChunks = (kvRows >= 8192.0) ? 32.0 : 16.0;
  const double tAttNs =
      150.0 + std::max(attBytes / pimBw, attFlops / pimComp) + attChunks * 200.0 + 120.0;

  return tLinNs + tAttNs;
}

static HeteroScheduleSolution solveHeteroSchedule(
    int64_t MPre, int64_t NLayerPre, int64_t KPre, unsigned bDec, unsigned sDec,
    unsigned numLayers, unsigned totalCh, unsigned pimBwMult,
    unsigned requestedMode, bool enableIsolation, bool adaptiveSplit,
    bool epochStaged) {
  HeteroScheduleSolution sol;
  const unsigned clampedCh = std::max<unsigned>(1u, std::min<unsigned>(totalCh, 30u));
  const int32_t fullMask = static_cast<int32_t>((1u << clampedCh) - 1u);
  const double layers = double(std::max<unsigned>(1u, numLayers));

  // Case 1: Single-User Long-Context (B_dec == 0 or explicitly forced Mode C)
  // Exp 2 Finding 3: Static 2+2 splitting hurts single-user by halving Chunk-0 Prefill
  // and serial 1st-decode bandwidth; optimal policy is Mode C with dynamic full channels.
  if (bDec == 0 || requestedMode == 3) {
    const double tAceC =
        layers * estimateLayerAceNs(std::max<int64_t>(16, MPre / 2), NLayerPre, KPre,
                                    clampedCh, clampedCh) *
        2.25;
    const double tPimC =
        layers * estimateLayerPimDecodeNs(1u, std::max<unsigned>(1024u, sDec),
                                          clampedCh, clampedCh, pimBwMult);
    sol.pipelineMode = 3; // ACE_PIPE_SINGLE_PROMPT_CHUNKED
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.estAceNs = tAceC;
    sol.estPimNs = tPimC;
    sol.estSerialNs = tAceC + tPimC;
    sol.estMakespanNs = tAceC + tPimC;
    return sol;
  }

  const double tSerialAce =
      layers * estimateLayerAceNs(MPre, NLayerPre, KPre, clampedCh, clampedCh);
  const double tSerialPim =
      layers * estimateLayerPimDecodeNs(bDec, sDec, clampedCh, clampedCh, pimBwMult);
  const double tSerial = tSerialAce + tSerialPim;
  sol.estSerialNs = tSerial;

  // Case 2: Unisolated Shared DDR (naive contention ablation: C0 / C1)
  if (!enableIsolation || clampedCh < 2u) {
    sol.pipelineMode = (requestedMode == 2) ? 2 : 1;
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.estAceNs = tSerialAce;
    sol.estPimNs = tSerialPim;
    // Exp 2 verified: unisolated single-row-buffer DDR serializes host behind PIM + ~90us row conflicts
    sol.estMakespanNs = tSerial + 90000.0;
    return sol;
  }

  // Case 3: Isolated Multi-Request Mode A — search c_pre in {1..C-1} (or fixed C/2)
  unsigned cStart = adaptiveSplit ? 1u : std::max<unsigned>(1u, clampedCh / 2u);
  unsigned cEnd = adaptiveSplit ? (clampedCh - 1u) : cStart;

  unsigned bestCPre = std::max<unsigned>(1u, clampedCh / 2u);
  double bestMakespan = 1e30;
  double bestAce = tSerialAce;
  double bestPim = tSerialPim;
  bool bestNeedStaging = false;

  for (unsigned cPre = cStart; cPre <= cEnd; ++cPre) {
    // Hardware constraint: x86 host memory-controller cache-line interleaving requires
    // power-of-2 channel counts (e.g. 1 or 2 on DDR5-4ch), whereas MMIO-dispatched PIM
    // channels (cPim = C - cPre, e.g. 3ch = 0xE) support arbitrary channel subsets.
    if (!isPowerOfTwo(cPre))
      continue;
    const unsigned cPim = clampedCh - cPre;
    const double tAce = layers * estimateLayerAceNs(MPre, NLayerPre, KPre, cPre, clampedCh);
    const double tPim = layers * estimateLayerPimDecodeNs(bDec, sDec, cPim, clampedCh, pimBwMult);
    // L2-eviction-horizon gating (512 KiB L2): dirty KV lines only begin evicting to Pool 1
    // after ~900 us of Layer-0 projection; shorter PIM finishes while Pool 1 sees 0 writebacks!
    const bool needStaging = epochStaged && (tPim > 900000.0);
    const double tPubNs = needStaging ? (layers * 62500.0) : 0.0;
    // Exp 2 Discovery 1: direct KV writeback into active PIM pool stalls host O3 MSHRs
    const double tBackpressure =
        needStaging ? 0.0 : ((tPim > 900000.0) ? std::min(1000000.0, 0.22 * tPim) : 0.0);
    const double tCand = std::max(tAce + tBackpressure, tPim) + tPubNs;
    if (tCand < bestMakespan) {
      bestMakespan = tCand;
      bestCPre = cPre;
      bestAce = tAce;
      bestPim = tPim;
      bestNeedStaging = needStaging;
    }
  }

  // Exp 2 Fallback Boundary: when min_c T_modeA(c) >= T_serial (e.g., B=1, S<=1024),
  // fall back cleanly to Serial-Hetero on all C channels to avoid channel-halving penalty.
  if (adaptiveSplit && requestedMode == 0 && bestMakespan >= tSerial) {
    sol.pipelineMode = 0; // ACE_PIPE_SERIAL
    sol.prefillChMask = fullMask;
    sol.pimChMask = fullMask;
    sol.useEpochStagedKv = false;
    sol.estAceNs = tSerialAce;
    sol.estPimNs = tSerialPim;
    sol.estMakespanNs = tSerial;
    return sol;
  }

  const int32_t preMask = static_cast<int32_t>((1u << bestCPre) - 1u);
  const int32_t pimMask = fullMask ^ preMask;
  sol.pipelineMode = (requestedMode == 2) ? 2 : 1; // Mode A by default (Mode B strictly dominated)
  sol.prefillChMask = preMask;
  sol.pimChMask = pimMask;
  sol.useEpochStagedKv = bestNeedStaging;
  sol.estAceNs = bestAce;
  sol.estPimNs = bestPim;
  sol.estMakespanNs = bestMakespan;
  return sol;
}

// ============================================================================
// Pass 1: ACEDDRPIMPartitionPass
//   - Exp-1 calibrated roofline partitioning between CPU ACE Prefill & DDR-PIM Decode
//   - Exp-2 calibrated adaptive pipeline mode (Mode A / Mode C / Serial fallback),
//     asymmetric physical DDR channel isolation (2+2 / 1+3 / 1+1), and Epoch-Staged KV
// ============================================================================
// The addressed program describes both devices and the intervening host
// code. Local predecessor masks stay compact even for large head counts.
// Separate rules instantiate loop-carried edges at request admission.
static void emitExecutionGraph(ModuleOp mod, OpBuilder &b, int64_t layers,
                               int64_t heads, int64_t chunk) {
  static_assert(ACE_G_COUNT < 64);
  SmallVector<Attribute> nodes, rules;
#define D(name) (uint64_t{1} << ACE_G_##name)
#define ACE_NODE(name, scope, engine, deps)                                    \
  nodes.push_back(b.getStringAttr(#name ":" #scope ":" #engine ":" +           \
                                  std::to_string(deps)));
#define ACE_RULE(label, src, dst)                                             \
  rules.push_back(b.getStringAttr(#label ":" #src ":" #dst));
#include "ace/Runtime/ace_graph.def"
#undef ACE_RULE
#undef ACE_NODE
#undef D
  mod->setAttr("ace.graph_nodes", b.getArrayAttr(nodes));
  mod->setAttr("ace.graph_rules", b.getArrayAttr(rules));
  mod->setAttr("ace.graph_shape", b.getDenseI64ArrayAttr({layers, heads, chunk}));
}

struct ACEDDRPIMPartitionPass
    : public impl::ACEDDRPIMPartitionBase<ACEDDRPIMPartitionPass> {
  using impl::ACEDDRPIMPartitionBase<
      ACEDDRPIMPartitionPass>::ACEDDRPIMPartitionBase;

  void runOnOperation() override {
    // Solve once before rewriting any sibling function. A func-level pass
    // cannot safely walk siblings being concurrently transformed by MLIR.
    ModuleOp mod = getOperation();
    const auto dense = inferDenseLayer(mod);
    auto weightMode = mod->getAttrOfType<IntegerAttr>("ace.weight_mode");
    auto replicas = mod->getAttrOfType<DenseI64ArrayAttr>("ace.replica_masks");
    if (mod->hasAttr("ace.weight_mode") || mod->hasAttr("ace.replica_masks")) {
      if (!addressedHeadDim || !weightMode || !replicas ||
          !weightMode.getType().isInteger(64) || weightMode.getInt() < 1 ||
          weightMode.getInt() > 5 || replicas.size() != numLayers) {
        mod.emitError("expected addressed weight mode 1..5 and one replica mask per layer");
        return signalPassFailure();
      }
      for (int64_t mask : replicas.asArrayRef()) {
        if (mask < 0 || mask > 127 || (weightMode.getInt() == 1 && mask != 127) ||
            (weightMode.getInt() != 1 && weightMode.getInt() != 4 && mask)) {
          mod.emitError("invalid seven-projection replica mask for this weight mode");
          return signalPassFailure();
        }
      }
    }
    const bool denseOptions = hostEngine == 0 && layerPrefillN == 0 &&
                              pipelineMode <= 1 && decodeBatch > 0 &&
                              enableChannelIsolation;
    if ((fullLayer || addressedHeadDim) && (!dense || !denseOptions)) {
      mod.emitError("full-layer requires seven consistent BF16 ACE projections, "
                    "decode-batch > 0, isolated channels, mode 0 or 1, and no reduced width");
      return signalPassFailure();
    }
    if (dense && denseOptions) {
      const double preFlops = 2.0 * dense->m * dense->weightElements();
      const double decFlops = dense->decodeFlops(decodeBatch, decodeSeqLen);
      if (!isPowerOfTwo(ddrChannels) || ddrChannels < 2 || ddrChannels > 16 ||
          dramKind > 1 || !pimBwMult || !numLayers || !decodeSeqLen ||
          2.0 * decodeBatch * decodeSeqLen > std::numeric_limits<int32_t>::max() ||
          std::max(preFlops, decFlops) * numLayers >=
              double(std::numeric_limits<int64_t>::max())) {
        mod.emitError("invalid dense schedule: expected 2/4/8/16 DDR channels, "
                      "DDR4/5, positive workload and bandwidth, representable command sizes");
        return signalPassFailure();
      }
      auto plan = solveDenseSchedule(*dense, decodeBatch, decodeSeqLen, numLayers,
                                    ddrChannels, pimBwMult, hostExtraNs, dramKind == 1,
                                    pipelineMode == 1, adaptiveChannelSplit, epochStagedKv);
      OpBuilder b(mod.getContext());
      auto setCount = [&](StringRef key, double value) {
        mod->setAttr(key, b.getI64IntegerAttr(std::llround(value)));
      };
      setCount("ace.prefill_flops_per_layer", preFlops);
      setCount("ace.decode_flops_per_layer", decFlops);
      setCount("ace.decode_kv_bytes_per_layer", dense->kvBytes(double(decodeBatch) * decodeSeqLen));
      setCount("ace.est_serial_ns", plan.estSerialNs);
      setCount("ace.chunk_m", dense->m);
      if (addressedHeadDim) {
        // The functional doorbell has one vector slot. Emit one group per
        // decoder layer, with a zero extent denoting the published KV length.
        const int64_t h = addressedHeadDim;
        if (decodeBatch != 1 || ddrChannels != 4 || dramKind != 0 ||
            pipelineMode != 1 || adaptiveChannelSplit || !epochStagedKv ||
            dense->m != 64 || h % 2 || dense->kv % h || dense->kv % 32 ||
            dense->hidden % 32 || dense->ffn % 32) {
          mod.emitError("addressed Decode needs one stream, M=64, a valid head "
                        "dimension, aligned BF16 projections and fixed DDR5 2+2 staged mode");
          return signalPassFailure();
        }
        const int64_t d = dense->hidden, kv = dense->kv, f = dense->ffn;
        // The global masks are the union of allowed channels. The layer
        // table narrows each matrix and its KV to its physical channel pair.
        const int64_t mode = weightMode ? weightMode.getInt() : 0;
        if (mode) {
          if (mode > 1)
            plan.prefillChMask = plan.pimChMask = 15;
          int64_t groupSize = 1;
          if (auto gs = mod->getAttrOfType<IntegerAttr>("ace.group_size")) {
            groupSize = gs.getInt();
            if (groupSize < 1 || groupSize > static_cast<int64_t>(numLayers)) {
              mod.emitError("ace.group_size must be in [1, numLayers]");
              return signalPassFailure();
            }
          }
          SmallVector<int64_t> masks;
          for (unsigned l = 0; l < numLayers; ++l) {
            int64_t ch = (mode == 1) ? 12 : (mode == 2) ? 15
                         : (((static_cast<int64_t>(l) / groupSize) & 1) ? 12 : 3);
            masks.push_back(ch);
          }
          mod->setAttr("ace.layer_channels", b.getDenseI64ArrayAttr(masks));
          if (mod->hasAttr("ace.group_size"))
            setCount("ace.group_size", groupSize);
          int64_t skew = 0;
          if (auto rs = mod->getAttrOfType<IntegerAttr>("ace.requested_skew")) {
            skew = rs.getInt();
            if (skew < 0 || skew >= static_cast<int64_t>(numLayers)) {
              mod.emitError("ace.requested_skew must be in [0, numLayers)");
              return signalPassFailure();
            }
          } else if ((mode == 3 || mode == 4) &&
                     static_cast<int64_t>(numLayers) > groupSize) {
            skew = groupSize;
          }
          setCount("ace.layer_skew", skew);
        }
        SmallVector<int64_t> program;
        auto issue = [&](int64_t op, int64_t k, int64_t n, int64_t col = 0) {
          if (mode > 1 && op == 1)
            op = 4; // immutable ACE panel32 / VNNI2 in the PIM window
          program.append({op, k, n, col});
        };
        issue(1, d, d);     // Q
        issue(1, d, kv);    // K
        issue(1, d, kv);    // V, then host RoPE and KV publication
        for (int64_t q = 0; q < d / h; ++q) {
          int64_t col = q / (d / kv) * h;
          issue(2, h, 0, col); // QK, then host softmax
          issue(3, 0, h, col); // PV
        }
        issue(1, d, d);     // O
        issue(1, d, f);     // Gate
        issue(1, d, f);     // Up
        issue(1, f, d);     // Down
        mod->setAttr("ace.decode_program", b.getDenseI64ArrayAttr(program));
        setCount("ace.decode_commands_per_layer", program.size() / 4);
        emitExecutionGraph(mod, b, numLayers, d / h, dense->m);
        // The four-descriptor timing estimate is inapplicable to this ABI.
        plan.estAceNs = plan.estPimNs = plan.estMakespanNs = 0;
        setCount("ace.est_serial_ns", 0);
      }
      for (func::FuncOp fn : mod.getOps<func::FuncOp>())
        partitionFunction(fn, plan);
      return;
    }

    // Explicit reduced-width experiments and non-dense/NPU kernels use
    // the existing representative-shape model.
    int64_t sumPrefillN = 0;
    int64_t repM = 64, repK = 3584;
    {
      int64_t maxM = 0, maxK = 0;
      mod.walk([&](Operation *op) {
        if (isa<linalg::MatmulOp, linalg::MatmulTransposeBOp>(op)) {
          if (auto s = extractStaticMatmul(op)) {
            if (s->M > static_cast<int64_t>(effectiveMBreakeven) ||
                op->hasAttr("ace.force_cpu_ace")) {
              sumPrefillN += s->N;
              maxM = std::max(maxM, s->M);
              maxK = std::max(maxK, s->K);
            }
          }
        }
      });
      if (maxM > 0) repM = maxM;
      if (maxK > 0) repK = maxK;
    }

    const int64_t effLayerN =
        (layerPrefillN > 0) ? static_cast<int64_t>(layerPrefillN)
                            : std::max<int64_t>(512, sumPrefillN);
    const HeteroScheduleSolution plan =
        (hostEngine == 0)
            ? solveHeteroSchedule(repM, effLayerN, repK, decodeBatch, decodeSeqLen,
                                  numLayers, ddrChannels, pimBwMult, pipelineMode,
                                  enableChannelIsolation, adaptiveChannelSplit,
                                  epochStagedKv)
            : solveThreeEngineSchedule(repM, effLayerN, repK, decodeBatch, decodeSeqLen,
                                       numLayers, ddrChannels, pimBwMult, pipelineMode,
                                       enableChannelIsolation, adaptiveChannelSplit,
                                       epochStagedKv, hostEngine, dramKind, npuTops,
                                       npuSramBytes, pcieLinkGbps, pcieLatencyNs);

    for (func::FuncOp fn : mod.getOps<func::FuncOp>())
      partitionFunction(fn, plan);
  }

  void partitionFunction(func::FuncOp func, const HeteroScheduleSolution &plan) {
    SmallVector<Operation *> candidates;
    func.walk([&](Operation *op) {
      if (isa<linalg::MatmulOp, linalg::MatmulTransposeBOp>(op) &&
          !op->getParentOfType<ace::HeteroStageOp>()) {
        candidates.push_back(op);
      }
    });

    // Stamp resolved schedule plan on function for downstream passes & inspection
    {
      OpBuilder fb(func.getContext());
      func->setAttr("ace.selected_pipeline_mode", fb.getI32IntegerAttr(plan.pipelineMode));
      func->setAttr("ace.prefill_ch_mask", fb.getI32IntegerAttr(plan.prefillChMask));
      func->setAttr("ace.pim_ch_mask", fb.getI32IntegerAttr(plan.pimChMask));
      func->setAttr("ace.epoch_staged_kv", fb.getBoolAttr(plan.useEpochStagedKv));
      func->setAttr("ace.host_engine_kind", fb.getI32IntegerAttr(plan.hostEngineKind));
      func->setAttr("ace.dram_kind", fb.getI32IntegerAttr(plan.dramKind));
      func->setAttr("ace.dma_kv_policy", fb.getI32IntegerAttr(plan.dmaKvPolicy));
      func->setAttr("ace.sram_double_buf_bytes", fb.getI32IntegerAttr(static_cast<int32_t>(npuSramBytes)));
      func->setAttr("ace.pcie_link_gbps", fb.getI32IntegerAttr(static_cast<int32_t>(std::llround(pcieLinkGbps))));
      func->setAttr("ace.est_cpu_ns", fb.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estCpuNs))));
      func->setAttr("ace.est_layer_ace_ns", fb.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estAceNs))));
      func->setAttr("ace.est_layer_pim_ns", fb.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estPimNs))));
      func->setAttr("ace.est_makespan_ns", fb.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estMakespanNs))));
    }

    for (Operation *op : candidates) {
      auto maybeShape = extractStaticMatmul(op);
      if (!maybeShape)
        continue;
      const MatmulShape &s = *maybeShape;
      const double tAceNs =
          (hostEngine == 0)
              ? estimateAceNs(s.M, s.N, s.K, ddrChannels)
              : estimateLayerNpuGemmNs(s.M, s.N, s.K, ddrChannels, dramKind,
                                       ddrChannels, hostEngine, npuTops,
                                       npuSramBytes, pcieLinkGbps, pcieLatencyNs);
      const double tPimNs = estimateDdrPimNs(s.M, s.N, s.K, ddrChannels, pimBwMult);
      const bool forceCpu = op->hasAttr("ace.force_cpu_ace") || op->hasAttr("ace.force_host_npu");
      const bool offloadToPim =
          !forceCpu &&
          ((s.M <= static_cast<int64_t>(effectiveMBreakeven)) || (tPimNs < tAceNs));

      OpBuilder builder(op);
      Location loc = op->getLoc();
      auto stage = builder.create<ace::HeteroStageOp>(
          loc,
          builder.getI32IntegerAttr(offloadToPim ? 1 : 0),
          builder.getI32IntegerAttr(plan.pipelineMode));
      Block *stageBlock = new Block();
      stage.getBody().push_back(stageBlock);
      OpBuilder stageBuilder = OpBuilder::atBlockBegin(stageBlock);

      stage->setAttr("ace.shape_m", builder.getI64IntegerAttr(s.M));
      stage->setAttr("ace.shape_n", builder.getI64IntegerAttr(s.N));
      stage->setAttr("ace.shape_k", builder.getI64IntegerAttr(s.K));
      stage->setAttr("ace.est_ace_ns", builder.getF64FloatAttr(tAceNs));
      stage->setAttr("ace.est_pim_ns", builder.getF64FloatAttr(tPimNs));
      stage->setAttr("ace.selected_pipeline_mode", builder.getI32IntegerAttr(plan.pipelineMode));
      stage->setAttr("ace.prefill_ch_mask", builder.getI32IntegerAttr(plan.prefillChMask));
      stage->setAttr("ace.pim_ch_mask", builder.getI32IntegerAttr(plan.pimChMask));
      stage->setAttr("ace.epoch_staged_kv", builder.getBoolAttr(plan.useEpochStagedKv));
      stage->setAttr("ace.host_engine_kind", builder.getI32IntegerAttr(plan.hostEngineKind));
      stage->setAttr("ace.dram_kind", builder.getI32IntegerAttr(plan.dramKind));
      stage->setAttr("ace.dma_kv_policy", builder.getI32IntegerAttr(plan.dmaKvPolicy));
      stage->setAttr("ace.sram_double_buf_bytes", builder.getI32IntegerAttr(static_cast<int32_t>(npuSramBytes)));
      stage->setAttr("ace.pcie_link_gbps", builder.getI32IntegerAttr(static_cast<int32_t>(std::llround(pcieLinkGbps))));
      stage->setAttr("ace.est_plan_cpu_ns", builder.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estCpuNs))));
      stage->setAttr("ace.est_plan_ace_ns", builder.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estAceNs))));
      stage->setAttr("ace.est_plan_pim_ns", builder.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estPimNs))));
      stage->setAttr("ace.est_makespan_ns", builder.getI64IntegerAttr(static_cast<int64_t>(std::llround(plan.estMakespanNs))));
      for (StringRef attrName : {"ace.kv_proj", "ace.layer_id", "ace.relu_epilogue", "ace.bf16_out"}) {
        if (auto a = op->getAttr(attrName))
          stage->setAttr(attrName, a);
      }

      if (offloadToPim) {
        stage->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.pimChMask));
        auto pimOp = stageBuilder.create<ace::DDRPIMGEMVOp>(
            loc, s.lhs, s.rhs, s.out,
            builder.getI32IntegerAttr(static_cast<int32_t>(s.M)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.N)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.K)),
            builder.getI32IntegerAttr(1)); // rank-level DDR/LPDDR PIM
        pimOp->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.pimChMask));
        stageBuilder.create<ace::YieldOp>(loc, ValueRange{});
        op->erase();
      } else if (hostEngine != 0) {
        // Offload Prefill GEMM to Integrated or PCIe/CXL NPU systolic engine + explicit DMA barrier!
        const bool isKv = op->hasAttr("ace.kv_proj");
        const int32_t layerId = op->hasAttr("ace.layer_id")
                                    ? static_cast<int32_t>(
                                          op->getAttrOfType<IntegerAttr>("ace.layer_id").getInt())
                                    : 0;
        stage->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.prefillChMask));
        auto npuOp = stageBuilder.create<ace::NPUGEMMOp>(
            loc, s.lhs, s.rhs, s.out,
            builder.getI32IntegerAttr(static_cast<int32_t>(s.M)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.N)),
            builder.getI32IntegerAttr(static_cast<int32_t>(s.K)),
            builder.getI32IntegerAttr(plan.hostEngineKind),
            builder.getI32IntegerAttr(plan.prefillChMask),
            builder.getI32IntegerAttr(static_cast<int32_t>(npuSramBytes)),
            builder.getBoolAttr(isKv));
        npuOp->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.prefillChMask));
        if (isKv) {
          stage->setAttr("ace.kv_fused", builder.getBoolAttr(true));
          stageBuilder.create<ace::DMABarrierOp>(
              loc,
              builder.getI32IntegerAttr(0x6), // bit1=NPU + bit2=PIM sync boundary
              builder.getI32IntegerAttr(plan.dmaKvPolicy),
              builder.getI32IntegerAttr(layerId),
              builder.getI64IntegerAttr(s.M * s.N * 2));
        }
        stageBuilder.create<ace::YieldOp>(loc, ValueRange{});
        op->erase();
      } else {
        int32_t mb = 4, nb = 2;
        if (auto aMb = op->getAttrOfType<IntegerAttr>("ace.tile_m_blocks")) {
          mb = static_cast<int32_t>(aMb.getInt());
        } else if (s.M <= 16 && (s.N % 128 == 0)) {
          mb = 1;
        } else if (s.M <= 32 && (s.N % 64 == 0)) {
          mb = 2;
        }
        if (auto aNb = op->getAttrOfType<IntegerAttr>("ace.tile_n_blocks")) {
          nb = static_cast<int32_t>(aNb.getInt());
        } else if (mb == 1) {
          nb = 8;
        } else if (mb == 2) {
          nb = 4;
        }
        int64_t chosenKBlk = std::min<int64_t>(s.K, 512);
        if ((chosenKBlk % 2) != 0)
          chosenKBlk = s.K;
        // Preserve the projection-specific reduction block selected by the
        // frontend. The stage profile and tile loop must describe the same K.
        if (op->hasAttr("ace.k_block")) {
          auto block = op->getAttrOfType<IntegerAttr>("ace.k_block");
          if (!block || block.getInt() <= 0 || block.getInt() > s.K ||
              (block.getInt() % 2) != 0 ||
              (op->hasAttr("ace.kv_proj") && s.K % block.getInt() != 0)) {
            op->emitError("expected a positive even ace.k_block within K "
                          "and an exact divisor for the fused KV projection");
            signalPassFailure();
            return;
          }
          chosenKBlk = block.getInt();
        }

        stage->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.prefillChMask));
        stage->setAttr("ace.tile_m_blocks", builder.getI32IntegerAttr(mb));
        stage->setAttr("ace.tile_n_blocks", builder.getI32IntegerAttr(nb));
        stage->setAttr("ace.k_block", builder.getI64IntegerAttr(chosenKBlk));

        op->setAttr("ace.tile_m_blocks", builder.getI32IntegerAttr(mb));
        op->setAttr("ace.tile_n_blocks", builder.getI32IntegerAttr(nb));
        op->setAttr("ace.k_block", builder.getI64IntegerAttr(chosenKBlk));
        op->setAttr("ace.ddr_channel_mask", builder.getI32IntegerAttr(plan.prefillChMask));

        op->moveBefore(stageBlock, stageBlock->end());
        stageBuilder.setInsertionPointToEnd(stageBlock);
        stageBuilder.create<ace::YieldOp>(loc, ValueRange{});
      }
    }
  }
};

// Emit ACE hardware 16x16 32-bit transpose VNNI-2 packing using TILEMOVCOL + TILEMOVROW:
//   Packs `numBlocks` x 16 rows x `kBlk` BF16 elements from `src[baseRow .., kBase .. kBase+kBlk]`
//   into `dst[0..kBlk/2, 0..numBlocks, 0..31]` using 64 instructions per 16x32 block (~47x fewer insns
//   than scalar packing, zero tile spills since accumulators are dead during packing).
static void emitAceTileTransposePack(OpBuilder &b, Location loc,
                                     Value src, Value dst,
                                     Value baseRow, Value kBase,
                                     unsigned numBlocks, int64_t kBlk) {
  Type bf16Ty = b.getBF16Type();
  Type f32Ty = b.getF32Type();
  Type i32Ty = b.getI32Type();
  auto tileTy = ace::TileType::get(b.getContext(), 16, 64, f32Ty);
  auto vec32Bf16Ty = VectorType::get({32}, bf16Ty);
  auto vec16I32Ty = VectorType::get({16}, i32Ty);
  auto vec16F32Ty = VectorType::get({16}, f32Ty);
  auto i16Rows = b.getI16IntegerAttr(16);
  auto i16ColBytes = b.getI16IntegerAttr(64);

  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
  Value c16 = b.create<arith::ConstantIndexOp>(loc, 16);
  Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
  Value cBlocks = b.create<arith::ConstantIndexOp>(loc, numBlocks);
  Value cKChunks = b.create<arith::ConstantIndexOp>(loc, kBlk / 32);

  auto blkLoop = b.create<scf::ForOp>(loc, c0, cBlocks, c1);
  OpBuilder blkB = OpBuilder::atBlockBegin(blkLoop.getBody());
  Value bIdx = blkLoop.getInductionVar();
  Value rowBaseBlk = blkB.create<arith::AddIOp>(
      loc, baseRow, blkB.create<arith::MulIOp>(loc, bIdx, c16));

  auto kcLoop = blkB.create<scf::ForOp>(loc, c0, cKChunks, c1);
  OpBuilder kcB = OpBuilder::atBlockBegin(kcLoop.getBody());
  Value kc = kcLoop.getInductionVar();
  Value kChunkOff = kcB.create<arith::AddIOp>(
      loc, kBase, kcB.create<arith::MulIOp>(loc, kc, c32));
  Value kpChunkBase = kcB.create<arith::MulIOp>(loc, kc, c16);

  // Stage 1: Load 16 rows x 32 BF16 (= 16 x i32 pairs) and insert as columns 0..15 via TILEMOVCOL
  Value tZero = kcB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes);
  auto colLoop = kcB.create<scf::ForOp>(loc, c0, c16, c1, ValueRange{tZero});
  {
    OpBuilder cB = OpBuilder::atBlockBegin(colLoop.getBody());
    Value r = colLoop.getInductionVar();
    Value r32 = cB.create<arith::IndexCastOp>(loc, i32Ty, r);
    Value srcRow = cB.create<arith::AddIOp>(loc, rowBaseBlk, r);
    Value rowBf16 = cB.create<vector::LoadOp>(loc, vec32Bf16Ty, src, ValueRange{srcRow, kChunkOff});
    Value rowI32 = cB.create<vector::BitCastOp>(loc, vec16I32Ty, rowBf16);
    Value tUpd = cB.create<ace::TileMovColInsertOp>(
        loc, tileTy, i16Rows, i16ColBytes, colLoop.getRegionIterArg(0), rowI32, r32);
    cB.create<scf::YieldOp>(loc, ValueRange{tUpd});
  }
  Value tTransposed = colLoop.getResult(0);

  // Stage 2: Extract rows 0..15 via TILEMOVROW -> exact VNNI-2 ZMMs stored directly to dst[kp, blk, 0]
  auto rowLoop = kcB.create<scf::ForOp>(loc, c0, c16, c1);
  {
    OpBuilder rB = OpBuilder::atBlockBegin(rowLoop.getBody());
    Value j = rowLoop.getInductionVar();
    Value j32 = rB.create<arith::IndexCastOp>(loc, i32Ty, j);
    Value kpIdx = rB.create<arith::AddIOp>(loc, kpChunkBase, j);
    Value rowF32 = rB.create<ace::TileMovRowOp>(
        loc, vec16F32Ty, i16Rows, i16ColBytes, tTransposed, j32);
    Value rowBf16 = rB.create<vector::BitCastOp>(loc, vec32Bf16Ty, rowF32);
    rB.create<vector::StoreOp>(loc, rowBf16, dst, ValueRange{kpIdx, bIdx, c0});
  }
}


// Helper: Lower a multi-matmul sibling stage (`ace.sibling_pack_group`) sharing
// `%A` and `kBlk` into a single K-blocked outer loop that packs `A -> aPack`
// ONCE per `(mp, kb)` segment in private L2 and immediately sweeps all sibling
// `panel32` weight streams (`Gate + Up` or `Q + K + V`) while `aPack` stays L2-hot.
static LogicalResult lowerSiblingSharedPackStage(
    func::FuncOp func, ace::HeteroStageOp stage,
    unsigned defaultMb, unsigned defaultNb, unsigned maxTilesOpt,
    unsigned defaultKBlk, bool enableOnDemandPack, bool enableTileTransposePack,
    bool alignAPack, bool enableAntiAliasPad, bool enableSnakeOrder,
    bool enableBiasResPreseed) {
  SmallVector<Operation *> ops;
  for (Operation &inner : stage.getBody().front()) {
    if (isa<linalg::MatmulTransposeBOp, linalg::MatmulOp>(&inner))
      ops.push_back(&inner);
  }
  if (ops.size() < 2)
    return success();

  SmallVector<MatmulShape> shapes;
  for (Operation *op : ops) {
    auto ms = extractStaticMatmul(op);
    if (!ms)
      return stage.emitError("sibling pack group requires static 2D matmuls");
    shapes.push_back(*ms);
  }

  const int64_t M = shapes[0].M;
  const int64_t K = shapes[0].K;
  Value sharedLhs = shapes[0].lhs;
  for (size_t j = 1; j < shapes.size(); ++j) {
    if (shapes[j].lhs != sharedLhs || shapes[j].M != M || shapes[j].K != K)
      return stage.emitError("sibling pack group requires identical shared activation A[M, K]");
  }

  unsigned mbBlocks = defaultMb;
  unsigned nbBlocks = defaultNb;
  if (auto aMb = ops[0]->getAttrOfType<IntegerAttr>("ace.tile_m_blocks"))
    mbBlocks = static_cast<unsigned>(aMb.getInt());
  if (auto aNb = ops[0]->getAttrOfType<IntegerAttr>("ace.tile_n_blocks"))
    nbBlocks = static_cast<unsigned>(aNb.getInt());
  if (mbBlocks * nbBlocks > maxTilesOpt || mbBlocks == 0 || nbBlocks != 2) {
    mbBlocks = std::max<unsigned>(1u, std::min<unsigned>(4u, static_cast<unsigned>(M / 16)));
    nbBlocks = 2;
  }
  const int64_t mTile = static_cast<int64_t>(mbBlocks) * 16;
  const int64_t nTile = static_cast<int64_t>(nbBlocks) * 16;
  if ((M % mTile) != 0 || (K % 2) != 0)
    return stage.emitError("sibling pack group M/K tile alignment invalid");
  for (const auto &sh : shapes) {
    if ((sh.N % nTile) != 0)
      return stage.emitError("sibling pack group N must be divisible by 32");
  }

  int64_t kBlk = static_cast<int64_t>(defaultKBlk);
  if (auto aKb = ops[0]->getAttrOfType<IntegerAttr>("ace.k_block"))
    kBlk = aKb.getInt();
  if (kBlk <= 0 || kBlk > K || (kBlk % 2) != 0)
    kBlk = K;
  bool anyKvProj = false;
  int64_t kvOutCols = 0;
  SmallVector<int64_t> sibNs;
  SmallVector<int32_t> sibKvFlags;
  for (size_t j = 0; j < ops.size(); ++j) {
    sibNs.push_back(shapes[j].N);
    bool isKv = ops[j]->hasAttr("ace.kv_proj");
    sibKvFlags.push_back(isKv ? 1 : 0);
    if (isKv) {
      anyKvProj = true;
      kvOutCols += shapes[j].N;
    }
  }
  if (anyKvProj && (K % kBlk) != 0)
    kBlk = K;

  const int64_t kMainEnd = (K / kBlk) * kBlk;
  const int64_t kTail = K - kMainEnd;
  const int64_t kPairsMax = kBlk / 2;
  const int64_t numTiles = static_cast<int64_t>(mbBlocks * nbBlocks);

  const bool opAntiAliasPad =
      ops[0]->hasAttr("ace.anti_alias_pad")
          ? ops[0]->getAttrOfType<BoolAttr>("ace.anti_alias_pad").getValue()
          : enableAntiAliasPad;
  const int64_t aPackCols =
      (opAntiAliasPad && isPowerOfTwo(mbBlocks))
          ? static_cast<int64_t>(mbBlocks + 1)
          : static_cast<int64_t>(mbBlocks);

  SmallVector<Value> wArgs(ops.size(), Value());
  SmallVector<Value> biasArgs(ops.size(), Value());
  SmallVector<int32_t> sibBiasFlags;
  for (size_t j = 0; j < ops.size(); ++j) {
    std::string wTag = "ace.weights_vnni2_" + std::to_string(j);
    wArgs[j] = findTaggedFuncArg(func, wTag);
    if (!wArgs[j] && j == 0)
      wArgs[j] = findTaggedFuncArg(func, "ace.weights_vnni2");
    if (!wArgs[j])
      return stage.emitError("missing tagged VNNI2 weight arg for sibling ") << j;
    if (enableBiasResPreseed) {
      std::string bTag = "ace.bias_" + std::to_string(j);
      biasArgs[j] = findTaggedFuncArg(func, bTag);
      if (!biasArgs[j] && j == 0)
        biasArgs[j] = findTaggedFuncArg(func, "ace.bias");
    }
    sibBiasFlags.push_back(biasArgs[j] ? 1 : 0);
  }

  OpBuilder b(ops[0]);
  Location loc = ops[0]->getLoc();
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
  Value cM = b.create<arith::ConstantIndexOp>(loc, M);
  Value cMTile = b.create<arith::ConstantIndexOp>(loc, mTile);
  Value cNTile = b.create<arith::ConstantIndexOp>(loc, nTile);
  Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
  Value cKMainEnd = b.create<arith::ConstantIndexOp>(loc, kMainEnd);
  Value cKLastMain = b.create<arith::ConstantIndexOp>(loc, kMainEnd - kBlk);
  Value cMbCnt = b.create<arith::ConstantIndexOp>(loc, mbBlocks);

  auto aPackTy = MemRefType::get({kPairsMax, aPackCols, 32}, bf16Ty);
  Value aPack = alignAPack
                    ? b.create<memref::AllocaOp>(loc, aPackTy, b.getI64IntegerAttr(64))
                    : b.create<memref::AllocaOp>(loc, aPackTy);

  bool anySnake = false;
  bool anyBiasPreseeded = false;
  int64_t totalN = 0;
  for (size_t j = 0; j < ops.size(); ++j) {
    totalN += shapes[j].N;
    if (enableSnakeOrder && (kBlk < K) && ((shapes[j].N / nTile) > 1))
      anySnake = true;
    if (biasArgs[j])
      anyBiasPreseeded = true;
  }

  auto mpLoop = b.create<scf::ForOp>(loc, c0, cM, cMTile);
  OpBuilder mbB = OpBuilder::atBlockBegin(mpLoop.getBody());
  Value mBase = mpLoop.getInductionVar();

  auto emitSiblingKBlock = [&](OpBuilder &kbB, Value kBase, int64_t thisKBlk,
                               Value isFirst, Value isLast, Value isOdd) {
    const int64_t thisKPairs = thisKBlk / 2;
    const bool thisTilePack = enableTileTransposePack && ((thisKBlk % 32) == 0);
    Value cThisKPairs = kbB.create<arith::ConstantIndexOp>(loc, thisKPairs);
    Value kPairBase = kbB.create<arith::DivUIOp>(loc, kBase, c2);

    // Pack shared source activation A[mBase..mBase+mTile, kBase..kBase+thisKBlk] ONCE!
    if (thisTilePack) {
      emitAceTileTransposePack(kbB, loc, sharedLhs, aPack, mBase, kBase, mbBlocks, thisKBlk);
    } else {
      auto paMb = kbB.create<scf::ForOp>(loc, c0, cMbCnt, c1);
      OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
      Value mbIdx = paMb.getInductionVar();
      Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
      auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
      OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
      Value mrIdx = paMr.getInductionVar();
      Value mIdx = pMrB.create<arith::AddIOp>(
          loc, mBase, pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx));
      Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
      Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
      auto paKp = pMrB.create<scf::ForOp>(loc, c0, cThisKPairs, c1);
      OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
      Value kpIdx = paKp.getInductionVar();
      Value kRel0 = pKpB.create<arith::MulIOp>(loc, kpIdx, c2);
      Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, kRel0);
      Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
      Value v0 = pKpB.create<memref::LoadOp>(loc, sharedLhs, ValueRange{mIdx, k0});
      Value v1 = pKpB.create<memref::LoadOp>(loc, sharedLhs, ValueRange{mIdx, k1});
      pKpB.create<memref::StoreOp>(loc, v0, aPack, ValueRange{kpIdx, mbIdx, lane0});
      pKpB.create<memref::StoreOp>(loc, v1, aPack, ValueRange{kpIdx, mbIdx, lane1});
    }

    for (size_t j = 0; j < ops.size(); ++j) {
      const MatmulShape &sj = shapes[j];
      Operation *opj = ops[j];
      const bool isKv = opj->hasAttr("ace.kv_proj");
      const int32_t layerId = opj->hasAttr("ace.layer_id")
                                  ? opj->getAttrOfType<IntegerAttr>("ace.layer_id").getInt()
                                  : 0;
      const bool useSnakeJ = enableSnakeOrder && (kBlk < K) && ((sj.N / nTile) > 1);
      const bool hasBiasJ = static_cast<bool>(biasArgs[j]);
      Value cNj = kbB.create<arith::ConstantIndexOp>(loc, sj.N);

      auto npLoop = kbB.create<scf::ForOp>(loc, c0, cNj, cNTile);
      if (useSnakeJ) {
        npLoop->setAttr("ace.snake_order", b.getUnitAttr());
        npLoop->setAttr("ace.n_last_start", b.getI64IntegerAttr(sj.N - nTile));
        npLoop->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
      }
      OpBuilder npB = OpBuilder::atBlockBegin(npLoop.getBody());
      Value npRaw = npLoop.getInductionVar();
      Value nBase = npRaw;
      if (useSnakeJ) {
        Value nLast = npB.create<arith::SubIOp>(loc, cNj, cNTile);
        Value nRev = npB.create<arith::SubIOp>(loc, nLast, npRaw);
        nBase = npB.create<arith::SelectOp>(loc, isOdd, nRev, npRaw);
      }
      Value npIdx = npB.create<arith::DivUIOp>(loc, nBase, cNTile);

      SmallVector<Value> zeroTiles;
      zeroTiles.reserve(numTiles);
      for (int64_t t = 0; t < numTiles; ++t)
        zeroTiles.push_back(npB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));

      auto emitPreloadJ = [&](OpBuilder &pb, ValueRange seedTiles, bool loadBias) {
        auto loadLoop = pb.create<scf::ForOp>(loc, c0, c16, c1, seedTiles);
        OpBuilder lB = OpBuilder::atBlockBegin(loadLoop.getBody());
        Value r = loadLoop.getInductionVar();
        Value r32 = lB.create<arith::IndexCastOp>(loc, i32Ty, r);
        SmallVector<Value> nextTiles;
        nextTiles.reserve(numTiles);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value rowM = lB.create<arith::AddIOp>(
              loc, mBase,
              lB.create<arith::AddIOp>(loc, lB.create<arith::ConstantIndexOp>(loc, mbi * 16), r));
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            Value colN = lB.create<arith::AddIOp>(
                loc, nBase, lB.create<arith::ConstantIndexOp>(loc, nbi * 16));
            Value rowVec = loadBias
                               ? lB.create<vector::LoadOp>(loc, vec16F32Ty, biasArgs[j], ValueRange{colN})
                               : lB.create<vector::LoadOp>(loc, vec16F32Ty, sj.out, ValueRange{rowM, colN});
            Value upd = lB.create<ace::TileMovRowInsertOp>(
                loc, tileTy, i16Rows, i16ColBytes, loadLoop.getRegionIterArg(tidx), rowVec, r32);
            nextTiles.push_back(upd);
          }
        }
        lB.create<scf::YieldOp>(loc, nextTiles);
        return SmallVector<Value>(loadLoop.getResults().begin(), loadLoop.getResults().end());
      };

      SmallVector<Value> initTiles;
      if (thisKBlk < K) {
        if (!isFirst) {
          initTiles = emitPreloadJ(npB, zeroTiles, /*loadBias=*/false);
        } else {
          SmallVector<Type> tileResultTys(numTiles, tileTy);
          auto reloadIf = npB.create<scf::IfOp>(loc, tileResultTys, isFirst, /*withElseRegion=*/true);
          {
            OpBuilder thenB = reloadIf.getThenBodyBuilder();
            if (hasBiasJ) {
              auto pre = emitPreloadJ(thenB, zeroTiles, /*loadBias=*/true);
              thenB.create<scf::YieldOp>(loc, pre);
            } else {
              thenB.create<scf::YieldOp>(loc, zeroTiles);
            }
          }
          {
            OpBuilder elseB = reloadIf.getElseBodyBuilder();
            auto rel = emitPreloadJ(elseB, zeroTiles, /*loadBias=*/false);
            elseB.create<scf::YieldOp>(loc, rel);
          }
          initTiles.assign(reloadIf.getResults().begin(), reloadIf.getResults().end());
        }
      } else if (hasBiasJ) {
        initTiles = emitPreloadJ(npB, zeroTiles, /*loadBias=*/true);
      } else {
        initTiles = zeroTiles;
      }

      auto kLoop = npB.create<scf::ForOp>(loc, c0, cThisKPairs, c1, initTiles);
      kLoop->setAttr("ace.k_reduction_loop", b.getUnitAttr());
      kLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
      kLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
      kLoop->setAttr("ace.k_pairs", b.getI64IntegerAttr(thisKPairs));
      {
        OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
        Value kp = kLoop.getInductionVar();
        SmallVector<Value> aVecs;
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
          auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, aPack, ValueRange{kp, mbC, c0});
          ld->setAttr("ace.load_role", b.getStringAttr("A"));
          ld->setAttr("ace.block_idx", b.getI32IntegerAttr(mbi));
          aVecs.push_back(ld);
        }
        SmallVector<Value> wVecs;
        Value kpGlobal = kB.create<arith::AddIOp>(loc, kPairBase, kp);
        for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
          Value nbC = kB.create<arith::ConstantIndexOp>(loc, nbi);
          auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, wArgs[j],
                                              ValueRange{npIdx, kpGlobal, nbC, c0});
          ld->setAttr("ace.load_role", b.getStringAttr("W"));
          ld->setAttr("ace.block_idx", b.getI32IntegerAttr(nbi));
          wVecs.push_back(ld);
        }
        SmallVector<Value> accNext;
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            accNext.push_back(kB.create<ace::Top2BF16PSOp>(
                loc, tileTy, i16Rows, i16ColBytes,
                kLoop.getRegionIterArg(tidx), aVecs[mbi], wVecs[nbi]));
          }
        }
        kB.create<scf::YieldOp>(loc, accNext);
      }

      auto emitFp32StoreJ = [&](OpBuilder &eb, ValueRange finalTiles) -> scf::ForOp {
        auto rLoop = eb.create<scf::ForOp>(loc, c0, c16, c1);
        OpBuilder rB = OpBuilder::atBlockBegin(rLoop.getBody());
        Value r = rLoop.getInductionVar();
        Value r32 = rB.create<arith::IndexCastOp>(loc, i32Ty, r);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value rowM = rB.create<arith::AddIOp>(
              loc, mBase,
              rB.create<arith::AddIOp>(loc, rB.create<arith::ConstantIndexOp>(loc, mbi * 16), r));
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            unsigned tidx = mbi * nbBlocks + nbi;
            Value colN = rB.create<arith::AddIOp>(
                loc, nBase, rB.create<arith::ConstantIndexOp>(loc, nbi * 16));
            Value rowVec = rB.create<ace::TileMovRowOp>(
                loc, vec16F32Ty, i16Rows, i16ColBytes, finalTiles[tidx], r32);
            rB.create<vector::StoreOp>(loc, rowVec, sj.out, ValueRange{rowM, colN});
          }
        }
        return rLoop;
      };

      auto tagKvJ = [&](scf::ForOp storeLoop) {
        storeLoop->setAttr("ace.kv_epilogue_candidate", b.getUnitAttr());
        storeLoop->setAttr("ace.shape_m", b.getI64IntegerAttr(sj.M));
        storeLoop->setAttr("ace.shape_n", b.getI64IntegerAttr(sj.N));
        storeLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
        storeLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
        storeLoop->setAttr("ace.layer_id", b.getI32IntegerAttr(layerId));
      };

      if (isKv && thisKBlk < K) {
        auto epiIf = npB.create<scf::IfOp>(loc, isLast, /*withElseRegion=*/true);
        OpBuilder lastB = epiIf.getThenBodyBuilder();
        tagKvJ(emitFp32StoreJ(lastB, kLoop.getResults()));
        OpBuilder midB = epiIf.getElseBodyBuilder();
        emitFp32StoreJ(midB, kLoop.getResults());
      } else {
        auto st = emitFp32StoreJ(npB, kLoop.getResults());
        if (isKv)
          tagKvJ(st);
      }
    }
  };

  auto kbLoop = mbB.create<scf::ForOp>(loc, c0, cKMainEnd, cKBlk);
  {
    OpBuilder kbB = OpBuilder::atBlockBegin(kbLoop.getBody());
    Value kBase = kbLoop.getInductionVar();
    Value isFirstKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, c0);
    Value isLastKb = (kTail == 0)
                         ? kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, cKLastMain).getResult()
                         : Value();
    Value isOddKb;
    if (anySnake) {
      Value kbIdx = kbB.create<arith::DivUIOp>(loc, kBase, cKBlk);
      Value kbParity = kbB.create<arith::AndIOp>(loc, kbIdx, c1);
      isOddKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, kbParity, c0);
    }
    emitSiblingKBlock(kbB, kBase, kBlk, isFirstKb, isLastKb, isOddKb);
  }
  if (kTail > 0) {
    Value isOddTail;
    if (anySnake) {
      bool odd = (((kMainEnd / kBlk) & 1) != 0);
      isOddTail = mbB.create<arith::ConstantIntOp>(loc, odd ? 1 : 0, 1);
    }
    emitSiblingKBlock(mbB, cKMainEnd, kTail, Value(), Value(), isOddTail);
  }

  stage->setAttr("ace.sibling_ways", b.getI32IntegerAttr(static_cast<int32_t>(ops.size())));
  stage->setAttr("ace.sibling_ns", b.getDenseI64ArrayAttr(sibNs));
  stage->setAttr("ace.sibling_kv_flags", b.getDenseI32ArrayAttr(sibKvFlags));
  stage->setAttr("ace.sibling_bias_flags", b.getDenseI32ArrayAttr(sibBiasFlags));
  stage->setAttr("ace.shape_m", b.getI64IntegerAttr(M));
  stage->setAttr("ace.shape_n", b.getI64IntegerAttr(totalN));
  stage->setAttr("ace.shape_k", b.getI64IntegerAttr(K));
  stage->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
  stage->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
  stage->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
  stage->setAttr("ace.on_demand_pack", b.getBoolAttr(enableOnDemandPack));
  stage->setAttr("ace.tile_transpose_pack",
                 b.getBoolAttr(enableTileTransposePack && ((kBlk % 32) == 0)));
  stage->setAttr("ace.anti_alias_pad", b.getBoolAttr(opAntiAliasPad));
  stage->setAttr("ace.snake_order", b.getBoolAttr(anySnake));
  if (anyBiasPreseeded)
    stage->setAttr("ace.bias_residual_preseeded", b.getBoolAttr(true));
  if (kvOutCols > 0)
    stage->setAttr("ace.kv_out_cols", b.getI64IntegerAttr(kvOutCols));

  for (Operation *op : ops)
    op->erase();
  SmallVector<Operation *> deadCasts;
  for (Operation &inner : stage.getBody().front()) {
    if (isa<memref::ReinterpretCastOp>(&inner) && inner.use_empty())
      deadCasts.push_back(&inner);
  }
  for (Operation *dc : deadCasts)
    dc->erase();
  return success();
}

// Simultaneous 8-TMM Paired Gate+Up -> L1-Microtile SwiGLU -> BF16 Lowering:
//   Eliminates the 1.16 MiB/core FP32 Gate/Up materialization and multi-Kb DDR5 spill
//   by partitioning M into <=32-row sub-tiles (`aPack` <= 336 KiB, 100% L2-resident across
//   full K), holding BOTH Gate (TMM0..3) and Up (TMM4..7) in the 8 ACE tile accumulators
//   simultaneously while sharing each `aPack` ZMM load across both projections (-50% A loads),
//   and fusing RNE-exact SwiGLU -> BF16 epilogue per 4 KiB L1D-hot micro-tile.
static LogicalResult lowerFusedGateUpSwigluStage(
    func::FuncOp func, ace::HeteroStageOp stage,
    bool enableTileTransposePack, bool alignAPack, bool enableAntiAliasPad) {
  Value aArg = func.getNumArguments() > 0 ? func.getArgument(0) : Value();
  Value outBf16 = findTaggedFuncArg(func, "ace.swiglu_bf16_out");
  Value w0 = findTaggedFuncArg(func, "ace.weights_vnni2_0");
  Value w1 = findTaggedFuncArg(func, "ace.weights_vnni2_1");
  if (!aArg || !outBf16 || !w0 || !w1)
    return stage.emitError("ace.fused_gate_up_swiglu requires %A, {ace.swiglu_bf16_out}, and {ace.weights_vnni2_0/1}");

  auto aTy = dyn_cast<MemRefType>(aArg.getType());
  auto outTy = dyn_cast<MemRefType>(outBf16.getType());
  auto w0Ty = dyn_cast<MemRefType>(w0.getType());
  auto w1Ty = dyn_cast<MemRefType>(w1.getType());
  if (!aTy || !outTy || !w0Ty || !w1Ty || !aTy.hasStaticShape() || !outTy.hasStaticShape() ||
      !w0Ty.hasStaticShape() || !w1Ty.hasStaticShape() ||
      !aTy.getElementType().isBF16() || !outTy.getElementType().isBF16() ||
      aTy.getRank() != 2 || outTy.getRank() != 2 || w0Ty.getRank() != 4 || w1Ty.getRank() != 4)
    return stage.emitError("ace.fused_gate_up_swiglu operand type/shape mismatch");

  const int64_t M = aTy.getDimSize(0);
  const int64_t K = aTy.getDimSize(1);
  const int64_t N = outTy.getDimSize(1);
  if (outTy.getDimSize(0) != M || (M % 16) != 0 || (N % 32) != 0 || (K % 32) != 0 ||
      w0Ty.getDimSize(0) != (N / 32) || w0Ty.getDimSize(1) != (K / 2) ||
      w0Ty.getDimSize(2) != 2 || w0Ty.getDimSize(3) != 32 || w1Ty != w0Ty)
    return stage.emitError("ace.fused_gate_up_swiglu requires 16-aligned M and 32-aligned N, K panel32 views");

  int32_t outNStride = static_cast<int32_t>(N);
  if (auto stAttr = stage->getAttrOfType<IntegerAttr>("ace.out_n_stride"))
    outNStride = static_cast<int32_t>(stAttr.getInt());

  Block &body = stage.getBody().front();
  SmallVector<Operation *> toErase;
  for (Operation &inner : body) {
    if (!isa<ace::YieldOp>(&inner))
      toErase.push_back(&inner);
  }

  OpBuilder b = OpBuilder::atBlockBegin(&body);
  Location loc = stage.getLoc();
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
  Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
  Value cM = b.create<arith::ConstantIndexOp>(loc, M);
  Value cN = b.create<arith::ConstantIndexOp>(loc, N);

  // Regime 3 (M >= 128, M % 64 == 0): Weight-Panel Stationary Multi-Tile L2 Reuse (Pillar 4)
  //   Outer N-strip (64 cols) -> K-block (512) -> Panel32 -> M-subtiles (64 rows each):
  //   mt=0 streams 32 KiB weight slice from DDR5; mt=1..mTiles-1 hit 100% in L1D/L2,
  //   cutting DDR5 weight reads by mTiles-fold while fusing SwiGLU->BF16 in 32 KiB L2 scratch!
  if (M >= 128 && (M % 64) == 0 && (K % 512) == 0) {
    const unsigned mTiles = static_cast<unsigned>(M / 64);
    const unsigned mbBlocks = 4u;
    const unsigned nbBlocks = 2u;
    const int64_t kBlk = 512;
    const int64_t kBlkPairs = kBlk / 2;
    const int64_t nBlk = (N >= 256) ? 256 : N; // 128x256x4x2=256KiB + aPacks(128KiB) + W(32KiB) = 416KiB < 512KiB L2
    const int64_t mainNEnd = (N / nBlk) * nBlk;
    const int64_t remN = N - mainNEnd;
    const int64_t aPackCols = enableAntiAliasPad ? 5 : 4;

    auto aPackTy = MemRefType::get({kBlkPairs, aPackCols, 32}, bf16Ty);
    SmallVector<Value> aPacks;
    for (unsigned mt = 0; mt < mTiles; ++mt) {
      auto ap = b.create<memref::AllocaOp>(loc, aPackTy);
      if (alignAPack)
        ap.setAlignmentAttr(b.getI64IntegerAttr(64));
      aPacks.push_back(ap);
    }
    auto blkTy = MemRefType::get({M, nBlk}, f32Ty);
    auto gBlk = b.create<memref::AllocaOp>(loc, blkTy);
    auto uBlk = b.create<memref::AllocaOp>(loc, blkTy);
    gBlk.setAlignmentAttr(b.getI64IntegerAttr(64));
    uBlk.setAlignmentAttr(b.getI64IntegerAttr(64));

    Value cK = b.create<arith::ConstantIndexOp>(loc, K);
    Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
    Value cKBlkPairs = b.create<arith::ConstantIndexOp>(loc, kBlkPairs);
    Value cNBlk = b.create<arith::ConstantIndexOp>(loc, nBlk);

    auto emitM128Strip = [&](OpBuilder &nbB, Value nStart, int64_t stripCols, Value curGBlk, Value curUBlk) {
      const unsigned panelsInStrip = static_cast<unsigned>(stripCols / 32);
      Value panelBase = nbB.create<arith::DivUIOp>(loc, nStart, c32);

      auto kbLoop = nbB.create<scf::ForOp>(loc, c0, cK, cKBlk);
      {
        OpBuilder kbB = OpBuilder::atBlockBegin(kbLoop.getBody());
        Value kBase = kbLoop.getInductionVar();
        Value kPairBase = kbB.create<arith::DivUIOp>(loc, kBase, c2);
        Value isFirst = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, c0);

        for (unsigned mt = 0; mt < mTiles; ++mt) {
          Value mBase = kbB.create<arith::ConstantIndexOp>(loc, static_cast<int64_t>(mt) * 64);
          if (enableTileTransposePack) {
            emitAceTileTransposePack(kbB, loc, aArg, aPacks[mt], mBase, kBase, mbBlocks, kBlk);
          } else {
            Value cMbCnt = kbB.create<arith::ConstantIndexOp>(loc, mbBlocks);
            auto paMb = kbB.create<scf::ForOp>(loc, c0, cMbCnt, c1);
            OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
            Value mbIdx = paMb.getInductionVar();
            Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
            auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
            OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
            Value mrIdx = paMr.getInductionVar();
            Value mIdx = pMrB.create<arith::AddIOp>(loc, mBase, pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx));
            Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
            Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
            auto paKp = pMrB.create<scf::ForOp>(loc, c0, cKBlkPairs, c1);
            OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
            Value kpIdx = paKp.getInductionVar();
            Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, pKpB.create<arith::MulIOp>(loc, kpIdx, c2));
            Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
            pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k0}),
                                         aPacks[mt], ValueRange{kpIdx, mbIdx, lane0});
            pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k1}),
                                         aPacks[mt], ValueRange{kpIdx, mbIdx, lane1});
          }
        }

        Value wInputs[2] = {w0, w1};
        Value blkBufs[2] = {curGBlk, curUBlk};
        for (unsigned way = 0; way < 2; ++way) {
          for (unsigned p = 0; p < panelsInStrip; ++p) {
            Value panel = (p == 0)
                              ? panelBase
                              : kbB.create<arith::AddIOp>(
                                    loc, panelBase, kbB.create<arith::ConstantIndexOp>(loc, p)).getResult();
            for (unsigned mt = 0; mt < mTiles; ++mt) {
              SmallVector<Value> zeroTiles;
              for (unsigned t = 0; t < 8; ++t)
                zeroTiles.push_back(kbB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));

              SmallVector<Type> tileResultTys(8, tileTy);
              auto reloadIf = kbB.create<scf::IfOp>(loc, tileResultTys, isFirst, /*withElseRegion=*/true);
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
                SmallVector<Value> reloaded;
                for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                  Value rLoc = lB.create<arith::AddIOp>(
                      loc, lB.create<arith::ConstantIndexOp>(loc, mt * 64 + mbi * 16), r);
                  for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                    Value cLoc = lB.create<arith::ConstantIndexOp>(loc, p * 32 + nbi * 16);
                    unsigned tidx = mbi * nbBlocks + nbi;
                    Value rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, blkBufs[way], ValueRange{rLoc, cLoc});
                    reloaded.push_back(lB.create<ace::TileMovRowInsertOp>(
                        loc, tileTy, i16Rows, i16ColBytes, loadLoop.getRegionIterArg(tidx), rowVec, r32));
                  }
                }
                lB.create<scf::YieldOp>(loc, reloaded);
                elseB.create<scf::YieldOp>(loc, loadLoop.getResults());
              }

              auto kLoop = kbB.create<scf::ForOp>(loc, c0, cKBlkPairs, c1, reloadIf.getResults());
              kLoop->setAttr("ace.k_reduction_loop", b.getUnitAttr());
              kLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
              kLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
              kLoop->setAttr("ace.k_pairs", b.getI64IntegerAttr(kBlkPairs));
              {
                OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
                Value kp = kLoop.getInductionVar();
                Value kpGlobal = kB.create<arith::AddIOp>(loc, kPairBase, kp);
                SmallVector<Value> aVecs;
                for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                  Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
                  auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, aPacks[mt], ValueRange{kp, mbC, c0});
                  ld->setAttr("ace.load_role", b.getStringAttr("A"));
                  ld->setAttr("ace.block_idx", b.getI32IntegerAttr(mbi));
                  aVecs.push_back(ld);
                }
                SmallVector<Value> wVecs;
                for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                  Value subCol = kB.create<arith::ConstantIndexOp>(loc, nbi);
                  auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, wInputs[way], ValueRange{panel, kpGlobal, subCol, c0});
                  ld->setAttr("ace.load_role", b.getStringAttr("W"));
                  ld->setAttr("ace.block_idx", b.getI32IntegerAttr(nbi));
                  wVecs.push_back(ld);
                }
                SmallVector<Value> accNext;
                for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                  for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                    unsigned tidx = mbi * nbBlocks + nbi;
                    accNext.push_back(kB.create<ace::Top2BF16PSOp>(
                        loc, tileTy, i16Rows, i16ColBytes, kLoop.getRegionIterArg(tidx), aVecs[mbi], wVecs[nbi]));
                  }
                }
                kB.create<scf::YieldOp>(loc, accNext);
              }

              auto rLoop = kbB.create<scf::ForOp>(loc, c0, c16, c1);
              {
                OpBuilder rB = OpBuilder::atBlockBegin(rLoop.getBody());
                Value r = rLoop.getInductionVar();
                Value r32 = rB.create<arith::IndexCastOp>(loc, i32Ty, r);
                for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                  Value rLoc = rB.create<arith::AddIOp>(
                      loc, rB.create<arith::ConstantIndexOp>(loc, mt * 64 + mbi * 16), r);
                  for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                    Value cLoc = rB.create<arith::ConstantIndexOp>(loc, p * 32 + nbi * 16);
                    unsigned tidx = mbi * nbBlocks + nbi;
                    Value rowVec = rB.create<ace::TileMovRowOp>(
                        loc, vec16F32Ty, i16Rows, i16ColBytes, kLoop.getResult(tidx), r32);
                    rB.create<vector::StoreOp>(loc, rowVec, blkBufs[way], ValueRange{rLoc, cLoc});
                  }
                }
              }
            }
          }
        }
      }
      nbB.create<ace::SwiGLUMicroTileOp>(
          loc, curGBlk, curUBlk, outBf16, c0, nStart,
          b.getI32IntegerAttr(outNStride),
          b.getI32IntegerAttr(static_cast<int32_t>(M)),
          b.getI32IntegerAttr(static_cast<int32_t>(stripCols)));
    };

    if (mainNEnd > 0) {
      Value cMainNEnd = b.create<arith::ConstantIndexOp>(loc, mainNEnd);
      auto nbLoop = b.create<scf::ForOp>(loc, c0, cMainNEnd, cNBlk);
      OpBuilder nbB = OpBuilder::atBlockBegin(nbLoop.getBody());
      emitM128Strip(nbB, nbLoop.getInductionVar(), nBlk, gBlk, uBlk);
    }
    if (remN > 0) {
      Value cMainNEnd = b.create<arith::ConstantIndexOp>(loc, mainNEnd);
      auto remBlkTy = MemRefType::get({M, remN}, f32Ty);
      auto gRem = b.create<memref::AllocaOp>(loc, remBlkTy);
      auto uRem = b.create<memref::AllocaOp>(loc, remBlkTy);
      gRem.setAlignmentAttr(b.getI64IntegerAttr(64));
      uRem.setAlignmentAttr(b.getI64IntegerAttr(64));
      emitM128Strip(b, cMainNEnd, remN, gRem, uRem);
    }

    const int64_t nStripes128 = (mainNEnd > 0 ? (mainNEnd / nBlk) : 0) + (remN > 0 ? 1 : 0);
    const int64_t kSplits128 = std::max<int64_t>(1, (K + kBlk - 1) / kBlk);
    const int64_t aPackCalls128 = nStripes128 * kSplits128 * 2;
    const int64_t aPackBytes128 = 2 * (kBlk / 2) * aPackCols * 32 * 2;
    const int64_t scratchBytes128 = 2 * 64 * nBlk * 4;
    stage->setAttr("ace.fused_swiglu_active", b.getBoolAttr(true));
    stage->setAttr("ace.weight_stationary_m", b.getBoolAttr(true));
    stage->setAttr("ace.sibling_ways", b.getI32IntegerAttr(2));
    stage->setAttr("ace.shape_m", b.getI64IntegerAttr(M));
    stage->setAttr("ace.shape_n", b.getI64IntegerAttr(2 * N));
    stage->setAttr("ace.out_cols", b.getI64IntegerAttr(N));
    stage->setAttr("ace.shape_k", b.getI64IntegerAttr(K));
    stage->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
    stage->setAttr("ace.n_block", b.getI64IntegerAttr(nBlk));
    stage->setAttr("ace.n_stripes", b.getI64IntegerAttr(nStripes128));
    stage->setAttr("ace.apack_calls", b.getI64IntegerAttr(aPackCalls128));
    stage->setAttr("ace.active_scratch_bytes", b.getI64IntegerAttr(scratchBytes128));
    stage->setAttr("ace.resident_reuse_bytes", b.getI64IntegerAttr(aPackBytes128 + scratchBytes128));
    stage->setAttr("ace.stream_panel_bytes", b.getI64IntegerAttr(32 * kBlk * 2));
    stage->setAttr("ace.streaming_weight_bytes", b.getI64IntegerAttr(2 * N * K * 2));
    stage->setAttr("ace.partial_sum_bytes", b.getI64IntegerAttr((kSplits128 - 1) * 2 * M * N * 4));
    stage->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
    stage->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
    stage->setAttr("ace.on_demand_pack", b.getBoolAttr(true));
    stage->setAttr("ace.tile_transpose_pack", b.getBoolAttr(enableTileTransposePack));
    stage->setAttr("ace.anti_alias_pad", b.getBoolAttr(enableAntiAliasPad));
    for (Operation *op : toErase)
      op->erase();
    return success();
  }

  // Regime 2 (M == 64): L2-Capacity-Bounded 64x128 Strip + K-Half Blocking (mb=4, nb=2)
  //   aPack = [896, 4, 32] = 224 KiB + gBlk/uBlk [64, nBlk<=128] (64 KiB) + W_way (112 KiB)
  //   = 432 KiB < 512 KiB 16-way L2! Zero aPack eviction EVEN under LRURP, W read 1.00x,
  //   and ZERO 1.16 MiB/core FP32 Gate/Up DDR5 spill!
  //   When Pillar 4 L2 streaming bypass (`ace.l2_streaming_bypass` + BRRIPRP) is enabled,
  //   streaming weights occupy only 1 RRPV=3 way (32 KiB), unlocking full-K 1-shot aPack
  //   (448 + 16 = 464 KiB = 14.5/16 ways) via Regime 1 below with ZERO repacks!
  bool forceHalfK = false;
  bool forceFullK = false;
  if (stage->hasAttr("ace.k_block")) {
    int64_t reqKBlk = stage->getAttrOfType<IntegerAttr>("ace.k_block").getInt();
    if (reqKBlk > 0 && reqKBlk < K)
      forceHalfK = true;
    else if (reqKBlk >= K)
      forceFullK = true;
  }
  if (M == 64 && (K % 64) == 0 && !forceFullK &&
      (forceHalfK || !stage->hasAttr("ace.l2_streaming_bypass"))) {
    const unsigned mbBlocks = 4u;
    const unsigned nbBlocks = 2u;
    const int64_t kBlk = ((K % 1792) == 0) ? 1792 : (K / 2);
    const int64_t kBlkPairs = kBlk / 2;
    const int64_t nBlk = (N >= 192) ? 192 : N; // 64x192x4x2 = 96 KiB + 224 + 112 = 432 KiB < 512 KiB L2
    const int64_t mainNEnd = (N / nBlk) * nBlk;
    const int64_t remN = N - mainNEnd;
    const int64_t aPackCols = 4; // 224 KiB = 7/16 ways of 512 KiB L2

    auto aPackTy = MemRefType::get({kBlkPairs, aPackCols, 32}, bf16Ty);
    auto aPackAlloc = b.create<memref::AllocaOp>(loc, aPackTy);
    if (alignAPack)
      aPackAlloc.setAlignmentAttr(b.getI64IntegerAttr(64));

    auto blkTy = MemRefType::get({64, nBlk}, f32Ty);
    auto gBlk = b.create<memref::AllocaOp>(loc, blkTy);
    auto uBlk = b.create<memref::AllocaOp>(loc, blkTy);
    gBlk.setAlignmentAttr(b.getI64IntegerAttr(64));
    uBlk.setAlignmentAttr(b.getI64IntegerAttr(64));

    Value cK = b.create<arith::ConstantIndexOp>(loc, K);
    Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
    Value cKBlkPairs = b.create<arith::ConstantIndexOp>(loc, kBlkPairs);
    Value cNBlk = b.create<arith::ConstantIndexOp>(loc, nBlk);

    auto emitM64Strip = [&](OpBuilder &nbB, Value nStart, int64_t stripCols, Value curGBlk, Value curUBlk) {
      const unsigned panelsInStrip = static_cast<unsigned>(stripCols / 32);
      Value panelBase = nbB.create<arith::DivUIOp>(loc, nStart, c32);

      auto kbLoop = nbB.create<scf::ForOp>(loc, c0, cK, cKBlk);
      {
        OpBuilder kbB = OpBuilder::atBlockBegin(kbLoop.getBody());
        Value kBase = kbLoop.getInductionVar();
        Value kPairBase = kbB.create<arith::DivUIOp>(loc, kBase, c2);
        Value isFirst = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, c0);

        if (enableTileTransposePack) {
          emitAceTileTransposePack(kbB, loc, aArg, aPackAlloc, c0, kBase, mbBlocks, kBlk);
        } else {
          Value cMbCnt = kbB.create<arith::ConstantIndexOp>(loc, mbBlocks);
          auto paMb = kbB.create<scf::ForOp>(loc, c0, cMbCnt, c1);
          OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
          Value mbIdx = paMb.getInductionVar();
          Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
          auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
          OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
          Value mrIdx = paMr.getInductionVar();
          Value mIdx = pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx);
          Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
          Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
          auto paKp = pMrB.create<scf::ForOp>(loc, c0, cKBlkPairs, c1);
          OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
          Value kpIdx = paKp.getInductionVar();
          Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, pKpB.create<arith::MulIOp>(loc, kpIdx, c2));
          Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
          pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k0}),
                                       aPackAlloc, ValueRange{kpIdx, mbIdx, lane0});
          pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k1}),
                                       aPackAlloc, ValueRange{kpIdx, mbIdx, lane1});
        }

        Value wInputs[2] = {w0, w1};
        Value blkBufs[2] = {curGBlk, curUBlk};
        for (unsigned p = 0; p < panelsInStrip; ++p) {
          Value panel = (p == 0)
                            ? panelBase
                            : kbB.create<arith::AddIOp>(
                                  loc, panelBase, kbB.create<arith::ConstantIndexOp>(loc, p)).getResult();
          for (unsigned way = 0; way < 2; ++way) {
            SmallVector<Value> zeroTiles;
            for (unsigned t = 0; t < 8; ++t)
              zeroTiles.push_back(kbB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));

            SmallVector<Type> tileResultTys(8, tileTy);
            auto reloadIf = kbB.create<scf::IfOp>(loc, tileResultTys, isFirst, /*withElseRegion=*/true);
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
              SmallVector<Value> reloaded;
              for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                Value rLoc = lB.create<arith::AddIOp>(
                    loc, lB.create<arith::ConstantIndexOp>(loc, mbi * 16), r);
                for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                  Value cLoc = lB.create<arith::ConstantIndexOp>(loc, p * 32 + nbi * 16);
                  unsigned tidx = mbi * nbBlocks + nbi;
                  Value rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, blkBufs[way], ValueRange{rLoc, cLoc});
                  reloaded.push_back(lB.create<ace::TileMovRowInsertOp>(
                      loc, tileTy, i16Rows, i16ColBytes, loadLoop.getRegionIterArg(tidx), rowVec, r32));
                }
              }
              lB.create<scf::YieldOp>(loc, reloaded);
              elseB.create<scf::YieldOp>(loc, loadLoop.getResults());
            }

            auto kLoop = kbB.create<scf::ForOp>(loc, c0, cKBlkPairs, c1, reloadIf.getResults());
            kLoop->setAttr("ace.k_reduction_loop", b.getUnitAttr());
            kLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
            kLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
            kLoop->setAttr("ace.k_pairs", b.getI64IntegerAttr(kBlkPairs));
            {
              OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
              Value kp = kLoop.getInductionVar();
              Value kpGlobal = kB.create<arith::AddIOp>(loc, kPairBase, kp);
              SmallVector<Value> aVecs;
              for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
                auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, aPackAlloc, ValueRange{kp, mbC, c0});
                ld->setAttr("ace.load_role", b.getStringAttr("A"));
                ld->setAttr("ace.block_idx", b.getI32IntegerAttr(mbi));
                aVecs.push_back(ld);
              }
              SmallVector<Value> wVecs;
              for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                Value subCol = kB.create<arith::ConstantIndexOp>(loc, nbi);
                auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, wInputs[way], ValueRange{panel, kpGlobal, subCol, c0});
                ld->setAttr("ace.load_role", b.getStringAttr("W"));
                ld->setAttr("ace.block_idx", b.getI32IntegerAttr(nbi));
                wVecs.push_back(ld);
              }
              SmallVector<Value> accNext;
              for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                  unsigned tidx = mbi * nbBlocks + nbi;
                  accNext.push_back(kB.create<ace::Top2BF16PSOp>(
                      loc, tileTy, i16Rows, i16ColBytes, kLoop.getRegionIterArg(tidx), aVecs[mbi], wVecs[nbi]));
                }
              }
              kB.create<scf::YieldOp>(loc, accNext);
            }

            auto rLoop = kbB.create<scf::ForOp>(loc, c0, c16, c1);
            {
              OpBuilder rB = OpBuilder::atBlockBegin(rLoop.getBody());
              Value r = rB.getInsertionBlock()->getArgument(0);
              Value r32 = rB.create<arith::IndexCastOp>(loc, i32Ty, r);
              for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
                Value rLoc = rB.create<arith::AddIOp>(
                    loc, rB.create<arith::ConstantIndexOp>(loc, mbi * 16), r);
                for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
                  Value cLoc = rB.create<arith::ConstantIndexOp>(loc, p * 32 + nbi * 16);
                  unsigned tidx = mbi * nbBlocks + nbi;
                  Value rowVec = rB.create<ace::TileMovRowOp>(
                      loc, vec16F32Ty, i16Rows, i16ColBytes, kLoop.getResult(tidx), r32);
                  rB.create<vector::StoreOp>(loc, rowVec, blkBufs[way], ValueRange{rLoc, cLoc});
                }
              }
            }
          }
        }
      }
      nbB.create<ace::SwiGLUMicroTileOp>(
          loc, curGBlk, curUBlk, outBf16, c0, nStart,
          b.getI32IntegerAttr(outNStride),
          b.getI32IntegerAttr(64),
          b.getI32IntegerAttr(static_cast<int32_t>(stripCols)));
    };

    if (mainNEnd > 0) {
      Value cMainNEnd = b.create<arith::ConstantIndexOp>(loc, mainNEnd);
      auto nbLoop = b.create<scf::ForOp>(loc, c0, cMainNEnd, cNBlk);
      OpBuilder nbB = OpBuilder::atBlockBegin(nbLoop.getBody());
      emitM64Strip(nbB, nbLoop.getInductionVar(), nBlk, gBlk, uBlk);
    }
    if (remN > 0) {
      Value cMainNEnd = b.create<arith::ConstantIndexOp>(loc, mainNEnd);
      auto remBlkTy = MemRefType::get({64, remN}, f32Ty);
      auto gRem = b.create<memref::AllocaOp>(loc, remBlkTy);
      auto uRem = b.create<memref::AllocaOp>(loc, remBlkTy);
      gRem.setAlignmentAttr(b.getI64IntegerAttr(64));
      uRem.setAlignmentAttr(b.getI64IntegerAttr(64));
      emitM64Strip(b, cMainNEnd, remN, gRem, uRem);
    }

    const int64_t nStripes64 = (mainNEnd > 0 ? (mainNEnd / nBlk) : 0) + (remN > 0 ? 1 : 0);
    const int64_t kSplits64 = K / kBlk;
    const int64_t aPackCalls64 = nStripes64 * kSplits64;
    const int64_t aPackBytes64 = (kBlk / 2) * aPackCols * 32 * 2;
    const int64_t scratchBytes64 = 2 * 64 * nBlk * 4;
    const int64_t packMov64 = aPackCalls64 * (M / 16) * (kBlk / 32) * 33;
    const int64_t tileMov64 = 2 * (M / 16) * (N / 16) * (17 + (kSplits64 - 1) * 33);
    stage->setAttr("ace.fused_swiglu_active", b.getBoolAttr(true));
    stage->setAttr("ace.sibling_ways", b.getI32IntegerAttr(2));
    stage->setAttr("ace.shape_m", b.getI64IntegerAttr(M));
    stage->setAttr("ace.shape_n", b.getI64IntegerAttr(2 * N));
    stage->setAttr("ace.out_cols", b.getI64IntegerAttr(N));
    stage->setAttr("ace.shape_k", b.getI64IntegerAttr(K));
    stage->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
    stage->setAttr("ace.n_block", b.getI64IntegerAttr(nBlk));
    stage->setAttr("ace.n_stripes", b.getI64IntegerAttr(nStripes64));
    stage->setAttr("ace.apack_calls", b.getI64IntegerAttr(aPackCalls64));
    stage->setAttr("ace.active_scratch_bytes", b.getI64IntegerAttr(scratchBytes64));
    stage->setAttr("ace.resident_reuse_bytes", b.getI64IntegerAttr(aPackBytes64 + scratchBytes64));
    stage->setAttr("ace.stream_panel_bytes", b.getI64IntegerAttr(32 * kBlk * 2));
    stage->setAttr("ace.streaming_weight_bytes", b.getI64IntegerAttr(2 * N * K * 2));
    stage->setAttr("ace.partial_sum_bytes", b.getI64IntegerAttr((kSplits64 - 1) * 2 * M * N * 4));
    stage->setAttr("ace.est_matrix_mov", b.getI64IntegerAttr(packMov64 + tileMov64));
    stage->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
    stage->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
    stage->setAttr("ace.on_demand_pack", b.getBoolAttr(true));
    stage->setAttr("ace.tile_transpose_pack", b.getBoolAttr(enableTileTransposePack));
    stage->setAttr("ace.anti_alias_pad", b.getBoolAttr(false));
    for (Operation *op : toErase)
      op->erase();
    return success();
  }

  // Regime 1 (M <= 32): Sequential-in-L1D Panel32 Microtile (mb = M/16, nb = 2)
  //   - M == 16: aPack (112 KiB) + W_way (224 KiB) = 336 KiB < 512 KiB L2, AND numTiles=2
  //     unlocks --k-accum-split (4 independent TMM chains hiding opLat=8 RAW stalls)!
  //   - M == 32: aPack (224 KiB, 7/16 ways) + W_way (224 KiB) = 448 KiB < 512 KiB L2
  //     (zero aPack eviction even under LRURP, 0 B FP32 Gate/Up DDR5 spill)!
  const unsigned mbBlocks = static_cast<unsigned>(M / 16);
  const unsigned nbBlocks = 2u;
  const int64_t mSub = M;
  const int64_t nStep = 32;
  const int64_t kPairs = K / 2;
  const unsigned tilesPerWay = mbBlocks * nbBlocks;
  const int64_t aPackCols = static_cast<int64_t>(mbBlocks); // <=224 KiB (<=7/16 ways of 512 KiB L2)

  auto aPackTy = MemRefType::get({kPairs, aPackCols, 32}, bf16Ty);
  auto aPackAlloc = b.create<memref::AllocaOp>(loc, aPackTy);
  if (alignAPack)
    aPackAlloc.setAlignmentAttr(b.getI64IntegerAttr(64));

  auto microTy = MemRefType::get({mSub, nStep}, f32Ty);
  auto gMicro = b.create<memref::AllocaOp>(loc, microTy);
  auto uMicro = b.create<memref::AllocaOp>(loc, microTy);
  gMicro.setAlignmentAttr(b.getI64IntegerAttr(64));
  uMicro.setAlignmentAttr(b.getI64IntegerAttr(64));

  Value cKPairs = b.create<arith::ConstantIndexOp>(loc, kPairs);
  if (enableTileTransposePack) {
    emitAceTileTransposePack(b, loc, aArg, aPackAlloc, c0, c0, mbBlocks, K);
  } else {
    Value cMbCnt = b.create<arith::ConstantIndexOp>(loc, mbBlocks);
    auto paMb = b.create<scf::ForOp>(loc, c0, cMbCnt, c1);
    OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
    Value mbIdx = paMb.getInductionVar();
    Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
    auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
    OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
    Value mrIdx = paMr.getInductionVar();
    Value mIdx = pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx);
    Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
    Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
    auto paKp = pMrB.create<scf::ForOp>(loc, c0, cKPairs, c1);
    OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
    Value kpIdx = paKp.getInductionVar();
    Value k0 = pKpB.create<arith::MulIOp>(loc, kpIdx, c2);
    Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
    pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k0}),
                                 aPackAlloc, ValueRange{kpIdx, mbIdx, lane0});
    pKpB.create<memref::StoreOp>(loc, pKpB.create<memref::LoadOp>(loc, aArg, ValueRange{mIdx, k1}),
                                 aPackAlloc, ValueRange{kpIdx, mbIdx, lane1});
  }

  auto npLoop = b.create<scf::ForOp>(loc, c0, cN, c32);
  OpBuilder npB = OpBuilder::atBlockBegin(npLoop.getBody());
  Value nBase = npLoop.getInductionVar();
  Value panel = npB.create<arith::DivUIOp>(loc, nBase, c32);

  Value wInputs[2] = {w0, w1};
  Value microBufs[2] = {gMicro, uMicro};
  for (unsigned way = 0; way < 2; ++way) {
    SmallVector<Value> zeroTiles;
    zeroTiles.reserve(tilesPerWay);
    for (unsigned t = 0; t < tilesPerWay; ++t)
      zeroTiles.push_back(npB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));

    auto kLoop = npB.create<scf::ForOp>(loc, c0, cKPairs, c1, zeroTiles);
    kLoop->setAttr("ace.k_reduction_loop", b.getUnitAttr());
    kLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
    kLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
    kLoop->setAttr("ace.k_pairs", b.getI64IntegerAttr(kPairs));
    {
      OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
      Value kp = kB.getInsertionBlock()->getArgument(0);
      SmallVector<Value> aVecs;
      for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
        Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
        auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, aPackAlloc, ValueRange{kp, mbC, c0});
        ld->setAttr("ace.load_role", b.getStringAttr("A"));
        ld->setAttr("ace.block_idx", b.getI32IntegerAttr(mbi));
        aVecs.push_back(ld);
      }
      SmallVector<Value> wVecs;
      for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
        Value subCol = kB.create<arith::ConstantIndexOp>(loc, nbi);
        auto ld = kB.create<vector::LoadOp>(loc, vec32Bf16Ty, wInputs[way], ValueRange{panel, kp, subCol, c0});
        ld->setAttr("ace.load_role", b.getStringAttr("W"));
        ld->setAttr("ace.block_idx", b.getI32IntegerAttr(nbi));
        wVecs.push_back(ld);
      }
      SmallVector<Value> accNext;
      for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
        for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
          unsigned tidx = mbi * nbBlocks + nbi;
          accNext.push_back(kB.create<ace::Top2BF16PSOp>(
              loc, tileTy, i16Rows, i16ColBytes, kLoop.getRegionIterArg(tidx), aVecs[mbi], wVecs[nbi]));
        }
      }
      kB.create<scf::YieldOp>(loc, accNext);
    }

    auto rLoop = npB.create<scf::ForOp>(loc, c0, c16, c1);
    {
      OpBuilder rB = OpBuilder::atBlockBegin(rLoop.getBody());
      Value r = rB.getInsertionBlock()->getArgument(0);
      Value r32 = rB.create<arith::IndexCastOp>(loc, i32Ty, r);
      for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
        Value rLoc = rB.create<arith::AddIOp>(
            loc, rB.create<arith::ConstantIndexOp>(loc, mbi * 16), r);
        for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
          Value cLoc = rB.create<arith::ConstantIndexOp>(loc, nbi * 16);
          unsigned tidx = mbi * nbBlocks + nbi;
          Value rowVec = rB.create<ace::TileMovRowOp>(
              loc, vec16F32Ty, i16Rows, i16ColBytes, kLoop.getResult(tidx), r32);
          rB.create<vector::StoreOp>(loc, rowVec, microBufs[way], ValueRange{rLoc, cLoc});
        }
      }
    }
  }
  npB.create<ace::SwiGLUMicroTileOp>(
      loc, gMicro, uMicro, outBf16, c0, nBase,
      b.getI32IntegerAttr(outNStride),
      b.getI32IntegerAttr(static_cast<int32_t>(mSub)),
      b.getI32IntegerAttr(32));

  const int64_t aPackBytesFull = (K / 2) * aPackCols * 32 * 2;
  const int64_t scratchBytesFull = 2 * mSub * nStep * 4;
  const int64_t packMovFull = 1 * (M / 16) * (K / 32) * 33;
  const int64_t tileMovFull = 2 * (M / 16) * (N / 16) * 17;
  stage->setAttr("ace.fused_swiglu_active", b.getBoolAttr(true));
  stage->setAttr("ace.sibling_ways", b.getI32IntegerAttr(2));
  stage->setAttr("ace.shape_m", b.getI64IntegerAttr(M));
  stage->setAttr("ace.shape_n", b.getI64IntegerAttr(2 * N));
  stage->setAttr("ace.out_cols", b.getI64IntegerAttr(N));
  stage->setAttr("ace.shape_k", b.getI64IntegerAttr(K));
  stage->setAttr("ace.k_block", b.getI64IntegerAttr(K));
  stage->setAttr("ace.n_block", b.getI64IntegerAttr(nStep));
  stage->setAttr("ace.n_stripes", b.getI64IntegerAttr(1));
  stage->setAttr("ace.apack_calls", b.getI64IntegerAttr(1));
  stage->setAttr("ace.active_scratch_bytes", b.getI64IntegerAttr(scratchBytesFull));
  stage->setAttr("ace.resident_reuse_bytes", b.getI64IntegerAttr(aPackBytesFull + scratchBytesFull));
  stage->setAttr("ace.stream_panel_bytes", b.getI64IntegerAttr(32 * K * 2));
  stage->setAttr("ace.streaming_weight_bytes", b.getI64IntegerAttr(2 * N * K * 2));
  stage->setAttr("ace.partial_sum_bytes", b.getI64IntegerAttr(0));
  stage->setAttr("ace.est_matrix_mov", b.getI64IntegerAttr(packMovFull + tileMovFull));
  stage->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
  stage->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
  stage->setAttr("ace.on_demand_pack", b.getBoolAttr(true));
  stage->setAttr("ace.tile_transpose_pack", b.getBoolAttr(enableTileTransposePack));
  stage->setAttr("ace.anti_alias_pad", b.getBoolAttr(false));

  for (Operation *op : toErase)
    op->erase();
  return success();
}

// ============================================================================
// Pass 2: ACEPrefillTileBlockingPass
//   - Lowers BF16->FP32 Prefill linalg.matmul into an executable 8-tile (T0..T7)
//     L2 K-blocked ACE outer-product loop nest
//   - ACE hardware TILEMOVCOL+TILEMOVROW 16x16 transpose on-demand VNNI-2 packing
//   - Cache-set anti-aliasing scratchpad padding & snake N-panel traversal
//   - Optional pre-packed VNNI-2 weight stream ({ace.weights_vnni2}) and
//     in-tile Bias/Residual pre-seeding via TILEMOVROW insert
// ============================================================================
struct ACEPrefillTileBlockingPass
    : public impl::ACEPrefillTileBlockingBase<ACEPrefillTileBlockingPass> {
  using impl::ACEPrefillTileBlockingBase<
      ACEPrefillTileBlockingPass>::ACEPrefillTileBlockingBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // Zero-spill simultaneous 8-TMM Gate+Up -> SwiGLU -> BF16 stages
    SmallVector<ace::HeteroStageOp> swigluStages;
    func.walk([&](ace::HeteroStageOp stg) {
      if (stg->hasAttr("ace.fused_gate_up_swiglu"))
        swigluStages.push_back(stg);
    });
    for (ace::HeteroStageOp stg : swigluStages) {
      if (failed(lowerFusedGateUpSwigluStage(
              func, stg, enableTileTransposePack, alignAPack, enableAntiAliasPad))) {
        signalPassFailure();
        return;
      }
    }

    // First lower any multi-matmul sibling shared-aPack stages (`Q+K+V`, `Gate+Up`).
    SmallVector<ace::HeteroStageOp> siblingStages;
    func.walk([&](ace::HeteroStageOp stg) {
      if (stg->hasAttr("ace.sibling_pack_group"))
        siblingStages.push_back(stg);
    });
    for (ace::HeteroStageOp stg : siblingStages) {
      if (failed(lowerSiblingSharedPackStage(
              func, stg, tileMBlocks, tileNBlocks, maxTiles, kBlock,
              enableOnDemandPack, enableTileTransposePack, alignAPack,
              enableAntiAliasPad, enableSnakeOrder, enableBiasResPreseed))) {
        signalPassFailure();
        return;
      }
    }

    // Optional compiler-managed fusion / pre-packed weight operands on function boundary
    Value wVnniArg = findTaggedFuncArg(func, "ace.weights_vnni2");
    Value biasArg = enableBiasResPreseed ? findTaggedFuncArg(func, "ace.bias") : Value();
    Value residualArg = enableBiasResPreseed ? findTaggedFuncArg(func, "ace.residual") : Value();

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

      const bool isKvProj = op->hasAttr("ace.kv_proj");
      const bool hasReluEpilogue = op->hasAttr("ace.relu_epilogue");
      const bool hasBf16Out = op->hasAttr("ace.bf16_out") ||
                              static_cast<bool>(findTaggedFuncArg(func, "ace.bf16_out"));
      const bool hasFusedFinalEpilogue = isKvProj || hasReluEpilogue || hasBf16Out;
      const int32_t layerId = op->hasAttr("ace.layer_id")
                                  ? static_cast<int32_t>(
                                        op->getAttrOfType<IntegerAttr>("ace.layer_id").getInt())
                                  : 0;

      int64_t kBlk = static_cast<int64_t>(kBlock);
      if (auto aKb = op->getAttrOfType<IntegerAttr>("ace.k_block"))
        kBlk = aKb.getInt();
      if (kBlk <= 0 || kBlk > s.K || (kBlk % 2) != 0)
        kBlk = s.K;
      if (hasFusedFinalEpilogue && (s.K % kBlk) != 0)
        kBlk = s.K;
      const int64_t kMainEnd = (s.K / kBlk) * kBlk;
      const int64_t kTail = s.K - kMainEnd;

      // panel32 is an ABI shared with PIM, not a limit on the ACE microtile.
      // Group only whole adjacent panels. Keep the original view (including
      // the full-K stride of O/Down shards) and never read B_unused.
      const bool groupPanels = op->hasAttr("ace.group_panel32");
      const unsigned panelBlocks = groupPanels ? 2u : nbBlocks;
      const int64_t panelWidth = 16 * static_cast<int64_t>(panelBlocks);
      bool usePrepackedW = false;
      if (wVnniArg) {
        if (auto wvTy = dyn_cast<MemRefType>(wVnniArg.getType())) {
          if (wvTy.hasStaticShape() && wvTy.getRank() == 4 &&
              wvTy.getElementType().isBF16() &&
              wvTy.getDimSize(0) == (s.N / panelWidth) &&
              wvTy.getDimSize(1) == (s.K / 2) &&
              wvTy.getDimSize(2) == static_cast<int64_t>(panelBlocks) &&
              wvTy.getDimSize(3) == 32) {
            usePrepackedW = true;
          }
        }
      }

      if (groupPanels) {
        if (!usePrepackedW || s.N % 32 || mbBlocks * 2 > maxTiles ||
            mbBlocks * 2 > 8) {
          op->emitError("ace.group_panel32 needs a complete panel32 weight view and enough accumulator tiles");
          signalPassFailure();
          return;
        }
        // The tensor path uses 1, 2 or 4 panels. An odd panel count
        // naturally falls back to the original 32-column kernel.
        for (unsigned width : {8u, 4u, 2u}) {
          if (mbBlocks * width <= maxTiles && mbBlocks * width <= 8 &&
              s.N % (16 * width) == 0) {
            nbBlocks = width;
            nTile = 16 * width;
            break;
          }
        }
      }

      bool hasBias = false;
      if (biasArg) {
        if (auto bt = dyn_cast<MemRefType>(biasArg.getType()))
          hasBias = bt.hasStaticShape() && bt.getRank() == 1 &&
                    bt.getElementType().isF32() && bt.getDimSize(0) == s.N;
      }
      bool hasResidual = false;
      if (residualArg) {
        if (auto rt = dyn_cast<MemRefType>(residualArg.getType()))
          hasResidual = rt.hasStaticShape() && rt.getRank() == 2 &&
                        rt.getElementType().isF32() &&
                        rt.getDimSize(0) == s.M && rt.getDimSize(1) == s.N;
      }

      const int64_t kPairsMax = kBlk / 2;
      const int64_t numTiles = static_cast<int64_t>(mbBlocks * nbBlocks);
      const bool useSnake = enableSnakeOrder && (kBlk < s.K) && ((s.N / nTile) > 1);

      // Outer N strips bound the partial-C span but repeat the A transpose.
      // The static working set alone cannot establish cache residency.
      int64_t nBlk = static_cast<int64_t>(nBlock);
      if (auto aNbBlk = op->getAttrOfType<IntegerAttr>("ace.n_block"))
        nBlk = aNbBlk.getInt();
      if (nBlk > 0)
        nBlk = std::max<int64_t>(nTile, (nBlk / nTile) * nTile);
      const bool useNBlock = usePrepackedW && !hasFusedFinalEpilogue &&
                             (kBlk < s.K) && (nBlk > 0) && (s.N > nBlk);

      // Padding adds a 64-byte slot to the K-pair stride. Odd strides have
      // full period under modulo indexing. Actual line touches also depend
      // on base alignment, live slots, K and the cache's indexing function.
      // Per-op `ace.anti_alias_pad` overrides the pass flag (e.g. false for mbBlocks==1,
      // which is already odd=1; legacy builds omit the op attr to preserve exact IR hashes).
      auto padAttr = op->getAttrOfType<BoolAttr>("ace.anti_alias_pad");
      if (op->hasAttr("ace.anti_alias_pad") && !padAttr) {
        op->emitError("ace.anti_alias_pad must be boolean");
        signalPassFailure();
        return;
      }
      const bool opAntiAliasPad = padAttr ? padAttr.getValue() : static_cast<bool>(enableAntiAliasPad);
      const int64_t aPackCols =
          (opAntiAliasPad && isPowerOfTwo(mbBlocks))
              ? static_cast<int64_t>(mbBlocks + 1)
              : static_cast<int64_t>(mbBlocks);
      const int64_t wPackCols =
          (opAntiAliasPad && isPowerOfTwo(nbBlocks))
              ? static_cast<int64_t>(nbBlocks + 1)
              : static_cast<int64_t>(nbBlocks);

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
      Value cMTile = b.create<arith::ConstantIndexOp>(loc, mTile);
      Value cNTile = b.create<arith::ConstantIndexOp>(loc, nTile);
      Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
      Value cKMainEnd = b.create<arith::ConstantIndexOp>(loc, kMainEnd);
      Value cKLastMain = b.create<arith::ConstantIndexOp>(loc, kMainEnd - kBlk);
      Value cMbCnt = b.create<arith::ConstantIndexOp>(loc, mbBlocks);
      Value cNbCnt = b.create<arith::ConstantIndexOp>(loc, nbBlocks);

      const bool useWeightStationaryM =
          op->hasAttr("ace.weight_stationary_m") && usePrepackedW &&
          !hasFusedFinalEpilogue && (s.M > mTile) && ((s.M % mTile) == 0);
      const unsigned wsMTiles = useWeightStationaryM
                                    ? static_cast<unsigned>(s.M / mTile)
                                    : 1u;

      // Preserve the unaligned ABI default for reproduction. Alignment
      // only constrains the local stack buffer and leaves panel32 untouched.
      auto aPackTy = MemRefType::get({kPairsMax, aPackCols, 32}, bf16Ty);
      SmallVector<Value> aPacks;
      aPacks.reserve(wsMTiles);
      for (unsigned mt = 0; mt < wsMTiles; ++mt) {
        auto ap = b.create<memref::AllocaOp>(loc, aPackTy);
        if (alignAPack)
          ap.setAlignmentAttr(b.getI64IntegerAttr(64));
        aPacks.push_back(ap);
      }
      Value wPack;
      if (!usePrepackedW) {
        auto wPackTy = MemRefType::get({kPairsMax, wPackCols, 32}, bf16Ty);
        wPack = b.create<memref::AllocaOp>(loc, wPackTy);
      }

      // Loop 1: mp over M in steps of mTile (omitted when weight-stationary M reuses W inside npLoop)
      Value outerMBase;
      OpBuilder mbB = b;
      if (!useWeightStationaryM) {
        auto mpLoop = b.create<scf::ForOp>(loc, c0, cM, cMTile);
        mbB = OpBuilder::atBlockBegin(mpLoop.getBody());
        outerMBase = mpLoop.getInductionVar();
      }

      // Optional Loop 1.5: nb over N in steps of nBlk (L2-resident output-stationary C blocking)
      Value nStartVal = c0;
      Value nEndVal = cN;
      OpBuilder outerKB = mbB;
      if (useNBlock) {
        Value cNBlk = mbB.create<arith::ConstantIndexOp>(loc, nBlk);
        auto nbLoop = mbB.create<scf::ForOp>(loc, c0, cN, cNBlk);
        outerKB = OpBuilder::atBlockBegin(nbLoop.getBody());
        nStartVal = nbLoop.getInductionVar();
        Value nbEndRaw = outerKB.create<arith::AddIOp>(loc, nStartVal, cNBlk);
        nEndVal = outerKB.create<arith::MinUIOp>(loc, nbEndRaw, cN);
      }

      auto emitKBlock = [&](OpBuilder &kbB, Value kBase, int64_t thisKBlk,
                            Value isFirst, Value isLast, Value isOdd) {
        const int64_t thisKPairs = thisKBlk / 2;
        const bool thisTilePack = enableTileTransposePack && ((thisKBlk % 32) == 0);
        Value cThisKPairs = kbB.create<arith::ConstantIndexOp>(loc, thisKPairs);
        Value kPairBase = kbB.create<arith::DivUIOp>(loc, kBase, c2);

        // Fine-grained on-demand A-slice packing into L2-hot aPacks[0..wsMTiles-1]:
        for (unsigned mt = 0; mt < wsMTiles; ++mt) {
          Value packMBase = useWeightStationaryM
                                ? kbB.create<arith::ConstantIndexOp>(
                                      loc, static_cast<int64_t>(mt) * mTile).getResult()
                                : outerMBase;
          Value curAPack = aPacks[mt];
          if (thisTilePack) {
            emitAceTileTransposePack(kbB, loc, s.lhs, curAPack, packMBase, kBase, mbBlocks, thisKBlk);
          } else {
            auto paMb = kbB.create<scf::ForOp>(loc, c0, cMbCnt, c1);
            OpBuilder pB = OpBuilder::atBlockBegin(paMb.getBody());
            Value mbIdx = paMb.getInductionVar();
            Value mbRowOff = pB.create<arith::MulIOp>(loc, mbIdx, c16);
            auto paMr = pB.create<scf::ForOp>(loc, c0, c16, c1);
            OpBuilder pMrB = OpBuilder::atBlockBegin(paMr.getBody());
            Value mrIdx = paMr.getInductionVar();
            Value rowOff = pMrB.create<arith::AddIOp>(loc, mbRowOff, mrIdx);
            Value mIdx = pMrB.create<arith::AddIOp>(loc, packMBase, rowOff);
            Value lane0 = pMrB.create<arith::MulIOp>(loc, mrIdx, c2);
            Value lane1 = pMrB.create<arith::AddIOp>(loc, lane0, c1);
            auto paKp = pMrB.create<scf::ForOp>(loc, c0, cThisKPairs, c1);
            OpBuilder pKpB = OpBuilder::atBlockBegin(paKp.getBody());
            Value kpIdx = paKp.getInductionVar();
            Value kRel0 = pKpB.create<arith::MulIOp>(loc, kpIdx, c2);
            Value k0 = pKpB.create<arith::AddIOp>(loc, kBase, kRel0);
            Value k1 = pKpB.create<arith::AddIOp>(loc, k0, c1);
            Value v0 = pKpB.create<memref::LoadOp>(loc, s.lhs, ValueRange{mIdx, k0});
            Value v1 = pKpB.create<memref::LoadOp>(loc, s.lhs, ValueRange{mIdx, k1});
            pKpB.create<memref::StoreOp>(loc, v0, curAPack, ValueRange{kpIdx, mbIdx, lane0});
            pKpB.create<memref::StoreOp>(loc, v1, curAPack, ValueRange{kpIdx, mbIdx, lane1});
          }
        }

        // Loop 3: np over [nStartVal, nEndVal) in steps of nTile
        auto npLoop = kbB.create<scf::ForOp>(loc, nStartVal, nEndVal, cNTile);
        if (useSnake && !useNBlock) {
          npLoop->setAttr("ace.snake_order", b.getUnitAttr());
          npLoop->setAttr("ace.n_last_start", b.getI64IntegerAttr(s.N - nTile));
          npLoop->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
        }
        OpBuilder npB = OpBuilder::atBlockBegin(npLoop.getBody());
        Value npRaw = npLoop.getInductionVar();
        Value nBase = npRaw;
        if (useSnake) {
          Value nLastInBlk = npB.create<arith::SubIOp>(loc, nEndVal, cNTile);
          Value nRevSum = npB.create<arith::AddIOp>(loc, nLastInBlk, nStartVal);
          Value nRev = npB.create<arith::SubIOp>(loc, nRevSum, npRaw);
          nBase = npB.create<arith::SelectOp>(loc, isOdd, nRev, npRaw);
        }
        Value panelStep = cNTile;
        if (panelWidth != nTile)
          panelStep = npB.create<arith::ConstantIndexOp>(loc, panelWidth);
        Value npIdx = npB.create<arith::DivUIOp>(loc, nBase, panelStep);
        SmallVector<Value> panels{npIdx};
        for (unsigned i = 1; i < nbBlocks / panelBlocks; ++i)
          panels.push_back(npB.create<arith::AddIOp>(
              loc, npIdx, npB.create<arith::ConstantIndexOp>(loc, i)));

        if (!usePrepackedW) {
          if (thisTilePack && s.transposeB) {
            emitAceTileTransposePack(npB, loc, s.rhs, wPack, nBase, kBase, nbBlocks, thisKBlk);
          } else {
            auto pwNb = npB.create<scf::ForOp>(loc, c0, cNbCnt, c1);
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
            auto pwKp = pNrB.create<scf::ForOp>(loc, c0, cThisKPairs, c1);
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
        }

        for (unsigned mt = 0; mt < wsMTiles; ++mt) {
          Value mBase = useWeightStationaryM
                            ? npB.create<arith::ConstantIndexOp>(
                                  loc, static_cast<int64_t>(mt) * mTile).getResult()
                            : outerMBase;
          Value aPack = aPacks[mt];

        SmallVector<Value> zeroTiles;
        zeroTiles.reserve(numTiles);
        for (int64_t t = 0; t < numTiles; ++t) {
          zeroTiles.push_back(
              npB.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));
        }

        auto emitTilePreload = [&](OpBuilder &pb, ValueRange seedTiles,
                                   bool loadBiasRes) -> SmallVector<Value> {
          auto loadLoop = pb.create<scf::ForOp>(loc, c0, c16, c1, seedTiles);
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
              Value rowVec;
              if (loadBiasRes) {
                if (hasResidual && hasBias) {
                  Value resV = lB.create<vector::LoadOp>(loc, vec16F32Ty, residualArg, ValueRange{rowM, colN});
                  Value biasV = lB.create<vector::LoadOp>(loc, vec16F32Ty, biasArg, ValueRange{colN});
                  rowVec = lB.create<arith::AddFOp>(loc, resV, biasV);
                } else if (hasResidual) {
                  rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, residualArg, ValueRange{rowM, colN});
                } else {
                  rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, biasArg, ValueRange{colN});
                }
              } else {
                rowVec = lB.create<vector::LoadOp>(loc, vec16F32Ty, s.out, ValueRange{rowM, colN});
              }
              Value upd = lB.create<ace::TileMovRowInsertOp>(
                  loc, tileTy, i16Rows, i16ColBytes,
                  loadLoop.getRegionIterArg(tidx), rowVec, r32);
              nextTiles.push_back(upd);
            }
          }
          lB.create<scf::YieldOp>(loc, nextTiles);
          return SmallVector<Value>(loadLoop.getResults().begin(), loadLoop.getResults().end());
        };

        SmallVector<Value> initTiles;
        if (thisKBlk < s.K) {
          if (!isFirst) {
            // Tail block: always strictly reload partial C (kMainEnd > 0)
            initTiles = emitTilePreload(npB, zeroTiles, /*loadBiasRes=*/false);
          } else {
            SmallVector<Type> tileResultTys(numTiles, tileTy);
            auto reloadIf = npB.create<scf::IfOp>(loc, tileResultTys, isFirst, /*withElseRegion=*/true);
            {
              OpBuilder thenB = reloadIf.getThenBodyBuilder();
              if (hasBias || hasResidual) {
                auto preSeeded = emitTilePreload(thenB, zeroTiles, /*loadBiasRes=*/true);
                thenB.create<scf::YieldOp>(loc, preSeeded);
              } else {
                thenB.create<scf::YieldOp>(loc, zeroTiles);
              }
            }
            {
              OpBuilder elseB = reloadIf.getElseBodyBuilder();
              auto reloaded = emitTilePreload(elseB, zeroTiles, /*loadBiasRes=*/false);
              elseB.create<scf::YieldOp>(loc, reloaded);
            }
            initTiles.assign(reloadIf.getResults().begin(), reloadIf.getResults().end());
          }
        } else if (hasBias || hasResidual) {
          initTiles = emitTilePreload(npB, zeroTiles, /*loadBiasRes=*/true);
        } else {
          initTiles = zeroTiles;
        }

        auto kLoop = npB.create<scf::ForOp>(loc, c0, cThisKPairs, c1, initTiles);
        kLoop->setAttr("ace.k_reduction_loop", b.getUnitAttr());
        kLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
        kLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
        kLoop->setAttr("ace.k_pairs", b.getI64IntegerAttr(thisKPairs));
        {
          OpBuilder kB = OpBuilder::atBlockBegin(kLoop.getBody());
          Value kp = kLoop.getInductionVar();

          SmallVector<Value> aVecs;
          aVecs.reserve(mbBlocks);
          for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
            Value mbC = kB.create<arith::ConstantIndexOp>(loc, mbi);
            auto ld = kB.create<vector::LoadOp>(
                loc, vec32Bf16Ty, aPack, ValueRange{kp, mbC, c0});
            ld->setAttr("ace.load_role", b.getStringAttr("A"));
            ld->setAttr("ace.block_idx", b.getI32IntegerAttr(mbi));
            aVecs.push_back(ld);
          }

          SmallVector<Value> wVecs;
          wVecs.reserve(nbBlocks);
          for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
            Value nbC = kB.create<arith::ConstantIndexOp>(loc, nbi % panelBlocks);
            vector::LoadOp ld;
            if (usePrepackedW) {
              Value kpGlobal = kB.create<arith::AddIOp>(loc, kPairBase, kp);
              ld = kB.create<vector::LoadOp>(
                  loc, vec32Bf16Ty, wVnniArg,
                  ValueRange{panels[nbi / panelBlocks], kpGlobal, nbC, c0});
            } else {
              ld = kB.create<vector::LoadOp>(
                  loc, vec32Bf16Ty, wPack, ValueRange{kp, nbC, c0});
            }
            ld->setAttr("ace.load_role", b.getStringAttr("W"));
            ld->setAttr("ace.block_idx", b.getI32IntegerAttr(nbi));
            wVecs.push_back(ld);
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

        auto tagFinalEpilogue = [&](scf::ForOp storeLoop) {
          if (isKvProj)
            storeLoop->setAttr("ace.kv_epilogue_candidate", b.getUnitAttr());
          if (hasReluEpilogue)
            storeLoop->setAttr("ace.relu_epilogue_candidate", b.getUnitAttr());
          if (hasBf16Out)
            storeLoop->setAttr("ace.bf16_epilogue_candidate", b.getUnitAttr());
          storeLoop->setAttr("ace.shape_m", b.getI64IntegerAttr(s.M));
          storeLoop->setAttr("ace.shape_n", b.getI64IntegerAttr(s.N));
          storeLoop->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
          storeLoop->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
          if (groupPanels)
            storeLoop->setAttr("ace.panel32_output", b.getUnitAttr());
          storeLoop->setAttr("ace.layer_id", b.getI32IntegerAttr(layerId));
        };

        if (hasFusedFinalEpilogue && thisKBlk < s.K) {
          auto epiIf = npB.create<scf::IfOp>(loc, isLast, /*withElseRegion=*/true);
          OpBuilder lastB = epiIf.getThenBodyBuilder();
          auto lastStore = emitFp32Store(lastB, kLoop.getResults());
          tagFinalEpilogue(lastStore);

          OpBuilder midB = epiIf.getElseBodyBuilder();
          emitFp32Store(midB, kLoop.getResults());
        } else {
          auto storeLoop = emitFp32Store(npB, kLoop.getResults());
          if (hasFusedFinalEpilogue)
            tagFinalEpilogue(storeLoop);
        }
        } // end wsMTiles loop
      };

      // Loop 2: kb over [0, kMainEnd) in steps of kBlk (L2-resident K-blocking)
      auto kbLoop = outerKB.create<scf::ForOp>(loc, c0, cKMainEnd, cKBlk);
      {
        OpBuilder kbB = OpBuilder::atBlockBegin(kbLoop.getBody());
        Value kBase = kbLoop.getInductionVar();
        Value isFirstKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, c0);
        Value isLastKb = (kTail == 0)
                             ? kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, kBase, cKLastMain).getResult()
                             : Value();
        Value isOddKb;
        if (useSnake) {
          Value kbIdx = kbB.create<arith::DivUIOp>(loc, kBase, cKBlk);
          Value kbParity = kbB.create<arith::AndIOp>(loc, kbIdx, c1);
          isOddKb = kbB.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, kbParity, c0);
        }
        emitKBlock(kbB, kBase, kBlk, isFirstKb, isLastKb, isOddKb);
      }

      // Optional static K-tail block [kMainEnd, s.K) when s.K is not divisible by kBlk
      // (e.g., Qwen2.5-7B TP=4 Down_proj K=4736 = 9*512 + 128, O_proj K=896 = 1*512 + 384).
      if (kTail > 0) {
        Value isOddTail;
        if (useSnake) {
          bool odd = (((kMainEnd / kBlk) & 1) != 0);
          isOddTail = outerKB.create<arith::ConstantIntOp>(loc, odd ? 1 : 0, 1);
        }
        emitKBlock(outerKB, cKMainEnd, kTail, Value(), Value(), isOddTail);
      }

      if (auto stage = op->getParentOfType<ace::HeteroStageOp>()) {
        stage->setAttr("ace.k_block", b.getI64IntegerAttr(kBlk));
        if (groupPanels) {
          stage->setAttr("ace.tile_m_blocks", b.getI32IntegerAttr(mbBlocks));
          stage->setAttr("ace.tile_n_blocks", b.getI32IntegerAttr(nbBlocks));
          stage->setAttr("ace.panel32_group", b.getI32IntegerAttr(nbBlocks / panelBlocks));
        }
        if (useNBlock)
          stage->setAttr("ace.n_block", b.getI64IntegerAttr(nBlk));
        if (useWeightStationaryM)
          stage->setAttr("ace.weight_stationary_m", b.getBoolAttr(true));
        stage->setAttr("ace.on_demand_pack", b.getBoolAttr(enableOnDemandPack));
        stage->setAttr("ace.tile_transpose_pack",
                       b.getBoolAttr(enableTileTransposePack && ((kBlk % 32) == 0)));
        stage->setAttr("ace.anti_alias_pad", b.getBoolAttr(opAntiAliasPad));
        stage->setAttr("ace.snake_order", b.getBoolAttr(useSnake));
        if (hasBias || hasResidual)
          stage->setAttr("ace.bias_residual_preseeded", b.getBoolAttr(true));
      }
      op->erase();
    }
  }
};

// Helper: recover true nBase accounting for optional snake traversal on npLoop
static Value resolveEffectiveNBase(OpBuilder &b, Location loc,
                                   scf::ForOp npLoop, scf::ForOp kbLoop) {
  Value npRaw = npLoop.getInductionVar();
  if (!npLoop->hasAttr("ace.snake_order") || !kbLoop)
    return npRaw;
  int64_t nLastStart = npLoop->getAttrOfType<IntegerAttr>("ace.n_last_start").getInt();
  int64_t kBlk = npLoop->getAttrOfType<IntegerAttr>("ace.k_block").getInt();
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
  Value cKBlk = b.create<arith::ConstantIndexOp>(loc, kBlk);
  Value cNLastStart = b.create<arith::ConstantIndexOp>(loc, nLastStart);
  Value kbIdx = b.create<arith::DivUIOp>(loc, kbLoop.getInductionVar(), cKBlk);
  Value kbParity = b.create<arith::AndIOp>(loc, kbIdx, c1);
  Value isOddKb = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, kbParity, c0);
  Value nRev = b.create<arith::SubIOp>(loc, cNLastStart, npRaw);
  return b.create<arith::SelectOp>(loc, isOddKb, nRev, npRaw);
}

// ============================================================================
// Pass 3: ACEKVLayoutEpilogueFusionPass (Generalized ACE Epilogue Fusion)
//   1) KV-PIM Fusion: hardware TCVTROWPS2BF16L/H + VORPS direct 64B VNNI-2
//      PIM bank-balanced BF16 write + `ace.kv_publish`
//   2) Linear BF16 Epilogue Fusion: direct TCVTROWPS2BF16L/H + VORPS write
//      out of Bias/Residual-fused FP32 tiles into `{ace.bf16_out}` (zero FP32 store)
//   3) In-Register ReLU Fusion: inserts AVX10.2 `VMAXPS(row, 0.0)` directly
//      between `ace.tilemovrow` and `vector.store` (zero second pass over DRAM)
// ============================================================================
struct ACEKVLayoutEpilogueFusionPass
    : public impl::ACEKVLayoutEpilogueFusionBase<ACEKVLayoutEpilogueFusionPass> {
  using impl::ACEKVLayoutEpilogueFusionBase<
      ACEKVLayoutEpilogueFusionPass>::ACEKVLayoutEpilogueFusionBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // The current ACEv1 lowering and runtime ABI implement the fixed
    // Panel32/DDR-PIM contract. Reject experimental option values here so a
    // bundle can never advertise a parameterized layout that the backend
    // silently ignores.
    if (numChannels != 4 || numBanks != 16 || pimGranularity != 1 ||
        !useTcvtRowBf16) {
      func.emitError("ACE KV fusion currently supports only num-channels=4, "
                     "num-banks=16, pim-granularity=1 and use-tcvtrow=true");
      signalPassFailure();
      return;
    }

    Value kvOutMemref = findTaggedFuncArg(func, "ace.kv_out");
    Value bf16OutMemref = findTaggedFuncArg(func, "ace.bf16_out");

    SmallVector<scf::ForOp> candidates;
    func.walk([&](scf::ForOp loop) {
      if (loop->hasAttr("ace.kv_epilogue_candidate") ||
          loop->hasAttr("ace.bf16_epilogue_candidate") ||
          loop->hasAttr("ace.relu_epilogue_candidate"))
        candidates.push_back(loop);
    });

    for (scf::ForOp storeLoop : candidates) {
      const bool isKv = storeLoop->hasAttr("ace.kv_epilogue_candidate");
      const bool isBf16Linear = enableLinearFusion &&
                                storeLoop->hasAttr("ace.bf16_epilogue_candidate");
      const bool isRelu = enableLinearFusion &&
                          storeLoop->hasAttr("ace.relu_epilogue_candidate");

      // Unfused KV ablation mode (--ace-kv-layout-fusion="fuse-kv-epilogue=false"):
      // Keep FP32 TILEMOVROW stores intact and emit `ace.kv_publish` with layout_kind=0
      // (ACE_KV_LAYOUT_ROW_MAJOR_CPU) so runtime performs explicit host KV repack!
      if (isKv && !enableKvFusion) {
        auto npLoop = storeLoop->getParentOfType<scf::ForOp>();
        auto kbLoop = npLoop ? npLoop->getParentOfType<scf::ForOp>() : nullptr;
        auto mpLoop = kbLoop ? kbLoop->getParentOfType<scf::ForOp>() : nullptr;
        if (mpLoop && kvOutMemref) {
          int64_t M = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_m").getInt();
          int64_t N = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_n").getInt();
          int32_t layerId = static_cast<int32_t>(
              storeLoop->getAttrOfType<IntegerAttr>("ace.layer_id").getInt());
          OpBuilder pubB(mpLoop);
          pubB.setInsertionPointAfter(mpLoop);
          Value tokBegin = pubB.create<arith::ConstantIntOp>(storeLoop.getLoc(), 0, 32);
          Value tokCount = pubB.create<arith::ConstantIntOp>(
              storeLoop.getLoc(), static_cast<int32_t>(M), 32);
          int32_t kvHeads = static_cast<int32_t>(std::max<int64_t>(1, N / 128));
          pubB.create<ace::KVPublishOp>(
              storeLoop.getLoc(), kvOutMemref,
              pubB.getI32IntegerAttr(layerId),
              pubB.getI32IntegerAttr(0),
              pubB.getI32IntegerAttr(kvHeads),
              tokBegin, tokCount,
              pubB.getI32IntegerAttr(0)); // ACE_KV_LAYOUT_ROW_MAJOR_CPU
        }
        if (auto stage = storeLoop->getParentOfType<ace::HeteroStageOp>())
          stage->setAttr("ace.kv_fused", OpBuilder(storeLoop).getBoolAttr(false));
        storeLoop->removeAttr("ace.kv_epilogue_candidate");
        continue;
      }

      // Case C: In-register ReLU activation fusion (TILEMOVROW -> VMAXPS -> store)
      if (isRelu && !isKv && !isBf16Linear) {
        OpBuilder b(storeLoop);
        Location loc = storeLoop.getLoc();
        auto vec16F32Ty = VectorType::get({16}, b.getF32Type());
        Value zeroVec = b.create<arith::ConstantOp>(
            loc, DenseElementsAttr::get(vec16F32Ty, b.getF32FloatAttr(0.0f)));
        SmallVector<ace::TileMovRowOp> movOps;
        storeLoop.getBody()->walk([&](ace::TileMovRowOp mov) { movOps.push_back(mov); });
        for (ace::TileMovRowOp mov : movOps) {
          OpBuilder mb(mov);
          mb.setInsertionPointAfter(mov);
          auto reluVal = mb.create<arith::MaximumFOp>(
              mov.getLoc(), mov.getRowVec(), zeroVec,
              arith::FastMathFlags::nnan | arith::FastMathFlags::nsz);
          mov.getRowVec().replaceAllUsesExcept(reluVal, reluVal);
        }
        if (auto stage = storeLoop->getParentOfType<ace::HeteroStageOp>())
          stage->setAttr("ace.relu_fused", b.getBoolAttr(true));
        storeLoop->removeAttr("ace.relu_epilogue_candidate");
        continue;
      }

      // Case A & B: TCVTROWPS2BF16L/H + VORPS direct 64B VNNI-2 BF16 epilogue fusion
      Value targetBf16Out = isKv ? kvOutMemref : bf16OutMemref;
      if (!targetBf16Out)
        continue;
      auto outTy = dyn_cast<MemRefType>(targetBf16Out.getType());
      if (!outTy || !outTy.getElementType().isBF16() || outTy.getRank() != 1)
        continue;

      int64_t M = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_m").getInt();
      int64_t N = storeLoop->getAttrOfType<IntegerAttr>("ace.shape_n").getInt();
      unsigned mbBlocks = static_cast<unsigned>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.tile_m_blocks").getInt());
      unsigned nbBlocks = static_cast<unsigned>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.tile_n_blocks").getInt());
      int32_t layerId = static_cast<int32_t>(
          storeLoop->getAttrOfType<IntegerAttr>("ace.layer_id").getInt());

      SmallVector<Value> finalTiles;
      storeLoop.getBody()->walk([&](ace::TileMovRowOp movOp) {
        finalTiles.push_back(movOp.getTile());
      });
      if (finalTiles.size() != static_cast<size_t>(mbBlocks * nbBlocks))
        continue;

      auto npLoop = storeLoop->getParentOfType<scf::ForOp>();
      if (!npLoop)
        continue;
      auto kbLoop = npLoop->getParentOfType<scf::ForOp>();
      auto mpLoop = kbLoop ? kbLoop->getParentOfType<scf::ForOp>() : nullptr;
      if (!mpLoop)
        continue;

      OpBuilder b(storeLoop);
      Location loc = storeLoop.getLoc();
      Value mBase = mpLoop.getInductionVar();
      Value nBase = resolveEffectiveNBase(b, loc, npLoop, kbLoop);
      // Preserve the V epilogue's physical panel pitch when a register
      // microtile covers multiple panels. One panel occupies M x 32 BF16.
      const unsigned outBlocks = storeLoop->hasAttr("ace.panel32_output") ? 2u : nbBlocks;
      int64_t nTile = static_cast<int64_t>(outBlocks) * 16;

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
          Value mbZmmBase = pB.create<arith::ConstantIndexOp>(
              loc, static_cast<int64_t>(mbi) * 8 * static_cast<int64_t>(outBlocks));
          Value pZmmOff = pB.create<arith::MulIOp>(
              loc, p, pB.create<arith::ConstantIndexOp>(loc, outBlocks));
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

            const int64_t zmmOffset = (nbi / outBlocks) * M + nbi % outBlocks;
            Value zmmIdx = pB.create<arith::AddIOp>(
                loc, zmmRowBase, pB.create<arith::ConstantIndexOp>(loc, zmmOffset));
            Value elemOff = pB.create<arith::AddIOp>(
                loc, bankBaseElem, pB.create<arith::MulIOp>(loc, zmmIdx, c32));
            pB.create<vector::StoreOp>(loc, vnniBf16, targetBf16Out, ValueRange{elemOff});
          }
        }
      }

      if (isKv) {
        auto stage = storeLoop->getParentOfType<ace::HeteroStageOp>();
        bool stagedKv = stage && stage->hasAttr("ace.epoch_staged_kv") &&
                        stage->getAttrOfType<BoolAttr>("ace.epoch_staged_kv").getValue();
        OpBuilder pubB(mpLoop);
        pubB.setInsertionPointAfter(mpLoop);
        Value tokBegin = pubB.create<arith::ConstantIntOp>(loc, 0, 32);
        Value tokCount = pubB.create<arith::ConstantIntOp>(loc, static_cast<int32_t>(M), 32);
        int32_t kvHeads = static_cast<int32_t>(std::max<int64_t>(1, N / 128));
        pubB.create<ace::KVPublishOp>(
            loc, targetBf16Out,
            pubB.getI32IntegerAttr(layerId),
            pubB.getI32IntegerAttr(0),
            pubB.getI32IntegerAttr(kvHeads),
            tokBegin, tokCount,
            // 2 = ACE_KV_LAYOUT_DDR_PIM_EPOCH_STAGED, 1 = ACE_KV_LAYOUT_DDR_PIM_BALANCED
            pubB.getI32IntegerAttr(stagedKv ? 2 : 1));
      }

      if (auto stage = storeLoop->getParentOfType<ace::HeteroStageOp>()) {
        if (isKv) {
          stage->setAttr("ace.kv_fused", b.getBoolAttr(true));
          stage->setAttr("ace.kv_pim_banks", b.getI32IntegerAttr(static_cast<int32_t>(numBanks)));
        } else {
          stage->setAttr("ace.bf16_linear_fused", b.getBoolAttr(true));
        }
      }
      storeLoop.erase();
    }
  }
};

// ============================================================================
// Pass 4: ACEScheduleAndPrefetchPass
//   - Dedicated ACE microarchitecture instruction-ordering & cache-hit optimizer:
//     1) Load/TOP2BF16PS Port Interleaving & ZMM live-range minimization
//     2) K-Unrolled (2x) Double-Buffered ZMM Software Pipelining across K-pairs
//     3) Distance-Aware Software Prefetching (`ace.prefetch` -> x86 `prefetcht0`)
//        for upcoming W & A cache lines, eliminating L1D/L2 streaming stalls
// ============================================================================
struct ACEScheduleAndPrefetchPass
    : public impl::ACEScheduleAndPrefetchBase<ACEScheduleAndPrefetchPass> {
  using impl::ACEScheduleAndPrefetchBase<
      ACEScheduleAndPrefetchPass>::ACEScheduleAndPrefetchBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    SmallVector<scf::ForOp> kLoops;
    func.walk([&](scf::ForOp loop) {
      if (loop->hasAttr("ace.k_reduction_loop"))
        kLoops.push_back(loop);
    });

    for (scf::ForOp oldLoop : kLoops) {
      unsigned mbBlocks = static_cast<unsigned>(
          oldLoop->getAttrOfType<IntegerAttr>("ace.tile_m_blocks").getInt());
      unsigned nbBlocks = static_cast<unsigned>(
          oldLoop->getAttrOfType<IntegerAttr>("ace.tile_n_blocks").getInt());
      unsigned dualWays = oldLoop->hasAttr("ace.dual_ways")
                              ? static_cast<unsigned>(
                                    oldLoop->getAttrOfType<IntegerAttr>("ace.dual_ways").getInt())
                              : 1u;
      int64_t kPairs = oldLoop->getAttrOfType<IntegerAttr>("ace.k_pairs").getInt();
      const unsigned tilesPerWay = mbBlocks * nbBlocks;
      const unsigned numTiles = dualWays * tilesPerWay;
      const unsigned numWLoads = dualWays * nbBlocks;

      if (oldLoop.getNumRegionIterArgs() != numTiles || kPairs <= 0 || dualWays == 0)
        continue;

      // Collect A and W vector.load templates in block order
      SmallVector<vector::LoadOp> aLoads(mbBlocks, nullptr);
      SmallVector<vector::LoadOp> wLoads(numWLoads, nullptr);
      for (Operation &op : oldLoop.getBody()->getOperations()) {
        auto ld = dyn_cast<vector::LoadOp>(&op);
        if (!ld || !ld->hasAttr("ace.load_role") || !ld->hasAttr("ace.block_idx"))
          continue;
        StringRef role = ld->getAttrOfType<StringAttr>("ace.load_role").getValue();
        unsigned idx = static_cast<unsigned>(
            ld->getAttrOfType<IntegerAttr>("ace.block_idx").getInt());
        if (role == "A" && idx < mbBlocks)
          aLoads[idx] = ld;
        else if (role == "W" && idx < numWLoads)
          wLoads[idx] = ld;
      }

      bool valid = true;
      for (auto l : aLoads)
        if (!l) valid = false;
      for (auto l : wLoads)
        if (!l) valid = false;
      if (!valid)
        continue;

      Value origKp = oldLoop.getInductionVar();
      Block *origBody = oldLoop.getBody();
      Location loc = oldLoop.getLoc();
      OpBuilder b(oldLoop);

      Type f32Ty = b.getF32Type();
      Type i32Ty = b.getI32Type();
      auto vec16F32Ty = VectorType::get({16}, f32Ty);
      auto tileTy = ace::TileType::get(b.getContext(), 16, 64, f32Ty);
      auto i16Rows = b.getI16IntegerAttr(16);
      auto i16ColBytes = b.getI16IntegerAttr(64);
      const int32_t pfLoc = static_cast<int32_t>(std::min<unsigned>(prefetchLocality, 3u));

      // Clone any loop-internal index-computation ops feeding `origLoad` mapped to `newKp`
      auto materializeIndices = [&](OpBuilder &ib, vector::LoadOp origLoad,
                                    Value newKp) -> SmallVector<Value> {
        IRMapping mapping;
        mapping.map(origKp, newKp);
        SmallVector<Value> res;
        res.reserve(origLoad.getIndices().size());
        std::function<Value(Value)> resolve = [&](Value v) -> Value {
          if (Value mapped = mapping.lookupOrNull(v))
            return mapped;
          Operation *def = v.getDefiningOp();
          if (!def || def->getBlock() != origBody)
            return v;
          for (Value operand : def->getOperands())
            resolve(operand);
          Operation *cloned = ib.clone(*def, mapping);
          return cloned->getResult(0);
        };
        for (Value idx : origLoad.getIndices())
          res.push_back(resolve(idx));
        return res;
      };

      auto emitLoadAt = [&](OpBuilder &ib, vector::LoadOp origLoad, Value newKp) -> Value {
        auto idxs = materializeIndices(ib, origLoad, newKp);
        return ib.create<vector::LoadOp>(loc, origLoad.getVectorType(),
                                         origLoad.getBase(), idxs);
      };

      auto emitPrefetchAt = [&](OpBuilder &ib, vector::LoadOp origLoad, Value pfKp) {
        auto idxs = materializeIndices(ib, origLoad, pfKp);
        ib.create<ace::PrefetchOp>(loc, origLoad.getBase(), idxs,
                                   ib.getI32IntegerAttr(0),     // read
                                   ib.getI32IntegerAttr(pfLoc)); // 3=T0, 0=NTA
      };

      const bool wIsFreshLocalScratch =
          isa_and_nonnull<memref::AllocaOp>(wLoads[0].getBase().getDefiningOp());
      const unsigned effPfDist = wIsFreshLocalScratch ? 0u : prefetchDistance;

      SmallVector<Value> initTiles(oldLoop.getInitArgs().begin(), oldLoop.getInitArgs().end());
      Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
      Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
      Value c2 = enableKAccumSplit ? b.create<arith::ConstantIndexOp>(loc, 2).getResult() : Value();
      Value c16 = enableKAccumSplit ? b.create<arith::ConstantIndexOp>(loc, 16).getResult() : Value();
      Value cKPairsLast = b.create<arith::ConstantIndexOp>(loc, kPairs - 1);
      Value cPfDist = b.create<arith::ConstantIndexOp>(loc, effPfDist);

      // Latency-Hiding K-Parity Dual-Accumulator Decoupling (`--k-accum-split`):
      //   When `numTiles <= 2` (e.g., M=16 1x2 projections), consecutive TOP2BF16PS writes
      //   hit the same TMM every 4 cycles (< opLat=8), stalling the systolic unit 50% of cycles.
      //   Splitting even/odd K-pairs across (T_even[0..1], T_odd[0..1]) yields 4 independent
      //   accumulator chains (4 * issueLat(2) = 8 cycles == opLat(8), zero RAW stall!) and
      //   reduces once at loop exit via 16-row vector addition.
      if (enableKAccumSplit && numTiles <= 2 && dualWays == 1 &&
          kPairs >= 8 && (kPairs % 2) == 0) {
        SmallVector<Value> splitInit;
        splitInit.reserve(2 * numTiles);
        splitInit.append(initTiles.begin(), initTiles.end());
        for (unsigned t = 0; t < numTiles; ++t)
          splitInit.push_back(b.create<ace::TileZeroOp>(loc, tileTy, i16Rows, i16ColBytes));

        const int64_t splitSafeEnd =
            (enablePrefetchLoopSplit && effPfDist > 0 && kPairs > static_cast<int64_t>(effPfDist + 2))
                ? (((kPairs - static_cast<int64_t>(effPfDist)) / 2) * 2)
                : kPairs;

        auto emitSplitBody = [&](OpBuilder &kB, Value kpBase, ValueRange curArgs,
                                 bool doPf, bool clampPf) -> SmallVector<Value> {
          Value kpOdd = kB.create<arith::AddIOp>(loc, kpBase, c1);
          if (doPf && effPfDist > 0) {
            Value pfEv = kB.create<arith::AddIOp>(loc, kpBase, cPfDist);
            if (clampPf)
              pfEv = kB.create<arith::MinUIOp>(loc, pfEv, cKPairsLast);
            for (unsigned wi = 0; wi < numWLoads; ++wi)
              emitPrefetchAt(kB, wLoads[wi], pfEv);
          }
          SmallVector<Value> wEv(numWLoads), wOd(numWLoads);
          for (unsigned wi = 0; wi < numWLoads; ++wi)
            wEv[wi] = emitLoadAt(kB, wLoads[wi], kpBase);
          for (unsigned wi = 0; wi < numWLoads; ++wi)
            wOd[wi] = emitLoadAt(kB, wLoads[wi], kpOdd);

          SmallVector<Value> nxt(2 * numTiles);
          for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
            Value aEv = emitLoadAt(kB, aLoads[mbi], kpBase);
            Value aOd = emitLoadAt(kB, aLoads[mbi], kpOdd);
            for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
              unsigned tidx = mbi * nbBlocks + nbi;
              nxt[tidx] = kB.create<ace::Top2BF16PSOp>(
                  loc, tileTy, i16Rows, i16ColBytes, curArgs[tidx], aEv, wEv[nbi]);
              nxt[numTiles + tidx] = kB.create<ace::Top2BF16PSOp>(
                  loc, tileTy, i16Rows, i16ColBytes, curArgs[numTiles + tidx], aOd, wOd[nbi]);
            }
          }
          return nxt;
        };

        Value cSplitSafe = b.create<arith::ConstantIndexOp>(loc, splitSafeEnd);
        auto loop1 = b.create<scf::ForOp>(loc, c0, cSplitSafe, c2, splitInit);
        {
          OpBuilder kB = OpBuilder::atBlockBegin(loop1.getBody());
          auto nxt = emitSplitBody(kB, loop1.getInductionVar(), loop1.getRegionIterArgs(),
                                   /*doPf=*/(effPfDist > 0),
                                   /*clampPf=*/(splitSafeEnd == kPairs));
          kB.create<scf::YieldOp>(loc, nxt);
        }
        SmallVector<Value> postSplit(loop1.getResults().begin(), loop1.getResults().end());
        if (splitSafeEnd < kPairs) {
          Value cKTotal = b.create<arith::ConstantIndexOp>(loc, kPairs);
          auto loop2 = b.create<scf::ForOp>(loc, cSplitSafe, cKTotal, c2, postSplit);
          OpBuilder kB2 = OpBuilder::atBlockBegin(loop2.getBody());
          auto nxt2 = emitSplitBody(kB2, loop2.getInductionVar(), loop2.getRegionIterArgs(),
                                    /*doPf=*/false, /*clampPf=*/false);
          kB2.create<scf::YieldOp>(loc, nxt2);
          postSplit.assign(loop2.getResults().begin(), loop2.getResults().end());
        }

        // Pairwise 16-row vector reduction: T_even[t] += T_odd[t]
        SmallVector<Value> evenSeed(postSplit.begin(), postSplit.begin() + numTiles);
        auto mergeLoop = b.create<scf::ForOp>(loc, c0, c16, c1, evenSeed);
        {
          OpBuilder mB = OpBuilder::atBlockBegin(mergeLoop.getBody());
          Value r = mergeLoop.getInductionVar();
          Value r32 = mB.create<arith::IndexCastOp>(loc, i32Ty, r);
          SmallVector<Value> merged(numTiles);
          for (unsigned t = 0; t < numTiles; ++t) {
            Value vEv = mB.create<ace::TileMovRowOp>(
                loc, vec16F32Ty, i16Rows, i16ColBytes, mergeLoop.getRegionIterArg(t), r32);
            Value vOd = mB.create<ace::TileMovRowOp>(
                loc, vec16F32Ty, i16Rows, i16ColBytes, postSplit[numTiles + t], r32);
            Value vSum = mB.create<arith::AddFOp>(loc, vEv, vOd);
            merged[t] = mB.create<ace::TileMovRowInsertOp>(
                loc, tileTy, i16Rows, i16ColBytes, mergeLoop.getRegionIterArg(t), vSum, r32);
          }
          mB.create<scf::YieldOp>(loc, merged);
        }
        oldLoop.replaceAllUsesWith(mergeLoop.getResults());
        if (auto stage = oldLoop->getParentOfType<ace::HeteroStageOp>()) {
          stage->setAttr("ace.scheduled_swp", b.getBoolAttr(true));
          stage->setAttr("ace.k_accum_split", b.getBoolAttr(true));
          stage->setAttr("ace.k_unroll", b.getI32IntegerAttr(2));
          stage->setAttr("ace.prefetch_dist", b.getI32IntegerAttr(static_cast<int32_t>(prefetchDistance)));
        }
        oldLoop.erase();
        continue;
      }

      // Case 1: Interleave + optional prefetch WITHOUT cross-iteration SWP (or tiny kPairs < 4)
      if (!enableSoftwarePipeline || kPairs < 4) {
        if (!enableLoadComputeInterleave && effPfDist == 0)
          continue; // nothing requested

        auto newLoop = b.create<scf::ForOp>(loc, oldLoop.getLowerBound(),
                                            oldLoop.getUpperBound(),
                                            oldLoop.getStep(), initTiles);
        OpBuilder kB = OpBuilder::atBlockBegin(newLoop.getBody());
        Value kp = newLoop.getInductionVar();
        Value pfKp;
        if (effPfDist > 0) {
          Value pfRaw = kB.create<arith::AddIOp>(loc, kp, cPfDist);
          pfKp = kB.create<arith::MinUIOp>(loc, pfRaw, cKPairsLast);
        }

        // Load W vectors first; interleave A loads with TOP2BF16PS to minimize live ZMMs
        SmallVector<Value> wVecs;
        wVecs.reserve(numWLoads);
        for (unsigned wi = 0; wi < numWLoads; ++wi) {
          if (effPfDist > 0)
            emitPrefetchAt(kB, wLoads[wi], pfKp);
          wVecs.push_back(emitLoadAt(kB, wLoads[wi], kp));
        }

        SmallVector<Value> accNext(numTiles);
        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          Value aVec = emitLoadAt(kB, aLoads[mbi], kp);
          for (unsigned way = 0; way < dualWays; ++way) {
            for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
              unsigned tidx = way * tilesPerWay + mbi * nbBlocks + nbi;
              accNext[tidx] = kB.create<ace::Top2BF16PSOp>(
                  loc, tileTy, i16Rows, i16ColBytes,
                  newLoop.getRegionIterArg(tidx), aVec, wVecs[way * nbBlocks + nbi]);
            }
          }
        }
        kB.create<scf::YieldOp>(loc, accNext);

        oldLoop.replaceAllUsesWith(newLoop.getResults());
        oldLoop.erase();
        continue;
      }

      // Case 2: Double-Buffered ZMM Software Pipelining + 2x K-Unrolling +
      //         Load/TOP2BF16PS Port Interleaving + Distance-Aware PREFETCH!
      const int64_t uFactor = (kUnroll >= 2 && (kPairs - 1) >= 2) ? 2 : 1;
      const int64_t mainEnd = ((kPairs - 1) / uFactor) * uFactor;

      // Prologue: preload iteration 0's W[0..numWLoads-1] and A[0] into live ZMM iter_args
      SmallVector<Value> loopInitArgs;
      loopInitArgs.reserve(numTiles + numWLoads + 1);
      loopInitArgs.append(initTiles.begin(), initTiles.end());
      for (unsigned wi = 0; wi < numWLoads; ++wi)
        loopInitArgs.push_back(emitLoadAt(b, wLoads[wi], c0));
      loopInitArgs.push_back(emitLoadAt(b, aLoads[0], c0));

      auto emitScheduledStep = [&](OpBuilder &sb,
                                   Value curKp, Value nxtKp,
                                   bool preloadNext, bool emitAPrefetch,
                                   bool emitWPrefetch, bool clampPrefetch,
                                   SmallVector<Value> &tiles,
                                   SmallVector<Value> &wCur,
                                   Value &a0Cur) {
        Value pfKp;
        if (emitWPrefetch && effPfDist > 0) {
          Value pfRaw = sb.create<arith::AddIOp>(loc, curKp, cPfDist);
          pfKp = clampPrefetch ? sb.create<arith::MinUIOp>(loc, pfRaw, cKPairsLast).getResult()
                               : pfRaw;
        }

        Value aCur = a0Cur;
        SmallVector<Value> wNxt;
        Value a0Nxt;

        for (unsigned mbi = 0; mbi < mbBlocks; ++mbi) {
          if (emitWPrefetch && effPfDist > 0 && mbi < numWLoads)
            emitPrefetchAt(sb, wLoads[mbi], pfKp);

          Value aLookahead;
          if (mbi + 1 < mbBlocks) {
            aLookahead = emitLoadAt(sb, aLoads[mbi + 1], curKp);
          } else if (preloadNext) {
            if (emitWPrefetch && effPfDist > 0) {
              for (unsigned wi = mbBlocks; wi < numWLoads; ++wi)
                emitPrefetchAt(sb, wLoads[wi], pfKp);
              if (emitAPrefetch)
                emitPrefetchAt(sb, aLoads[0], pfKp);
            }
            wNxt.reserve(numWLoads);
            for (unsigned wi = 0; wi < numWLoads; ++wi)
              wNxt.push_back(emitLoadAt(sb, wLoads[wi], nxtKp));
            a0Nxt = emitLoadAt(sb, aLoads[0], nxtKp);
          }

          for (unsigned way = 0; way < dualWays; ++way) {
            for (unsigned nbi = 0; nbi < nbBlocks; ++nbi) {
              unsigned tidx = way * tilesPerWay + mbi * nbBlocks + nbi;
              tiles[tidx] = sb.create<ace::Top2BF16PSOp>(
                  loc, tileTy, i16Rows, i16ColBytes, tiles[tidx], aCur, wCur[way * nbBlocks + nbi]);
            }
          }

          if (mbi + 1 < mbBlocks)
            aCur = aLookahead;
        }

        if (preloadNext) {
          wCur = std::move(wNxt);
          a0Cur = a0Nxt;
        }
      };

      const bool doSplitPf = enablePrefetchLoopSplit && effPfDist > 0 &&
                             mainEnd > static_cast<int64_t>(effPfDist + uFactor);
      const int64_t safeEnd = doSplitPf
                                  ? (((kPairs - 1 - static_cast<int64_t>(effPfDist)) / uFactor) * uFactor)
                                  : mainEnd;

      Value cSafeEnd = enablePrefetchLoopSplit
                           ? b.create<arith::ConstantIndexOp>(loc, safeEnd).getResult()
                           : Value();
      Value cMainEnd = b.create<arith::ConstantIndexOp>(loc, mainEnd);
      Value cUStep = b.create<arith::ConstantIndexOp>(loc, uFactor);
      auto swpLoop = b.create<scf::ForOp>(
          loc, c0, enablePrefetchLoopSplit ? cSafeEnd : cMainEnd, cUStep, loopInitArgs);
      {
        OpBuilder sB = OpBuilder::atBlockBegin(swpLoop.getBody());
        Value kp = swpLoop.getInductionVar();

        SmallVector<Value> tiles(numTiles);
        for (unsigned t = 0; t < numTiles; ++t)
          tiles[t] = swpLoop.getRegionIterArg(t);
        SmallVector<Value> wCur(numWLoads);
        for (unsigned wi = 0; wi < numWLoads; ++wi)
          wCur[wi] = swpLoop.getRegionIterArg(numTiles + wi);
        Value a0Cur = swpLoop.getRegionIterArg(numTiles + numWLoads);

        for (int64_t sub = 0; sub < uFactor; ++sub) {
          Value curKp = (sub == 0)
                            ? kp
                            : sB.create<arith::AddIOp>(
                                  loc, kp, sB.create<arith::ConstantIndexOp>(loc, sub));
          Value nxtKp = sB.create<arith::AddIOp>(
              loc, kp, sB.create<arith::ConstantIndexOp>(loc, sub + 1));
          emitScheduledStep(sB, curKp, nxtKp, /*preloadNext=*/true,
                            /*emitAPrefetch=*/(sub == 0),
                            /*emitWPrefetch=*/true,
                            /*clampPrefetch=*/(!doSplitPf),
                            tiles, wCur, a0Cur);
        }

        SmallVector<Value> nextYield;
        nextYield.reserve(numTiles + numWLoads + 1);
        nextYield.append(tiles.begin(), tiles.end());
        nextYield.append(wCur.begin(), wCur.end());
        nextYield.push_back(a0Cur);
        sB.create<scf::YieldOp>(loc, nextYield);
      }

      SmallVector<Value> curState(swpLoop.getResults().begin(), swpLoop.getResults().end());
      if (doSplitPf && safeEnd < mainEnd) {
        auto drainLoop = b.create<scf::ForOp>(loc, cSafeEnd, cMainEnd, cUStep, curState);
        OpBuilder dB = OpBuilder::atBlockBegin(drainLoop.getBody());
        Value kp = drainLoop.getInductionVar();
        SmallVector<Value> tiles(numTiles);
        for (unsigned t = 0; t < numTiles; ++t)
          tiles[t] = drainLoop.getRegionIterArg(t);
        SmallVector<Value> wCur(numWLoads);
        for (unsigned wi = 0; wi < numWLoads; ++wi)
          wCur[wi] = drainLoop.getRegionIterArg(numTiles + wi);
        Value a0Cur = drainLoop.getRegionIterArg(numTiles + numWLoads);
        for (int64_t sub = 0; sub < uFactor; ++sub) {
          Value curKp = (sub == 0)
                            ? kp
                            : dB.create<arith::AddIOp>(
                                  loc, kp, dB.create<arith::ConstantIndexOp>(loc, sub));
          Value nxtKp = dB.create<arith::AddIOp>(
              loc, kp, dB.create<arith::ConstantIndexOp>(loc, sub + 1));
          emitScheduledStep(dB, curKp, nxtKp, /*preloadNext=*/true,
                            /*emitAPrefetch=*/false,
                            /*emitWPrefetch=*/false,
                            /*clampPrefetch=*/false,
                            tiles, wCur, a0Cur);
        }
        SmallVector<Value> nextYield;
        nextYield.reserve(numTiles + numWLoads + 1);
        nextYield.append(tiles.begin(), tiles.end());
        nextYield.append(wCur.begin(), wCur.end());
        nextYield.push_back(a0Cur);
        dB.create<scf::YieldOp>(loc, nextYield);
        curState.assign(drainLoop.getResults().begin(), drainLoop.getResults().end());
      }

      // Extract state after main/drain SWP loop
      SmallVector<Value> finalTiles(numTiles);
      for (unsigned t = 0; t < numTiles; ++t)
        finalTiles[t] = curState[t];
      SmallVector<Value> wCur(numWLoads);
      for (unsigned wi = 0; wi < numWLoads; ++wi)
        wCur[wi] = curState[numTiles + wi];
      Value a0Cur = curState[numTiles + numWLoads];

      // Optional single tail step when mainEnd < kPairs - 1 (e.g. kPairs=256, uFactor=2 -> kp=254)
      for (int64_t remKp = mainEnd; remKp < kPairs - 1; ++remKp) {
        Value curKpV = b.create<arith::ConstantIndexOp>(loc, remKp);
        Value nxtKpV = b.create<arith::ConstantIndexOp>(loc, remKp + 1);
        emitScheduledStep(b, curKpV, nxtKpV, /*preloadNext=*/true,
                          /*emitAPrefetch=*/false,
                          /*emitWPrefetch=*/(!enablePrefetchLoopSplit),
                          /*clampPrefetch=*/(!enablePrefetchLoopSplit),
                          finalTiles, wCur, a0Cur);
      }

      // Epilogue: final K-pair (kPairs - 1), no preload beyond bounds!
      emitScheduledStep(b, cKPairsLast, cKPairsLast, /*preloadNext=*/false,
                        /*emitAPrefetch=*/false,
                        /*emitWPrefetch=*/(!enablePrefetchLoopSplit),
                        /*clampPrefetch=*/(!enablePrefetchLoopSplit),
                        finalTiles, wCur, a0Cur);

      for (unsigned t = 0; t < numTiles; ++t)
        oldLoop.getResult(t).replaceAllUsesWith(finalTiles[t]);

      if (auto stage = oldLoop->getParentOfType<ace::HeteroStageOp>()) {
        stage->setAttr("ace.scheduled_swp", b.getBoolAttr(true));
        stage->setAttr("ace.k_unroll", b.getI32IntegerAttr(static_cast<int32_t>(uFactor)));
        stage->setAttr("ace.prefetch_dist", b.getI32IntegerAttr(static_cast<int32_t>(prefetchDistance)));
        if (doSplitPf)
          stage->setAttr("ace.split_prefetch_loop", b.getBoolAttr(true));
      }
      oldLoop.erase();
    }
  }
};

// ============================================================================
// Pass 5: ACEAccessProfileEmissionPass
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
      bool bf16LinearFused = stage->hasAttr("ace.bf16_linear_fused") &&
                             stage->getAttrOfType<BoolAttr>("ace.bf16_linear_fused").getValue();
      bool fusedSwiglu = stage->hasAttr("ace.fused_swiglu_active") &&
                         stage->getAttrOfType<BoolAttr>("ace.fused_swiglu_active").getValue();
      bool isKvProj = stage->hasAttr("ace.kv_proj");
      int32_t chMask = stage->hasAttr("ace.ddr_channel_mask")
                           ? static_cast<int32_t>(
                                 stage->getAttrOfType<IntegerAttr>("ace.ddr_channel_mask").getInt())
                           : static_cast<int32_t>((1u << ddrChannels) - 1u);

      const int64_t flops = 2 * M * N * K;
      const int64_t mbBlocks = stage->hasAttr("ace.tile_m_blocks")
                                   ? stage->getAttrOfType<IntegerAttr>("ace.tile_m_blocks").getInt()
                                   : std::max<int64_t>(1, std::min<int64_t>(M, 64) / 16);
      const int64_t nbBlocks = stage->hasAttr("ace.tile_n_blocks")
                                   ? stage->getAttrOfType<IntegerAttr>("ace.tile_n_blocks").getInt()
                                   : 2;
      const int64_t mTile = mbBlocks * 16;
      const int64_t nTile = nbBlocks * 16;
      const bool antiAliasPad = !stage->hasAttr("ace.anti_alias_pad") ||
                                stage->getAttrOfType<BoolAttr>("ace.anti_alias_pad").getValue();
      const bool mbPow2 = (mbBlocks > 0) && ((mbBlocks & (mbBlocks - 1)) == 0);
      const int64_t aPackCols = (antiAliasPad && mbPow2) ? (mbBlocks + 1) : mbBlocks;
      const int64_t aPackBytes = (kBlk / 2) * aPackCols * 32 * 2;

      const bool useNBlk = stage->hasAttr("ace.n_block");
      const int64_t effN = useNBlk
                               ? std::min<int64_t>(N, stage->getAttrOfType<IntegerAttr>("ace.n_block").getInt())
                               : N;
      const int64_t nBlocks = std::max<int64_t>(1, (N + effN - 1) / effN);
      const int64_t kSplits = std::max<int64_t>(1, (K + kBlk - 1) / kBlk);
      const int64_t aPackRepacks = useNBlk ? nBlocks : 1;

      const bool biasPreseeded = stage->hasAttr("ace.bias_residual_preseeded") &&
                                 stage->getAttrOfType<BoolAttr>("ace.bias_residual_preseeded").getValue();
      const bool hasBias = biasPreseeded &&
                           (static_cast<bool>(findTaggedFuncArg(func, "ace.bias")) ||
                            static_cast<bool>(findTaggedFuncArg(func, "ace.bias_0")));
      const bool hasResidual = biasPreseeded && static_cast<bool>(findTaggedFuncArg(func, "ace.residual"));
      const int64_t kvOutCols = stage->hasAttr("ace.kv_out_cols")
                                    ? stage->getAttrOfType<IntegerAttr>("ace.kv_out_cols").getInt()
                                    : (isKvProj ? N : 0);
      const int64_t logicalReadBytes = N * K * 2 + M * K * 2 +
                                       (hasBias ? (N * 4) : 0) +
                                       (hasResidual ? (M * N * 4) : 0);
      const int64_t logicalWriteBytes =
          fusedSwiglu
              ? (M * (N / 2) * 2)
              : (bf16LinearFused
                     ? (M * N * 2)
                     : (kvFused && kvOutCols > 0
                            ? (M * (N - kvOutCols) * 4 + M * kvOutCols * 2)
                            : (M * N * 4)));

      int64_t activeEffN = effN;
      if (auto sibNsAttr = stage->getAttrOfType<DenseI64ArrayAttr>("ace.sibling_ns")) {
        activeEffN = 0;
        for (int64_t nj : sibNsAttr.asArrayRef())
          activeEffN = std::max<int64_t>(activeEffN, nj);
      }
      const int64_t cSubBytes = mTile * effN * 4;
      const int64_t activeCSubBytes = mTile * activeEffN * 4;
      const int64_t wPanelBytes = nTile * kBlk * 2;
      int64_t workingSet = aPackBytes + cSubBytes + wPanelBytes;
      int64_t activeWorkingSet = aPackBytes + activeCSubBytes + wPanelBytes;
      int64_t effNBlocks = nBlocks;
      int64_t effAPackRepacks = aPackRepacks;

      int64_t dramReadBytes = logicalReadBytes;
      int64_t dramWriteBytes = logicalWriteBytes;
      double fusedEstAceNs = -1.0;

      if (fusedSwiglu && stage->hasAttr("ace.out_cols")) {
        // True loop-derived FFN access profile separating resident reuse data from
        // single-pass streaming weights under target L2 insertion policy.
        const int64_t outCols = stage->getAttrOfType<IntegerAttr>("ace.out_cols").getInt();
        const int64_t nStripes = stage->hasAttr("ace.n_stripes")
                                     ? stage->getAttrOfType<IntegerAttr>("ace.n_stripes").getInt()
                                     : 1;
        const int64_t aPackCalls = stage->hasAttr("ace.apack_calls")
                                       ? stage->getAttrOfType<IntegerAttr>("ace.apack_calls").getInt()
                                       : 1;
        const int64_t residentBytes =
            stage->hasAttr("ace.resident_reuse_bytes")
                ? stage->getAttrOfType<IntegerAttr>("ace.resident_reuse_bytes").getInt()
                : (aPackBytes + 2 * mTile * 32 * 4);
        const int64_t streamPanelBytes =
            stage->hasAttr("ace.stream_panel_bytes")
                ? stage->getAttrOfType<IntegerAttr>("ace.stream_panel_bytes").getInt()
                : (32 * kBlk * 2);
        const int64_t estMov =
            stage->hasAttr("ace.est_matrix_mov")
                ? stage->getAttrOfType<IntegerAttr>("ace.est_matrix_mov").getInt()
                : (aPackCalls * (mTile / 16) * (kBlk / 32) * 33 +
                   2 * (M / 16) * (outCols / 16) * (17 + (kSplits - 1) * 33));
        const bool l2Bypass = stage->hasAttr("ace.l2_streaming_bypass");
        const int64_t capL2 = static_cast<int64_t>(l2Bytes);
        // Under streaming-bypass BRRIP, RRPV=3 streaming weights reserve 1 victim way (1/16 L2).
        const int64_t protectedL2 = l2Bypass ? (capL2 - capL2 / 16) : capL2;

        effNBlocks = nStripes;
        effAPackRepacks = aPackCalls;
        workingSet = residentBytes;

        if (!l2Bypass && (residentBytes + streamPanelBytes > capL2)) {
          // Plain LRU cyclic self-eviction across sequential Gate/Up 32-col sweeps when
          // resident aPack + active microtile + 1-way streaming panel exceeds L2 capacity.
          const int64_t numPanelSweeps = 2 * std::max<int64_t>(1, outCols / 32);
          const int64_t cyclicSpill = std::min<int64_t>(
              aPackBytes, (residentBytes + streamPanelBytes) - (capL2 * 3) / 4);
          if (cyclicSpill > 0 && numPanelSweeps > 1)
            dramReadBytes += (numPanelSweeps - 1) * cyclicSpill;
        }
        if (nStripes > 1 && (M * K * 2 + residentBytes > protectedL2)) {
          const int64_t aSpill = std::min<int64_t>(
              M * K * 2, (M * K * 2 + residentBytes) - protectedL2);
          dramReadBytes += (nStripes - 1) * aSpill;
        }
        // First-principles per-worker service model: sustained 4-ch DDR5 per-worker stream
        // share (~8.0 B/ns across 8 active workers = 64 GB/s) + MatrixMov/L2 epilogue cost.
        const double memBwPerWorkerBPerNs = 2.0 * static_cast<double>(std::max<unsigned>(1, ddrChannels));
        const double memNs = static_cast<double>(dramReadBytes + dramWriteBytes) / memBwPerWorkerBPerNs;
        const double movAndEpilogueNs =
            static_cast<double>(estMov) * 14.0 + static_cast<double>(M * outCols) * 2.0;
        fusedEstAceNs = memNs + movAndEpilogueNs;
      } else {
        if (kSplits > 1 && activeWorkingSet > static_cast<int64_t>(l2Bytes)) {
          // Output-stationary C sub-block spills private L2 across K-splits: reload/write FP32 partial C.
          dramReadBytes += (kSplits - 1) * (M * N * 4);
          dramWriteBytes += (kSplits - 1) * (M * N * 4);
        }
        if (aPackRepacks > 1 && (M * K * 2 + cSubBytes + aPackBytes) > static_cast<int64_t>(l2Bytes)) {
          // Partial A eviction across outer N-blocks when A + C_blk + aPack exceeds private L2.
          const int64_t aSpillPerBlock =
              std::min<int64_t>(M * K * 2, (M * K * 2 + cSubBytes + aPackBytes) - static_cast<int64_t>(l2Bytes));
          dramReadBytes += (aPackRepacks - 1) * aSpillPerBlock;
        }
      }
      const int64_t kvPubBytes = (kvOutCols > 0) ? (M * kvOutCols * 2) : 0;

      OpBuilder attrB(stage.getContext());
      stage->setAttr("ace.logical_read_bytes", attrB.getI64IntegerAttr(logicalReadBytes));
      stage->setAttr("ace.logical_write_bytes", attrB.getI64IntegerAttr(logicalWriteBytes));
      stage->setAttr("ace.l2_working_set_bytes", attrB.getI64IntegerAttr(workingSet));
      // Retain existing IR fingerprints at the original 512 KiB target.
      if (l2Bytes != 524288)
        stage->setAttr("ace.l2_capacity_bytes", attrB.getI64IntegerAttr(l2Bytes));
      else
        stage->removeAttr("ace.l2_capacity_bytes");
      stage->setAttr("ace.apack_bytes", attrB.getI64IntegerAttr(aPackBytes));
      stage->setAttr("ace.apack_repacks", attrB.getI64IntegerAttr(effAPackRepacks));
      stage->setAttr("ace.n_blocks", attrB.getI64IntegerAttr(effNBlocks));
      stage->setAttr("ace.k_splits", attrB.getI64IntegerAttr(kSplits));

      const bool isDecode = (stage.getStageKind() == 1);
      const double estAce = stage->hasAttr("ace.est_ace_ns")
                                ? stage->getAttrOfType<FloatAttr>("ace.est_ace_ns").getValueAsDouble()
                                : (fusedEstAceNs > 0.0 ? fusedEstAceNs : estimateAceNs(M, N, K, ddrChannels));
      const double estPim = stage->hasAttr("ace.est_pim_ns")
                                ? stage->getAttrOfType<FloatAttr>("ace.est_pim_ns").getValueAsDouble()
                                : estimateDdrPimNs(M, N, K, ddrChannels, 4);
      const bool overlapBeneficial =
          (ddrChannels >= 2) && (isDecode ? (estPim >= 100000.0) : (estAce >= 100000.0));

      OpBuilder b = OpBuilder::atBlockBegin(&stage.getBody().front());
      int32_t pMode = stage->hasAttr("ace.selected_pipeline_mode")
                          ? static_cast<int32_t>(
                                stage->getAttrOfType<IntegerAttr>("ace.selected_pipeline_mode").getInt())
                          : static_cast<int32_t>(stage.getPipelineMode());
      int32_t preMask = stage->hasAttr("ace.prefill_ch_mask")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.prefill_ch_mask").getInt())
                            : chMask;
      int32_t pimMask = stage->hasAttr("ace.pim_ch_mask")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.pim_ch_mask").getInt())
                            : chMask;
      bool staged = stage->hasAttr("ace.epoch_staged_kv") &&
                    stage->getAttrOfType<BoolAttr>("ace.epoch_staged_kv").getValue();
      int64_t pAceNs = stage->hasAttr("ace.est_plan_ace_ns")
                           ? stage->getAttrOfType<IntegerAttr>("ace.est_plan_ace_ns").getInt()
                           : static_cast<int64_t>(std::llround(estAce));
      int64_t pPimNs = stage->hasAttr("ace.est_plan_pim_ns")
                           ? stage->getAttrOfType<IntegerAttr>("ace.est_plan_pim_ns").getInt()
                           : static_cast<int64_t>(std::llround(estPim));
      int64_t pMsNs = stage->hasAttr("ace.est_makespan_ns")
                          ? stage->getAttrOfType<IntegerAttr>("ace.est_makespan_ns").getInt()
                          : (pAceNs + pPimNs);

      if (auto sibNsAttr = stage->getAttrOfType<DenseI64ArrayAttr>("ace.sibling_ns")) {
        auto sibKvAttr = stage->getAttrOfType<DenseI32ArrayAttr>("ace.sibling_kv_flags");
        auto sibBiasAttr = stage->getAttrOfType<DenseI32ArrayAttr>("ace.sibling_bias_flags");
        ArrayRef<int64_t> ns = sibNsAttr.asArrayRef();
        int64_t remRd = dramReadBytes, remWr = dramWriteBytes;
        for (size_t j = 0; j < ns.size(); ++j) {
          int64_t nj = ns[j];
          bool kvj = sibKvAttr && j < sibKvAttr.size() && sibKvAttr[j] != 0;
          bool bj = hasBias && sibBiasAttr && j < sibBiasAttr.size() && sibBiasAttr[j] != 0;
          int64_t flj = 2 * M * nj * K;
          int64_t rdj = (j + 1 == ns.size())
                            ? remRd
                            : (nj * K * 2 + (j == 0 ? M * K * 2 : 0) + (bj ? nj * 4 : 0));
          int64_t wrj = (j + 1 == ns.size())
                            ? remWr
                            : (M * nj * ((kvj && kvFused) ? 2 : 4));
          remRd -= rdj;
          remWr -= wrj;
          int64_t pubj = kvj ? (M * nj * 2) : 0;
          b.create<ace::AccessProfileOp>(
              stage.getLoc(), b.getI32IntegerAttr(nextChunkId++),
              b.getI64IntegerAttr(flj), b.getI64IntegerAttr(rdj),
              b.getI64IntegerAttr(wrj), b.getI64IntegerAttr(pubj),
              b.getI32IntegerAttr(chMask), b.getBoolAttr(true),
              b.getBoolAttr(overlapBeneficial));
          if (emitSchedulePlan) {
            b.create<ace::SchedulePlanOp>(
                stage.getLoc(), b.getI32IntegerAttr(pMode),
                b.getI32IntegerAttr(preMask), b.getI32IntegerAttr(pimMask),
                b.getBoolAttr(staged), b.getBoolAttr(kvj && kvFused),
                b.getI64IntegerAttr(pAceNs), b.getI64IntegerAttr(pPimNs),
                b.getI64IntegerAttr(pMsNs));
          }
        }
      } else {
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
        if (emitSchedulePlan) {
          b.create<ace::SchedulePlanOp>(
              stage.getLoc(),
              b.getI32IntegerAttr(pMode),
              b.getI32IntegerAttr(preMask),
              b.getI32IntegerAttr(pimMask),
              b.getBoolAttr(staged),
              b.getBoolAttr(kvFused),
              b.getI64IntegerAttr(pAceNs),
              b.getI64IntegerAttr(pPimNs),
              b.getI64IntegerAttr(pMsNs));
        }
      }

      if (emitDevicePlan) {
        int32_t hEng = stage->hasAttr("ace.host_engine_kind")
                           ? static_cast<int32_t>(
                                 stage->getAttrOfType<IntegerAttr>("ace.host_engine_kind").getInt())
                           : 0;
        int32_t dKind = stage->hasAttr("ace.dram_kind")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.dram_kind").getInt())
                            : 0;
        int32_t pMode = stage->hasAttr("ace.selected_pipeline_mode")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.selected_pipeline_mode").getInt())
                            : static_cast<int32_t>(stage.getPipelineMode());
        int32_t preMask = stage->hasAttr("ace.prefill_ch_mask")
                              ? static_cast<int32_t>(
                                    stage->getAttrOfType<IntegerAttr>("ace.prefill_ch_mask").getInt())
                              : chMask;
        int32_t pimMask = stage->hasAttr("ace.pim_ch_mask")
                              ? static_cast<int32_t>(
                                    stage->getAttrOfType<IntegerAttr>("ace.pim_ch_mask").getInt())
                              : chMask;
        int32_t sramB = stage->hasAttr("ace.sram_double_buf_bytes")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.sram_double_buf_bytes").getInt())
                            : 4194304;
        int32_t kvPol = stage->hasAttr("ace.dma_kv_policy")
                            ? static_cast<int32_t>(
                                  stage->getAttrOfType<IntegerAttr>("ace.dma_kv_policy").getInt())
                            : 2;
        int32_t linkBw = stage->hasAttr("ace.pcie_link_gbps")
                             ? static_cast<int32_t>(
                                   stage->getAttrOfType<IntegerAttr>("ace.pcie_link_gbps").getInt())
                             : 0;
        int64_t pCpuNs = stage->hasAttr("ace.est_plan_cpu_ns")
                             ? stage->getAttrOfType<IntegerAttr>("ace.est_plan_cpu_ns").getInt()
                             : 0;
        int64_t pNpuNs = stage->hasAttr("ace.est_plan_ace_ns")
                             ? stage->getAttrOfType<IntegerAttr>("ace.est_plan_ace_ns").getInt()
                             : static_cast<int64_t>(std::llround(estAce));
        int64_t pPimNs = stage->hasAttr("ace.est_plan_pim_ns")
                             ? stage->getAttrOfType<IntegerAttr>("ace.est_plan_pim_ns").getInt()
                             : static_cast<int64_t>(std::llround(estPim));
        int64_t pMsNs = stage->hasAttr("ace.est_makespan_ns")
                            ? stage->getAttrOfType<IntegerAttr>("ace.est_makespan_ns").getInt()
                            : (pNpuNs + pPimNs);
        b.create<ace::HeteroDevicePlanOp>(
            stage.getLoc(),
            b.getI32IntegerAttr(hEng),
            b.getI32IntegerAttr(dKind),
            b.getI32IntegerAttr(pMode),
            b.getI32IntegerAttr(preMask),
            b.getI32IntegerAttr(pimMask),
            b.getI32IntegerAttr(sramB),
            b.getI32IntegerAttr(kvPol),
            b.getI32IntegerAttr(linkBw),
            b.getI64IntegerAttr(pCpuNs),
            b.getI64IntegerAttr(pNpuNs),
            b.getI64IntegerAttr(pPimNs),
            b.getI64IntegerAttr(pMsNs));
      }
    });
  }
};

} // namespace

} // namespace mlir::ace
