#!/usr/bin/env bash
# Pillar 1 Controlled Ablation Suite (Intel SDE -future-ag + gem5 O3 DDR5-4ch / DDR4-2ch)
# Measures:
#   1) ACE Hardware TILEMOVCOL+TILEMOVROW 16x16 Transpose On-Demand Packing vs Scalar Packing
#   2) Cache-Set Anti-Aliasing Padding + Snake N-Panel Traversal
#   3) ACEScheduleAndPrefetch: 2x K-Unroll Double-Buffered SWP + Load/TOP2BF16PS Interleaving
#   4) Distance-Aware Software Prefetching (PREFETCH_T0) -> L1D/L2 Cache Hit Rate
#   5) ACE-Specific Operator Fusion: TCVTROWPS2BF16L/H+VORPS KV-PIM, Bias+Res->BF16, Bias+Res+ReLU (VMAXPS)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp1_pillar1_codegen"
BUILD_DIR="${REPO_ROOT}/build/exp1_pillar1"
OUT_DIR="${EXP_DIR}/results"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"
INPUT_MLIR="${EXP_DIR}/pillar1_qwen_ops.mlir"

compile_variant() {
  local name="$1"
  shift
  local vdir="${BUILD_DIR}/${name}"
  mkdir -p "$vdir"
  echo "--- Compiling MLIR variant: ${name} ---"
  "$ACE_OPT" "$INPUT_MLIR" "$@" -o "${vdir}/opt.mlir"
  "$ACE_OPT" "${vdir}/opt.mlir" --convert-ace-to-llvm -o "${vdir}/llvm.mlir"
  "$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${vdir}/llvm.mlir" -o "${vdir}/kernel.ll"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=asm "${vdir}/kernel.ll" -o "${vdir}/kernel.s"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=obj "${vdir}/kernel.ll" -o "${vdir}/kernel.o"

  local top col tcvt pf vmax spills
  top=$(grep -ic "top2bf16ps" "${vdir}/kernel.s" || true)
  col=$(grep -ic "tilemovcol" "${vdir}/kernel.s" || true)
  tcvt=$(grep -ic "tcvtrowps2bf16" "${vdir}/kernel.s" || true)
  pf=$(grep -ic "prefetcht0" "${vdir}/kernel.s" || true)
  vmax=$(grep -ic "vmaxps" "${vdir}/kernel.s" || true)
  spills=$(grep -icE "tilestored|tileloadd" "${vdir}/kernel.s" || true)
  echo "  [${name}] top2bf16ps=${top} tilemovcol=${col} tcvtrow=${tcvt} prefetcht0=${pf} vmaxps=${vmax} tile_spills=${spills}"
  test "$spills" -eq 0

  gcc -O2 -std=c11 "${EXP_DIR}/pillar1_bench_driver.c" "${vdir}/kernel.o" -lm -o "${vdir}/bench_sde"
  gcc -O2 -static -std=c11 -DACE_GEM5_ROI "${EXP_DIR}/pillar1_bench_driver.c" "${vdir}/kernel.o" -lm -o "${vdir}/bench_gem5"
}

echo "=== [1/4] Compiling 5 Controlled MLIR -> ACEv1 Variants ==="
# V0: Baseline MLIR (scalar on-demand packing, no anti-alias pad, no snake, unscheduled K-loop, no epilogue fusion)
compile_variant V0_base \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=false anti-alias-pad=false snake-order=false" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288"

# V1: +ACE Hardware TILEMOVCOL+TILEMOVROW 16x16 Transpose Packing + Anti-Aliasing Pad + Snake Order
compile_variant V1_tilepack_cache \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288"

# V2: +ACEScheduleAndPrefetch (2x K-unroll Double-Buffered SWP + Load/TOP Interleaving, NO prefetch)
compile_variant V2_swp_interleave \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=0" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288"

# V3: +Distance-Aware Software Prefetch (PREFETCH_T0, pfDist=8)
compile_variant V3_swp_prefetch \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288"

# V4: Full Dual-Pillar ACE Compiler (+TCVTROWPS2BF16L/H+VORPS KV-PIM & Linear BF16 + VMAXPS ReLU Fusion)
compile_variant V4_full_fused \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-kv-layout-fusion="num-channels=4 num-banks=16 use-tcvtrow=true fuse-linear-epilogue=true" \
  --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288"

echo "=== [2/4] Gate 1: Intel SDE (-future-ag) Bit-Exact Functional Verification ==="
for v in V0_base V1_tilepack_cache V2_swp_interleave V3_swp_prefetch; do
  "$ACE_SDE" -future-ag -- "${BUILD_DIR}/${v}/bench_sde" kv_serving 1 0
  "$ACE_SDE" -future-ag -- "${BUILD_DIR}/${v}/bench_sde" dynpack 1 0
done
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/V4_full_fused/bench_sde" kv_serving 1 2
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/V4_full_fused/bench_sde" linear_bf16 1 0
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/V4_full_fused/bench_sde" linear_bf16 1 1
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/V4_full_fused/bench_sde" linear_relu 1 0
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/V4_full_fused/bench_sde" linear_relu 1 1

# Collect SDE dynamic instruction mix for packing comparison (V0 scalar vs V1 TILEMOVCOL)
"$ACE_SDE" -future-ag -omix "${OUT_DIR}/sde_dynpack_V0.mix" -- "${BUILD_DIR}/V0_base/bench_sde" dynpack 0 0
"$ACE_SDE" -future-ag -omix "${OUT_DIR}/sde_dynpack_V1.mix" -- "${BUILD_DIR}/V1_tilepack_cache/bench_sde" dynpack 0 0

echo "=== [3/4] Gate 2: gem5 O3 Controlled Ablation Benchmarks (DDR5-4ch & DDR4-2ch) ==="
rm -rf "${OUT_DIR}/gem5_runs"
mkdir -p "${OUT_DIR}/gem5_runs"

run_gem5() {
  local tag="$1"
  local dram="$2"
  local bin="$3"
  shift 3
  local d="${OUT_DIR}/gem5_runs/${tag}"
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "${REPO_ROOT}/experiments/exp1_calibration/se_ddr_o3.py" \
    --scope roi --cpu o3 --dram "$dram" "$bin" "$@" >"${d}/run.log" 2>&1
}

PIDS=()
launch() {
  "$@" &
  PIDS+=($!)
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
    sleep 0.5
  done
}

for dram in ddr5_4ch ddr4_2ch; do
  # Suite A: Dynamic On-Demand Packing (A & W both unpacked N x K, 64x512x512)
  launch run_gem5 "dynpack_${dram}_V0_scalar"     "$dram" "${BUILD_DIR}/V0_base/bench_gem5" dynpack 0 0
  launch run_gem5 "dynpack_${dram}_V1_tilemovcol" "$dram" "${BUILD_DIR}/V1_tilepack_cache/bench_gem5" dynpack 0 0
  launch run_gem5 "dynpack_${dram}_V3_swp_pf"     "$dram" "${BUILD_DIR}/V3_swp_prefetch/bench_gem5" dynpack 0 0

  # Suite B: Real Qwen2.5-7B kv_proj (64x512x3584, offline VNNI-2 W + dynamic A) 5-Step Ablation
  launch run_gem5 "kv_${dram}_V0_base"            "$dram" "${BUILD_DIR}/V0_base/bench_gem5" kv_serving 0 0
  launch run_gem5 "kv_${dram}_V1_tilepack_cache"  "$dram" "${BUILD_DIR}/V1_tilepack_cache/bench_gem5" kv_serving 0 0
  launch run_gem5 "kv_${dram}_V2_swp_interleave"  "$dram" "${BUILD_DIR}/V2_swp_interleave/bench_gem5" kv_serving 0 0
  launch run_gem5 "kv_${dram}_V3_swp_prefetch"    "$dram" "${BUILD_DIR}/V3_swp_prefetch/bench_gem5" kv_serving 0 0
  launch run_gem5 "kv_${dram}_V3_unfused_repack"  "$dram" "${BUILD_DIR}/V3_swp_prefetch/bench_gem5" kv_serving 0 1
  launch run_gem5 "kv_${dram}_V4_full_fused"      "$dram" "${BUILD_DIR}/V4_full_fused/bench_gem5" kv_serving 0 2

  # Suite C: ACE-Specific General Linear Epilogue Fusion (64x512x1024)
  launch run_gem5 "lin_bf16_${dram}_unfused"      "$dram" "${BUILD_DIR}/V4_full_fused/bench_gem5" linear_bf16 0 0
  launch run_gem5 "lin_bf16_${dram}_ace_fused"    "$dram" "${BUILD_DIR}/V4_full_fused/bench_gem5" linear_bf16 0 1
  launch run_gem5 "lin_relu_${dram}_unfused"      "$dram" "${BUILD_DIR}/V4_full_fused/bench_gem5" relu_linear 0 0
  launch run_gem5 "lin_relu_${dram}_ace_fused"    "$dram" "${BUILD_DIR}/V4_full_fused/bench_gem5" relu_linear 0 1
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more gem5 runs failed!"
  exit 1
fi

echo "=== [4/4] Parsing Pillar 1 Ablation Results (IPC, L1D/L2 Hit Rate, GFLOP/s, DRAM) ==="
python3 "${EXP_DIR}/parse_pillar1_results.py" "${OUT_DIR}/gem5_runs" "${OUT_DIR}/PILLAR1_ABLATION_REPORT.md"
cat "${OUT_DIR}/PILLAR1_ABLATION_REPORT.md"
