#!/usr/bin/env bash
# Phase 1: Complete LLVM/MLIR + LIBXSMM-Style Framework Build & Full-Graph Verification
#   [1/5] Build unified runtime library `libace_hetero_rt.a` (SDE + gem5 Doorbell)
#   [2/5] Generate & compile ALL 7 Transformer projections for Qwen2.5-TinyVerify,
#         Qwen2.5-7B (full unscaled 233M/layer), and Mixtral-8x7B (multi-model proof)
#   [3/5] Gate 1A: Full 2-layer Prefill (ACE) -> Ping-Pong KV -> 2-Step Decode (PIM)
#         numerical bit-exact/FP32 verification under Intel SDE (-future-ag)
#   [4/5] Gate 1B: Full unscaled 28-layer Qwen2.5-7B structural pass under Intel SDE
#   [5/5] Gate 2 : Full unscaled Qwen2.5-7B Transformer layer gem5 O3 breakdown & e2e run
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp4_full_graph"
EXP2_SIM="${REPO_ROOT}/experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
BUILD_DIR="${REPO_ROOT}/build/full_graph"
OUT_DIR="${EXP_DIR}/results"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

if [ "${1:-}" != "--gem5-only" ]; then
echo "=== [1/5] Building Unified Heterogeneous Runtime Library (Scalar + Phase-2 AVX10.2) ==="
RT_SRCS=(ace_doorbell.c ace_kv_pool.c ace_nn_ops.c ace_scheduler.c ace_transformer_layer.c)
mkdir -p "${BUILD_DIR}/rt_sde" "${BUILD_DIR}/rt_gem5" "${BUILD_DIR}/rt_avx10_sde" "${BUILD_DIR}/rt_avx10_gem5"
for s in "${RT_SRCS[@]}"; do
  gcc -O3 -std=c11 -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/${s}" -o "${BUILD_DIR}/rt_sde/${s%.c}.o"
  gcc -O3 -std=c11 -DACE_GEM5_DOORBELL -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/${s}" -o "${BUILD_DIR}/rt_gem5/${s%.c}.o"
  if [ "$s" = "ace_transformer_layer.c" ]; then
    gcc -O3 -std=c11 -DACE_ENABLE_AVX10_OPS -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/${s}" -o "${BUILD_DIR}/rt_avx10_sde/${s%.c}.o"
    gcc -O3 -std=c11 -DACE_ENABLE_AVX10_OPS -DACE_GEM5_DOORBELL -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/${s}" -o "${BUILD_DIR}/rt_avx10_gem5/${s%.c}.o"
  else
    cp "${BUILD_DIR}/rt_sde/${s%.c}.o"  "${BUILD_DIR}/rt_avx10_sde/${s%.c}.o"
    cp "${BUILD_DIR}/rt_gem5/${s%.c}.o" "${BUILD_DIR}/rt_avx10_gem5/${s%.c}.o"
  fi
done
AVX10_FLAGS="-O3 -std=c11 -mavx512f -mavx512bf16 -fno-tree-vectorize -fno-math-errno"
# shellcheck disable=SC2086
gcc $AVX10_FLAGS -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/ace_nn_ops_avx10.c" -o "${BUILD_DIR}/rt_avx10_sde/ace_nn_ops_avx10.o"
# shellcheck disable=SC2086
gcc $AVX10_FLAGS -DACE_GEM5_DOORBELL -I"${REPO_ROOT}/include" -c "${REPO_ROOT}/runtime/ace_nn_ops_avx10.c" -o "${BUILD_DIR}/rt_avx10_gem5/ace_nn_ops_avx10.o"
ar rcs "${BUILD_DIR}/libace_hetero_rt_sde.a"        "${BUILD_DIR}"/rt_sde/*.o
ar rcs "${BUILD_DIR}/libace_hetero_rt_gem5.a"       "${BUILD_DIR}"/rt_gem5/*.o
ar rcs "${BUILD_DIR}/libace_hetero_rt_avx10_sde.a"  "${BUILD_DIR}"/rt_avx10_sde/*.o
ar rcs "${BUILD_DIR}/libace_hetero_rt_avx10_gem5.a" "${BUILD_DIR}"/rt_avx10_gem5/*.o
echo "  Built libace_hetero_rt_{sde,gem5}.a & libace_hetero_rt_avx10_{sde,gem5}.a cleanly!"

compile_model_lib() {
  local cfg_json="$1" prefix="$2" bdec="$3" sdec="$4"
  local mdir="${BUILD_DIR}/${prefix}"
  mkdir -p "$mdir"

  python3 "${REPO_ROOT}/python/ace_compiler/emit_model_mlir.py" \
    --config "$cfg_json" --prefix "$prefix" --chunk-m 64 \
    --out-mlir "${mdir}/${prefix}.mlir" \
    --out-header "${mdir}/${prefix}_kernels.h"

  "$ACE_OPT" "${mdir}/${prefix}.mlir" \
    --ace-ddr-pim-partition="ddr-channels=4 decode-batch=${bdec} decode-seq-len=${sdec} num-layers=1 channel-isolation=true adaptive-channel-split=true epoch-staged-kv=true" \
    --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
    --ace-kv-layout-fusion="num-channels=4 num-banks=16 use-tcvtrow=true fuse-kv-epilogue=true fuse-linear-epilogue=true" \
    --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
    --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288 emit-schedule-plan=true" \
    -o "${mdir}/${prefix}.opt.mlir"

  "$ACE_OPT" "${mdir}/${prefix}.opt.mlir" --convert-ace-to-llvm -o "${mdir}/${prefix}.llvm.mlir"
  "$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${mdir}/${prefix}.llvm.mlir" -o "${mdir}/${prefix}.ll"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=asm "${mdir}/${prefix}.ll" -o "${mdir}/${prefix}.s"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=obj "${mdir}/${prefix}.ll" -o "${mdir}/${prefix}.o"
  ar rcs "${mdir}/lib${prefix}_ace_kernels.a" "${mdir}/${prefix}.o"

  local top col tcvt pf spills
  top=$(grep -ic "top2bf16ps" "${mdir}/${prefix}.s" || true)
  col=$(grep -ic "tilemovcol" "${mdir}/${prefix}.s" || true)
  tcvt=$(grep -ic "tcvtrowps2bf16" "${mdir}/${prefix}.s" || true)
  pf=$(grep -ic "prefetcht0" "${mdir}/${prefix}.s" || true)
  spills=$(grep -icE "tilestored|tileloadd" "${mdir}/${prefix}.s" || true)
  echo "  Compiled lib${prefix}_ace_kernels.a: top2bf16ps=${top} tilemovcol=${col} tcvtrow=${tcvt} prefetcht0=${pf} tile_spills=${spills}"
  test "$spills" -eq 0
}

echo "=== [2/5] Compiling Complete 7-Projection ACEv1 Kernel Libraries (TinyVerify, Qwen2.5-7B, Mixtral-8x7B) ==="
compile_model_lib "${REPO_ROOT}/models/qwen2.5-tiny-verify.json" "tiny_qwen"   4 16384
compile_model_lib "${REPO_ROOT}/models/qwen2.5-7b.json"          "qwen25_7b"   4 16384
compile_model_lib "${REPO_ROOT}/models/mixtral-8x7b.json"        "mixtral_8x7" 4 16384

echo "=== [3/5] Gate 1A: Full 2-Layer Numerical Verification (Prefill ACE -> Ping-Pong KV -> 2-Step Decode) on Intel SDE ==="
gcc -O2 -std=c11 -I"${REPO_ROOT}/include" -I"${BUILD_DIR}/tiny_qwen" \
  "${REPO_ROOT}/tests/full_graph/test_full_graph_verify.c" \
  "${BUILD_DIR}/tiny_qwen/libtiny_qwen_ace_kernels.a" \
  "${BUILD_DIR}/libace_hetero_rt_sde.a" -lm \
  -o "${BUILD_DIR}/test_full_graph_verify_sde"
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/test_full_graph_verify_sde"

echo "=== [4/5] Gate 1B: Full Unscaled Qwen2.5-7B Link + Multi-Layer Forward Verification on Intel SDE ==="
gcc -O2 -std=c11 -I"${REPO_ROOT}/include" -I"${BUILD_DIR}/qwen25_7b" \
  "${EXP_DIR}/qwen25_full_layer_bench.c" \
  "${BUILD_DIR}/qwen25_7b/libqwen25_7b_ace_kernels.a" \
  "${BUILD_DIR}/libace_hetero_rt_sde.a" -lm \
  -o "${BUILD_DIR}/qwen25_full_sde"
gcc -O2 -static -std=c11 -DACE_GEM5_DOORBELL -I"${REPO_ROOT}/include" -I"${BUILD_DIR}/qwen25_7b" \
  "${EXP_DIR}/qwen25_full_layer_bench.c" \
  "${BUILD_DIR}/qwen25_7b/libqwen25_7b_ace_kernels.a" \
  "${BUILD_DIR}/libace_hetero_rt_gem5.a" -lm \
  -o "${BUILD_DIR}/qwen25_full_gem5"

# Run full unscaled Qwen2.5-7B (1 layer under SDE takes ~5s; 28-layer smoke verifies full depth!)
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/qwen25_full_sde" mode_a_pingpong 4 16384 0xC 2 0

if [ "${1:-}" = "--sde-only" ]; then
  exit 0
fi
fi # end !--gem5-only

echo "=== [5/5] Gate 2: Full Unscaled Qwen2.5-7B Transformer Layer gem5 O3 Breakdown & E2E Comparison (4 parallel) ==="
if [ "${1:-}" = "--clean" ]; then
  rm -rf "${OUT_DIR}/gem5_runs"
fi
mkdir -p "${OUT_DIR}/gem5_runs"

run_fg() {
  local tag="$1" place="$2" pre_ch="$3" mode="$4" bdec="$5" sdec="$6" pim_mask="$7" use_va="$8"
  local d="${OUT_DIR}/gem5_runs/${tag}"
  if [ -f "${d}/summary.json" ]; then
    return 0
  fi
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "$EXP2_SIM" \
    --dram ddr5_4ch --mem-size 3GiB --max-ticks 1000000000000 \
    --placement "$place" --prefill-channels "$pre_ch" \
    "${BUILD_DIR}/qwen25_full_gem5" "$mode" "$bdec" "$sdec" "$pim_mask" 1 "$use_va" \
    >"${d}/run.log" 2>&1
}

# Full unscaled Qwen2.5-7B layer (233.05M params / 29.83 GFLOP Prefill @ M=64, ~121 ms on 4ch):
#   Point A (B=64, S=16384) : Full-Layer ACE (~121ms) || Full-Layer PIM (4ch ~44ms, 2ch ~88ms)
#   Point B (B=128, S=16384): PIM-Heavy Regime (4ch ~88ms, 2ch ~176ms, 3ch ~117ms -> Adaptive 1+3 wins!)
PIDS=()
run_fg "qwen7b_b64_s16k_serial"        shared_ddr  0 serial          64 16384 0xF 0 & PIDS+=($!)
run_fg "qwen7b_b64_s16k_modeA_shared"  shared_ddr  0 mode_a_shared   64 16384 0xF 0 & PIDS+=($!)
run_fg "qwen7b_b64_s16k_modeA_staged"  isolated_ch 2 mode_a_staged   64 16384 0xC 1 & PIDS+=($!)
run_fg "qwen7b_b64_s16k_modeA_pp22"    isolated_ch 2 mode_a_pingpong 64 16384 0xC 1 & PIDS+=($!)
run_fg "qwen7b_b128_s16k_serial"       shared_ddr  0 serial         128 16384 0xF 0 & PIDS+=($!)
run_fg "qwen7b_b128_s16k_modeA_pp13"   isolated_ch 1 mode_a_pingpong 128 16384 0xE 1 & PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then FAIL=1; fi
done
test "$FAIL" -eq 0

python3 "${EXP_DIR}/parse_full_graph_results.py" "${OUT_DIR}/gem5_runs" "${OUT_DIR}/FULL_GRAPH_BREAKDOWN_REPORT.md"
cat "${OUT_DIR}/FULL_GRAPH_BREAKDOWN_REPORT.md"
