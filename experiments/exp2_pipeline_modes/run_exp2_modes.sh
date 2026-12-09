#!/usr/bin/env bash
# Exp 2: Controlled Empirical Comparison of Heterogeneous Pipeline Parallelism Modes A / B / C
# Platform: Real MLIR-compiled V4_full_fused ACEv1 Prefill + Native gem5 AcePimDoorbell DDR DIMM-PIM
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp2_pipeline_modes"
BUILD_DIR="${REPO_ROOT}/build/exp2_modes"
OUT_DIR="${EXP_DIR}/results"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

echo "=== [1/4] Compiling Exp 2 Qwen2.5-7B ACEv1 Kernels via Full 5-Pass MLIR Stack (V4_full_fused) ==="
"$ACE_OPT" "${EXP_DIR}/exp2_qwen_kernels.mlir" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-kv-layout-fusion="num-channels=4 num-banks=16 use-tcvtrow=true fuse-linear-epilogue=true" \
  --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
  -o "${BUILD_DIR}/exp2_opt.mlir"

"$ACE_OPT" "${BUILD_DIR}/exp2_opt.mlir" --convert-ace-to-llvm -o "${BUILD_DIR}/exp2_llvm.mlir"
"$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${BUILD_DIR}/exp2_llvm.mlir" -o "${BUILD_DIR}/exp2_kernels.ll"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm "${BUILD_DIR}/exp2_kernels.ll" -o "${BUILD_DIR}/exp2_kernels.s"
"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj "${BUILD_DIR}/exp2_kernels.ll" -o "${BUILD_DIR}/exp2_kernels.o"

TOP_CNT=$(grep -ic "top2bf16ps" "${BUILD_DIR}/exp2_kernels.s" || true)
COL_CNT=$(grep -ic "tilemovcol" "${BUILD_DIR}/exp2_kernels.s" || true)
TCVT_CNT=$(grep -ic "tcvtrowps2bf16" "${BUILD_DIR}/exp2_kernels.s" || true)
PF_CNT=$(grep -ic "prefetcht0" "${BUILD_DIR}/exp2_kernels.s" || true)
SPILLS=$(grep -icE "tilestored|tileloadd" "${BUILD_DIR}/exp2_kernels.s" || true)
echo "  Emitted Exp2 ACEv1 ASM: top2bf16ps=${TOP_CNT} tilemovcol=${COL_CNT} tcvtrow=${TCVT_CNT} prefetcht0=${PF_CNT} tile_spills=${SPILLS}"
test "$SPILLS" -eq 0

gcc -O2 -std=c11 "${EXP_DIR}/exp2_pipeline_driver.c" "${BUILD_DIR}/exp2_kernels.o" -lm \
  -o "${BUILD_DIR}/exp2_sde_elf"
gcc -O2 -static -std=c11 -DACE_GEM5_DOORBELL "${EXP_DIR}/exp2_pipeline_driver.c" "${BUILD_DIR}/exp2_kernels.o" -lm \
  -o "${BUILD_DIR}/exp2_gem5_elf"

echo "=== [2/4] Gate 1: Intel SDE (-future-ag) Functional Verification Across ALL Pipeline Modes ==="
for m in serial cpu_only mode_a mode_a_staged mode_b mode_c mode_c_unfused; do
  "$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp2_sde_elf" "$m" 2 1024 0xC 0 1
done

if [ "${1:-}" = "--smoke-only" ]; then
  echo "=== Running 1-case gem5 O3 AcePimDoorbell + Isolated-Channel Smoke Test ==="
  mkdir -p "${OUT_DIR}/smoke_mode_a"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "${OUT_DIR}/smoke_mode_a" \
    "${EXP_DIR}/se_exp2_pipeline_o3.py" \
    --dram ddr5_4ch --placement isolated_ch \
    "${BUILD_DIR}/exp2_gem5_elf" mode_a 2 4096 0xC 1 1
  cat "${OUT_DIR}/smoke_mode_a/guest.bin"
  cat "${OUT_DIR}/smoke_mode_a/summary.json"
  exit 0
fi

echo "=== [3/4] Gate 2: Controlled Exp 2 gem5 O3 Matrix (DDR5-4ch & DDR4-2ch, Modes A/B/C vs Serial vs CPU-Only) ==="
if [ "${1:-}" = "--clean" ]; then
  rm -rf "${OUT_DIR}/gem5_runs"
fi
mkdir -p "${OUT_DIR}/gem5_runs"

run_case() {
  local tag="$1" dram="$2" place="$3" pre_ch="$4"; shift 4
  local d="${OUT_DIR}/gem5_runs/${tag}"
  if [ -f "${d}/summary.json" ]; then
    return 0
  fi
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "${EXP_DIR}/se_exp2_pipeline_o3.py" \
    --dram "$dram" --placement "$place" --prefill-channels "$pre_ch" \
    "${BUILD_DIR}/exp2_gem5_elf" "$@" >"${d}/run.log" 2>&1
}

PIDS=()
launch() {
  "$@" &
  PIDS+=($!)
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
    sleep 0.5
  done
}

# ==============================================================================
# Part 1: DDR5-4ch Multi-Request Regimes — Sweeping (B_dec, S_dec) across:
#   - Fallback Regime     : B=1, S=1024  (tiny Decode -> tests fallback threshold!)
#   - Mid Overlap Regime  : B=2, S=4096  (moderate Decode)
#   - High Overlap Regime : B=4, S=4096  (multi-req mid-context)
#   - Sweet-Spot Regime   : B=2, S=16384 (1:1 ACE vs PIM balance!)
#   - PIM-Heavy Regime    : B=4, S=16384 (tests symmetric 2+2 vs asymmetric 1+3ch!)
# ==============================================================================
for cfg in "1:1024" "2:4096" "4:4096" "2:16384" "4:16384"; do
  B="${cfg%%:*}"
  S="${cfg##*:}"
  # Serial baseline (full 4ch = 0xF for both Prefill & Decode, zero overlap)
  launch run_case "ddr5_b${B}_s${S}_serial"          ddr5_4ch shared_ddr      0 serial   "$B" "$S" 0xF 0 2
  # Mode A (Cross-Request) — Compiler Channel Isolation (2ch Prefill 0x3 + 2ch PIM 0xC)
  launch run_case "ddr5_b${B}_s${S}_modeA_iso22"     ddr5_4ch isolated_ch     2 mode_a   "$B" "$S" 0xC 1 2
  # Mode A (Cross-Request) — Unisolated Shared DDR (naive contention!)
  launch run_case "ddr5_b${B}_s${S}_modeA_shared"    ddr5_4ch shared_ddr      0 mode_a   "$B" "$S" 0xF 0 2
  # Mode B (Sub-Batch Interleaved, NeuPIMs-style) — Channel Isolated (2ch + 2ch)
  launch run_case "ddr5_b${B}_s${S}_modeB_iso22"     ddr5_4ch isolated_ch     2 mode_b   "$B" "$S" 0xC 1 2
done

# Extra Architecture Sensitivity & Baselines on key regimes (DDR5-4ch):
#   - CPU-Only ACE baseline on B=2, S=4096 and B=2, S=16384
launch run_case "ddr5_b2_s4096_cpu_only"           ddr5_4ch shared_ddr      0 cpu_only 2 4096  0x0 0 2
launch run_case "ddr5_b2_s16384_cpu_only"          ddr5_4ch shared_ddr      0 cpu_only 2 16384 0x0 0 2
#   - Compiler-Adaptive Asymmetric Split (1ch Prefill 0x1 + 3ch PIM 0xE) on PIM-heavy B=4, S=16384 & B=2, S=16384
launch run_case "ddr5_b4_s16384_modeA_iso13"       ddr5_4ch isolated_ch     1 mode_a   4 16384 0xE 1 2
launch run_case "ddr5_b2_s16384_modeA_iso13"       ddr5_4ch isolated_ch     1 mode_a   2 16384 0xE 1 2
#   - Hardware Dual-Row-Buffer Upper Bound on B=2, S=16384 & B=4, S=16384
launch run_case "ddr5_b2_s16384_modeA_drb"         ddr5_4ch dual_row_buffer 0 mode_a   2 16384 0xF 0 2
launch run_case "ddr5_b4_s16384_modeA_drb"         ddr5_4ch dual_row_buffer 0 mode_a   4 16384 0xF 0 2
#   - Compiler Epoch-Staged KV Publishing (Eliminates Cross-Pool Dirty-KV Writeback Backpressure!)
launch run_case "ddr5_b2_s16384_modeA_staged_iso22" ddr5_4ch isolated_ch    2 mode_a_staged 2 16384 0xC 1 2
launch run_case "ddr5_b4_s16384_modeA_staged_iso22" ddr5_4ch isolated_ch    2 mode_a_staged 4 16384 0xC 1 2
launch run_case "ddr5_b4_s16384_modeA_staged_iso13" ddr5_4ch isolated_ch    1 mode_a_staged 4 16384 0xE 1 2
#   - Extreme PIM-Heavy Regime (B=8, S=16384): Static 2+2ch collapses below Serial; Adaptive 1+3ch wins!
launch run_case "ddr5_b8_s16384_serial"             ddr5_4ch shared_ddr     0 serial        8 16384 0xF 0 2
launch run_case "ddr5_b8_s16384_modeA_shared"       ddr5_4ch shared_ddr     0 mode_a        8 16384 0xF 0 2
launch run_case "ddr5_b8_s16384_modeA_staged_iso22" ddr5_4ch isolated_ch    2 mode_a_staged 8 16384 0xC 1 2
launch run_case "ddr5_b8_s16384_modeA_staged_iso13" ddr5_4ch isolated_ch    1 mode_a_staged 8 16384 0xE 1 2
launch run_case "ddr5_b8_s16384_modeA_drb"          ddr5_4ch dual_row_buffer 0 mode_a       8 16384 0xF 0 2

# ==============================================================================
# Part 2: Single-User Long-Context Mode C Ablation (DDR5-4ch, S_prefix = 4096 / 16384)
# ==============================================================================
for S in 4096 16384; do
  launch run_case "ddr5_s${S}_modeC_fused_iso22"   ddr5_4ch isolated_ch     2 mode_c         1 "$S" 0xC 1 2
  launch run_case "ddr5_s${S}_modeC_unfused_iso22" ddr5_4ch isolated_ch     2 mode_c_unfused 1 "$S" 0xC 1 2
  launch run_case "ddr5_s${S}_modeC_fused_shared"  ddr5_4ch shared_ddr      0 mode_c         1 "$S" 0xF 0 2
done
launch run_case "ddr5_s16384_modeC_unfused_shared" ddr5_4ch shared_ddr      0 mode_c_unfused 1 16384 0xF 0 2

# ==============================================================================
# Part 3: DDR4-2ch Cross-Generation Validation (1ch Prefill 0x1 + 1ch PIM 0x2)
# ==============================================================================
for cfg in "2:16384"; do
  B="${cfg%%:*}"
  S="${cfg##*:}"
  launch run_case "ddr4_b${B}_s${S}_serial"        ddr4_2ch shared_ddr      0 serial   "$B" "$S" 0x3 0 2
  launch run_case "ddr4_b${B}_s${S}_modeA_iso11"   ddr4_2ch isolated_ch     1 mode_a   "$B" "$S" 0x2 1 2
  launch run_case "ddr4_b${B}_s${S}_modeA_staged_iso11" ddr4_2ch isolated_ch 1 mode_a_staged "$B" "$S" 0x2 1 2
  launch run_case "ddr4_b${B}_s${S}_modeA_shared"  ddr4_2ch shared_ddr      0 mode_a   "$B" "$S" 0x3 0 2
  launch run_case "ddr4_b${B}_s${S}_modeB_iso11"   ddr4_2ch isolated_ch     1 mode_b   "$B" "$S" 0x2 1 2
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more Exp 2 gem5 runs failed!"
  exit 1
fi

echo "=== [4/4] Parsing Exp 2 Pipeline Mode Comparison & Phase Diagram ==="
python3 "${EXP_DIR}/parse_exp2_results.py" "${OUT_DIR}/gem5_runs" "${OUT_DIR}/EXP2_PIPELINE_MODES_REPORT.md"
cat "${OUT_DIR}/EXP2_PIPELINE_MODES_REPORT.md"
