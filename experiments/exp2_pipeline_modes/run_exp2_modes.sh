#!/usr/bin/env bash
# Exp 2: Controlled Empirical Comparison of Heterogeneous Pipeline Parallelism Modes A / B / C
# Platform: Real MLIR-compiled V4_full_fused ACEv1 Prefill + Native gem5 AcePimDoorbell DDR DIMM-PIM
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp2_pipeline_modes"
BUILD_DIR="${EXP2_BUILD_DIR:-${REPO_ROOT}/build/exp2_modes}"
# Keep the original (incorrectly linked) Mode C results out of this dataset.
OUT_DIR="${EXP2_OUT_DIR:-${EXP_DIR}/results/kv_control_v2}"
case "${1:-}" in
  ""|--smoke-only|--clean|--sde-only) ;;
  *) echo "Usage: $0 [--sde-only|--smoke-only|--clean]" >&2; exit 2 ;;
esac
mkdir -p "$BUILD_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

echo "=== [1/4] Compiling separate fused and unfused KV kernels ==="
build_variant() {
  local fused="$1" prefix="$2"
  "$ACE_OPT" "${EXP_DIR}/exp2_qwen_kernels.mlir" \
    --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
    --ace-kv-layout-fusion="num-channels=4 num-banks=16 use-tcvtrow=true fuse-linear-epilogue=true fuse-kv-epilogue=${fused}" \
    --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
    -o "${prefix}_opt.mlir"

  "$ACE_OPT" "${prefix}_opt.mlir" --convert-ace-to-llvm -o "${prefix}_llvm.mlir"
  "$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${prefix}_llvm.mlir" -o "${prefix}_kernels.ll"
  local flags=(-O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 -verify-machineinstrs)
  "$ACE_LLC" "${flags[@]}" -filetype=asm "${prefix}_kernels.ll" -o "${prefix}_kernels.s"
  "$ACE_LLC" "${flags[@]}" -filetype=obj "${prefix}_kernels.ll" -o "${prefix}_kernels.o"

  local asm="${prefix}_kernels.s"
  echo "  KV fusion=$fused top2bf16ps=$(grep -ic top2bf16ps "$asm") tilemovcol=$(grep -ic tilemovcol "$asm") tcvtrow=$(grep -ic tcvtrowps2bf16 "$asm") prefetcht0=$(grep -ic prefetcht0 "$asm")"
  grep -qi top2bf16ps "$asm"
  if grep -iE 'tilestored|tileloadd' "$asm"; then
    echo "Unexpected tile memory instruction" >&2
    exit 1
  fi

  gcc -O2 -std=c11 "${EXP_DIR}/exp2_pipeline_driver.c" "${prefix}_kernels.o" -lm \
    -o "${prefix}_sde_elf"
  gcc -O2 -static -std=c11 -DACE_GEM5_DOORBELL "${EXP_DIR}/exp2_pipeline_driver.c" "${prefix}_kernels.o" -lm \
    -o "${prefix}_gem5_elf"
}

build_variant true  "${BUILD_DIR}/exp2"
build_variant false "${BUILD_DIR}/exp2_unfused"

guest_elf() {
  local prefix="${BUILD_DIR}/exp2"
  if [ "$1" = mode_c_unfused ]; then prefix="${prefix}_unfused"; fi
  printf '%s_%s_elf' "$prefix" "$2"
}

echo "=== [2/4] Gate 1: Intel SDE smoke tests and elementwise Mode C controls ==="
for m in serial cpu_only mode_a mode_a_staged mode_b; do
  "$ACE_SDE" -future-ag -- "$(guest_elf "$m" sde)" "$m" 2 1024 0xC 0 1
done
for m in mode_c mode_c_unfused; do
  "$ACE_SDE" -future-ag -- "$(guest_elf "$m" sde)" "$m" 1 16384 0xC 0 2
  "$ACE_SDE" -future-ag -- "$(guest_elf "$m" sde)" "$m" 1 16384 0xC 0 2 --nonuniform
done
if [ "${1:-}" = "--sde-only" ]; then exit 0; fi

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
rerun=0
if [ "${1:-}" = "--clean" ]; then rerun=1; fi
mkdir -p "${OUT_DIR}/gem5_runs"

run_case() {
  local tag="$1" dram="$2" place="$3" pre_ch="$4"; shift 4
  local d="${OUT_DIR}/gem5_runs/${tag}"
  if [ "$rerun" -eq 0 ] && [ -f "${d}/summary.json" ]; then
    return 0
  fi
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "${EXP_DIR}/se_exp2_pipeline_o3.py" \
    --dram "$dram" --placement "$place" --prefill-channels "$pre_ch" \
    "$(guest_elf "$1" gem5)" "$@" >"${d}/run.log" 2>&1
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
  launch run_case "ddr5_s${S}_modeC_unfused_shared" ddr5_4ch shared_ddr      0 mode_c_unfused 1 "$S" 0xF 0 2
done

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
