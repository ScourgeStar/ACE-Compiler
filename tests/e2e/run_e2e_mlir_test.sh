#!/usr/bin/env bash
# End-to-End MLIR -> LLVM IR -> LLVM 24 ACEv1 ASM -> Intel SDE & gem5 O3 Verification
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "${REPO_ROOT}/scripts/env_13950hx.sh"

ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
OUT_DIR="${REPO_ROOT}/build/e2e_mlir"
mkdir -p "$OUT_DIR"

INPUT_MLIR="${REPO_ROOT}/tests/e2e/qwen_hetero_prefill_decode.mlir"

echo "=== [1/6] Running ACE-Compiler Dual-Pillar 5-Pass MLIR Pipeline ==="
"$ACE_OPT" "$INPUT_MLIR" \
  --ace-ddr-pim-partition="m-breakeven=8 ddr-channels=4 pim-bw-mult=4" \
  --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
  --ace-kv-layout-fusion="num-channels=4 num-banks=16 use-tcvtrow=true fuse-linear-epilogue=true" \
  --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
  --ace-emit-access-profile="ddr-channels=4 l2-bytes=524288" \
  -o "${OUT_DIR}/after_ace_passes.mlir"

echo "Checking emitted high-level ACE dialect ops:"
grep -c "ace.hetero_stage"     "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.hetero_stage:"
grep -c "ace.tilemovcol_insert" "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.tilemovcol_insert:"
grep -c "ace.top2bf16ps"       "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.top2bf16ps:"
grep -c "ace.prefetch"         "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.prefetch:"
grep -c "ace.tcvtrowps2bf16"   "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.tcvtrowps2bf16:"
grep -c "ace.kv_publish"       "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.kv_publish:"
grep -c "ace.ddr_pim_gemv"     "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.ddr_pim_gemv:"
grep -c "ace.access_profile"   "${OUT_DIR}/after_ace_passes.mlir" | xargs echo "  ace.access_profile:"

echo "=== [2/6] Lowering ACE + SCF + Vector + MemRef to MLIR LLVM Dialect ==="
"$ACE_OPT" "${OUT_DIR}/after_ace_passes.mlir" \
  --convert-ace-to-llvm \
  -o "${OUT_DIR}/after_llvm_dialect.mlir"

echo "=== [3/6] Translating MLIR LLVM Dialect to LLVM IR (.ll) ==="
"$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${OUT_DIR}/after_llvm_dialect.mlir" \
  -o "${OUT_DIR}/qwen_hetero.ll"

echo "=== [4/6] Compiling LLVM IR to x86-64 ACEv1 Assembly & Object via LLVM 24 llc ==="
"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm \
  "${OUT_DIR}/qwen_hetero.ll" -o "${OUT_DIR}/qwen_hetero.s"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${OUT_DIR}/qwen_hetero.ll" -o "${OUT_DIR}/qwen_hetero.o"

echo "Verifying emitted x86-64 ACEv1 instructions in qwen_hetero.s:"
TOP_CNT=$(grep -ic "top2bf16ps" "${OUT_DIR}/qwen_hetero.s" || true)
TCVT_CNT=$(grep -ic "tcvtrowps2bf16" "${OUT_DIR}/qwen_hetero.s" || true)
MOV_CNT=$(grep -ic "tilemovrow" "${OUT_DIR}/qwen_hetero.s" || true)
COL_CNT=$(grep -ic "tilemovcol" "${OUT_DIR}/qwen_hetero.s" || true)
PF_CNT=$(grep -ic "prefetcht0" "${OUT_DIR}/qwen_hetero.s" || true)
SPILL_CNT=$(grep -icE "tilestored|tileloadd" "${OUT_DIR}/qwen_hetero.s" || true)
echo "  top2bf16ps=${TOP_CNT}  tcvtrowps2bf16=${TCVT_CNT}  tilemovrow=${MOV_CNT}  tilemovcol=${COL_CNT}  prefetcht0=${PF_CNT}  legacy_spills=${SPILL_CNT}"
test "$TOP_CNT" -ge 32
test "$TCVT_CNT" -ge 16
test "$COL_CNT" -ge 2
test "$SPILL_CNT" -eq 0

echo "=== [5/6] Gate 1: Intel SDE (-future-ag) End-to-End Bit-Exact Verification ==="
gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
  "${REPO_ROOT}/tests/e2e/e2e_runtime_driver.c" "${OUT_DIR}/qwen_hetero.o" -lm \
  -o "${OUT_DIR}/e2e_sde_elf"
"$ACE_SDE" -future-ag -- "${OUT_DIR}/e2e_sde_elf"

echo "=== [6/6] Gate 2: gem5 O3 End-to-End Execution Verification ==="
gcc -O2 -static -std=c11 -I"${REPO_ROOT}/include" \
  "${REPO_ROOT}/tests/e2e/e2e_runtime_driver.c" "${OUT_DIR}/qwen_hetero.o" -lm \
  -o "${OUT_DIR}/e2e_gem5_elf"

GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"
rm -rf "${OUT_DIR}/gem5_e2e_out"
mkdir -p "${OUT_DIR}/gem5_e2e_out"
# shellcheck disable=SC2086
$TASKSET_PREFIX "$GEM5_BIN" -d "${OUT_DIR}/gem5_e2e_out" \
  "${REPO_ROOT}/experiments/exp1_calibration/se_ddr_o3.py" \
  --scope whole --cpu o3 --dram ddr5_4ch "${OUT_DIR}/e2e_gem5_elf"
cat "${OUT_DIR}/gem5_e2e_out/guest.bin"
echo "=== ALL E2E MLIR -> ACEv1 -> SDE & gem5 O3 GATES PASSED! ==="
