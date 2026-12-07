#!/usr/bin/env bash
# Compile the 4x2 multi-tile dense ACE Prefill BF16 smoke kernel with LLVM 24 ACEv1 (`llc`)
# and verify FP32 outputs under Intel SDE (-future-ag) and optionally gem5 O3.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPO_ROOT}/scripts/env_13950hx.sh"

BUILD_DIR="${REPO_ROOT}/build/dense_prefill_smoke"
mkdir -p "$BUILD_DIR"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm \
  "${REPO_ROOT}/tests/smoke/ace_dense_prefill_bf16.ll" -o "${BUILD_DIR}/ace_dense_prefill_bf16.s"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${REPO_ROOT}/tests/smoke/ace_dense_prefill_bf16.ll" -o "${BUILD_DIR}/ace_dense_prefill_bf16.o"

TOP_COUNT=$(grep -ic "top2bf16ps" "${BUILD_DIR}/ace_dense_prefill_bf16.s")
MOV_COUNT=$(grep -ic "tilemovrow" "${BUILD_DIR}/ace_dense_prefill_bf16.s")
echo "Emitted instructions: top2bf16ps=${TOP_COUNT}, tilemovrow=${MOV_COUNT}"
test "$TOP_COUNT" -ge 8
test "$MOV_COUNT" -ge 8

gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
  "${REPO_ROOT}/tests/smoke/dense_prefill_driver.c" \
  "${BUILD_DIR}/ace_dense_prefill_bf16.o" -lm \
  -o "${BUILD_DIR}/ace_dense_prefill_elf"

echo "=== 1. Intel SDE (-future-ag) Functional Verification ==="
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/ace_dense_prefill_elf"

if [[ "${1:-}" == "--with-gem5" ]]; then
  gcc -O2 -static -std=c11 -I"${REPO_ROOT}/include" \
    "${REPO_ROOT}/tests/smoke/dense_prefill_driver.c" \
    "${BUILD_DIR}/ace_dense_prefill_bf16.o" -lm \
    -o "${BUILD_DIR}/ace_dense_prefill_static.elf"

  GEM5_BIN=""
  for cand in "${ACE_GEM5_ROOT}/build/X86/gem5.fast" \
              "${ACE_GEM5_ROOT}/build/X86/gem5.opt" \
              "${ACE_GEM5_PREBUILT}/gem5.fast" \
              "${ACE_GEM5_PREBUILT}/gem5.opt"; do
    if [ -x "$cand" ]; then
      GEM5_BIN="$cand"
      break
    fi
  done

  if [ -z "$GEM5_BIN" ]; then
    echo "gem5 requested but no executable was found in the configured paths." >&2
    exit 1
  fi

  echo "=== 2. gem5 ACE O3 Verification (${GEM5_BIN}) ==="
  "$GEM5_BIN" -d "${BUILD_DIR}/m5out" \
    "${ACE_GEM5_ROOT}/configs/ace/se_o3.py" --scope whole --cpu o3 \
    "${BUILD_DIR}/ace_dense_prefill_static.elf"
  cat "${BUILD_DIR}/m5out/guest.bin"
fi
