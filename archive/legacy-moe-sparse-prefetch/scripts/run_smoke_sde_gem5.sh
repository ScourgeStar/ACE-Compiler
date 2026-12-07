#!/usr/bin/env bash
# Compile the Day-0 ACE-BSR sparse BF16 smoke kernel with LLVM 24 ACEv1 (`llc`)
# and check FP32 results under Intel SDE (-future-ag) and optionally gem5.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPO_ROOT}/scripts/env_13950hx.sh"

BUILD_DIR="${REPO_ROOT}/build/smoke"
mkdir -p "$BUILD_DIR"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm \
  "${REPO_ROOT}/tests/smoke/ace_sms_bf16_smoke.ll" -o "${BUILD_DIR}/ace_sms_bf16_smoke.s"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${REPO_ROOT}/tests/smoke/ace_sms_bf16_smoke.ll" -o "${BUILD_DIR}/ace_sms_bf16_smoke.o"

grep -iq "top2bf16ps" "${BUILD_DIR}/ace_sms_bf16_smoke.s"
grep -iq "tilemovrow" "${BUILD_DIR}/ace_sms_bf16_smoke.s"

gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
  "${REPO_ROOT}/tests/smoke/smoke_driver.c" \
  "${BUILD_DIR}/ace_sms_bf16_smoke.o" -lm \
  -o "${BUILD_DIR}/ace_smoke_elf"

echo "=== 1. Intel SDE (-future-ag) Functional Verification ==="
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/ace_smoke_elf"

if [[ "${1:-}" == "--with-gem5" ]]; then
  gcc -O2 -static -std=c11 -I"${REPO_ROOT}/include" \
    "${REPO_ROOT}/tests/smoke/smoke_driver.c" \
    "${BUILD_DIR}/ace_sms_bf16_smoke.o" -lm \
    -o "${BUILD_DIR}/ace_smoke_static.elf"

  GEM5_BIN=""
  for cand in "${ACE_GEM5_ROOT}/build/X86/gem5.fast" \
              "${ACE_GEM5_ROOT}/build/X86/gem5.opt" \
              "${ACE_GEM5_PREBUILT}/gem5.fast" \
              "${ACE_GEM5_PREBUILT}/gem5.opt" \
              "${ACE_WORKSPACE}/gem5_ace_20261127/build/X86/gem5.ace-o3-build19"; do
    if [ -x "$cand" ]; then
      GEM5_BIN="$cand"
      break
    fi
  done

  if [ -z "$GEM5_BIN" ]; then
    echo "gem5 requested but no executable was found in the configured paths." >&2
    exit 1
  fi

  echo "=== 2. gem5 ACE O3 Functional Verification (${GEM5_BIN}) ==="
  "$GEM5_BIN" -d "${BUILD_DIR}/m5out" \
    "${ACE_GEM5_ROOT}/configs/ace/se_o3.py" --scope whole --cpu o3 \
    "${BUILD_DIR}/ace_smoke_static.elf"
  cat "${BUILD_DIR}/m5out/guest.bin"
fi
