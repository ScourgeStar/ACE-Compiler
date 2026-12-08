#!/usr/bin/env bash
# Build MLIR + LLVM 24 (PR #208408 ACEv1) from local cached source tree on `ssh 13950hx`.
# Note: GCC 15.2.0 has an internal compiler error on two files at -O3; -O2 is fast and safe.
set -euo pipefail
source "$(dirname "$0")/env_13950hx.sh"

BUILD_DIR="${ACE_LLVM_ROOT}/build-mlir-acev1"
mkdir -p "$BUILD_DIR"

"$ACE_CMAKE" -G Ninja -S "${ACE_LLVM_SRC}/llvm" -B "$BUILD_DIR" \
  -DCMAKE_MAKE_PROGRAM="$ACE_NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DLLVM_TARGETS_TO_BUILD="X86" \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF \
  -DLLVM_ENABLE_Z3_SOLVER=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBEDIT=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_PARALLEL_LINK_JOBS=2 \
  -DLLVM_ENABLE_ASSERTIONS=ON

TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"
# shellcheck disable=SC2086
NINJA_STATUS='[%f/%t %e] ' $TASKSET_PREFIX "$ACE_NINJA" -C "$BUILD_DIR" -j"${JOBS:-14}" \
  llc mlir-opt mlir-translate mlir-tblgen llvm-tblgen FileCheck
