#!/usr/bin/env bash
# Configure & build ACE-Compiler (`ace-opt`) out-of-tree against MLIR 22 SDK on `ssh 13950hx`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${REPO_ROOT}/scripts/env_13950hx.sh"

BUILD_DIR="${ACE_COMPILER_BUILD_DIR:-${REPO_ROOT}/build/ace-compiler}"
mkdir -p "$BUILD_DIR"

TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

"$ACE_CMAKE" -G Ninja -S "$REPO_ROOT" -B "$BUILD_DIR" \
  -DCMAKE_MAKE_PROGRAM="$ACE_NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR="${ACE_MLIR_DIR}" \
  -DLLVM_DIR="${ACE_LLVM_CMAKE_DIR}" \
  -DACE_ENABLE_MLIR=ON \
  -DACE_ENABLE_DDR_PIM=ON

# shellcheck disable=SC2086
$TASKSET_PREFIX "$ACE_NINJA" -C "$BUILD_DIR" -j"${JOBS:-12}" ace-opt
echo "Built ace-opt: ${BUILD_DIR}/tools/ace-opt/ace-opt"
