#!/usr/bin/env bash
# Configure & build ACE-Compiler (`ace-opt`) out-of-tree against MLIR 22 SDK.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "${REPO_ROOT}/scripts/env_hpc01.sh" ]] && [[ -d "/share/hlx/ACE" && ! -d "/home/scourgestar/workspace" ]]; then
  source "${REPO_ROOT}/scripts/env_hpc01.sh"
  TASKSET_PREFIX="${ACE_TASKSET-}"
  EXTRA_CMAKE_ARGS=(
    -DCMAKE_C_COMPILER="${ACE_HOST_CC}"
    -DCMAKE_CXX_COMPILER="${ACE_HOST_CXX}"
    -DCMAKE_INSTALL_RPATH="${ACE_MLIR_SDK}/lib;${ACE_CONDA_ENV}/lib"
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  )
else
  source "${REPO_ROOT}/scripts/env_13950hx.sh"
  TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"
  EXTRA_CMAKE_ARGS=()
fi

BUILD_DIR="${ACE_COMPILER_BUILD_DIR:-${REPO_ROOT}/build/ace-compiler}"
mkdir -p "$BUILD_DIR"

"$ACE_CMAKE" -G Ninja -S "$REPO_ROOT" -B "$BUILD_DIR" \
  -DCMAKE_MAKE_PROGRAM="$ACE_NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR="${ACE_MLIR_DIR}" \
  -DLLVM_DIR="${ACE_LLVM_CMAKE_DIR}" \
  -DACE_ENABLE_MLIR=ON \
  -DACE_ENABLE_DDR_PIM=ON \
  "${EXTRA_CMAKE_ARGS[@]}"

# shellcheck disable=SC2086
$TASKSET_PREFIX "$ACE_NINJA" -C "$BUILD_DIR" -j"${JOBS:-32}" ace-opt
echo "Built ace-opt: ${BUILD_DIR}/tools/ace-opt/ace-opt"
