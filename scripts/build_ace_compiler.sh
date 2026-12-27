#!/usr/bin/env bash
# Configure & build ACE-Compiler (`ace-opt`) out-of-tree against MLIR 22 SDK.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO_ROOT/scripts/framework_env.sh"
EXTRA_CMAKE_ARGS=()
TASKSET_PREFIX="${ACE_TASKSET-}"
if [[ "$framework_host" == hpc01 ]]; then
  EXTRA_CMAKE_ARGS=(
    -DCMAKE_C_COMPILER="${ACE_HOST_CC}"
    -DCMAKE_CXX_COMPILER="${ACE_HOST_CXX}"
    -DCMAKE_INSTALL_RPATH="${ACE_MLIR_SDK}/lib;${ACE_CONDA_ENV}/lib"
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  )
elif [[ "$framework_host" == hep ]]; then
  # Use the allotted CPU set and the cluster's known-good C++ Release flags.
  EXTRA_CMAKE_ARGS=("-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG")
elif [[ -z "${SLURM_JOB_ID:-}" ]]; then
  TASKSET_PREFIX="${ACE_TASKSET-taskset -c 16-31}"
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
$TASKSET_PREFIX "$ACE_NINJA" -C "$BUILD_DIR" -j"${JOBS:-${SLURM_CPUS_PER_TASK:-4}}" ace-opt
echo "Built ace-opt: ${BUILD_DIR}/tools/ace-opt/ace-opt"
