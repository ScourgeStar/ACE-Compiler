#!/usr/bin/env bash
# Standard environment paths on `ssh hep` (/home/hlx/workspace/ACE, 4-node Xeon Gold 6338 Slurm cluster)

export ACE_WORKSPACE="${ACE_WORKSPACE:-/home/hlx/workspace/ACE}"
export ACE_TOOLCHAIN_ROOT="${ACE_TOOLCHAIN_ROOT:-${ACE_WORKSPACE}/toolchain}"
export ACE_CONDA_BIN="${ACE_CONDA_BIN:-/home/hlx/.local/miniconda/bin}"
export ACE_MLIR_SDK="${ACE_MLIR_SDK:-${ACE_TOOLCHAIN_ROOT}/llvm-22}"

export PATH="${ACE_TOOLCHAIN_ROOT}/bin:${ACE_CONDA_BIN}:${PATH}"
export LD_LIBRARY_PATH="${ACE_MLIR_SDK}/lib:${ACE_TOOLCHAIN_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export ACE_LLVM_ROOT="${ACE_WORKSPACE}/llvm"
export ACE_LLVM_SRC="${ACE_LLVM_ROOT}/src"
export ACE_LLC="${ACE_LLVM_ROOT}/build/bin/llc"
export ACE_CMAKE="${ACE_CMAKE:-/usr/bin/cmake}"
export ACE_NINJA="${ACE_NINJA:-${ACE_CONDA_BIN}/ninja}"
export ACE_SDE="${ACE_SDE:-${ACE_TOOLCHAIN_ROOT}/sde/sde64}"
export ACE_GEM5_ROOT="${ACE_WORKSPACE}/gem5"
export ACE_GEM5_PREBUILT="${ACE_GEM5_ROOT}/build/X86"

# Out-of-tree MLIR 22.1 SDK + LLVM 24 ACEv1 llc backend
export ACE_MLIR_DIR="${ACE_MLIR_DIR:-${ACE_MLIR_SDK}/lib/cmake/mlir}"
export ACE_LLVM_CMAKE_DIR="${ACE_LLVM_CMAKE_DIR:-${ACE_MLIR_SDK}/lib/cmake/llvm}"
export ACE_MLIR_OPT="${ACE_MLIR_OPT:-${ACE_MLIR_SDK}/bin/mlir-opt}"
export ACE_MLIR_TRANSLATE="${ACE_MLIR_TRANSLATE:-${ACE_MLIR_SDK}/bin/mlir-translate}"
export ACE_FILECHECK="${ACE_FILECHECK:-${ACE_MLIR_SDK}/bin/FileCheck}"

# Raise soft open-files limit without sudo (hard limit on hep is 524288)
ulimit -n 65536 2>/dev/null || true

# Disable 13950hx E-core taskset default inside Slurm cgroups
export ACE_TASKSET="${ACE_TASKSET-}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
