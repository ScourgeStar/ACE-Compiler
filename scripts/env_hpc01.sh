#!/usr/bin/env bash
# Standard environment paths on `ssh hpc01` (/share/hlx/ACE, Kunpeng aarch64)

export ACE_WORKSPACE="${ACE_WORKSPACE:-/share/hlx/ACE}"
export ACE_TOOLCHAIN_ROOT="${ACE_TOOLCHAIN_ROOT:-${ACE_WORKSPACE}/toolchain}"
export ACE_CONDA_ENV="${ACE_CONDA_ENV:-${ACE_TOOLCHAIN_ROOT}/env}"
export ACE_MLIR_SDK="${ACE_MLIR_SDK:-${ACE_TOOLCHAIN_ROOT}/mlir-sdk}"

export PATH="${ACE_TOOLCHAIN_ROOT}/bin:${ACE_CONDA_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${ACE_MLIR_SDK}/lib:${ACE_CONDA_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export ACE_LLVM_ROOT="${ACE_WORKSPACE}/llvm"
export ACE_LLVM_SRC="${ACE_LLVM_ROOT}/src"
export ACE_LLC="${ACE_LLVM_ROOT}/build/bin/llc"
export ACE_CMAKE="${ACE_CONDA_ENV}/bin/cmake"
export ACE_NINJA="${ACE_CONDA_ENV}/bin/ninja"
export ACE_GEM5_ROOT="${ACE_WORKSPACE}/gem5"
export ACE_GEM5_PREBUILT="${ACE_GEM5_ROOT}/build/X86"

# Host aarch64 C/C++ compilers & Guest x86_64 static cross-compiler
export ACE_HOST_CC="${ACE_HOST_CC:-${ACE_TOOLCHAIN_ROOT}/bin/host-gcc}"
export ACE_HOST_CXX="${ACE_HOST_CXX:-${ACE_TOOLCHAIN_ROOT}/bin/host-g++}"
export ACE_X86_CC="${ACE_X86_CC:-${ACE_TOOLCHAIN_ROOT}/bin/x86_64-linux-gnu-gcc}"

# Out-of-tree MLIR 22.1.8 SDK + LLVM 24 ACEv1 llc backend
export ACE_MLIR_DIR="${ACE_MLIR_DIR:-${ACE_MLIR_SDK}/lib/cmake/mlir}"
export ACE_LLVM_CMAKE_DIR="${ACE_LLVM_CMAKE_DIR:-${ACE_MLIR_SDK}/lib/cmake/llvm}"
export ACE_MLIR_OPT="${ACE_MLIR_OPT:-${ACE_MLIR_SDK}/bin/mlir-opt}"
export ACE_MLIR_TRANSLATE="${ACE_MLIR_TRANSLATE:-${ACE_MLIR_SDK}/bin/mlir-translate}"
export ACE_FILECHECK="${ACE_FILECHECK:-${ACE_LLVM_ROOT}/build/bin/FileCheck}"

# Disable 13950hx E-core taskset default on 256-thread hpc01
export ACE_TASKSET="${ACE_TASKSET-}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

