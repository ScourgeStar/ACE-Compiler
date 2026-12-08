#!/usr/bin/env bash
# Standard environment paths on `ssh 13950hx` (/home/scourgestar/workspace)

export ACE_WORKSPACE="${ACE_WORKSPACE:-/home/scourgestar/workspace}"
export ACE_LLVM_ROOT="${ACE_WORKSPACE}/ace_six_baselines_20261124/llvm"
export ACE_LLVM_SRC="${ACE_LLVM_ROOT}/src"
export ACE_LLC="${ACE_LLVM_ROOT}/build/bin/llc"
export ACE_CMAKE="${ACE_LLVM_ROOT}/tools/cmake/data/bin/cmake"
export ACE_NINJA="${ACE_LLVM_ROOT}/tools/ninja-1.13.2.data/scripts/ninja"
export ACE_SDE="${ACE_WORKSPACE}/ace_six_baselines_20261124/tools/sde/sde64"
export ACE_LIBXSMM_ROOT="${ACE_WORKSPACE}/ace_six_baselines_20261124/tools/libxsmm"
export ACE_ONEDNN_ROOT="${ACE_WORKSPACE}/ace-onednn-v314.BlcNeP"
export ACE_GEM5_ROOT="${ACE_WORKSPACE}/gem5"
export ACE_GEM5_PREBUILT="${ACE_WORKSPACE}/gem5_ace_bf16_o3/build/X86"

# Out-of-tree MLIR 22 SDK (system package) + LLVM 24 ACEv1 llc backend
export ACE_MLIR_DIR="${ACE_MLIR_DIR:-/usr/lib/llvm-22/lib/cmake/mlir}"
export ACE_LLVM_CMAKE_DIR="${ACE_LLVM_CMAKE_DIR:-/usr/lib/llvm-22/lib/cmake/llvm}"
export ACE_MLIR_OPT="${ACE_MLIR_OPT:-/usr/bin/mlir-opt-22}"
export ACE_MLIR_TRANSLATE="${ACE_MLIR_TRANSLATE:-/usr/bin/mlir-translate-22}"
export ACE_FILECHECK="${ACE_FILECHECK:-/usr/lib/llvm-22/bin/FileCheck}"
