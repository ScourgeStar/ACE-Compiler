cmake_minimum_required(VERSION 3.24)
project(ACECompiler LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ACE_ENABLE_MLIR "Build out-of-tree MLIR ACE dialect and passes" ON)
option(ACE_ENABLE_DDR_PIM "Enable DDR DIMM-PIM heterogeneous partition and profile passes" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

if(ACE_ENABLE_MLIR)
  find_package(MLIR REQUIRED CONFIG)
  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)

  include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
  include_directories(${PROJECT_BINARY_DIR}/include)
  add_definitions(${LLVM_DEFINITIONS})
  if(ACE_ENABLE_DDR_PIM)
    add_definitions(-DACE_ENABLE_DDR_PIM=1)
  endif()

  add_subdirectory(include/ace)
  add_subdirectory(lib)
  add_subdirectory(tools)
endif()
