add_mlir_conversion_library(MLIRACEToLLVM
  LowerACEToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/ace/Conversion/ACEToLLVM

  LINK_LIBS PUBLIC
  MLIRACEDialect
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPass
)
