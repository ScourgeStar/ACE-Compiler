add_mlir_conversion_library(MLIRACEToLLVM
  LowerACEToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/ace/Conversion/ACEToLLVM

  LINK_LIBS PUBLIC
  MLIRACEDialect
  MLIRArithDialect
  MLIRArithToLLVM
  MLIRControlFlowDialect
  MLIRControlFlowToLLVM
  MLIRFuncDialect
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMemRefToLLVM
  MLIRPass
  MLIRSCFDialect
  MLIRSCFToControlFlow
  MLIRTransforms
  MLIRVectorDialect
  MLIRVectorToLLVM
)
