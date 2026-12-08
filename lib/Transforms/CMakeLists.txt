add_mlir_library(MLIRACETransforms
  ACEHeteroPasses.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/ace/Transforms

  DEPENDS
  MLIRACETransformsIncGen

  LINK_LIBS PUBLIC
  MLIRACEDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRPass
)
