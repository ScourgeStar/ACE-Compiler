add_mlir_library(MLIRACETransforms
  ACESwingModuloPipelining.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/ace/Transforms

  DEPENDS
  MLIRACETransformsIncGen

  LINK_LIBS PUBLIC
  MLIRACEDialect
  MLIRFuncDialect
  MLIRSCF
  MLIRPass
)
