add_mlir_dialect_library(MLIRACEDialect
  ACEDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/ace/Dialect/ACE

  DEPENDS
  MLIRACEOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
)
