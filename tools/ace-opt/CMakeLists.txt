get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

set(register_libs "")
if(TARGET MLIRRegisterAllDialects)
  list(APPEND register_libs MLIRRegisterAllDialects)
endif()
if(TARGET MLIRRegisterAllPasses)
  list(APPEND register_libs MLIRRegisterAllPasses)
endif()

add_llvm_executable(ace-opt ace-opt.cpp)
llvm_update_compile_flags(ace-opt)
target_link_libraries(ace-opt PRIVATE
  ${register_libs}
  ${dialect_libs}
  ${conversion_libs}
  MLIRACEDialect
  MLIRACETransforms
  MLIRACEToLLVM
  MLIROptLib
)
mlir_check_all_link_libraries(ace-opt)
