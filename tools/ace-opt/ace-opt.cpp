#include "ace/Conversion/ACEToLLVM/ACEToLLVM.h"
#include "ace/Dialect/ACE/ACEDialect.h"
#include "ace/Transforms/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::ace::registerACETransformsPasses();
  mlir::ace::registerACEToLLVMPass();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  registry.insert<mlir::ace::ACEDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "ACE-Compiler modular optimizer\n", registry));
}
