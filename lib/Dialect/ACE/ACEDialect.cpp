#include "ace/Dialect/ACE/ACEDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::ace;

#include "ace/Dialect/ACE/ACEOpsDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "ace/Dialect/ACE/ACETypes.cpp.inc"
#define GET_OP_CLASSES
#include "ace/Dialect/ACE/ACEOps.cpp.inc"

void ACEDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "ace/Dialect/ACE/ACETypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "ace/Dialect/ACE/ACEOps.cpp.inc"
      >();
}
