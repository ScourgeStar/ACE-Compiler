#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "ace/Dialect/ACE/ACEOpsDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "ace/Dialect/ACE/ACETypes.h.inc"
#define GET_OP_CLASSES
#include "ace/Dialect/ACE/ACEOps.h.inc"
