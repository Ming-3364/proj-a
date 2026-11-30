// 方言 + 类型 + 算子 的全部定义，集中在一个 TU 展开（MLIR 惯例）。
// 原因：同一份 .inc 的 GET_* 宏必须只展开一次；而 initialize() 里 addTypes/addOperations
// 又需要类型的完整定义（storage），所以它们必须同处一个翻译单元。
#include "minittir/TtirDialect.h"
#include "minittir/TtirOps.h"
#include "minittir/TtirTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace minittir;

#include "minittir/TtirDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "minittir/TtirTypes.cpp.inc"

#define GET_OP_CLASSES
#include "minittir/TtirOps.cpp.inc"

void TtirDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "minittir/TtirOps.cpp.inc"
      >();
  addTypes<PtrType>();
}
