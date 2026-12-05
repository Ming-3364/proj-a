// TTGIR 方言 + 布局属性的定义（单 TU，和 TtirDialect.cpp 同一套路）。
#include "minittir/TtgirDialect.h"
#include "minittir/TtgirAttrs.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "minittir/TtgirDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "minittir/TtgirAttrs.cpp.inc"

void minittir::ttgir::TtgirDialect::initialize() {
  addAttributes<BlockedAttr>();
}

namespace minittir::ttgir {

static ParseResult parseUnsignedList(AsmParser &p, SmallVectorImpl<unsigned> &out) {
  out.clear();
  return p.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() -> ParseResult {
    int64_t v = 0;
    if (p.parseInteger(v)) return failure();
    out.push_back(static_cast<unsigned>(v));
    return success();
  });
}

static void printUnsignedList(AsmPrinter &p, ArrayRef<unsigned> v) {
  p << "[";
  llvm::interleaveComma(v, p);
  p << "]";
}

Attribute BlockedAttr::parse(AsmParser &p, Type) {
  SmallVector<unsigned> spt, tpw, wpc, order;
  if (p.parseLess() || parseUnsignedList(p, spt) || p.parseComma() ||
      parseUnsignedList(p, tpw) || p.parseComma() || parseUnsignedList(p, wpc) ||
      p.parseComma() || parseUnsignedList(p, order) || p.parseGreater())
    return {};
  return BlockedAttr::get(p.getContext(), spt, tpw, wpc, order);
}

void BlockedAttr::print(AsmPrinter &p) const {
  p << "<";
  printUnsignedList(p, getSizePerThread());
  p << ", ";
  printUnsignedList(p, getThreadsPerWarp());
  p << ", ";
  printUnsignedList(p, getWarpsPerCTA());
  p << ", ";
  printUnsignedList(p, getOrder());
  p << ">";
}

} // namespace minittir::ttgir
