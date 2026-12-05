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
  // 空消息：真正的内容由 verify 里的 emitError() 填充，避免两条诊断叠在一起
  auto diag = [&]() { return p.emitError(p.getCurrentLocation()); };
  if (failed(BlockedAttr::verify(diag, spt, tpw, wpc, order)))
    return {};
  return BlockedAttr::get(p.getContext(), spt, tpw, wpc, order);
}

// 布局自身的合法性（S2）：只看这个属性，不需要 op/module 上下文。
LogicalResult BlockedAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  ArrayRef<unsigned> sizePerThread,
                                  ArrayRef<unsigned> threadsPerWarp,
                                  ArrayRef<unsigned> warpsPerCTA,
                                  ArrayRef<unsigned> order) {
  unsigned rank = sizePerThread.size();
  if (rank == 0) return emitError() << "layout rank must be >= 1";
  if (threadsPerWarp.size() != rank || warpsPerCTA.size() != rank ||
      order.size() != rank)
    return emitError() << "sizePerThread/threadsPerWarp/warpsPerCTA/order must "
                          "have the same rank, got "
                       << rank << ", " << threadsPerWarp.size() << ", "
                       << warpsPerCTA.size() << ", " << order.size();

  for (unsigned v : sizePerThread)
    if (v == 0) return emitError() << "sizePerThread must be > 0";
  for (unsigned v : threadsPerWarp)
    if (v == 0) return emitError() << "threadsPerWarp must be > 0";
  for (unsigned v : warpsPerCTA)
    if (v == 0) return emitError() << "warpsPerCTA must be > 0";

  // order 必须是 0..rank-1 的排列
  SmallVector<bool> seen(rank, false);
  for (unsigned d : order) {
    if (d >= rank) return emitError() << "order element " << d << " out of range";
    if (seen[d]) return emitError() << "order must be a permutation, duplicate " << d;
    seen[d] = true;
  }
  return success();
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
