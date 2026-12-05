// TTIR -> TTGIR：给所有 shaped 类型挂上 blocked 布局。
//
// R2 范围：只处理 1-D 张量；布局参数按 num-warps 推导（每线程连续 sizePerThread 个）。
// 不做的事：不插 convert_layout、不选"更好的"布局（那是 K3）。
//
// 两个断言（S2 的全局部分）：
//   入口：输入里不能已有 encoding（否则重复转换会叠加编码，静默产生垃圾）
//   出口：转换后每个 shaped 类型都必须有 encoding（防漏改）
#include "minittir/TtirOps.h"
#include "minittir/TtgirAttrs.h"
#include "minittir/TtgirDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace minittir {

namespace {
constexpr unsigned kThreadsPerWarp = 32;
constexpr unsigned kNumWarps = 4;
} // namespace

// 默认布局：每线程连续 sizePerThread 个元素。
// 若 numel 不能被 32*numWarps 整除，就退化为 sizePerThread=1（布局会重复覆盖，合法）。
static ttgir::BlockedAttr defaultBlockedFor(MLIRContext *ctx, int64_t numel,
                                     unsigned numWarps) {
  unsigned perThread = 1;
  int64_t tile = static_cast<int64_t>(kThreadsPerWarp) * numWarps;
  if (numel > 0 && tile > 0 && numel % tile == 0)
    perThread = static_cast<unsigned>(numel / tile);
  SmallVector<unsigned> spt{perThread};
  SmallVector<unsigned> tpw{kThreadsPerWarp};
  SmallVector<unsigned> wpc{numWarps};
  SmallVector<unsigned> order{0};
  return ttgir::BlockedAttr::get(ctx, spt, tpw, wpc, order);
}

static Type encodeType(Type t, unsigned numWarps) {
  auto rt = dyn_cast<RankedTensorType>(t);
  if (!rt || rt.getEncoding() || rt.getRank() != 1)
    return t; // 非张量 / 已有编码 / 非 1-D：原样返回
  return RankedTensorType::get(
      rt.getShape(), rt.getElementType(),
      defaultBlockedFor(rt.getContext(), rt.getNumElements(), numWarps));
}

struct TtirToTtgirPass
    : public PassWrapper<TtirToTtgirPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TtirToTtgirPass)

  StringRef getArgument() const final { return "ttir-to-ttgir"; }
  StringRef getDescription() const final {
    return "attach blocked layouts to all shaped types (TTIR -> TTGIR)";
  }

  void runOnOperation() override {
    func::FuncOp f = getOperation();

    // 关键：方言是按需加载的。输入是纯 TTIR 时 ttgir 还没被加载，
    // 直接 BlockedAttr::get() 会因 storage uniquer 未初始化而崩溃。
    (void)f.getContext()->getOrLoadDialect<ttgir::TtgirDialect>();

    // ---- 入口断言：不应已有编码 ----
    bool alreadyEncoded = false;
    f.walk([&](Operation *op) {
      for (Value r : op->getResults())
        if (auto rt = dyn_cast<RankedTensorType>(r.getType()))
          if (rt.getEncoding())
            alreadyEncoded = true;
    });
    if (alreadyEncoded) {
      f.emitError() << "input already carries encodings; --ttir-to-ttgir "
                       "expects pure TTIR (run it only once)";
      return signalPassFailure();
    }

    // ---- 函数签名 + entry block 参数 ----
    auto fnTy = f.getFunctionType();
    SmallVector<Type> ins(fnTy.getInputs().begin(), fnTy.getInputs().end());
    for (Type &t : ins)
      t = encodeType(t, kNumWarps);
    f.setType(FunctionType::get(f.getContext(), ins, fnTy.getResults()));
    for (auto [arg, t] : llvm::zip(f.getArguments(), ins))
      arg.setType(t);

    // ---- 逐 op 改结果类型 ----
    // SSA 值的类型由定义 op 拥有：改这里，所有使用者立刻看到新类型。
    f.walk([&](Operation *op) {
      for (Value r : op->getResults())
        r.setType(encodeType(r.getType(), kNumWarps));
    });

    // ---- 出口断言：全部带编码 ----
    bool missing = false;
    f.walk([&](Operation *op) {
      for (Value r : op->getResults())
        if (auto rt = dyn_cast<RankedTensorType>(r.getType()))
          if (!rt.getEncoding())
            missing = true;
    });
    if (missing) {
      f.emitError() << "some shaped types still have no encoding after "
                       "--ttir-to-ttgir";
      return signalPassFailure();
    }
  }
};

extern "C" ::mlir::PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return ::mlir::PassPluginLibraryInfo{
      MLIR_PLUGIN_API_VERSION, "minittir-passes", "0.1.0", []() {
        ::mlir::PassRegistration<::minittir::TtirToTtgirPass>();
      }};
}

} // namespace minittir
