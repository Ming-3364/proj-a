// TTGIR（tile 级 IR）：布局住在这里。
//
// 设计要点（与 Triton 一致）：布局是**属性**，挂在 builtin tensor 的 encoding 槽上，
// 不是新的张量类型、也不是新算子。所以 TTGIR 与 TTIR 的 op 集合完全相同，
// 区别只在"类型上有没有 encoding"。
#ifndef MINITTR_TTGIR_DIALECT
#define MINITTR_TTGIR_DIALECT
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

def Ttgir_Dialect : Dialect {
  let name = "ttgir";
  let cppNamespace = "::minittir::ttgir";
  let summary = "minitriton tile-level IR: layouts live here";
  let useDefaultAttributePrinterParser = 1;
}

class Ttgir_Attr<string name, string attrMnemonic>
    : AttrDef<Ttgir_Dialect, name> {
  let mnemonic = attrMnemonic;
}

// blocked 布局：张量元素 -> (线程, 线程内序号) 的映射。
// 恒等式: prod(sizePerThread) * prod(threadsPerWarp) * prod(warpsPerCTA) == numel
def BlockedEncodingAttr : Ttgir_Attr<"Blocked", "blocked"> {
  let summary = "blocked layout: how tensor elements map to threads";
  let parameters = (ins
      ArrayRefParameter<"unsigned">:$sizePerThread,
      ArrayRefParameter<"unsigned">:$threadsPerWarp,
      ArrayRefParameter<"unsigned">:$warpsPerCTA,
      ArrayRefParameter<"unsigned">:$order);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}
#endif // MINITTR_TTGIR_DIALECT
