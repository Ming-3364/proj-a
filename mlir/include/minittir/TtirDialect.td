// dialect 定义 + op/type 的公共基类。
// 拆出来的原因：TtirOps.td 与 TtirTypes.td 都要 include 它（避免循环）。
#ifndef MINITTR_TTIR_DIALECT
#define MINITTR_TTIR_DIALECT
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Ttir_Dialect : Dialect {
  let name = "ttir";
  let cppNamespace = "::minittir";
  let summary = "minitriton tensor-level IR (no layout, no threads)";
  // 让 tblgen 生成 parseType/printType 的分发骨架（我们的类型实现 mnemonic 解析）
  let useDefaultTypePrinterParser = 1;
}

class Ttir_Op<string mnemonic, list<Trait> traits = []>
    : Op<Ttir_Dialect, mnemonic, traits>;

class Ttir_Type<string name, string typeMnemonic>
    : TypeDef<Ttir_Dialect, name> {
  let mnemonic = typeMnemonic;
}

def Ttir_PtrType : Ttir_Type<"Ptr", "ptr"> {
  let summary = "pointer to a typed element in global memory";
  let parameters = (ins "::mlir::Type":$pointee);
  let assemblyFormat = "`<` $pointee `>`";
}

// 指针类型的类型约束，供 op 的 arguments 使用
def Ttir_Ptr : 
  Type<
    CPred<"::llvm::isa<::minittir::PtrType>($_self)">, 
    "ttir pointer"
  >;
#endif // MINITTR_TTIR_DIALECT
