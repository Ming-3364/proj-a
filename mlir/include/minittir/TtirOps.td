// TTIR 算子集合（R1：够表达一个完整 vector-add kernel）。
//
// 设计原则：只定义 Triton 特有的语义；纯算术交给 arith（addf/addi/cmpi/muli）。
// 对照 Triton：tt.get_program_id / tt.make_range / tt.splat / tt.addptr / tt.load / tt.store
#ifndef MINITTR_TTIR_OPS
#define MINITTR_TTIR_OPS
include "TtirDialect.td"

def Ttir_ProgramIdOp : Ttir_Op<"program_id", [Pure]> {
  let hasVerifier = 1;
  let summary = "current program (CTA) id along an axis";
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "`axis` `=` $axis attr-dict `:` type($result)";
}

// 语义：start 起、长度 size 的连续整数张量。
// 用 SSA 的 start（而不是属性）是为了让 pid*BLOCK 能直接进来，省掉一次 broadcast。
def Ttir_ArangeOp : Ttir_Op<"arange", [Pure]> {
  let hasVerifier = 1;
  let summary = "tensor of consecutive i32 starting at %start";
  let arguments = (ins I32:$start, I32Attr:$size);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$start `,` $size attr-dict `:` type($start) `->` type($result)";
}

def Ttir_SplatOp : Ttir_Op<"splat", [Pure]> {
  let hasVerifier = 1;
  let summary = "broadcast a scalar to a tensor";
  let arguments = (ins AnyType:$value);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$value attr-dict `:` type($value) `->` type($result)";
}

def Ttir_AddPtrOp : Ttir_Op<"addptr", [Pure]> {
  let hasVerifier = 1;
  let summary = "base pointer + per-element offsets -> tensor of pointers";
  let arguments = (ins Ttir_Ptr:$base, AnyRankedTensor:$offsets);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat =
      "$base `,` $offsets attr-dict `:` type($base) `,` type($offsets) `->` type($result)";
}

// mask 与 other 都做成必需：R1 的目标 kernel 总是带 mask，
// 避免 Optional<> 带来的解析分支（少一处出错的地方）。
def Ttir_LoadOp : Ttir_Op<"load", [Pure]> {
  let hasVerifier = 1;
  let summary = "masked gather from a tensor of pointers";
  let arguments = (ins AnyRankedTensor:$ptrs, AnyRankedTensor:$mask, F64Attr:$other);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$ptrs `,` $mask attr-dict `:` type($ptrs) `,` type($mask) `->` type($result)";
}

def Ttir_StoreOp : Ttir_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let hasVerifier = 1;
  let summary = "masked scatter to a tensor of pointers";
  let arguments = (ins AnyRankedTensor:$value, AnyRankedTensor:$ptrs, AnyRankedTensor:$mask);
  let assemblyFormat = "$value `,` $ptrs `,` $mask attr-dict `:` type($value) `,` type($ptrs) `,` type($mask)";
}
#endif // MINITTR_TTIR_OPS
