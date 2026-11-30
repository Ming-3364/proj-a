// TTIR 的语义校验（L2）：ODS 只管"结构"，这里管"意思"。
//
// 为什么值得单独写：tiling pass 会依赖 shape/mask 一致性；
// 若等 lowering 阶段才发现错误，报错点会离真因很远。
#include "minittir/TtirOps.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"

using namespace mlir;

namespace minittir {

static RankedTensorType asTensor(Type t) { return dyn_cast<RankedTensorType>(t); }

static LogicalResult sameShape(Operation *op, RankedTensorType a, RankedTensorType b,
                               StringRef what) {
  if (a.getShape() != b.getShape())
    return op->emitOpError()
           << what << " shape mismatch: " << a.getShape() << " vs " << b.getShape();
  return success();
}

static LogicalResult requirePtrTensor(Operation *op, Type t, StringRef what,
                                      RankedTensorType *out = nullptr) {
  auto rt = asTensor(t);
  if (!rt)
    return op->emitOpError() << what << " must be a ranked tensor of !ttir.ptr";
  if (!isa<PtrType>(rt.getElementType()))
    return op->emitOpError() << what << " element type must be !ttir.ptr, got "
                             << rt.getElementType();
  if (out)
    *out = rt;
  return success();
}

LogicalResult ProgramIdOp::verify() {
  if (getAxis() < 0)
    return emitOpError() << "axis must be >= 0, got " << getAxis();
  return success();
}

LogicalResult ArangeOp::verify() {
  auto rt = asTensor(getResult().getType());
  if (!rt || rt.getRank() != 1)
    return emitOpError() << "result must be a 1-D ranked tensor";
  if (!rt.getElementType().isInteger(32))
    return emitOpError() << "result element type must be i32";
  if (rt.getDimSize(0) != static_cast<int64_t>(getSize()))
    return emitOpError() << "result length " << rt.getDimSize(0)
                         << " != size attribute " << getSize();
  if (!getStart().getType().isInteger(32))
    return emitOpError() << "start must be i32";
  return success();
}

LogicalResult SplatOp::verify() {
  if (isa<ShapedType>(getValue().getType()))
    return emitOpError() << "value must be a scalar, got " << getValue().getType();
  auto rt = asTensor(getResult().getType());
  if (!rt)
    return emitOpError() << "result must be a ranked tensor";
  if (rt.getElementType() != getValue().getType())
    return emitOpError() << "result element type must equal value type";
  return success();
}

LogicalResult AddPtrOp::verify() {
  auto offs = asTensor(getOffsets().getType());
  if (!offs)
    return emitOpError() << "offsets must be a ranked tensor";
  if (!offs.getElementType().isIntOrIndex())
    return emitOpError() << "offsets element type must be integer, got "
                         << offs.getElementType();

  auto res = asTensor(getResult().getType());
  if (!res)
    return emitOpError() << "result must be a ranked tensor of !ttir.ptr";
  auto resPtr = dyn_cast<PtrType>(res.getElementType());
  if (!resPtr)
    return emitOpError() << "result element type must be !ttir.ptr";
  if (resPtr.getPointee() != getBase().getType().cast<PtrType>().getPointee())
    return emitOpError() << "result pointee type must equal base pointee type";
  if (failed(sameShape(*this, offs, res, "result")))
    return failure();
  return success();
}

LogicalResult LoadOp::verify() {
  RankedTensorType ptrs;
  if (failed(requirePtrTensor(*this, getPtrs().getType(), "ptrs", &ptrs)))
    return failure();

  auto mask = asTensor(getMask().getType());
  if (!mask)
    return emitOpError() << "mask must be a ranked tensor";
  if (!mask.getElementType().isInteger(1))
    return emitOpError() << "mask element type must be i1, got " << mask.getElementType();
  if (failed(sameShape(*this, ptrs, mask, "mask")))
    return failure();

  auto res = asTensor(getResult().getType());
  if (!res)
    return emitOpError() << "result must be a ranked tensor";
  auto pointee = dyn_cast<PtrType>(ptrs.getElementType()).getPointee();
  if (res.getElementType() != pointee)
    return emitOpError() << "result dtype " << res.getElementType()
                         << " must equal pointee type " << pointee;
  if (failed(sameShape(*this, ptrs, res, "result")))
    return failure();
  return success();
}

LogicalResult StoreOp::verify() {
  RankedTensorType ptrs;
  if (failed(requirePtrTensor(*this, getPtrs().getType(), "ptrs", &ptrs)))
    return failure();

  auto mask = asTensor(getMask().getType());
  if (!mask)
    return emitOpError() << "mask must be a ranked tensor";
  if (!mask.getElementType().isInteger(1))
    return emitOpError() << "mask element type must be i1, got " << mask.getElementType();
  if (failed(sameShape(*this, ptrs, mask, "mask")))
    return failure();

  auto val = asTensor(getValue().getType());
  if (!val)
    return emitOpError() << "value must be a ranked tensor";
  auto pointee = dyn_cast<PtrType>(ptrs.getElementType()).getPointee();
  if (val.getElementType() != pointee)
    return emitOpError() << "value dtype " << val.getElementType()
                         << " must equal pointee type " << pointee;
  if (failed(sameShape(*this, ptrs, val, "value")))
    return failure();
  return success();
}

} // namespace minittir
