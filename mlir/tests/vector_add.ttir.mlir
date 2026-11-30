// R1 目标：用 TTIR 表达一个完整的 vector-add kernel。
//
// 对应 Triton:
//   pid  = tl.program_id(0)
//   offs = pid * BLOCK + tl.arange(0, BLOCK)
//   mask = offs < n
//   x = tl.load(a + offs, mask=mask, other=0.0)
//   y = tl.load(b + offs, mask=mask)
//   tl.store(c + offs, x + y, mask=mask)
func.func @add_kernel(%a: !ttir.ptr<f32>, %b: !ttir.ptr<f32>, %c: !ttir.ptr<f32>, %n: i32) {
  %blk = arith.constant 1024 : i32
  %pid = ttir.program_id axis = 0 : i32
  %base = arith.muli %pid, %blk : i32
  %offs = ttir.arange %base, 1024 : i32 -> tensor<1024xi32>
  %nvec = ttir.splat %n : i32 -> tensor<1024xi32>
  %mask = arith.cmpi slt, %offs, %nvec : tensor<1024xi32>

  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %pb = ttir.addptr %b, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %pc = ttir.addptr %c, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>

  %x = ttir.load %pa, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  %y = ttir.load %pb, %mask {other = 0.0 : f64} : tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xf32>
  %sum = arith.addf %x, %y : tensor<1024xf32>
  ttir.store %sum, %pc, %mask : tensor<1024xf32>, tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>
  return
}
