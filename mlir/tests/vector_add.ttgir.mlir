// S1 验收：布局属性 #ttgir.blocked 挂到 builtin tensor 的 encoding 槽上。
// 1024 = 8 (sizePerThread) × 32 (threadsPerWarp) × 4 (warpsPerCTA)
func.func @f(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32, #ttgir.blocked<[8], [32], [4], [0]>>
  return
}
