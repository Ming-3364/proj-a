# MLIR out-of-tree 环境配方（已实测通过）

> 目标：不构建 LLVM、不写 CMake，用 brew 的预编译 MLIR，把我们的方言以**插件**形式注入 `mlir-opt`。
> 状态：**spike 已通过** —— `mlir-opt --load-dialect-plugin=build/libminittir.dylib tests/spike.mlir` 能解析打印 `ttir.add`。

## 环境事实（本机实测）

| 项 | 值 |
|---|---|
| LLVM | Homebrew `llvm@20` **20.1.8**，路径 `/opt/homebrew/opt/llvm@20` |
| 有 | `mlir-tblgen`、`mlir-opt`、`mlir-translate`、`llc`、`include/mlir`（26 个目录）、329 个 `libMLIR*.dylib` |
| 没有 | **任何 `.cmake` 配置**（`find -name '*.cmake'` = 0），所以 `find_package(MLIR)` 不可用 |
| 没有 | Python bindings |

结论：**Makefile + tblgen + clang++**，不依赖 CMake。

## 四个 TableGen 产物

```bash
B=/opt/homebrew/opt/llvm@20
$B/bin/mlir-tblgen -gen-dialect-decls TtirOps.td -I $B/include -o inc/TtirDialect.h.inc
$B/bin/mlir-tblgen -gen-dialect-defs  TtirOps.td -I $B/include -o inc/TtirDialect.cpp.inc
$B/bin/mlir-tblgen -gen-op-decls      TtirOps.td -I $B/include -o inc/TtirOps.h.inc
$B/bin/mlir-tblgen -gen-op-defs       TtirOps.td -I $B/include -o inc/TtirOps.cpp.inc
```

生成的代码形状（决定了头文件怎么写）：

- `TtirDialect.h.inc`：自带 `namespace minittir { class TtirDialect ... }` + `MLIR_DECLARE_EXPLICIT_TYPE_ID`
- `TtirDialect.cpp.inc`：构造函数（内部调 `initialize()`）+ `MLIR_DEFINE_EXPLICIT_TYPE_ID`
- `TtirOps.h.inc`：先 `namespace minittir { class AddOp; }`，然后 `#ifdef GET_OP_CLASSES` 块
- `TtirOps.cpp.inc`：`#ifdef GET_OP_LIST`（供 `addOperations<>`）与 `GET_OP_CLASSES` 定义

所以头文件三层：

```cpp
// TtirDialect.h
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "minittir/TtirDialect.h.inc"

// TtirOps.h
#include "minittir/TtirDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"   // ★ 见坑 1
#define GET_OP_CLASSES
#include "minittir/TtirOps.h.inc"
```

`.cpp` 侧：

```cpp
// TtirDialect.cpp
#include "minittir/TtirDialect.cpp.inc"      // 构造函数
void TtirDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "minittir/TtirOps.cpp.inc"
      >();
}

// TtirOps.cpp
#define GET_OP_CLASSES
#include "minittir/TtirOps.cpp.inc"
```

## 插件入口

```cpp
extern "C" ::mlir::DialectPluginLibraryInfo mlirGetDialectPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "minittir", "0.1.0",
          [](::mlir::DialectRegistry *r) { r->insert<::minittir::TtirDialect>(); }};
}
```

链接（macOS）：

```bash
clang++ -shared -undefined dynamic_lookup -o build/libminittir.dylib build/*.o
```

`-undefined dynamic_lookup` 是关键：MLIR 符号留给宿主 `mlir-opt` 解析，插件不链接 329 个 dylib。

## 四个坑（都真实踩到了）

| # | 坑 | 现象 | 解法 |
|---|---|---|---|
| 1 | `Pure` 的依赖没带全 | `no member named 'ConditionallySpeculatable' in namespace 'mlir'` | `.td` 里 `include "mlir/Interfaces/SideEffectInterfaces.td"`；`.h` 里 `#include "mlir/Interfaces/SideEffectInterfaces.h"` |
| 2 | `SameOperandsAndResultType` 不是可用的 td trait | `Variable not defined: 'SameOperandsAndResultType'` | 用 `AllTypesMatch<["lhs","rhs","result"]>`（在 `OpBase.td`） |
| 3 | `assemblyFormat` 没给 result 类型 | `type of result #0 ... is not buildable` | 写 `:` `type($result)`（或用 inferType 类 trait） |
| 4 | macOS `sed -i` | `invalid command code T` | 用 `sed -i ''` |

## 验证

```bash
make -C mlir spike        # 或根目录 make mlir-spike
```

期望输出：

```mlir
module {
  func.func @add(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
    %0 = ttir.add %arg0, %arg1 : tensor<16xf32>
    return %0 : tensor<16xf32>
  }
}
```

已纳入回归：`tests/test_mlir_plugin.py`（没有 mlir-opt 时自动 skip）。

## R1 新增的四个坑（把 TTIR 扩到 6 op + 1 类型时踩到）

| # | 坑 | 现象 | 解法 |
|---|---|---|---|
| 5 | `useDefaultTypePrinterParser` 要求**类型与 dialect 同一次 tblgen** | 类型拆分到另一个 .td 后，dialect 生成的 parseType 不知道类型表 | 把 TypeDef 放进 `TtirDialect.td`，typedef 也从它生成 |
| 6 | 每个 `.cpp.inc` 的 `GET_*` 只能展开一次，而 `addTypes<T>()` 需要**完整的 storage 类型** | `incomplete type 'PtrTypeStorage' used in type trait` | 三个 `.cpp.inc`（dialect/types/ops）放进**同一个 TU** 展开 |
| 7 | 带属性的 op 会自动带 bytecode 接口 | `no member named 'BytecodeOpInterface'` | `#include "mlir/Bytecode/BytecodeOpInterface.h"` |
| 8 | `assemblyFormat` 里每个操作数类型都必须可推导，标点要反引号 | `type of operand #1 is not buildable` / `expected literal, variable...` | 写 `type($mask)`；标点写成 `` `<` `` `` `,` `` `` `->` `` |

## R2-S1 新增的坑（定义布局属性时）

| # | 坑 | 现象 | 解法 |
|---|---|---|---|
| 9 | `ArrayRefParameter` 的**自动** assemblyFormat 解析器只吃单值 | `expected integer value`（遇到 `[`） | 用 `hasCustomAssemblyFormat = 1` 手写 parse/print |
| 10 | 手写 `parseOptionalRSquare()` 的语义容易搞反 | `expected ','`（实际停在 `[` 后面一个字符） | **不要手搓列表**，用 `AsmParser::parseCommaSeparatedList(Delimiter::Square, ...)` |
| 11 | `DenseI64ArrayAttr` 是**约束**不是参数类型 | `Missing cppType field in Attribute/Type parameter` | 参数用 `ArrayRefParameter<"unsigned">`，别用 `DenseI64ArrayAttr` |

最终语法：`#ttgir.blocked<[8], [32], [4], [0]>`（sizePerThread / threadsPerWarp / warpsPerCTA / order）。

## R2-S3 新增的坑（写第一个 pass 时）

| # | 坑 | 现象 | 解法 |
|---|---|---|---|
| 12 | 插件 pass **不能用快捷开关** | `Unknown command line argument '--ttir-to-ttgir'` | 用 `--pass-pipeline='builtin.module(func.func(ttir-to-ttgir))'` |
| 13 | 方言是**按需加载**的 | `storage uniquer isn't initialized: the dialect was likely not loaded` | pass 开头 `ctx->getOrLoadDialect<TtgirDialect>()` |
| 14 | pass 带 `Option<>` 成员时不可拷贝 | `call to implicitly-deleted copy constructor`（`PassRegistration<T>` 需要拷贝） | 先写死参数，或用 `Option` 之外的手段；R2 直接硬编码 numWarps=4 |

另外一条经验：**SSA 值的类型由定义 op 拥有**，所以"给所有 tensor 挂编码"只需
遍历每个 op 的 results 调 `setType()`，使用者立刻看到新类型——不需要改写使用者。

## 下一步

1. 扩充 TTIR op 集合（`load/store/arange/const`），按 `docs/spec/language-subset.md`。
2. 加第一个 pass：`ttir-to-ttgir`（layout 与线程映射的诞生处）。
3. 加 `mlir-opt --load-pass-plugin` 的验证用例。
