# minitriton 的 MLIR 部分（C++ 方言 + pass），以插件形式注入 stock mlir-opt。
#
# 为什么不用 CMake：Homebrew 的 llvm@20 不带任何 .cmake 配置，find_package(MLIR) 不可用。
# 只需要 tblgen + clang++ 两条命令。
#
# 关键：插件链接时用 -undefined dynamic_lookup，MLIR 符号由宿主 mlir-opt 提供。
LLVM   ?= /opt/homebrew/opt/llvm@20
TBLGEN := $(LLVM)/bin/mlir-tblgen
CXX    := $(LLVM)/bin/clang++
MLIROP := $(LLVM)/bin/mlir-opt

TDINC    := -I$(LLVM)/include -Iinclude/minittir
CXXFLAGS := $(shell $(LLVM)/bin/llvm-config --cxxflags) -fPIC -fvisibility-inlines-hidden -Wall -Wextra -Wno-unused-parameter
INC      := -I$(LLVM)/include -Iinclude -Ibuild/inc

GEN := build/inc/minittir
LIB := build/libminittir.dylib
SRCS := lib/TtirDialect.cpp lib/TtirVerifiers.cpp lib/TtgirDialect.cpp \
        lib/TtirToTtgir.cpp lib/Plugin.cpp
OBJS := $(patsubst lib/%.cpp,build/%.o,$(SRCS))

TD_DIALECT := include/minittir/TtirDialect.td
TD_OPS     := include/minittir/TtirOps.td
TD_TTGIR   := include/minittir/TtgirDialect.td
INCS := $(GEN)/TtirDialect.h.inc $(GEN)/TtirDialect.cpp.inc \
        $(GEN)/TtirOps.h.inc $(GEN)/TtirOps.cpp.inc \
        $(GEN)/TtirTypes.h.inc $(GEN)/TtirTypes.cpp.inc \
        $(GEN)/TtgirDialect.h.inc $(GEN)/TtgirDialect.cpp.inc \
        $(GEN)/TtgirAttrs.h.inc $(GEN)/TtgirAttrs.cpp.inc

.PHONY: all spike convert print-ir clean

all: $(LIB)

# ---- TableGen：6 个产物（声明/定义 × dialect/op/type）----
$(GEN)/TtirDialect.h.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-decls $< $(TDINC) -o $@

$(GEN)/TtirDialect.cpp.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-defs $< $(TDINC) -o $@

$(GEN)/TtirOps.h.inc: $(TD_OPS) $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-op-decls $< $(TDINC) -o $@

$(GEN)/TtirOps.cpp.inc: $(TD_OPS) $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-op-defs $< $(TDINC) -o $@

$(GEN)/TtirTypes.h.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-typedef-decls $(TD_DIALECT) $(TDINC) -o $@

$(GEN)/TtirTypes.cpp.inc: $(TD_DIALECT)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-typedef-defs $(TD_DIALECT) $(TDINC) -o $@

$(GEN)/TtgirDialect.h.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-decls $< $(TDINC) -o $@

$(GEN)/TtgirDialect.cpp.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-dialect-defs $< $(TDINC) -o $@

$(GEN)/TtgirAttrs.h.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-attrdef-decls $< $(TDINC) -o $@

$(GEN)/TtgirAttrs.cpp.inc: $(TD_TTGIR)
	@mkdir -p $(GEN)
	$(TBLGEN) -gen-attrdef-defs $< $(TDINC) -o $@

# ---- 编译与链接 ----
build/%.o: lib/%.cpp $(INCS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(LIB): $(OBJS)
	$(CXX) -shared -undefined dynamic_lookup -o $@ $(OBJS)

# ---- 验收 ----
spike: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttir.mlir
	@echo "--- TTGIR（布局属性）---"
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttgir.mlir

convert: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) --load-pass-plugin=$(LIB) \
	  --pass-pipeline='builtin.module(func.func(ttir-to-ttgir))' tests/vector_add.ttir.mlir

print-ir: $(LIB)
	$(MLIROP) --load-dialect-plugin=$(LIB) tests/vector_add.ttir.mlir --mlir-print-op-generic

clean:
	rm -rf build
