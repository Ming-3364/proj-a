"""MLIR 插件回归：stock `mlir-opt` 能加载我们的方言，并解析/打印一个**完整 kernel**。

守住两件事：
  1. out-of-tree 插件机制可用（不需要构建 LLVM、不需要 CMake）；
  2. TTIR 的表达力足够覆盖一个真实 Triton kernel 的骨架
     （ptr 类型 / program_id / arange / splat / addptr / load / store）。

不需要 GPU；需要 brew 的 llvm（含 mlir-opt）。没有就 skip。
"""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MLIR = ROOT / "mlir"
SAMPLE = MLIR / "tests" / "vector_add.ttir.mlir"


def _mlir_opt() -> str:
    for cand in ("mlir-opt", "/opt/homebrew/opt/llvm@20/bin/mlir-opt"):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return p
    raise unittest.SkipTest("找不到 mlir-opt（brew install llvm 后可用）")


def _run_spike() -> str:
    opt = _mlir_opt()
    if not (MLIR / "Makefile").exists():
        raise unittest.SkipTest("mlir/ 目录不存在")

    build = subprocess.run(["make", "-s", "all"], cwd=MLIR, capture_output=True, text=True)
    assert build.returncode == 0, f"插件构建失败:\n{build.stderr[-2000:]}"

    dylib = MLIR / "build" / "libminittir.dylib"
    assert dylib.exists(), "应有 build/libminittir.dylib"

    run = subprocess.run(
        [opt, f"--load-dialect-plugin={dylib}", str(SAMPLE)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, f"mlir-opt 解析失败:\n{run.stderr[-2000:]}"
    return run.stdout


def test_plugin_loads_and_prints_custom_ops():
    out = _run_spike()
    # 自定义类型
    assert "!ttir.ptr<f32>" in out
    # 六个算子都出现
    for op in ("ttir.program_id", "ttir.arange", "ttir.splat", "ttir.addptr",
               "ttir.load", "ttir.store"):
        assert op in out, f"缺少 {op}：\n{out}"
    # 结构：3 个 addptr、2 个 load、1 个 store
    assert out.count("ttir.addptr") == 3, out
    assert out.count("ttir.load") == 2, out
    assert out.count("ttir.store") == 1, out
    # mask 来自 arith.cmpi（复用标准方言，而不是自己造）
    assert "arith.cmpi slt" in out
    assert "arith.addf" in out


def test_ttgir_layout_encoding_roundtrips():
    """TTGIR 的验收点：布局属性挂在 builtin tensor 的 encoding 槽上，能往返。"""
    opt = _mlir_opt()
    subprocess.run(["make", "-s", "all"], cwd=MLIR, capture_output=True, text=True, check=True)
    dylib = MLIR / "build" / "libminittir.dylib"
    sample = MLIR / "tests" / "vector_add.ttgir.mlir"
    r = subprocess.run([opt, f"--load-dialect-plugin={dylib}", str(sample)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "#ttgir.blocked<[8], [32], [4], [0]>" in r.stdout, r.stdout
    # 布局必须出现在类型里（encoding 槽），而不是作为独立 op
    assert "tensor<1024xi32, #ttgir.blocked" in r.stdout


def test_roundtrip_is_stable():
    """同一份 IR 打印两次应完全一致（否则 golden 测试没法做）。"""
    assert _run_spike() == _run_spike()
