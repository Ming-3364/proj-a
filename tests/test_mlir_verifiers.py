"""TTIR 语义校验（L2）回归：故意写错的 IR 必须被拒。

与 test_mlir_plugin 的分工：那个守"语法能过"，这个守"语义能挡"。
每个用例都断言报错里出现关键信息——否则错误信息退化成"某处出错"，无法定位。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MLIR = ROOT / "mlir"
GOOD = MLIR / "tests" / "vector_add.ttir.mlir"

HEADER = """func.func @f(%a: !ttir.ptr<f32>, %b: !ttir.ptr<f32>, %c: !ttir.ptr<f32>, %n: i32) {
  %i0 = arith.constant 0 : i32
  %offs = ttir.arange %i0, 1024 : i32 -> tensor<1024xi32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xi32> -> tensor<1024x!ttir.ptr<f32>>
  %mask = arith.constant dense<true> : tensor<1024xi1>
"""


def _mlir_opt() -> str:
    for cand in ("mlir-opt", "/opt/homebrew/opt/llvm@20/bin/mlir-opt"):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return p
    raise unittest.SkipTest("找不到 mlir-opt（brew install llvm 后可用）")


def _run(src: str) -> subprocess.CompletedProcess:
    opt = _mlir_opt()
    subprocess.run(["make", "-s", "all"], cwd=MLIR, capture_output=True, text=True, check=True)
    dylib = MLIR / "build" / "libminittir.dylib"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "case.mlir"
        f.write_text(src, encoding="utf-8")
        return subprocess.run(
            [opt, f"--load-dialect-plugin={dylib}", str(f)],
            capture_output=True, text=True,
        )


def _expect_reject(src: str, needle: str):
    r = _run(src)
    assert r.returncode != 0, f"应当被拒绝，但通过了：\n{r.stdout[-800:]}"
    assert needle in r.stderr, f"报错里应包含 {needle!r}：\n{r.stderr[-800:]}"


def test_good_ir_passes():
    r = _run(GOOD.read_text(encoding="utf-8"))
    assert r.returncode == 0, r.stderr[-800:]


def test_mask_shape_must_match_ptrs():
    _expect_reject(
        HEADER
        + "  %m2 = arith.constant dense<true> : tensor<512xi1>\n"
        + "  %x = ttir.load %pa, %m2 {other = 0.0 : f64} : "
          "tensor<1024x!ttir.ptr<f32>>, tensor<512xi1> -> tensor<1024xf32>\n  return\n}\n",
        "mask shape mismatch",
    )


def test_mask_must_be_i1():
    _expect_reject(
        HEADER
        + "  %mr = arith.constant dense<0> : tensor<1024xi32>\n"
        + "  %x = ttir.load %pa, %mr {other = 0.0 : f64} : "
          "tensor<1024x!ttir.ptr<f32>>, tensor<1024xi32> -> tensor<1024xf32>\n  return\n}\n",
        "mask element type must be i1",
    )


def test_load_result_dtype_must_equal_pointee():
    _expect_reject(
        HEADER
        + "  %x = ttir.load %pa, %mask {other = 0.0 : f64} : "
          "tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1> -> tensor<1024xi32>\n  return\n}\n",
        "must equal pointee type",
    )


def test_store_value_dtype_must_equal_pointee():
    _expect_reject(
        HEADER
        + "  %v = arith.constant dense<1> : tensor<1024xi32>\n"
        + "  ttir.store %v, %pa, %mask : tensor<1024xi32>, "
          "tensor<1024x!ttir.ptr<f32>>, tensor<1024xi1>\n  return\n}\n",
        "value dtype",
    )


def test_arange_size_must_match_result_length():
    _expect_reject(
        """func.func @f(%a: !ttir.ptr<f32>) {
  %i0 = arith.constant 0 : i32
  %o = ttir.arange %i0, 512 : i32 -> tensor<1024xi32>
  return
}
""",
        "!= size attribute",
    )


def test_splat_value_must_be_scalar():
    _expect_reject(
        HEADER
        + "  %v = ttir.splat %mask : tensor<1024xi1> -> tensor<1024xi1>\n  return\n}\n",
        "value must be a scalar",
    )


def test_addptr_offsets_must_be_integer():
    _expect_reject(
        """func.func @f(%a: !ttir.ptr<f32>) {
  %offs = arith.constant dense<0.0> : tensor<1024xf32>
  %pa = ttir.addptr %a, %offs : !ttir.ptr<f32>, tensor<1024xf32> -> tensor<1024x!ttir.ptr<f32>>
  return
}
""",
        "offsets element type must be integer",
    )
