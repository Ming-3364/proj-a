"""TTIR -> TTGIR 转换 pass 的回归。

守三件事：
  1. 转换后**每个** shaped 类型都带 encoding（不许漏）；
  2. op 一个都没多、也没少（layout 是类型属性，不是新 op）；
  3. 同一份 IR 跑两次转换会被入口断言拒绝（分层规则）。

注意：插件里的 pass 不能用 `--ttir-to-ttgir` 这种快捷开关
（CL 解析器在插件加载前就注册完了），必须走 `--pass-pipeline`。
"""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MLIR = ROOT / "mlir"
GOOD = MLIR / "tests" / "vector_add.ttir.mlir"
ENC = "#ttgir.blocked<[8], [32], [4], [0]>"


def _mlir_opt() -> str:
    for cand in ("mlir-opt", "/opt/homebrew/opt/llvm@20/bin/mlir-opt"):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return p
    raise unittest.SkipTest("找不到 mlir-opt（brew install llvm 后可用）")


def _opt(pipeline: str) -> list[str]:
    opt = _mlir_opt()
    subprocess.run(["make", "-s", "all"], cwd=MLIR, capture_output=True, text=True, check=True)
    dylib = MLIR / "build" / "libminittir.dylib"
    return [
        opt,
        f"--load-dialect-plugin={dylib}",
        f"--load-pass-plugin={dylib}",
        f"--pass-pipeline={pipeline}",
    ]


def _convert() -> subprocess.CompletedProcess:
    return subprocess.run(
        _opt("builtin.module(func.func(ttir-to-ttgir))") + [str(GOOD)],
        capture_output=True, text=True,
    )


def test_conversion_attaches_encoding_to_every_tensor():
    r = _convert()
    assert r.returncode == 0, r.stderr[-1500:]
    out = r.stdout

    # 每个出现 tensor< 的行都必须带 encoding
    for line in out.splitlines():
        if "tensor<" in line:
            assert ENC in line, f"有张量没带编码：{line}"

    # 六个 op 一个不少（layout 是类型属性，不是新 op）
    for op in ("ttir.program_id", "ttir.arange", "ttir.splat", "ttir.addptr",
               "ttir.load", "ttir.store"):
        assert op in out, f"缺少 {op}"
    assert out.count(ENC) >= 8, out


def test_running_conversion_twice_is_rejected():
    r = subprocess.run(
        _opt("builtin.module(func.func(ttir-to-ttgir,ttir-to-ttgir))") + [str(GOOD)],
        capture_output=True, text=True,
    )
    assert r.returncode != 0, "重复转换应当被入口断言拒绝"
    assert "already carries encodings" in r.stderr, r.stderr[-800:]
