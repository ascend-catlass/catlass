# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT floating-point predicates preserve the input precision and return a Bool."""

import numpy as np
import pytest

from catlass import tla
from catlass.frontend_diagnostics import FrontendDiagnosticError
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _classify(src: tla.Tensor, dst: tla.Tensor, predicate: tla.Constexpr):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            flag = predicate(src[tid], mask=None)
            dst[tid] = tla.where(flag, 1, 0)


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("isnan", tla.Float16),
        ("isnan", tla.BFloat16),
        ("isnan", tla.Float32),
        ("isinf", tla.Float16),
        ("isinf", tla.BFloat16),
        ("isinf", tla.Float32),
        ("isfinite", tla.Float32),
    ],
)
def test_float_predicate_preserves_precision_and_feeds_scalar_where(name, dtype):
    src = make_fake_tensor(dtype, (32,), (1,))
    dst = make_fake_tensor(tla.Int32, (32,), (1,))
    predicate = getattr(tla.math, name)
    text = _classify.dump_mlir(type_args=(src, dst, predicate))
    assert any(f"tla.simt_{name} " in line and f": {dtype.dtype}" in line for line in text.splitlines())
    assert "tla.simt_where" in text


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16])
def test_isfinite_rejects_half_precision(dtype):
    src = make_fake_tensor(dtype, (32,), (1,))
    dst = make_fake_tensor(tla.Int32, (32,), (1,))
    with pytest.raises(FrontendDiagnosticError, match=rf"isfinite.*f32.*{dtype.__name__}"):
        _classify.dump_mlir(type_args=(src, dst, tla.math.isfinite))


@pytest.mark.parametrize("name", ["isnan", "isinf", "isfinite"])
def test_float_predicate_rejects_loaded_float64(name):
    src = make_fake_tensor(tla.Float64, (32,), (1,))
    dst = make_fake_tensor(tla.Int32, (32,), (1,))
    predicate = getattr(tla.math, name)
    with pytest.raises(FrontendDiagnosticError, match=rf"{name}.*Float64"):
        _classify.dump_mlir(type_args=(src, dst, predicate))


@tla.kernel
def _vote(src: tla.Tensor, dst: tla.Tensor, use_alias: tla.Constexpr):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            if tla.const_expr(use_alias):
                nan = tla.isnan(operand=x)
                inf = tla.isinf(x)
                finite = tla.isfinite(x, mask=None)
            else:
                nan = tla.math.isnan(operand=x)
                inf = tla.math.isinf(x)
                finite = tla.math.isfinite(x, mask=None)
            dst[tid] = tla.arch.vote_ballot_sync(nan)
            dst[tid + 32] = tla.arch.vote_ballot_sync(inf)
            dst[tid + 64] = tla.arch.vote_ballot_sync(finite)


def test_float_predicate_aliases_feed_votes_with_identical_ir():
    src = make_fake_tensor(tla.Float32, (32,), (1,))
    dst = make_fake_tensor(tla.UInt32, (96,), (1,))
    text = _vote.dump_mlir(type_args=(src, dst, False))
    assert text.count("tla.arch.vote_ballot") == 3
    assert _vote.dump_mlir(type_args=(src, dst, True)) == text


@tla.kernel
def _literal(value: tla.Constexpr, mask: tla.Constexpr, predicate: tla.Constexpr):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            predicate(value, mask=mask)


@pytest.mark.parametrize("name", ["isnan", "isinf", "isfinite"])
def test_float_predicate_python_float_defaults_to_f32(name):
    text = _literal.dump_mlir(type_args=(1.0, None, getattr(tla.math, name)))
    assert any(f"tla.simt_{name} " in line and ": f32" in line for line in text.splitlines())


@pytest.mark.parametrize("value", [1, True, np.float64(1e300)])
def test_float_predicate_rejects_unsupported_literals(value):
    with pytest.raises(FrontendDiagnosticError, match=r"isnan.*(float|f16)"):
        _literal.dump_mlir(type_args=(value, None, tla.math.isnan))


@pytest.mark.parametrize("name", ["isnan", "isinf", "isfinite"])
@pytest.mark.parametrize("mask", [False, True])
def test_float_predicate_requires_none_mask(name, mask):
    with pytest.raises(FrontendDiagnosticError, match=rf"{name}: .*mask"):
        _literal.dump_mlir(type_args=(1.0, mask, getattr(tla.math, name)))


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32, tla.Bool, tla.Float8E4M3FN])
def test_float_predicate_rejects_unsupported_numeric_types(dtype):
    @tla.kernel
    def kernel():
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.math.isinf(dtype(1))

    with pytest.raises(FrontendDiagnosticError, match=r"isinf.*(float|f16)"):
        kernel.dump_mlir()


def test_float_predicate_rejects_tensor():
    @tla.kernel
    def kernel(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.math.isfinite(src)

    src = make_fake_tensor(tla.Float32, (32,), (1,))
    with pytest.raises(FrontendDiagnosticError, match=r"isfinite.*f32"):
        kernel.dump_mlir(type_args=(src,))


@pytest.mark.parametrize("scope", ["vector", "simd"])
def test_float_predicate_requires_simt(scope):
    @tla.kernel
    def kernel():
        with tla.vector():
            if tla.const_expr(scope == "vector"):
                tla.math.isnan(1.0)
            else:
                with tla.vec.func(mode="simd"):
                    tla.math.isnan(tla.full(1.0, tla.Float32))

    with pytest.raises(FrontendDiagnosticError, match="isnan.*simt"):
        kernel.dump_mlir()
