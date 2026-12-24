# -------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and
# conditions of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the
# License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -------------------------------------------------------------------------------------------------

"""Frontend surface of tla.arch.atomic_max / atomic_min."""

from __future__ import annotations

import pytest

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor

_EXTREME_DTYPES = (tla.Int32, tla.UInt32, tla.Float32, tla.Int64, tla.UInt64)


def _tensor(dtype: type[tla.Numeric], addrspace: tla.AddressSpace = tla.AddressSpace.gm) -> tla.Tensor:
    return make_fake_tensor(
        dtype, (8,), (1,), addrspace=addrspace, origin_shape=(8,), layout_tag=tla.arch.RowMajor
    )


def _mlir_elem(dtype: type[tla.Numeric]) -> str:
    token = dtype.dtype
    return "ui" + token[1:] if token.startswith("u") else token


@pytest.mark.parametrize("dtype", _EXTREME_DTYPES)
@pytest.mark.parametrize("op_name", ("atomic_max", "atomic_min"))
def test_atomic_max_min_emits_arch_op(dtype: type[tla.Numeric], op_name: str) -> None:
    op = getattr(tla.arch, op_name)

    @tla.kernel
    def k(dst: tla.Tensor, old: tla.Tensor) -> None:
        with tla.vector():
            old[0] = op(dst.ptr, 1)

    mlir = k.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    elem = _mlir_elem(dtype)
    lines = [line for line in mlir.splitlines() if f"tla.arch.{op_name}" in line]
    assert len(lines) == 1
    assert f"!tla.ptr<{elem}, gm" in lines[0]
    assert f"{elem} -> {elem}" in lines[0]
    assert "isUnsigned" not in lines[0]


def test_atomic_max_min_scopes_and_offset() -> None:
    @tla.kernel
    def cube_k(dst: tla.Tensor, idx: tla.Int32) -> None:
        with tla.cube():
            tla.arch.atomic_max(dst.ptr + idx, tla.Float32(1.5))

    cube = cube_k.dump_mlir(type_args=(_tensor(tla.Float32), tla.Int32(0)))
    assert "tla.cube" in cube and "tla.ptr_add" in cube and "tla.arch.atomic_max" in cube

    @tla.kernel
    def top_k(dst: tla.Tensor) -> None:
        tla.arch.atomic_min(dst.ptr, tla.Int32(1))

    top = top_k.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert "tla.arch.atomic_min" in top and "tla.vector" not in top and "tla.cube" not in top


def test_atomic_max_min_rejects_invalid_scopes_and_addrspace() -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="@tla.kernel"):
        tla.arch.atomic_max(tla.make_ptr(tla.Int32, 0), 1)

    @tla.kernel
    def simt_k(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_min(dst.ptr, 1)

    with pytest.raises(tla.TlaCoreAPIError, match='mode="simt"'):
        simt_k.dump_mlir(type_args=(_tensor(tla.Int32),))

    @tla.kernel
    def simd_k(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.arch.atomic_min(dst.ptr, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="tla.vec.func"):
        simd_k.dump_mlir(type_args=(_tensor(tla.Int32),))

    @tla.kernel
    def ub_k(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_max(dst.ptr, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="expected a gm pointer, got ub"):
        ub_k.dump_mlir(type_args=(_tensor(tla.Int32, tla.AddressSpace.ub),))


@pytest.mark.parametrize("dtype", (tla.Int8, tla.Float16, tla.BFloat16, tla.Float64))
def test_atomic_max_rejects_unsupported_type(dtype: type[tla.Numeric]) -> None:
    @tla.kernel
    def k(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_max(dst.ptr, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="supported types are i32, u32, f32, i64, u64"):
        k.dump_mlir(type_args=(_tensor(dtype),))


def test_atomic_max_min_rejects_mismatch_and_underaligned() -> None:
    @tla.kernel
    def mismatch_k(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_min(dst.ptr, tla.Int32(1))

    with pytest.raises(tla.TlaCoreAPIError, match="cast explicitly with .to\\(UInt32\\)"):
        mismatch_k.dump_mlir(type_args=(_tensor(tla.UInt32),))

    @tla.kernel
    def bad_align_k() -> None:
        with tla.vector():
            ptr = tla.make_ptr(tla.Int64, 0x1004)
            tla.arch.atomic_max(ptr, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
        bad_align_k.dump_mlir()


@pytest.mark.parametrize("op", (tla.arch.atomic_max, tla.arch.atomic_min))
def test_atomic_max_min_tensor_pointer_alignment(op) -> None:
    @tla.kernel
    def from_view(dst: tla.Tensor, offset: tla.Constexpr) -> None:
        view = tla.tile_view(dst, tla.make_shape(1), tla.make_coord(offset))
        with tla.vector():
            ptr = tla.recast_ptr(view.ptr_with_coord, dtype=tla.UInt64)
            op(ptr, 1)

    @tla.kernel
    def from_base(dst: tla.Tensor, offset: tla.Constexpr) -> None:
        layout = tla.make_layout(tla.make_shape(4), tla.make_stride(1))
        view = tla.make_tensor(dst.ptr + offset, layout)
        with tla.vector():
            ptr = tla.recast_ptr(view.ptr, dtype=tla.UInt64)
            op(ptr, 1)

    @tla.kernel
    def scaled(dst: tla.Tensor, idx: tla.Int32, scale: tla.Constexpr) -> None:
        with tla.vector():
            ptr = tla.recast_ptr(dst.ptr + idx * tla.Int32(scale), dtype=tla.UInt64)
            op(ptr, 1)

    dst = make_fake_tensor(tla.UInt32, (8,), (1,), assumed_align=8, layout_tag=tla.arch.RowMajor)
    with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
        scaled.dump_mlir(type_args=(dst, tla.Int32(0), 1))
    scaled.dump_mlir(type_args=(dst, tla.Int32(0), 2))
    for k in (from_view, from_base):
        with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
            k.dump_mlir(type_args=(dst, 1))
        k.dump_mlir(type_args=(dst, 2))
