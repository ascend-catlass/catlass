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

"""Frontend surface of tla.arch.atomic_cas."""

from __future__ import annotations

import pytest

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype: type[tla.Numeric], addrspace: tla.AddressSpace = tla.AddressSpace.gm) -> tla.Tensor:
    return make_fake_tensor(
        dtype, (8,), (1,), addrspace=addrspace, origin_shape=(8,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize(("dtype", "elem"), ((tla.UInt32, "ui32"), (tla.UInt64, "ui64")))
def test_atomic_cas_emits_arch_op(dtype: type[tla.Numeric], elem: str) -> None:
    @tla.kernel
    def k(lock: tla.Tensor, old: tla.Tensor) -> None:
        with tla.vector():
            old[0] = tla.arch.atomic_cas(lock.ptr, 0, 1)

    mlir = k.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    lines = [line for line in mlir.splitlines() if "tla.arch.atomic_cas" in line]
    assert len(lines) == 1
    assert f"!tla.ptr<{elem}, gm" in lines[0]
    assert f"{elem}, {elem} -> {elem}" in lines[0]


def test_atomic_cas_scopes_offset_and_recast() -> None:
    @tla.kernel
    def cube_k(scores: tla.Tensor, idx: tla.Int32) -> None:
        with tla.cube():
            bits = tla.recast_ptr(scores.ptr, dtype=tla.UInt32)
            tla.arch.atomic_cas(bits + idx, tla.UInt32(0), tla.UInt32(1))

    cube = cube_k.dump_mlir(type_args=(_tensor(tla.Float32), tla.Int32(0)))
    assert "tla.cube" in cube and "tla.recast_ptr" in cube and "tla.ptr_add" in cube and "tla.arch.atomic_cas" in cube

    @tla.kernel
    def top_k(lock: tla.Tensor) -> None:
        tla.arch.atomic_cas(lock.ptr, tla.UInt32(0), tla.UInt32(1))

    top = top_k.dump_mlir(type_args=(_tensor(tla.UInt32),))
    assert "tla.arch.atomic_cas" in top and "tla.vector" not in top and "tla.cube" not in top


def test_atomic_cas_rejects_invalid_scopes_and_addrspace() -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="@tla.kernel"):
        tla.arch.atomic_cas(tla.make_ptr(tla.UInt32, 0), 0, 1)

    @tla.kernel
    def simt_k(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, 0, 1)

    ir = simt_k.dump_mlir(type_args=(_tensor(tla.UInt32),))
    assert "tla.simt_atomic_cas" in ir and "tla.arch.atomic_cas" not in ir

    @tla.kernel
    def simd_k(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.arch.atomic_cas(dst.ptr, 0, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="tla.vec.func"):
        simd_k.dump_mlir(type_args=(_tensor(tla.UInt32),))

    @tla.kernel
    def ub_k(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_cas(dst.ptr, 0, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="expected a gm pointer, got ub"):
        ub_k.dump_mlir(type_args=(_tensor(tla.UInt32, tla.AddressSpace.ub),))


@pytest.mark.parametrize("dtype", (tla.Int32, tla.Int64, tla.Float32, tla.Int8))
def test_atomic_cas_rejects_unsupported_type(dtype: type[tla.Numeric]) -> None:
    @tla.kernel
    def k(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_cas(dst.ptr, 0, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="supported types are u32, u64"):
        k.dump_mlir(type_args=(_tensor(dtype),))


def test_atomic_cas_rejects_mismatched_operands_and_underaligned() -> None:
    @tla.kernel
    def bad_cmp(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_cas(dst.ptr, tla.Int32(0), tla.UInt32(1))

    with pytest.raises(tla.TlaCoreAPIError, match="'compare'"):
        bad_cmp.dump_mlir(type_args=(_tensor(tla.UInt32),))

    @tla.kernel
    def bad_val(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_cas(dst.ptr, tla.UInt32(0), tla.Int32(1))

    with pytest.raises(tla.TlaCoreAPIError, match="'value'"):
        bad_val.dump_mlir(type_args=(_tensor(tla.UInt32),))

    @tla.kernel
    def bad_align() -> None:
        with tla.vector():
            ptr = tla.make_ptr(tla.UInt64, 0x1004)
            tla.arch.atomic_cas(ptr, 0, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
        bad_align.dump_mlir()


def test_atomic_cas_tensor_pointer_alignment() -> None:
    @tla.kernel
    def from_view(dst: tla.Tensor, offset: tla.Constexpr) -> None:
        view = tla.tile_view(dst, tla.make_shape(1), tla.make_coord(offset))
        with tla.vector():
            ptr = tla.recast_ptr(view.ptr_with_coord, dtype=tla.UInt64)
            tla.arch.atomic_cas(ptr, 0, 1)

    @tla.kernel
    def from_base(dst: tla.Tensor, offset: tla.Constexpr) -> None:
        layout = tla.make_layout(tla.make_shape(4), tla.make_stride(1))
        view = tla.make_tensor(dst.ptr + offset, layout)
        with tla.vector():
            ptr = tla.recast_ptr(view.ptr, dtype=tla.UInt64)
            tla.arch.atomic_cas(ptr, 0, 1)

    dst = make_fake_tensor(tla.UInt32, (8,), (1,), assumed_align=8, layout_tag=tla.arch.RowMajor)
    for k in (from_view, from_base):
        with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
            k.dump_mlir(type_args=(dst, 1))
        k.dump_mlir(type_args=(dst, 2))


def test_atomic_cas_packed_pointer_alignment() -> None:
    @tla.kernel
    def k(dst: tla.Tensor, offset: tla.Constexpr) -> None:
        with tla.vector():
            fp4 = tla.recast_ptr(dst.ptr, dtype=tla.Float4E2M1)
            ptr = tla.recast_ptr(fp4 + offset, dtype=tla.UInt64)
            tla.arch.atomic_cas(ptr, 0, 1)

    dst = make_fake_tensor(tla.UInt32, (8,), (1,), assumed_align=8, layout_tag=tla.arch.RowMajor)
    with pytest.raises(tla.TlaCoreAPIError, match="ptr must be 8-byte aligned"):
        k.dump_mlir(type_args=(dst, 8))
    k.dump_mlir(type_args=(dst, 16))
