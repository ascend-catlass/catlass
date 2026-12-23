# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest

import catlass.tla as tla
from end_to_end.complex_add import complex_add_kernel, complex_full_kernel, complex_scalar_add_kernel


def _tile(dtype, extent, addrspace=tla.AddressSpace.gm):
    return tla.make_fake_tensor(dtype, (extent,), (1,), addrspace=addrspace, layout_tag=tla.arch.RowMajor)


@pytest.mark.parametrize("dtype,component", [(tla.ComplexFloat16, "f16"), (tla.ComplexFloat32, "f32")])
@pytest.mark.parametrize("mode", ["aligned", "unaligned"])
def test_complex_add_uses_interleaved_components(dtype, component, mode):
    src = _tile(dtype, 7)
    ir = complex_add_kernel.dump_mlir(type_args=(src, src, _tile(dtype, 15), 7, mode))
    assert f"!tla.ptr<complex<{component}>, gm, " in ir
    assert ir.count("tla.copy ") == 3
    assert ir.count("tla.load ") == 2
    (addition,) = [line for line in ir.splitlines() if "tla.add " in line]
    assert f"!tla.vector<7xcomplex<{component}>>" in addition
    assert ir.count("tla.store ") == 1
    assert f"!tla.vector<14x{component}>" in ir
    assert "!tla.coord<7>" in ir


@pytest.mark.parametrize(
    "dtype,rhs_dtype,extent,error",
    [
        (tla.ComplexFloat16, tla.ComplexFloat32, 7, "matching complex dtypes"),
        (tla.ComplexFloat32, tla.ComplexFloat32, 33, r"complex SIMD extent must be in \[1, 32\]"),
    ],
)
def test_complex_add_rejects_unsupported_operands(dtype, rhs_dtype, extent, error):
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        complex_add_kernel.dump_mlir(
            type_args=(_tile(dtype, extent), _tile(rhs_dtype, extent), _tile(dtype, 2 * extent), extent, "aligned")
        )


@tla.kernel
def _add_registers(lhs: tla.Tensor, rhs: tla.Tensor, masked: tla.Constexpr, length: tla.Constexpr) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            params = tla.params.NormalLoadParams(length=length)
            a = lhs.load(params)
            b = rhs.load(params)
            if tla.const_expr(masked):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                tla.add(a, b, mask=mask)
            else:
                tla.add(a, b)


@pytest.mark.parametrize(
    "rhs_dtype,rhs_extent,masked,error",
    [
        (tla.ComplexFloat16, 7, False, "rhs has element type"),
        (tla.ComplexFloat32, 8, False, "equal static valid lane counts"),
        (tla.ComplexFloat32, 7, True, "does not support an explicit mask"),
    ],
)
def test_complex_register_add_rejects_invalid_operands(rhs_dtype, rhs_extent, masked, error):
    lhs = _tile(tla.ComplexFloat32, 7, tla.AddressSpace.ub)
    rhs = _tile(rhs_dtype, rhs_extent, tla.AddressSpace.ub)
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        _add_registers.dump_mlir(type_args=(lhs, rhs, masked, None))


@pytest.mark.parametrize(
    "dtype,component,capacity", [(tla.ComplexFloat16, "f16", 128), (tla.ComplexFloat32, "f32", 64)]
)
@pytest.mark.parametrize("masked", [False, True])
def test_complex_add_x2_register_pair(dtype, component, capacity, masked):
    assert tla.VectorSSA[dtype, 2].element_type == dtype.dtype
    gm = _tile(dtype, capacity)
    extent = capacity // 2 + 3 if masked else capacity
    ir = complex_add_kernel.dump_mlir(type_args=(gm, gm, gm, extent, "double"))
    assert f"!tla.vector_x2<complex<{component}>>" in ir
    assert ir.count("tla.load_x2 ") == 2
    assert ir.count("tla.add_x2 ") == 1
    assert ir.count("tla.store_x2 ") == 1
    assert f"!tla.mask<{capacity}>" in ir
    assert ("tla.update_mask " in ir) == masked


@pytest.mark.parametrize("dtype,component", [(tla.ComplexFloat16, tla.Float16), (tla.ComplexFloat32, tla.Float32)])
@pytest.mark.parametrize("double_vl", [False, True])
def test_complex_scalar_add(dtype, component, double_vl):
    size = 4096 // dtype.width if double_vl else 7
    tile = _tile(dtype, size)
    mode = "double" if double_vl else "aligned"
    ir = complex_scalar_add_kernel.dump_mlir(type_args=(tile, tile, 7, mode, component(1.25), component(-0.5)))
    expected = f"!tla.vector_x2<{dtype.dtype}>" if double_vl else f"!tla.vector<7x{dtype.dtype}>"
    (broadcast,) = [line for line in ir.splitlines() if "tla.full " in line]
    assert f": {component.dtype}, {component.dtype} -> {expected}" in broadcast
    assert ("tla.add_x2 " if double_vl else "tla.add ") in ir
    assert ("tla.update_mask " in ir) == double_vl
    assert ir.count("tla.copy ") == 2


@tla.kernel
def _add_selected_complex_scalar(ub: tla.Tensor, swap: tla.Int32, length: tla.Constexpr, real, imag):
    dtype = ub.element_type
    with tla.vector():
        with tla.vec.func(mode="simd"):
            bias = dtype(real, imag)
            if swap > 0:
                bias = dtype(imag, real)
            ub.store(tla.add(ub.load(tla.params.NormalLoadParams(length=length)), bias))


@pytest.mark.parametrize("dtype,component", [(tla.ComplexFloat16, tla.Float16), (tla.ComplexFloat32, tla.Float32)])
@pytest.mark.parametrize("double_vl", [False, True])
def test_complex_scalar_add_after_runtime_if(dtype, component, double_vl):
    size = 4096 // dtype.width if double_vl else 7
    ub = _tile(dtype, size, tla.AddressSpace.ub)
    length = tla.arch.VLx2 if double_vl else None
    ir = _add_selected_complex_scalar.dump_mlir(type_args=(ub, tla.Int32(0), length, component(1.25), component(-0.5)))

    (branch,) = [line.strip() for line in ir.splitlines() if "scf.if " in line]
    assert f"-> ({component.dtype}, {component.dtype})" in branch
    branch_result = branch.split(" = ", 1)[0].removesuffix(":2")
    assert f"tla.full {branch_result}#0, {branch_result}#1 " in ir
    assert ("tla.add_x2 " if double_vl else "tla.add ") in ir


@pytest.mark.parametrize("dtype,component", [(tla.ComplexFloat16, tla.Float16), (tla.ComplexFloat32, tla.Float32)])
@pytest.mark.parametrize("double_vl", [False, True])
def test_complex_full_with_element_mask(dtype, component, double_vl):
    size = (4096 if double_vl else 2048) // dtype.width
    length = tla.arch.VLx2 if double_vl else None
    ir = complex_full_kernel.dump_mlir(type_args=(_tile(dtype, size), 3, length, component(1.25), component(-0.5)))
    expected = f"!tla.vector_x2<{dtype.dtype}>" if double_vl else f"!tla.vector<{size}x{dtype.dtype}>"
    (broadcast,) = [line for line in ir.splitlines() if "tla.full " in line]
    assert f"{component.dtype}, {component.dtype} mask !tla.mask<{size}> -> {expected}" in broadcast


def test_complex_scalar_components_require_matching_precision():
    assert isinstance(tla.ComplexFloat16(real=1, imag=-0.5), tla.ComplexFloat16)
    with pytest.raises(TypeError, match="ComplexFloat16 components require Float16"):
        tla.ComplexFloat16(tla.Float32(1), -0.5)


@pytest.mark.parametrize("dtype,capacity", [(tla.ComplexFloat16, 128), (tla.ComplexFloat32, 64)])
def test_complex_x2_load_rejects_short_ub_window(dtype, capacity):
    ub = _tile(dtype, capacity - 1, tla.AddressSpace.ub)
    with pytest.raises(tla.TlaCoreAPIError, match=f"requires a static {capacity}-element UB window"):
        _add_registers.dump_mlir(type_args=(ub, ub, False, tla.arch.VLx2))
