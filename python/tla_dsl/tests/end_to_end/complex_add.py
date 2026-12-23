# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check complex addition and bitwise-preserving DMA on Ascend 950."""

import argparse

import catlass.tla as tla


@tla.kernel(auto_sync="v0")
def complex_add_kernel(
    lhs: tla.Tensor,
    rhs: tla.Tensor,
    dst: tla.Tensor,
    extent: tla.Constexpr,
    mode: tla.Constexpr,
) -> None:
    dtype = lhs.element_type
    double_vl = mode == "double"
    capacity = 512 * 8 // dtype.width if double_vl else 128
    layout = tla.make_layout(
        tla.make_shape(capacity),
        tla.make_stride(1),
        origin_shape=tla.make_shape(capacity if double_vl else extent),
    )
    lhs_ub = tla.make_tensor(tla.allocate(capacity, dtype, tla.AddressSpace.ub, 32), layout)
    rhs_ub = tla.make_tensor(tla.allocate(capacity, dtype, tla.AddressSpace.ub, 32), layout)
    dst_ub = tla.make_tensor(tla.allocate(capacity, dtype, tla.AddressSpace.ub, 32), layout)
    gm_dst = dst if double_vl else tla.tile_view(dst, tla.make_shape(extent), tla.make_coord(1))
    masked = double_vl and extent != capacity
    with tla.vector():
        tla.copy(lhs_ub, lhs)
        tla.copy(rhs_ub, rhs)
        if tla.const_expr(masked):
            tla.copy(dst_ub, dst)
        with tla.vec.func(mode="simd"):
            load = None
            store = None
            if tla.const_expr(mode == "unaligned"):
                load = tla.params.UnalignLoadParams()
                store = tla.params.UnalignStoreParams()
            elif tla.const_expr(double_vl):
                load = tla.params.NormalLoadParams(length=tla.arch.VLx2)
            a = lhs_ub.load(load)
            b = rhs_ub.load(load)
            if tla.const_expr(masked):
                mask, _ = tla.update_mask(extent, dtype=dtype, length=tla.arch.VLx2)
                dst_ub.store(tla.add(a, b, mask=mask), mask=mask)
            else:
                dst_ub.store(a + b, store)
        tla.copy(gm_dst, dst_ub)


@tla.kernel(auto_sync="v0")
def complex_scalar_add_kernel(
    src: tla.Tensor, dst: tla.Tensor, extent: tla.Constexpr, mode: tla.Constexpr, real, imag
) -> None:
    dtype = src.element_type
    double_vl = mode == "double"
    capacity = (512 if double_vl else 256) * 8 // dtype.width
    layout = tla.make_layout(
        tla.make_shape(capacity),
        tla.make_stride(1),
        origin_shape=tla.make_shape(capacity if double_vl else extent),
    )
    ub = tla.make_tensor(tla.allocate(capacity, dtype, tla.AddressSpace.ub, 32), layout)
    params = tla.params.NormalLoadParams(length=tla.arch.VLx2 if double_vl else None)
    bias = dtype(real, imag)
    with tla.vector():
        tla.copy(ub, src)
        with tla.vec.func(mode="simd"):
            value = ub.load(params)
            if tla.const_expr(double_vl and extent != capacity):
                mask, _ = tla.update_mask(extent, dtype=dtype, length=tla.arch.VLx2)
                ub.store(tla.add(value, bias, mask=mask), mask=mask)
            else:
                ub.store(bias + value)
        tla.copy(dst, ub)


@tla.kernel(auto_sync="v0")
def complex_full_kernel(dst: tla.Tensor, extent: tla.Constexpr, length: tla.Constexpr, real, imag) -> None:
    dtype = dst.element_type
    capacity = (512 if length is tla.arch.VLx2 else 256) * 8 // dtype.width
    layout = tla.make_layout(tla.make_shape(capacity), tla.make_stride(1))
    ub = tla.make_tensor(tla.allocate(capacity, dtype, tla.AddressSpace.ub, 32), layout)
    with tla.vector():
        with tla.vec.func(mode="simd"):
            mask, _ = tla.update_mask(extent, dtype=dtype, length=length)
            ub.store(tla.full(dtype(real, imag), dtype=dtype, mask=mask, length=length))
        tla.copy(dst, ub)


@tla.kernel(auto_sync="v0")
def complex_roundtrip_kernel(src: tla.Tensor, dst: tla.Tensor, extent: tla.Constexpr) -> None:
    layout = tla.make_layout(tla.make_shape(extent), tla.make_stride(1))
    ub = tla.make_tensor(tla.allocate(128, src.element_type, tla.AddressSpace.ub, 32), layout)
    result = tla.make_tensor(dst.ptr + 1, layout)
    with tla.vector():
        tla.copy(ub, src)
        tla.copy(result, ub)


def main() -> None:
    import torch
    import torch_npu

    del torch_npu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    def launch(kernel, cpu_buffers, dtype, extent, *options, scalars=()):
        buffers = [tensor.to(device) for tensor in cpu_buffers]
        bindings = [tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor, element_type=dtype) for tensor in buffers]
        compiled = tla.compile(kernel, *bindings, extent, *options, *scalars, options="--npu-arch 3510")
        compiled(*bindings, *scalars, block_num=1)
        torch.npu.synchronize()
        return buffers[-1].cpu()

    for dtype, component_type, bits_type, carrier, patterns in (
        (tla.ComplexFloat16, torch.float16, torch.int16, torch.int32, (0x7E01, -0x8000, 0x7C00, 0)),
        (tla.ComplexFloat32, torch.float32, torch.int32, torch.int64, (0x7FC01234, -0x80000000, 0x7F800000, 0)),
    ):
        for mode, extent in (("aligned", 7), ("aligned", 256 * 8 // dtype.width), ("unaligned", 7)):
            lhs = torch.arange(2 * extent, dtype=component_type).reshape(-1, 2)
            lhs[:, 1] = -lhs[:, 1] - 3
            rhs = (torch.arange(2 * extent, dtype=torch.float32).reshape(-1, 2) * 0.25 + 2).to(component_type)
            dst = torch.full((2 * extent + 1, 2), -123, dtype=component_type)
            packed = [tensor.view(carrier).flatten() for tensor in (lhs, rhs, dst)]
            got = launch(complex_add_kernel, packed, dtype, extent, mode).view(component_type).reshape(-1, 2)
            dst[extent : 2 * extent] = lhs + rhs
            torch.testing.assert_close(got, dst, rtol=0, atol=0)
            print(f"{dtype.__name__} {mode} addition and bounds passed at extent {extent}")

        capacity = 512 * 8 // dtype.width
        values = torch.arange(capacity, dtype=component_type)
        lhs = torch.stack((values + 1, -values - 2), dim=1)
        rhs = torch.stack((2 * values + 3, values + 5), dim=1)
        for extent in (capacity, capacity // 2 + 3, capacity // 2 - 3, 0):
            dst = torch.full_like(lhs, -123)
            packed = [tensor.view(carrier).flatten() for tensor in (lhs, rhs, dst)]
            got = launch(complex_add_kernel, packed, dtype, extent, "double").view(component_type).reshape(-1, 2)
            dst[:extent] = (lhs + rhs)[:extent]
            torch.testing.assert_close(got, dst, rtol=0, atol=0)
            print(f"{dtype.__name__} 2VL addition and mask passed at extent {extent}")

        scalar_type = tla.Float16 if dtype is tla.ComplexFloat16 else tla.Float32
        bias = torch.tensor([1.25, -0.5], dtype=component_type)
        for mode, size, extent in (("aligned", 7, 7), ("double", capacity, capacity // 2 + 3)):
            data = lhs[:size]
            packed = [data.view(carrier).flatten(), torch.empty(size, dtype=carrier)]
            got = launch(
                complex_scalar_add_kernel, packed, dtype, extent, mode, scalars=(scalar_type(1.25), scalar_type(-0.5))
            )
            expected = data.clone()
            expected[:extent] += bias
            torch.testing.assert_close(got.view(component_type).reshape(-1, 2), expected, rtol=0, atol=0)
            print(f"{dtype.__name__} {mode} scalar addition passed at extent {extent}")

        for length, size in ((None, capacity // 2), (tla.arch.VLx2, capacity)):
            extent = size // 2 + 3
            got = launch(
                complex_full_kernel,
                [torch.empty(size, dtype=carrier)],
                dtype,
                extent,
                length,
                scalars=(scalar_type(1.25), scalar_type(-0.5)),
            )
            expected = torch.zeros((size, 2), dtype=component_type)
            expected[:extent] = bias
            torch.testing.assert_close(got.view(component_type).reshape(-1, 2), expected, rtol=0, atol=0)
            print(f"{dtype.__name__} masked full passed at extent {extent} of {size}")

        src = torch.tensor(patterns, dtype=bits_type).view(carrier)
        dst = torch.full((src.numel() + 2,), -123, dtype=carrier)
        got = launch(complex_roundtrip_kernel, [src, dst], dtype, src.numel())
        dst[1:-1] = src
        torch.testing.assert_close(got, dst, rtol=0, atol=0)
        print(f"{dtype.__name__} bitwise roundtrip and pointer offset passed")


if __name__ == "__main__":
    main()
