# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check 32-byte gathers on a nonzero UB view, including sparse and disabled blocks."""

import argparse

import catlass.tla as tla

_DTYPES = {
    "i8": (tla.Int8, "int8"),
    "u8": (tla.UInt8, "uint8"),
    "i16": (tla.Int16, "int16"),
    "u16": (tla.UInt16, "uint16"),
    "i32": (tla.Int32, "int32"),
    "u32": (tla.UInt32, "uint32"),
    "i64": (tla.Int64, "int64"),
    "u64": (tla.UInt64, "uint64"),
    "f16": (tla.Float16, "float16"),
    "bf16": (tla.BFloat16, "bfloat16"),
    "f32": (tla.Float32, "float32"),
}
_DTYPE = tla.Float32
_LANES = 64


@tla.kernel
def gather_block_op(src: tla.Tensor, idx: tla.Tensor, dst: tla.Tensor):
    ready = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    done = tla.flag("done", tla.pipes.VECTOR, tla.pipes.MTE3)
    x = tla.make_tensor_like(tla.allocate(4 * _LANES, _DTYPE, tla.AddressSpace.ub, 256), src, tla.arch.RowMajor)
    y = tla.make_tensor_like(tla.allocate(64, tla.UInt32, tla.AddressSpace.ub, 256), idx, tla.arch.RowMajor)
    out = tla.make_tensor_like(tla.allocate(4 * _LANES, _DTYPE, tla.AddressSpace.ub, 256), dst, tla.arch.RowMajor)
    with tla.vector():
        tla.copy(x, src)
        tla.copy(y, idx)
        tla.set_flag(ready)
        tla.wait_flag(ready)
        with tla.vec.func(mode="simd"):
            view = tla.tile_view(x, tla.make_shape(2 * _LANES), tla.make_coord(1))
            offsets = tla.tile_view(y, tla.make_shape(8), tla.make_coord(0)).load()
            full = tla.gather(view, offsets, mode=tla.GatherMode.BLOCK)
            prefix = tla.create_mask(pattern=tla.mask.VL4, dtype=tla.UInt32)
            sparse = tla.create_mask(pattern=tla.mask.M3, dtype=tla.UInt32)
            zero = tla.create_mask(pattern=tla.mask.ALLF, dtype=tla.UInt32)
            partial = tla.gather(view, offsets, mode=tla.GatherMode.BLOCK, mask=prefix)
            holes = tla.gather(view, offsets, mode=tla.GatherMode.BLOCK, mask=sparse)
            empty = tla.gather(view, offsets, mode=tla.GatherMode.BLOCK, mask=zero)
            tla.tile_view(out, tla.make_shape(_LANES), tla.make_coord(0)).store(full)
            tla.tile_view(out, tla.make_shape(_LANES), tla.make_coord(1)).store(partial)
            tla.tile_view(out, tla.make_shape(_LANES), tla.make_coord(2)).store(holes)
            tla.tile_view(out, tla.make_shape(_LANES), tla.make_coord(3)).store(empty)
        tla.set_flag(done)
        tla.wait_flag(done)
        tla.copy(dst, out)
        tla.pipe_barrier(tla.pipes.ALL)


def main():
    global _DTYPE, _LANES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--dtype", choices=("all", *_DTYPES), default="all")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    for name in _DTYPES if args.dtype == "all" else (args.dtype,):
        _DTYPE, torch_name = _DTYPES[name]
        dtype = getattr(torch, torch_name)
        _LANES = 256 // torch.empty((), dtype=dtype).element_size()
        # Distinguish blocks even across 256-byte boundaries. Include duplicate and last blocks.
        data = torch.randint(0, 256, (1024,), dtype=torch.uint8, generator=torch.Generator().manual_seed(42))
        blocks = [15, 0, 6, 6, 9, 2, 12, 1]
        offsets = torch.tensor([32 * b for b in blocks] + [32] * 56, dtype=torch.uint32)
        expected = data[512:].reshape(16, 32)[blocks].repeat(4, 1, 1)
        expected[1, 4:] = 0
        expected[2, [1, 2, 4, 5, 7]] = 0
        expected[3] = 0

        src, idx = data.view(dtype).npu(), offsets.npu()
        dst = torch.full_like(data, 0xA5).view(dtype).npu()
        tensors = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (src, idx, dst))
        kernel = tla.compile(gather_block_op, *tensors, options="--npu-arch 3510")
        kernel(*tensors, block_num=1)
        torch.npu.synchronize()
        torch.testing.assert_close(dst.cpu().view(torch.uint8), expected.flatten(), rtol=0, atol=0)
        print(f"dtype={name} masks=default,VL4,M3,ALLF bitwise_equal=True")
        print(f"kernel.o path={kernel.kernel_binary_path}")


if __name__ == "__main__":
    main()
