"""Read back unscaled FP4 loads byte for byte on Ascend 950."""

from __future__ import annotations

import argparse

import torch
import torch_npu  # noqa: F401

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def load_unscaled(
    packed: tla.Tensor,
    identity: tla.Tensor,
    output: tla.Tensor,
    dtype: tla.Constexpr,
    src_layout: tla.Constexpr,
    to_l0a: tla.Constexpr,
    rows: tla.Constexpr,
    cols: tla.Constexpr,
) -> None:
    # Both source and destination fit in the allocation for C0-padded axes.
    capacity = ((rows + 63) // 64 * 64) * ((cols + 63) // 64 * 64)
    src_layout_desc = tla.make_layout_with_tag((rows, cols), dtype, src_layout)
    source = tla.make_tensor(tla.recast_ptr(packed.ptr, dtype=dtype), src_layout_desc)
    l1 = tla.make_tensor(
        tla.allocate(capacity, dtype, tla.AddressSpace.l1, 512), src_layout_desc
    )
    eye_l1 = tla.make_tensor_like(
        tla.allocate(64 * 64, tla.Int8, tla.AddressSpace.l1, 512), identity, tla.arch.zN
    )
    # A packed INT8 view of the written L0 operand can be read through an
    # identity MMAD, so the result exposes each original FP4 byte.
    if tla.const_expr(to_l0a):
        ptr = tla.allocate(capacity, dtype, tla.AddressSpace.l0a, 512)
        fp4_l0 = tla.make_tensor(
            ptr, tla.make_layout_with_tag((rows, cols), dtype, tla.arch.zN)
        )
        a = tla.make_tensor_like(
            tla.recast_ptr(ptr, dtype=tla.Int8), output, tla.arch.zN
        )
        b = tla.make_tensor_like(
            tla.allocate(64 * 64, tla.Int8, tla.AddressSpace.l0b, 512),
            identity,
            tla.arch.nZ,
        )
    else:
        ptr = tla.allocate(capacity, dtype, tla.AddressSpace.l0b, 512)
        fp4_l0 = tla.make_tensor(
            ptr, tla.make_layout_with_tag((rows, cols), dtype, tla.arch.nZ)
        )
        a = tla.make_tensor_like(
            tla.allocate(64 * 64, tla.Int8, tla.AddressSpace.l0a, 512),
            identity,
            tla.arch.zN,
        )
        b = tla.make_tensor_like(
            tla.recast_ptr(ptr, dtype=tla.Int8), output, tla.arch.nZ
        )
    acc = tla.make_tensor_like(
        tla.allocate(rows * cols // 2, tla.Int32, tla.AddressSpace.l0c, 1024),
        output,
        tla.arch.L0Clayout,
    )
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    loaded = tla.flag("loaded", tla.pipes.MTE1, tla.pipes.CUBE)
    produced = tla.flag("produced", tla.pipes.CUBE, tla.pipes.FIX)
    with tla.cube():
        tla.copy(l1, source)
        tla.copy(eye_l1, identity)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        tla.copy(fp4_l0, l1)
        if tla.const_expr(to_l0a):
            tla.copy(b, eye_l1)
        else:
            tla.copy(a, eye_l1)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        tla.mmad(acc, a, b, init_c=True)
        tla.set_flag(produced)
        tla.wait_flag(produced)
        tla.copy(output, acc)


def _pack_pairs(data: torch.Tensor) -> torch.Tensor:
    return (data[..., ::2] | (data[..., 1::2] << 4)).to(torch.int8)


def _pack_fractals(data: torch.Tensor, layout: str) -> torch.Tensor:
    rows, cols = data.shape
    if layout == tla.arch.zN:
        padded_cols = (cols + 63) // 64 * 64
        data = torch.nn.functional.pad(data, (0, padded_cols - cols))
        data = data.reshape(rows, padded_cols // 64, 64).transpose(0, 1)
    else:
        padded_rows = (rows + 63) // 64 * 64
        data = torch.nn.functional.pad(data, (0, 0, 0, padded_rows - rows))
        data = data.reshape(padded_rows // 64, 64, cols).transpose(1, 2)
    return _pack_pairs(data).flatten()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = f"npu:{args.device}"
    torch.npu.set_device(device)

    generator = torch.Generator().manual_seed(37)
    identity = torch.eye(64, dtype=torch.int8, device=device)
    cases = [
        (layout, to_l0a, 128, 128)
        for layout in (tla.arch.zN, tla.arch.nZ)
        for to_l0a in (True, False)
    ]
    # A 48-element outer axis forces the transposed kernel's per-C0 loop.
    cases.extend([(tla.arch.nZ, True, 48, 128), (tla.arch.zN, False, 128, 48)])
    for layout, to_l0a, rows, cols in cases:
        data = torch.randint(0, 16, (rows, cols), generator=generator)
        packed = _pack_fractals(data, layout).to(device)
        expected = _pack_pairs(data) if to_l0a else _pack_pairs(data.T).T
        output = torch.empty(expected.shape, dtype=torch.int32, device=device)
        tensors = tuple(
            from_dlpack(tensor, layout_tag=tla.arch.RowMajor, assumed_align=32)
            for tensor in (packed, identity, output)
        )
        for dtype in (tla.Float4E2M1, tla.Float4E1M2):
            kernel = tla.compile(
                load_unscaled,
                *tensors,
                dtype,
                layout,
                to_l0a,
                rows,
                cols,
                options="--npu-arch 3510",
            )
            kernel(*tensors, block_num=1)
            destination = "L0A" if to_l0a else "L0B"
            torch.testing.assert_close(
                output.cpu(),
                expected.to(torch.int32),
                rtol=0,
                atol=0,
                msg=lambda msg: f"{dtype.__name__} {layout} -> {destination} {rows}x{cols}: {msg}",
            )
            print(f"{dtype.__name__} {layout} -> {destination} {rows}x{cols} PASS")


if __name__ == "__main__":
    main()
