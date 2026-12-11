"""Verify private scalar tensor indexing and per-core storage on Ascend 950."""

from __future__ import annotations

import argparse

from catlass import tla


@tla.kernel
def _scalar(out: tla.Tensor, n: tla.Int32, col: tla.Int32) -> None:
    layout = tla.make_layout(tla.make_shape((2, 3), 4), tla.make_stride((1, 4), 16))
    table = tla.make_rmem_tensor(layout, tla.Int32)
    other = tla.make_rmem_tensor(layout, tla.Int32)
    for j in tla.range(n):
        temp = tla.make_rmem_tensor(2, tla.Int32)
        temp[0] = j + 20
        temp[1] = j + 40
        table[(0, 1), j] = temp[0]
        table[(1, 2), j] = temp[1]
        other[(0, 1), j] = j + 60

    selected = table
    if col == 1:
        selected = other
    out[0] = selected[(0, 1), col]
    out[1] = table[(1, 2), col]

    flags = tla.make_rmem_tensor(4, tla.Bool)
    flag_index = tla.Int32(0)
    while flag_index < n:
        flags[flag_index] = flag_index == 1
        flag_index += 1
    if flags[col]:
        out[2] = 1
    else:
        out[2] = 0


@tla.kernel(core_ratio=tla.arch.C1V1)
def _mixed(cube_out: tla.Tensor, vector_out: tla.Tensor, index: tla.Int32) -> None:
    scratch = tla.make_rmem_tensor(4, tla.Int32)
    with tla.cube():
        for i in tla.range(4):
            scratch[i] = i + 3
        cube_out[0] = scratch[index]
    with tla.vector():
        for j in tla.range(4):
            scratch[j] = j + 7
        vector_out[0] = scratch[index]


@tla.kernel
def _simt(out: tla.Tensor, rotation: tla.Int32) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            local = tla.make_rmem_tensor(4, tla.Int32)
            for i in tla.range(4):
                local[i] = tid * 10 + i
            out[tid] = local[(tid + rotation) % 4]
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _simd(out: tla.Tensor, index: tla.Int32) -> None:
    ptr = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 512)
    shape = tla.make_shape(64)
    tile = tla.make_tensor(ptr, tla.make_layout(shape, tla.make_stride(1)))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            local = tla.make_rmem_tensor(4, tla.Int32)
            for i in tla.range_constexpr(4):
                local[i] = i + 3
            if index > 1:
                local[3] = 9
            view = tla.tile_view(tile, shape, tla.make_coord(0))
            view.store(tla.full(local[index], tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(out, tile)
        tla.pipe_barrier(tla.pipes.ALL)


def main() -> None:
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    out = torch.full((3,), -1, dtype=torch.int32, device=f"npu:{args.device}")
    tensor = tla.from_dlpack(out, layout_tag=tla.arch.RowMajor)
    scalar = tla.compile(_scalar, tensor, tla.Int32(0), tla.Int32(0))
    for n, col, expected in ((1, 0, [20, 40, 0]), (4, 1, [61, 41, 1]), (4, 3, [23, 43, 0])):
        scalar(tensor, tla.Int32(n), tla.Int32(col), block_num=1)
        actual = out.cpu().tolist()
        if actual != expected:
            raise AssertionError(f"n={n}, col={col}: expected {expected}, got {actual}")

    cube_out = torch.full_like(out, -1)
    vector_out = torch.full_like(out, -1)
    cube_tensor = tla.from_dlpack(cube_out, layout_tag=tla.arch.RowMajor)
    vector_tensor = tla.from_dlpack(vector_out, layout_tag=tla.arch.RowMajor)
    mixed = tla.compile(_mixed, cube_tensor, vector_tensor, tla.Int32(0))
    mixed(cube_tensor, vector_tensor, tla.Int32(2), block_num=1)
    actual = [cube_out.cpu().tolist()[0], vector_out.cpu().tolist()[0]]
    expected = [5, 9]
    if actual != expected:
        raise AssertionError(f"expected {expected}, got {actual}")

    simt_out = torch.full((32,), -1, dtype=torch.int32, device=out.device)
    simt_tensor = tla.from_dlpack(simt_out, layout_tag=tla.arch.RowMajor)
    simt = tla.compile(_simt, simt_tensor, tla.Int32(0))
    simt(simt_tensor, tla.Int32(3), block_num=1)
    actual = simt_out.cpu().tolist()
    expected = [i * 10 + (i + 3) % 4 for i in range(32)]
    if actual != expected:
        raise AssertionError(f"SIMT expected {expected}, got {actual}")

    simd_out = torch.full((64,), -1, dtype=torch.int32, device=out.device)
    simd_tensor = tla.from_dlpack(simd_out, layout_tag=tla.arch.RowMajor)
    simd = tla.compile(_simd, simd_tensor, tla.Int32(0))
    for index, expected in ((0, 3), (3, 9)):
        simd(simd_tensor, tla.Int32(index), block_num=1)
        actual = simd_out.cpu().tolist()
        if actual != [expected] * 64:
            raise AssertionError(f"index={index} expected {expected} at every output, got {actual}")


if __name__ == "__main__":
    main()
