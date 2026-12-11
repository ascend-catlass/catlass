"""Check mirrored L1-to-UB layouts and continuous BiasTable copies on Ascend 950."""

from __future__ import annotations

import argparse

import torch

from catlass import tla
from catlass.tla.runtime import from_dlpack

COPY_BUFFER_BYTES = 16 * 1024
BIAS_ELEMS = 128


@tla.kernel(core_ratio=tla.arch.C1V2)
def l1_to_ub(
    source: tla.Tensor,
    initial: tla.Tensor,
    output: tla.Tensor,
    dtype: tla.Constexpr,
    src_parent: tla.Constexpr,
    dst_parent: tla.Constexpr,
    src_tag: tla.Constexpr,
    dst_tag: tla.Constexpr,
    shape: tla.Constexpr,
    src_coord: tla.Constexpr,
    dst_coord: tla.Constexpr,
    aiv_id: tla.Constexpr,
    src_bytes: tla.Constexpr,
    dst_bytes: tla.Constexpr,
    src_base_offset: tla.Constexpr,
) -> None:
    l1_ptr = tla.allocate(src_bytes, tla.UInt8, tla.AddressSpace.l1, 32)
    ub_ptr = tla.allocate(dst_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
    l1 = tla.make_tensor_like(l1_ptr, source, tla.arch.VectorLayout)
    ub = tla.make_tensor_like(ub_ptr, output, tla.arch.VectorLayout)
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    ready = tla.cross_flag("ub_ready", mode=4)
    done = tla.cross_flag("copy_done", mode=4)
    with tla.cube():
        tla.copy(l1, source)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=aiv_id)
        source_ptr = tla.recast_ptr(l1_ptr, dtype=dtype) + src_base_offset
        target_ptr = tla.recast_ptr(ub_ptr, dtype=dtype)
        tile_shape = tla.make_shape(*shape)
        source_coord = tla.make_coord(*src_coord)
        target_coord = tla.make_coord(*dst_coord)
        if tla.const_expr(src_tag == tla.arch.VectorLayout):
            src_layout = tla.make_layout(
                tla.make_shape(*src_parent), tla.make_stride(1), origin_shape=tile_shape, layoutTag=src_tag
            )
            dst_layout = tla.make_layout(
                tla.make_shape(*dst_parent), tla.make_stride(1), origin_shape=tile_shape, layoutTag=dst_tag
            )
            src = tla.make_tensor(source_ptr, src_layout, coord=source_coord)
            dst = tla.make_tensor(target_ptr, dst_layout, coord=target_coord)
        else:
            src = tla.make_tensor(source_ptr, tla.make_layout_with_tag(src_parent, dtype, src_tag))
            dst = tla.make_tensor(target_ptr, tla.make_layout_with_tag(dst_parent, dtype, dst_tag))
            src = tla.get_tile(src, source_coord, tile_shape)
            dst = tla.get_tile(dst, target_coord, tile_shape)
        if tla.const_expr(aiv_id == 0):
            tla.copy(dst, src)
        else:
            tla.copy(dst, src, params=tla.params.CopyL12UBParams(tla.params.L12UBMode.NO_SPLIT_VEC_1))
        tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=aiv_id)
    with tla.vector():
        if tla.arch.sub_block_idx() == aiv_id:
            tla.copy(ub, initial)
            tla.cross_core_set_flag(ready, tla.pipes.MTE2, aiv_id=aiv_id)
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=aiv_id)
            tla.copy(output, ub)


@tla.kernel
def l1_to_bias(
    lhs: tla.Tensor,
    rhs: tla.Tensor,
    source: tla.Tensor,
    initial: tla.Tensor,
    output: tla.Tensor,
    row_copy: tla.Constexpr,
) -> None:
    a1 = tla.make_tensor_like(
        tla.allocate(16 * 32, lhs.ptr.dtype, tla.AddressSpace.l1, 512),
        lhs,
        tla.arch.zN,
    )
    b1 = tla.make_tensor_like(
        tla.allocate(32 * BIAS_ELEMS, rhs.ptr.dtype, tla.AddressSpace.l1, 512),
        rhs,
        tla.arch.zN,
    )
    a0 = tla.make_tensor_like(
        tla.allocate(16 * 32, lhs.ptr.dtype, tla.AddressSpace.l0a, 512),
        lhs,
        tla.arch.zN,
    )
    b0 = tla.make_tensor_like(
        tla.allocate(32 * BIAS_ELEMS, rhs.ptr.dtype, tla.AddressSpace.l0b, 512),
        rhs,
        tla.arch.nZ,
    )
    acc = tla.make_tensor_like(
        tla.allocate(16 * BIAS_ELEMS, output.ptr.dtype, tla.AddressSpace.l0c, 1024),
        output,
        tla.arch.L0Clayout,
    )
    l1 = tla.make_tensor_like(
        tla.allocate(BIAS_ELEMS, source.ptr.dtype, tla.AddressSpace.l1, 32),
        source,
        tla.arch.VectorLayout,
    )
    if tla.const_expr(row_copy is not None):
        initial_l1 = tla.make_tensor_like(
            tla.allocate(BIAS_ELEMS, initial.ptr.dtype, tla.AddressSpace.l1, 32),
            initial,
            tla.arch.VectorLayout,
        )
    bias = tla.make_tensor(
        tla.allocate(BIAS_ELEMS, output.ptr.dtype, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(tla.make_shape(BIAS_ELEMS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    loaded = tla.flag("loaded", tla.pipes.MTE1, tla.pipes.CUBE)
    produced = tla.flag("produced", tla.pipes.CUBE, tla.pipes.FIX)
    with tla.cube():
        tla.copy(a1, lhs)
        tla.copy(b1, rhs)
        tla.copy(l1, source)
        if tla.const_expr(row_copy is not None):
            tla.copy(initial_l1, initial)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        tla.copy(a0, a1)
        tla.copy(b0, b1)
        if tla.const_expr(row_copy is None):
            tla.copy(bias, l1)
        else:
            # Initialize the untouched gaps, then update both rows in one copy.
            tla.copy(bias, initial_l1)
            tla.pipe_barrier(tla.pipes.MTE1)
            rows, width, src_pitch, dst_pitch, src_start, dst_start = row_copy
            shape = tla.make_shape(rows, width)
            src_view = tla.make_tensor(
                l1.ptr,
                tla.make_layout(shape, tla.make_stride(src_pitch, 1), layoutTag=tla.arch.RowMajor),
                coord=tla.make_coord(0, src_start),
            )
            dst_view = tla.make_tensor(
                bias.ptr,
                tla.make_layout(shape, tla.make_stride(dst_pitch, 1), layoutTag=tla.arch.RowMajor),
                coord=tla.make_coord(0, dst_start),
            )
            tla.copy(dst_view, src_view)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        # Zero operands make the bias values readable in the result.
        tla.mmad(acc, a0, b0, bias=bias)
        tla.set_flag(produced)
        tla.wait_flag(produced)
        tla.copy(output, acc)


def _bind(tensor: torch.Tensor, layout: str = tla.arch.VectorLayout):
    return from_dlpack(tensor, layout_tag=layout, assumed_align=32)


def _matrix_copy_spans(tag, block_elems, src_parent, dst_parent, shape, src_coord, dst_coord):
    rows, cols = shape
    src_pitch = ((src_parent[0] + 15) // 16) * 16 * 32
    src_offset = src_coord[0] * 32 + src_coord[1] // block_elems * src_pitch
    block_columns = (cols + block_elems - 1) // block_elems
    if tag == tla.arch.RowMajor:
        dst_pitch = ((dst_parent[1] + block_elems - 1) // block_elems) * 32
        dst_offset = dst_coord[0] * dst_pitch + dst_coord[1] // block_elems * 32
        for row in range(rows):
            for column in range(block_columns):
                yield src_offset + row * 32 + column * src_pitch, dst_offset + row * dst_pitch + column * 32, 32
    else:
        dst_rows = dst_parent[0] if tag == tla.arch.zNUnAlign else ((dst_parent[0] + 15) // 16) * 16
        dst_pitch = dst_rows * 32
        dst_offset = dst_coord[0] * 32 + dst_coord[1] // block_elems * dst_pitch
        for column in range(block_columns):
            yield src_offset + column * src_pitch, dst_offset + column * dst_pitch, rows * 32


def _scale_copy_spans(tag, src_parent, dst_parent, shape, src_coord, dst_coord):
    # Normalize the B-side transpose to the A-side 16x2 logical grouping.
    if tag == tla.arch.nNMxScale:
        src_parent, dst_parent, shape, src_coord, dst_coord = (
            (cols, rows) for rows, cols in (src_parent, dst_parent, shape, src_coord, dst_coord)
        )
    src_pitch = (src_parent[1] + 1) // 2 * 32
    dst_pitch = (dst_parent[1] + 1) // 2 * 32
    src_offset = src_coord[0] // 16 * src_pitch + src_coord[1] // 2 * 32
    dst_offset = dst_coord[0] // 16 * dst_pitch + dst_coord[1] // 2 * 32
    for group in range((shape[0] + 15) // 16):
        yield src_offset + group * src_pitch, dst_offset + group * dst_pitch, (shape[1] + 1) // 2 * 32


def _check_ub(device: str, *, compile_only: bool) -> None:
    generator = torch.Generator().manual_seed(4)

    def buffers(src_bytes, dst_bytes):
        source = torch.randint(256, (src_bytes,), dtype=torch.uint8, generator=generator)
        initial = torch.randint(256, (dst_bytes,), dtype=torch.uint8, generator=generator)
        output = torch.empty_like(initial, device=device)
        tensors = (_bind(source.to(device)), _bind(initial.to(device)), _bind(output))
        return source, initial, output, tensors

    source, initial, output, tensors = buffers(COPY_BUFFER_BYTES, COPY_BUFFER_BYTES)

    def check(
        dtype, src_parent, dst_parent, tag, shape, src_coord, dst_coord, aiv, spans, *, src_tag=None, src_base_offset=0
    ):
        if src_tag is None:
            src_tag = tag if tag in (tla.arch.zZMxScale, tla.arch.nNMxScale) else tla.arch.zN
        kernel = tla.compile(
            l1_to_ub,
            *tensors,
            dtype,
            src_parent,
            dst_parent,
            src_tag,
            tag,
            shape,
            src_coord,
            dst_coord,
            aiv,
            source.numel(),
            initial.numel(),
            src_base_offset,
            options="--npu-arch 3510",
        )
        label = f"L1 to UB {dtype.__name__} -> {tag} {shape} AIV {aiv}"
        if compile_only:
            print(f"{label} COMPILED {kernel.kernel_binary_path}")
            return
        kernel(*tensors, block_num=1)
        expected = initial.clone()
        for src, dst, size in spans:
            expected[dst : dst + size] = source[src : src + size]
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        print(f"{label} PASS")

    matrix_dtypes = (
        (tla.Float32, 32),
        (tla.Float16, 16),
        (tla.BFloat16, 16),
        (tla.Int8, 8),
        (tla.Bool, 8),
        (tla.Int16, 16),
        (tla.Int32, 32),
        (tla.UInt8, 8),
        (tla.UInt16, 16),
        (tla.UInt32, 32),
        (tla.Float8E4M3FN, 8),
        (tla.Float8E5M2, 8),
        (tla.HiFloat8, 8),
        (tla.Float4E2M1, 4),
        (tla.Float4E1M2, 4),
    )
    compact_types = (tla.Float32, tla.Float16, tla.BFloat16, tla.Int8, tla.Float8E4M3FN, tla.Float8E5M2, tla.HiFloat8)
    for index, (dtype, bits) in enumerate(matrix_dtypes):
        block_elems = 256 // bits
        tags = [tla.arch.RowMajor, tla.arch.zN]
        if dtype in compact_types:
            tags.append(tla.arch.zNUnAlign)
        for tag in tags:
            src_parent = (32, 8 * block_elems)
            dst_parent = (46, 10 * block_elems)
            shape = (17, 3 * block_elems - 1)
            # Also cover the row-wise transpose loop when N has more C0s than M has rows.
            if tag == tla.arch.RowMajor and dtype is tla.Float16:
                shape = (3, 5 * block_elems)
            src_coord = (2, block_elems)
            dst_coord = (1, 2 * block_elems)
            spans = _matrix_copy_spans(tag, block_elems, src_parent, dst_parent, shape, src_coord, dst_coord)
            check(dtype, src_parent, dst_parent, tag, shape, src_coord, dst_coord, index % 2, spans)

    for tag, src_parent, dst_parent, shape, src_coord, dst_coord in (
        (tla.arch.zZMxScale, (64, 32), (64, 48), (23, 7), (16, 4), (16, 2)),
        (tla.arch.nNMxScale, (32, 64), (48, 64), (7, 23), (4, 16), (2, 16)),
    ):
        for aiv in (0, 1):
            spans = _scale_copy_spans(tag, src_parent, dst_parent, shape, src_coord, dst_coord)
            check(tla.Float8E8M0, src_parent, dst_parent, tag, shape, src_coord, dst_coord, aiv, spans)

    tag = tla.arch.VectorLayout
    # Combine a partial block pointer offset and coordinate on both linear routes.
    check(
        tla.Float8E8M0, (256,), (288,), tag, (64,), (16,), (64,), 0, ((32, 64, 64),), src_tag=tag, src_base_offset=16
    )
    tag = tla.arch.RowMajor
    spans = ((160 + row * 128, 32 + row * 96, 64) for row in range(3))
    check(tla.Float16, (4, 64), (4, 48), tag, (3, 32), (1, 8), (0, 16), 1, spans, src_tag=tag, src_base_offset=8)

    source, initial, output, tensors = buffers(256 * 1024, 160 * 1024)
    coord = (0, 0)
    # A long packed C0 column fits one contiguous burst.
    tag = tla.arch.RowMajor
    src_parent, dst_parent, shape = (4112, 32), (4097, 32), (4097, 32)
    spans = _matrix_copy_spans(tag, 32, src_parent, dst_parent, shape, coord, coord)
    check(tla.UInt8, src_parent, dst_parent, tag, shape, coord, coord, 1, spans)


def _check_bias(device: str, *, compile_only: bool) -> None:
    for src_dtype, dst_dtype, operand_dtype in (
        (torch.float16, torch.float32, torch.float16),
        (torch.bfloat16, torch.float32, torch.float16),
        (torch.float32, torch.float32, torch.float16),
        (torch.int32, torch.int32, torch.int8),
    ):
        lhs = torch.zeros((16, 32), dtype=operand_dtype, device=device)
        rhs = torch.zeros((32, BIAS_ELEMS), dtype=operand_dtype, device=device)
        output = torch.empty((16, BIAS_ELEMS), dtype=dst_dtype, device=device)
        source = (torch.arange(BIAS_ELEMS) / 4 - 2).to(src_dtype)
        initial = torch.full((BIAS_ELEMS,), -27, dtype=dst_dtype)
        tensors = (
            _bind(lhs, tla.arch.RowMajor),
            _bind(rhs, tla.arch.RowMajor),
            _bind(source.to(device)),
            _bind(initial.to(device)),
            _bind(output, tla.arch.RowMajor),
        )
        elements_per_block = 32 // source.element_size()
        row_width = 2 * elements_per_block
        dst_gap = 64 // initial.element_size()
        cases = (
            ("VectorLayout", None),
            (
                "RowMajor gapped",
                (2, row_width, row_width + elements_per_block, row_width + dst_gap, elements_per_block, 16),
            ),
            (
                "RowMajor contiguous",
                (2, elements_per_block, elements_per_block, elements_per_block, elements_per_block, 16),
            ),
        )
        for label, row_copy in cases:
            kernel = tla.compile(l1_to_bias, *tensors, row_copy, options="--npu-arch 3510")
            if compile_only:
                print(f"L1 to BiasTable {src_dtype} -> {dst_dtype} {label} COMPILED {kernel.kernel_binary_path}")
                continue
            kernel(*tensors, block_num=1)
            if row_copy is None:
                expected = source.to(dst_dtype)
            else:
                rows, width, src_pitch, dst_pitch, src_start, dst_start = row_copy
                expected = initial.clone()
                for row in range(rows):
                    src = src_start + row * src_pitch
                    dst = dst_start + row * dst_pitch
                    expected[dst : dst + width] = source[src : src + width].to(dst_dtype)
            torch.testing.assert_close(output.cpu(), expected.expand_as(output), rtol=0, atol=0)
            print(f"L1 to BiasTable {src_dtype} -> {dst_dtype} {label} PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=("ub", "bias"), required=True)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    device = "cpu" if args.compile_only else f"npu:{args.device}"
    if not args.compile_only:
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
    if args.case == "ub":
        _check_ub(device, compile_only=args.compile_only)
    else:
        _check_bias(device, compile_only=args.compile_only)


if __name__ == "__main__":
    main()
