"""Check C1V2 L1-to-UB and L1-to-BiasTable data and gaps on Ascend 950."""

from __future__ import annotations

import argparse

import torch
import torch_npu  # noqa: F401

from catlass import tla
from catlass.tla.runtime import from_dlpack

UB_ELEMS = 256
BIAS_ELEMS = 128


def _vector_window(ptr, capacity, offset):
    layout = tla.make_layout(
        tla.make_shape(capacity),
        tla.make_stride(1),
        origin_shape=tla.make_shape(capacity - offset),
        layoutTag=tla.arch.VectorLayout,
    )
    return tla.make_tensor(ptr, layout, coord=tla.make_coord(offset))


@tla.kernel(core_ratio=tla.arch.C1V2)
def l1_to_ub(
    source: tla.Tensor,
    initial: tla.Tensor,
    output: tla.Tensor,
    dtype: tla.Constexpr,
    aiv_id: tla.Constexpr,
    block_count: tla.Constexpr,
    block_len: tla.Constexpr,
    block_elems: tla.Constexpr,
) -> None:
    # Same-width carriers keep GM staging and writeback independent of the
    # dtype of the L1-to-UB instruction being exercised.
    carrier = source.ptr.dtype
    l1_ptr = tla.allocate(UB_ELEMS, carrier, tla.AddressSpace.l1, 32)
    ub_ptr = tla.allocate(UB_ELEMS, carrier, tla.AddressSpace.ub, 32)
    l1 = tla.make_tensor_like(l1_ptr, source, tla.arch.VectorLayout)
    ub = tla.make_tensor_like(ub_ptr, output, tla.arch.VectorLayout)
    typed_l1 = tla.make_tensor_like(
        tla.recast_ptr(l1_ptr, dtype=dtype), l1, tla.arch.VectorLayout
    )
    typed_ub = tla.make_tensor_like(
        tla.recast_ptr(ub_ptr, dtype=dtype), ub, tla.arch.VectorLayout
    )
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    ready = tla.cross_flag("ub_ready", mode=4)
    done = tla.cross_flag("copy_done", mode=4)
    with tla.cube():
        tla.copy(l1, source)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=aiv_id)
        if tla.const_expr(block_count < 0):
            tla.copy(typed_ub, typed_l1)
        else:
            l1_tile = _vector_window(typed_l1.ptr, UB_ELEMS, 2 * block_elems)
            ub_tile = _vector_window(typed_ub.ptr, UB_ELEMS, block_elems)
            tla.copy(
                ub_tile,
                l1_tile,
                params=tla.params.CopyBlockParams(block_count, block_len, 1, 2, aiv_id),
            )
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
    block_count: tla.Constexpr,
    src_offset: tla.Constexpr,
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
    initial_l1 = tla.make_tensor_like(
        tla.allocate(BIAS_ELEMS, initial.ptr.dtype, tla.AddressSpace.l1, 32),
        initial,
        tla.arch.VectorLayout,
    )
    bias = tla.make_tensor_like(
        tla.allocate(BIAS_ELEMS, initial.ptr.dtype, tla.AddressSpace.biasbuf, 64),
        initial,
        tla.arch.VectorLayout,
    )
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    loaded = tla.flag("loaded", tla.pipes.MTE1, tla.pipes.CUBE)
    produced = tla.flag("produced", tla.pipes.CUBE, tla.pipes.FIX)
    with tla.cube():
        tla.copy(a1, lhs)
        tla.copy(b1, rhs)
        tla.copy(l1, source)
        tla.copy(initial_l1, initial)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        tla.copy(a0, a1)
        tla.copy(b0, b1)
        if tla.const_expr(block_count < 0):
            tla.copy(bias, l1)
        else:
            tla.copy(bias, initial_l1)
            tla.pipe_barrier(tla.pipes.MTE1)
            l1_tile = _vector_window(l1.ptr, BIAS_ELEMS, src_offset)
            bias_tile = _vector_window(bias.ptr, BIAS_ELEMS, 16)
            tla.copy(
                bias_tile, l1_tile, tla.params.CopyBlockParams(block_count, 2, 1, 2)
            )
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        # Zero operands make the bias values readable in the result.
        tla.mmad(acc, a0, b0, bias=bias)
        tla.set_flag(produced)
        tla.wait_flag(produced)
        tla.copy(output, acc)


def _bind(tensor: torch.Tensor, layout: str = tla.arch.VectorLayout):
    return from_dlpack(tensor, layout_tag=layout, assumed_align=32)


def _check_ub(device: str) -> None:
    generator = torch.Generator().manual_seed(29)
    for dtype, carrier in (
        (tla.Bool, torch.uint8),
        (tla.Int8, torch.uint8),
        (tla.UInt8, torch.uint8),
        (tla.HiFloat8, torch.uint8),
        (tla.Float8E4M3FN, torch.uint8),
        (tla.Float8E5M2, torch.uint8),
        (tla.Float8E8M0, torch.uint8),
        (tla.Int16, torch.int16),
        (tla.UInt16, torch.int16),
        (tla.Float16, torch.int16),
        (tla.BFloat16, torch.int16),
        (tla.Float32, torch.int32),
    ):
        limit = torch.iinfo(carrier)
        low, high = (0, 2) if dtype is tla.Bool else (limit.min, limit.max + 1)
        source = torch.randint(
            low, high, (UB_ELEMS,), dtype=carrier, generator=generator
        )
        initial = torch.randint(
            low, high, (UB_ELEMS,), dtype=carrier, generator=generator
        )
        output = torch.empty_like(initial, device=device)
        tensors = (_bind(source.to(device)), _bind(initial.to(device)), _bind(output))
        block = 32 // source.element_size()
        cases = [(0, -1, 0), (0, 3, 1), (1, 3, 1)]
        if dtype is tla.UInt8:
            cases.extend([(0, 0, 1), (1, 3, 0)])
        for aiv_id, count, length in cases:
            kernel = tla.compile(
                l1_to_ub,
                *tensors,
                dtype,
                aiv_id,
                count,
                length,
                block,
                options="--npu-arch 3510",
            )
            kernel(*tensors, block_num=1)
            expected = source if count < 0 else initial.clone()
            for index in range(count if length else 0):
                src_start = (2 + 2 * index) * block
                dst_start = (1 + 3 * index) * block
                expected[dst_start : dst_start + block] = source[
                    src_start : src_start + block
                ]
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            print(
                f"L1 to UB {dtype.__name__} AIV {aiv_id} count {count} length {length} PASS"
            )


def _check_bias(device: str) -> None:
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
        initial = torch.full((BIAS_ELEMS,), -99, dtype=dst_dtype)
        tensors = (
            _bind(lhs, tla.arch.RowMajor),
            _bind(rhs, tla.arch.RowMajor),
            _bind(source.to(device)),
            _bind(initial.to(device)),
            _bind(output, tla.arch.RowMajor),
        )
        src_offset = 32 // source.element_size()
        elems_per_block = 64 // source.element_size()
        for count in (-1, 2, 0) if src_dtype == torch.float32 else (-1, 2):
            kernel = tla.compile(
                l1_to_bias, *tensors, count, src_offset, options="--npu-arch 3510"
            )
            kernel(*tensors, block_num=1)
            source_values = source.to(dst_dtype)
            expected = source_values if count < 0 else initial.clone()
            for index in range(count):
                src_start = src_offset + index * (elems_per_block + src_offset)
                dst_start = 16 + index * (elems_per_block + 16)
                expected[dst_start : dst_start + elems_per_block] = source_values[
                    src_start : src_start + elems_per_block
                ]
            torch.testing.assert_close(
                output.cpu(), expected.expand_as(output), rtol=0, atol=0
            )
            print(f"L1 to BiasTable {src_dtype} -> {dst_dtype} count {count} PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=("ub", "bias"), required=True)
    args = parser.parse_args()
    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    if args.case == "ub":
        _check_ub(device)
    else:
        _check_bias(device)


if __name__ == "__main__":
    main()
