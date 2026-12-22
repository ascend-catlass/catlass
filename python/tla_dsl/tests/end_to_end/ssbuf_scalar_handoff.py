# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Bidirectional scalar handoff through SSBuf in C1V2."""

import argparse

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack, make_fake_tensor

ROUNDS = 3
GROUPS = 2
SLOTS_PER_BUFFER = 2
WORDS_PER_ROUND = 4
SSBUF_GM_BYTES_PER_BLOCK = 128


DTYPES = (
    tla.Bool,
    tla.Int8,
    tla.UInt8,
    tla.Int16,
    tla.UInt16,
    tla.Int32,
    tla.UInt32,
    tla.Int64,
    tla.UInt64,
    tla.Float16,
    tla.BFloat16,
    tla.Float32,
    tla.Float64,
)
FLOAT_BITS = {
    tla.Float16: (0, 0x8000, 0x7C00, 0xFC00, 0x7E11, 1),
    tla.BFloat16: (0, 0x8000, 0x7F80, 0xFF80, 0x7FC9, 1),
    tla.Float32: (0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC01234, 1),
    tla.Float64: (
        0,
        0x8000000000000000,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8000012345678,
        1,
    ),
}


@tla.kernel(core_ratio=tla.arch.C1V2)
def ssbuf_scalar_handoff(
    src: tla.Tensor,
    dst: tla.Tensor,
    rotation: tla.Int32,
    dtype: tla.Constexpr,
    elements_per_block: tla.Constexpr,
):
    layout = tla.make_layout(tla.make_shape(SLOTS_PER_BUFFER), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    gm_layout = tla.make_layout(
        tla.make_shape(GROUPS * elements_per_block),
        tla.make_stride(1),
        layoutTag=tla.arch.VectorLayout,
    )
    src_view = tla.make_tensor(tla.recast_ptr(src.ptr, dtype=dtype), gm_layout)
    dst_view = tla.make_tensor(tla.recast_ptr(dst.ptr, dtype=dtype), gm_layout)
    first = tla.make_tensor(tla.allocate(SLOTS_PER_BUFFER, dtype, tla.AddressSpace.ssbuf, byte_alignment=32), layout)
    second = tla.make_tensor(tla.allocate(SLOTS_PER_BUFFER, dtype, tla.AddressSpace.ssbuf, byte_alignment=32), layout)
    request_ready = tla.cross_flag("request_ready", mode=4)
    request_done = tla.cross_flag("request_done", mode=4)
    response_ready = tla.cross_flag("response_ready", mode=4)
    response_done = tla.cross_flag("response_done", mode=4)

    with tla.vector():
        # Give each block its own GM output cache line.
        base = tla.arch.block_idx() * elements_per_block
        producer = tla.arch.sub_block_idx() == 0
        for step in tla.range(ROUNDS):
            index = base + step * WORDS_PER_ROUND
            slot = (step.to(tla.Int32) + rotation) % SLOTS_PER_BUFFER
            neighbor = (slot + 1) % SLOTS_PER_BUFFER
            if producer:
                first[slot] = src_view[index]
                first[neighbor] = src_view[index + 1]
                second[0] = src_view[index + 2]
                second[1] = src_view[index + 3]
                tla.cross_core_set_flag(request_ready, tla.pipes.SCALAR, aiv_id=0)
                tla.cross_core_wait_flag(request_done, tla.pipes.SCALAR, aiv_id=0)
            else:
                tla.cross_core_wait_flag(response_ready, tla.pipes.SCALAR, aiv_id=1)
                dst_view[index] = first[slot]
                dst_view[index + 1] = first[neighbor]
                dst_view[index + 2] = second[slot.to(tla.Int64)]
                dst_view[index + 3] = second[neighbor.to(tla.Int64)]
                tla.cross_core_set_flag(response_done, tla.pipes.SCALAR, aiv_id=1)

    with tla.cube():
        for step in tla.range(ROUNDS):
            slot = (step.to(tla.Int32) + rotation) % SLOTS_PER_BUFFER
            neighbor = (slot + 1) % SLOTS_PER_BUFFER
            tla.cross_core_wait_flag(request_ready, tla.pipes.SCALAR, aiv_id=0)
            # Mix constant and runtime indices so the result depends on physical slot order.
            left = first[0]
            right = first[1]
            first[0] = second[slot.to(tla.Int64)]
            first[1] = second[neighbor.to(tla.Int64)]
            second[slot.to(tla.Int64)] = left
            second[neighbor.to(tla.Int64)] = right
            tla.cross_core_set_flag(response_ready, tla.pipes.SCALAR, aiv_id=1)
            tla.cross_core_wait_flag(response_done, tla.pipes.SCALAR, aiv_id=1)
            # AIV0 can reuse the slots once AIV1 has read them.
            tla.cross_core_set_flag(request_done, tla.pipes.SCALAR, aiv_id=0)


def _payloads(dtype, element_bytes, rotation):
    sign = 1 << (dtype.width - 1)
    if dtype.is_float:
        words = FLOAT_BITS[dtype]
    elif dtype is tla.Bool:
        words = (0, 1, 1, 0, 0, 1)
    else:
        words = (0, sign, sign - 1, sign + 3, 2 * sign - 1, 0x123456789ABCDEF % (2 * sign))

    def pack(block):
        data = b"".join(word.to_bytes(element_bytes, "little") for word in block)
        return data.ljust(SSBUF_GM_BYTES_PER_BLOCK, b"\0")

    def expected_block(block):
        result = []
        for step in range(ROUNDS):
            offset = step * WORDS_PER_ROUND
            left, right, first, second = block[offset : offset + WORDS_PER_ROUND]
            # The output starts with the second buffer in order. The first buffer
            # follows in physical slot order, which depends on the runtime rotation.
            if (step + rotation) % SLOTS_PER_BUFFER:
                left, right = right, left
            result.extend((first, second, left, right))
        return result

    # Blocks receive the same patterns in different orders, with zero padding.
    words = words + words[::-1]
    blocks = (words, words[2:] + words[:2])
    payload = b"".join(pack(block) for block in blocks)
    expected = b"".join(pack(expected_block(block)) for block in blocks)
    return payload, expected


def _run_ssbuf(args, dtypes):
    start_slot = 1
    rotation = tla.Int32(start_slot)
    if args.compile_only:
        sample = make_fake_tensor(tla.Int64, (GROUPS * SSBUF_GM_BYTES_PER_BLOCK // 8,), (1,))
        for dtype in dtypes:
            elements_per_block = SSBUF_GM_BYTES_PER_BLOCK // max(1, dtype.width // 8)
            tla.compile(
                ssbuf_scalar_handoff, sample, sample, rotation, dtype, elements_per_block, options="--npu-arch 3510"
            )
            print(f"SSBuf C1V2 {dtype.__name__} kernel compiled")
        return

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    for dtype in dtypes:
        # Signed 64-bit GM buffers preserve all payload bits without requiring
        # a framework dtype for each SSBuf scalar type.
        element_bytes = max(1, dtype.width // 8)
        payload, expected = _payloads(dtype, element_bytes, start_slot)
        src = torch.tensor(list(payload), dtype=torch.uint8).view(torch.int64).npu()
        dst = torch.zeros_like(src)
        inputs = tuple(from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, dst))
        elements_per_block = SSBUF_GM_BYTES_PER_BLOCK // element_bytes
        artifact = tla.compile(
            ssbuf_scalar_handoff, *inputs, rotation, dtype, elements_per_block, options="--npu-arch 3510"
        )
        artifact(*inputs, rotation, block_num=GROUPS)
        torch.npu.synchronize()
        torch.testing.assert_close(
            dst.cpu().view(torch.uint8),
            torch.tensor(list(expected), dtype=torch.uint8),
            rtol=0,
            atol=0,
            msg=dtype.__name__,
        )
        print(f"SSBuf C1V2 {dtype.__name__} handoff passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    dtypes = {dtype.__name__: dtype for dtype in DTYPES}
    parser.add_argument("--dtype", choices=dtypes, help="Test one C1V2 dtype. Default tests all dtypes.")
    args = parser.parse_args()
    _run_ssbuf(args, (dtypes[args.dtype],) if args.dtype else DTYPES)


if __name__ == "__main__":
    main()
