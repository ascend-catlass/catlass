# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the license.
# -----------------------------------------------------------------------------------------------------------
"""Check UB ordering between aligned double-VL accesses and single-VL unaligned UPDATE."""

from __future__ import annotations

import argparse

from catlass import tla
from catlass.tla.params import (
    MemType,
    NormalLoadParams,
    PostMode,
    UnalignLoadParams,
    UnalignStoreParams,
)
from catlass.tla.runtime import from_dlpack

BUFFER_ELEMENTS = 128


@tla.kernel
def vector_ssa_x2_ub_ordering(
    gm_storage: tla.Tensor,
    gm_payload: tla.Tensor,
    gm_out: tla.Tensor,
    check_store_tail: tla.Constexpr[bool],
) -> None:
    dtype = tla.Int64
    ready = tla.flag("ready", tla.pipes.MTE2, tla.pipes.VECTOR)
    done = tla.flag("done", tla.pipes.VECTOR, tla.pipes.MTE3)
    storage_ptr = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)
    payload_ptr = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)
    out_ptr = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)
    storage = tla.make_tensor_like(storage_ptr, gm_storage, tla.arch.RowMajor)
    payload = tla.make_tensor_like(payload_ptr, gm_payload, tla.arch.RowMajor)
    out = tla.make_tensor_like(out_ptr, gm_out, tla.arch.RowMajor)

    one_vl = tla.make_shape(32)
    two_vl = tla.make_shape(64)
    unaligned_single_vl = tla.make_tensor(
        storage_ptr + 1, tla.make_layout(one_vl, tla.make_stride(1))
    )
    aligned_double_vl = tla.tile_view(storage, two_vl, tla.make_coord(0))

    with tla.vector():
        tla.copy(storage, gm_storage)
        tla.copy(payload, gm_payload)
        tla.copy(out, gm_out)
        tla.set_flag(ready)
        tla.wait_flag(ready)
        with tla.vec.func(mode="simd"):
            load_x2 = NormalLoadParams(length=tla.arch.VLx2)
            mask = tla.create_mask(
                pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2
            )
            if tla.const_expr(check_store_tail):
                # The aligned read must see the tail of the first single-VL write.
                first = tla.tile_view(payload, one_vl, tla.make_coord(0)).load()
                second = tla.tile_view(payload, one_vl, tla.make_coord(1)).load()
                update = UnalignStoreParams(post_mode=PostMode.POST_MODE_UPDATE)
                following = unaligned_single_vl.store(first, update)
                tla.local_mem_bar(MemType.VEC_STORE, MemType.VEC_LOAD)
                snapshot = aligned_double_vl.load(load_x2)
                tla.local_mem_bar(MemType.VEC_LOAD, MemType.VEC_STORE)
                following.store(second, update)
                tla.tile_view(out, two_vl, tla.make_coord(0)).store(snapshot, mask=mask)
            else:
                # The second single-VL read must see the aligned write's new data.
                replacement = tla.tile_view(payload, two_vl, tla.make_coord(0)).load(
                    load_x2
                )
                update = UnalignLoadParams(post_mode=PostMode.POST_MODE_UPDATE)
                first, following = unaligned_single_vl.load(update)
                tla.local_mem_bar(MemType.VEC_LOAD, MemType.VEC_STORE)
                aligned_double_vl.store(replacement, mask=mask)
                tla.local_mem_bar(MemType.VEC_STORE, MemType.VEC_LOAD)
                second, _ = following.load(update)
                tla.tile_view(out, one_vl, tla.make_coord(0)).store(first)
                tla.tile_view(out, one_vl, tla.make_coord(1)).store(second)
        tla.set_flag(done)
        tla.wait_flag(done)
        tla.copy(gm_out, out)
        tla.pipe_barrier(tla.pipes.ALL)


def main() -> int:
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    storage = torch.arange(1, BUFFER_ELEMENTS + 1, dtype=torch.int64)
    payload = (1 << 40) + 3 * storage
    for check_store_tail in (True, False):
        expected = torch.full_like(storage, -7)
        out = expected.to(device)
        if check_store_tail:
            expected[:64] = storage[:64]
            expected[1:33] = payload[:32]
        else:
            expected[:32] = storage[1:33]
            expected[32:63] = payload[33:64]
            expected[63] = storage[64]
        tensors = tuple(
            from_dlpack(buffer, layout_tag=tla.arch.RowMajor)
            for buffer in (storage.to(device), payload.to(device), out)
        )
        artifact = tla.compile(
            vector_ssa_x2_ub_ordering,
            *tensors,
            check_store_tail,
            options="--npu-arch 3510",
        )
        artifact(*tensors, block_num=1)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.0, atol=0.0)
        print(
            f"passed check_store_tail={check_store_tail} cache_key={artifact.cache_key}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
