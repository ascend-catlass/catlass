# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""On-device double-VL VectorSSA addition with full and partial 64-element UB tiles."""

from __future__ import annotations

import argparse

from catlass import tla
from catlass.tla.runtime import from_dlpack

BUFFER_ELEMENTS = 256
TILE_ELEMENTS = 64
DTYPES = {"i64": tla.Int64, "u64": tla.UInt64}


@tla.kernel
def vector_ssa_x2_add(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_c: tla.Tensor,
    n_ele: tla.Int32,
    add_mode: tla.Int32,
    iterations: tla.Int32,
    control_flow: tla.Constexpr[bool],
) -> None:
    dtype = gm_a.element_type
    ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3)

    ub_ptr_a = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)
    ub_ptr_b = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)
    ub_ptr_c = tla.allocate(BUFFER_ELEMENTS, dtype, tla.AddressSpace.ub, 256)

    ub_a = tla.make_tensor_like(ub_ptr_a, gm_a, tla.arch.RowMajor)
    ub_b = tla.make_tensor_like(ub_ptr_b, gm_b, tla.arch.RowMajor)
    ub_c = tla.make_tensor_like(ub_ptr_c, gm_c, tla.arch.RowMajor)

    with tla.vector():
        tla.copy(ub_a, gm_a)
        tla.copy(ub_b, gm_b)
        tla.copy(ub_c, gm_c)

        tla.set_flag(ub_loaded)
        tla.wait_flag(ub_loaded)
        with tla.vec.func(mode="simd"):
            remain = n_ele
            for i in tla.range((n_ele + TILE_ELEMENTS - 1) // TILE_ELEMENTS):
                preg, remain = tla.update_mask(
                    remain, dtype=dtype, length=tla.arch.VLx2
                )
                ub_vl_a = tla.tile_view(
                    ub_a, tla.make_shape(TILE_ELEMENTS), tla.make_coord(i)
                )
                ub_vl_b = tla.tile_view(
                    ub_b, tla.make_shape(TILE_ELEMENTS), tla.make_coord(i)
                )
                ub_vl_c = tla.tile_view(
                    ub_c, tla.make_shape(TILE_ELEMENTS), tla.make_coord(i)
                )

                load_params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                reg_a = ub_vl_a.load(load_params)
                reg_b = ub_vl_b.load(load_params)
                if tla.const_expr(control_flow):
                    reg_c = reg_a
                    if add_mode > 0:
                        reg_c = tla.add(reg_c, reg_b, mask=preg)
                    for _ in tla.range(iterations):
                        if add_mode > 1:
                            reg_c = tla.add(reg_c, reg_b, mask=preg)
                else:
                    reg_c = tla.add(reg_a, reg_b, mask=preg)
                ub_vl_c.store(reg_c, mask=preg)

        tla.set_flag(vec_done)
        tla.wait_flag(vec_done)

        tla.copy(gm_c, ub_c)
        tla.pipe_barrier(tla.pipes.ALL)


def main() -> int:
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dtype", choices=DTYPES, default="i64")
    parser.add_argument("--n", type=int, default=BUFFER_ELEMENTS)
    parser.add_argument("--control-flow", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.n <= BUFFER_ELEMENTS:
        parser.error(f"--n must be in [1, {BUFFER_ELEMENTS}]")

    dtype = DTYPES[args.dtype]
    device = f"npu:{args.device}"
    torch.npu.set_device(args.device)
    generator = torch.Generator().manual_seed(1710)
    # Every load sees a fully initialized 64-element tile, including the tail.
    a, b = [
        torch.randint(
            -(1 << 62),
            1 << 62,
            (BUFFER_ELEMENTS,),
            dtype=torch.int64,
            generator=generator,
        )
        for _ in range(2)
    ]
    a[0], b[0] = -1, 1  # Carry out of the low word and unsigned wraparound.
    a[1], b[1] = torch.iinfo(torch.int64).max, 1  # Signed wraparound.
    out = torch.full_like(a, -7, device=device)

    # The signed buffers hold the same 64-bit payloads for both TLA dtypes.
    tensors = tuple(
        from_dlpack(buffer, layout_tag=tla.arch.RowMajor, element_type=dtype)
        for buffer in (a.to(device), b.to(device), out)
    )
    n_valid = tla.Int32(args.n)
    artifact = tla.compile(
        vector_ssa_x2_add,
        *tensors,
        n_valid,
        tla.Int32(0),
        tla.Int32(0),
        args.control_flow,
        options="--npu-arch 3510",
    )
    cases = ((0, 0), (1, 0), (0, 3), (1, 3), (2, 3)) if args.control_flow else ((1, 0),)
    for add_mode, iterations in cases:
        out.fill_(-7)
        artifact(
            *tensors, n_valid, tla.Int32(add_mode), tla.Int32(iterations), block_num=1
        )
        torch.npu.synchronize()

        add_count = int(add_mode > 0) + (iterations if add_mode > 1 else 0)
        expected = torch.full_like(a, -7)
        expected[: args.n] = a[: args.n] + add_count * b[: args.n]
        torch.testing.assert_close(out.cpu(), expected, rtol=0.0, atol=0.0)

    print(
        f"passed dtype={args.dtype} n={args.n} control_flow={args.control_flow} cache_key={artifact.cache_key}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
