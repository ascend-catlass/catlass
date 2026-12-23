# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end tests for get_arch_version, dynamic_ub_size, and get_program_counter."""

from __future__ import annotations

import argparse

from catlass import tla


@tla.kernel
def _dynamic_ub_no_region_kernel(out_gm: tla.Tensor) -> None:
    """Kernel without get_dyn_ub(): dynamic_ub_size() must return 0."""
    ub = tla.make_tensor(
        tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
    )
    top_q = tla.arch.dynamic_ub_size()
    with tla.vector():
        with tla.vec.func(mode="simd"):
            ub.store(tla.full(tla.arch.dynamic_ub_size(), tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        out_gm[0] = top_q
        out_gm[1] = ub[0]


@tla.kernel
def _dynamic_ub_simd_kernel(out_gm: tla.Tensor) -> None:
    """Pure SIMD kernel with static UB + get_dyn_ub(): returns exact launch ub=."""
    static_ptr = tla.allocate(300, tla.Int32, tla.AddressSpace.ub, 32)
    static_ub = tla.make_tensor(static_ptr, tla.make_layout(tla.make_shape(300), tla.make_stride(1)))
    simd_ub = tla.make_tensor(static_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
    with tla.vector():
        outer_q = tla.arch.dynamic_ub_size()
        with tla.vec.func(mode="simd"):
            simd_ub.store(tla.full(tla.arch.dynamic_ub_size(), tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        out_gm[0] = outer_q
        out_gm[1] = static_ub[0]


@tla.kernel
def _dynamic_ub_simt_simd_kernel(
    meta_gm: tla.Tensor,
    tile_gm: tla.Tensor,
    launch_ub_bytes: tla.Int32,
) -> None:
    """Mixed SIMT+SIMD kernel querying launch dynamic_ub_size() in all scopes.

    Trailing Int32 ``launch_ub_bytes`` both supplies an independent bound for
    dynamic UB indexing (preventing out-of-bounds writes if the query regresses)
    and exercises 8-byte alignment before the hidden dynamic_ub_size ABI slot.
    ``meta_gm`` is written only by scalar stores and ``tile_gm`` only by SIMT
    stores so scalar and SIMT caches do not alias.
    """
    static_ptr = tla.allocate(300, tla.Int32, tla.AddressSpace.ub, 32)
    static_ub = tla.make_tensor(static_ptr, tla.make_layout(tla.make_shape(300), tla.make_stride(1)))
    simd_ub = tla.make_tensor(static_ptr, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    dyn_ub = tla.make_tensor(
        tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256),
        tla.make_layout(tla.make_shape(65536), tla.make_stride(1)),
    )
    with tla.vector():
        scalar_q = tla.arch.dynamic_ub_size()
        with tla.vec.func(mode="simd"):
            simd_ub.store(tla.full(tla.arch.dynamic_ub_size(), tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        meta_gm[0] = scalar_q
        meta_gm[1] = static_ub[0]
        static_ub[0] = tla.Int32(1111)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            simt_q = tla.arch.dynamic_ub_size()
            elems = launch_ub_bytes // tla.Int32(4)
            if tid == 0:
                tile_gm[2] = static_ub[0]
                tile_gm[3] = launch_ub_bytes + tla.Int32(tla.arch.get_arch_version())
                tile_gm[4] = simt_q
                if elems > 0:
                    dyn_ub[0] = tla.Int32(7)
                    dyn_ub[elems - tla.Int32(1)] = (elems - tla.Int32(1)) * tla.Int32(3) + tla.Int32(7)
                    tile_gm[0] = dyn_ub[0]
                    tile_gm[1] = dyn_ub[elems - tla.Int32(1)]
                else:
                    tile_gm[0] = tla.Int32(0)
                    tile_gm[1] = tla.Int32(0)


@tla.kernel
def _mix_queries_kernel(
    out_aiv: tla.Tensor,
    out_aic: tla.Tensor,
    iters: tla.Int32,
) -> None:
    """MIX kernel verifying arch version, launch dynamic_ub_size, and loop PC."""
    _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
    entry_pc = tla.arch.get_program_counter()
    with tla.vector():
        out_aiv[0] = tla.Int64(tla.arch.get_arch_version())
        out_aiv[1] = tla.Int64(tla.arch.dynamic_ub_size())
        out_aiv[2] = entry_pc
        for step in tla.range(0, iters, 1):
            out_aiv[step + tla.Int32(3)] = tla.arch.get_program_counter()
        out_aiv[iters + tla.Int32(3)] = tla.arch.get_program_counter()
    with tla.cube():
        out_aic[0] = tla.Int64(tla.arch.get_arch_version())
        out_aic[1] = tla.Int64(tla.arch.dynamic_ub_size())
        out_aic[2] = entry_pc
        for step in tla.range(0, iters, 1):
            out_aic[step + tla.Int32(3)] = tla.arch.get_program_counter()
        out_aic[iters + tla.Int32(3)] = tla.arch.get_program_counter()


def _verify_mix_queries(label: str, values: list[int], expected_ub: int) -> None:
    version, dyn_ub, *samples = values
    if version != 3510:
        raise RuntimeError(f"{label}: expected architecture 3510, got {version}")
    if dyn_ub != expected_ub:
        raise RuntimeError(f"{label}: expected dynamic_ub_size {expected_ub}, got {dyn_ub}")
    # The backend may share a PC read across loop iterations and the loop exit.
    if any(not 0 < pc < (1 << 48) for pc in samples):
        raise RuntimeError(f"{label}: invalid 48-bit PC in {list(map(hex, samples))}")


def main() -> None:
    import torch
    import torch_npu  # noqa: F401
    from catlass.tla.runtime import from_dlpack

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    meta2 = torch.full((2,), -1, dtype=torch.int32, device="npu")
    tile_out = torch.full((5,), -1, dtype=torch.int32, device="npu")
    meta2_arg = from_dlpack(meta2, layout_tag=tla.arch.RowMajor)
    tile_arg = from_dlpack(tile_out, layout_tag=tla.arch.RowMajor)

    # 1. Kernel without get_dyn_ub(): always returns 0.
    no_reg_art = tla.compile(_dynamic_ub_no_region_kernel, meta2_arg, options="--npu-arch 3510")
    meta2.fill_(-1)
    no_reg_art(meta2_arg, block_num=1)
    torch.npu.synchronize()
    vals = meta2.cpu().tolist()
    if vals != [0, 0]:
        raise RuntimeError(f"dynamic_ub_size (no_region): expected [0, 0], got {vals}")

    # 2. Pure SIMD with get_dyn_ub(): returns exact launch ub= (including 0 and non-128B sizes).
    simd_art = tla.compile(_dynamic_ub_simd_kernel, meta2_arg, options="--npu-arch 3510")
    for launch_ub in (0, 1000, 16 * 1024):
        meta2.fill_(-1)
        simd_art(meta2_arg, block_num=1, ub=launch_ub)
        torch.npu.synchronize()
        vals = meta2.cpu().tolist()
        if vals != [launch_ub, launch_ub]:
            raise RuntimeError(
                f"dynamic_ub_size (simd ub={launch_ub}): expected [{launch_ub}, {launch_ub}], got {vals}"
            )

    # 3. Mixed SIMT+SIMD with static gap + trailing Int32 arg: exact launch ub= across all 3 scopes.
    simt_art = tla.compile(
        _dynamic_ub_simt_simd_kernel,
        meta2_arg,
        tile_arg,
        tla.Int32(0),
        options="--npu-arch 3510",
    )
    dyn_base = simt_art.jit_module.ub_dynamic_base
    if simt_art.get_kernel_ub_size() != 1216 or dyn_base != 1280:
        raise RuntimeError(f"unexpected UB layout: static={simt_art.get_kernel_ub_size()}, base={dyn_base}")
    for launch_ub in (0, 1000, 16 * 1024, 48 * 1024):
        meta2.fill_(-1)
        tile_out.fill_(-1)
        simt_art(meta2_arg, tile_arg, tla.Int32(launch_ub), block_num=1, ub=launch_ub)
        torch.npu.synchronize()
        got_meta = meta2.cpu().tolist()
        if got_meta != [launch_ub, launch_ub]:
            raise RuntimeError(
                f"dynamic_ub_size (simt+simd ub={launch_ub}): expected {[launch_ub, launch_ub]}, got {got_meta}"
            )
        elems = launch_ub // 4
        expected_tag = launch_ub + 3510
        expected_tile = (
            [7, (elems - 1) * 3 + 7, 1111, expected_tag, launch_ub]
            if elems > 0
            else [0, 0, 1111, expected_tag, launch_ub]
        )
        tile = tile_out.cpu().tolist()
        if tile != expected_tile:
            raise RuntimeError(f"simt tile writeback mismatch (ub={launch_ub}): expected {expected_tile}, got {tile}")

    # 4. MIX kernel: verifies arch version, launch dynamic_ub_size, and loop PC on both AIC and AIV.
    iters = 4
    mix_ub = 8 * 1024
    pc_aiv = torch.full((iters + 4,), -1, dtype=torch.int64, device="npu")
    pc_aic = torch.full_like(pc_aiv, -1)
    pc_aiv_arg = from_dlpack(pc_aiv, layout_tag=tla.arch.RowMajor)
    pc_aic_arg = from_dlpack(pc_aic, layout_tag=tla.arch.RowMajor)
    pc_art = tla.compile(
        _mix_queries_kernel,
        pc_aiv_arg,
        pc_aic_arg,
        tla.Int32(iters),
        options="--npu-arch 3510",
    )
    pc_art(pc_aiv_arg, pc_aic_arg, tla.Int32(iters), block_num=1, ub=mix_ub)
    torch.npu.synchronize()
    _verify_mix_queries("mix[aiv]", pc_aiv.cpu().tolist(), mix_ub)
    _verify_mix_queries("mix[aic]", pc_aic.cpu().tolist(), mix_ub)
    print("PASS sys_var_queries", flush=True)


if __name__ == "__main__":
    main()
