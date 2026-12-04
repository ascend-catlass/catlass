# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""ACLNN FP16 MatMul taking raw addresses as Int64 and runtime M/N/K from tiling.

The compute body is copied from
``examples/python/tla_dsl/tla/kernel/matmul/basic_mmad/basic_matmul.py`` without
changing its algorithm. Only the entry is adapted: the five ACLNN arguments
arrive as Int64 addresses and the M, N, and K dimensions are read from the
tiling buffer to build the GM tensor views. The sample's compile-time settings
are fixed here: default TilingParams, SWIZZLE_DIRECTION=0, FP32 accumulation,
ReLU off, and no HF32 (FP16 inputs).
"""

import catlass.tla as tla

# TilingParams defaults from examples/python/tla_dsl/helpers/params.py.
L1_TM = 256
L1_TN = 256
L1_TK = 128
L0_TM = 256
L0_TN = 256
L0_TK = 32
# SwizzleParams: the sample picks the direction on the host; fix it to 0 here.
SWIZZLE_DIRECTION = 0
SWIZZLE_OFFSET = 3


@tla.kernel
def catlass_python_basic_matmul_1(
    a: tla.Int64,
    b: tla.Int64,
    c: tla.Int64,
    workspace: tla.Int64,
    tiling: tla.Int64,
) -> None:
    # ACLNN passes one 8-byte address per tensor. The kernel receives each as an
    # Int64 and rebuilds the pointer, so the entry needs no tensor descriptors.
    tiling_data = tla.make_tensor(
        tla.make_ptr(tla.Int32, tiling, tla.AddressSpace.gm),
        tla.make_layout(tla.make_shape(3), tla.make_stride(1)),
    )
    tiling_m = tla.Int32(tiling_data[0])
    tiling_n = tla.Int32(tiling_data[1])
    tiling_k = tla.Int32(tiling_data[2])
    gm_a = tla.make_tensor(
        tla.make_ptr(tla.Float16, a, tla.AddressSpace.gm),
        tla.make_layout(tla.make_shape(tiling_m, tiling_k), tla.make_stride(tiling_k, 1)),
    )
    gm_b = tla.make_tensor(
        tla.make_ptr(tla.Float16, b, tla.AddressSpace.gm),
        tla.make_layout(tla.make_shape(tiling_k, tiling_n), tla.make_stride(tiling_n, 1)),
    )
    gm_c = tla.make_tensor(
        tla.make_ptr(tla.Float16, c, tla.AddressSpace.gm),
        tla.make_layout(tla.make_shape(tiling_m, tiling_n), tla.make_stride(tiling_n, 1)),
    )

    c0 = 0
    c1 = 1

    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype

    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    k = gm_a.origin_shape[1]

    l1a0_data_ready = tla.flag("l1a0_data_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a1_data_ready = tla.flag("l1a1_data_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b0_data_ready = tla.flag("l1b0_data_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1b1_data_ready = tla.flag("l1b1_data_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l1a0_available = tla.flag("l1a0_available", tla.pipes.MTE1, tla.pipes.MTE2)
    l1a1_available = tla.flag("l1a1_available", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b0_available = tla.flag("l1b0_available", tla.pipes.MTE1, tla.pipes.MTE2)
    l1b1_available = tla.flag("l1b1_available", tla.pipes.MTE1, tla.pipes.MTE2)
    l0a0_available = tla.flag("l0a0_available", tla.pipes.CUBE, tla.pipes.MTE1)
    l0a1_available = tla.flag("l0a1_available", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b0_available = tla.flag("l0b0_available", tla.pipes.CUBE, tla.pipes.MTE1)
    l0b1_available = tla.flag("l0b1_available", tla.pipes.CUBE, tla.pipes.MTE1)
    l0_ab_data_ready = tla.flag("l0_ab_data_ready", tla.pipes.MTE1, tla.pipes.CUBE)

    l1a0_ptr = tla.allocate(L1_TM * L1_TK, dtype_a, tla.AddressSpace.l1, 512)
    l1a1_ptr = tla.allocate(L1_TM * L1_TK, dtype_a, tla.AddressSpace.l1, 512)
    l1b0_ptr = tla.allocate(L1_TK * L1_TN, dtype_b, tla.AddressSpace.l1, 512)
    l1b1_ptr = tla.allocate(L1_TK * L1_TN, dtype_b, tla.AddressSpace.l1, 512)

    l0a0_ptr = tla.allocate(L0_TM * L0_TK, dtype_a, tla.AddressSpace.l0a, 512)
    l0a1_ptr = tla.allocate(L0_TM * L0_TK, dtype_a, tla.AddressSpace.l0a, 512)
    l0b0_ptr = tla.allocate(L0_TK * L0_TN, dtype_b, tla.AddressSpace.l0b, 512)
    l0b1_ptr = tla.allocate(L0_TK * L0_TN, dtype_b, tla.AddressSpace.l0b, 512)

    acc_dtype = tla.Float32
    l0c_ptr = tla.allocate(L0_TM * L0_TN, acc_dtype, tla.AddressSpace.l0c, 1024)

    grid_m = (m + L1_TM - 1) // L1_TM
    grid_n = (n + L1_TN - 1) // L1_TN
    total_blocks = grid_m * grid_n

    with tla.cube():
        tla.set_flag(l1a0_available)
        tla.set_flag(l1a1_available)
        tla.set_flag(l1b0_available)
        tla.set_flag(l1b1_available)
        tla.set_flag(l0a0_available)
        tla.set_flag(l0a1_available)
        tla.set_flag(l0b0_available)
        tla.set_flag(l0b1_available)

        runtime_zero = tla.as_numeric(0)
        l1_buf_idx = runtime_zero
        l0_buf_idx = runtime_zero

        last_n_row = grid_m - SWIZZLE_OFFSET * ((grid_m + SWIZZLE_OFFSET - 1) // SWIZZLE_OFFSET - 1)
        block_range = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
        for block_linear in block_range:
            tile_block_idx = block_linear // (SWIZZLE_OFFSET * grid_n)
            in_tile = block_linear % (SWIZZLE_OFFSET * grid_n)
            tile_block_loop = (grid_m + SWIZZLE_OFFSET - 1) // SWIZZLE_OFFSET
            n_row = last_n_row if tile_block_idx == tile_block_loop - 1 else SWIZZLE_OFFSET
            block_row = tile_block_idx * SWIZZLE_OFFSET + in_tile % n_row
            block_col = in_tile // n_row
            odd = tile_block_idx % 2
            block_col = block_col + odd * (grid_n - 1 - 2 * block_col)

            gm_a_by_core = tla.tile_view(gm_a, tla.make_shape(L1_TM, k), tla.make_coord(block_row, c0))
            gm_b_by_core = tla.tile_view(gm_b, tla.make_shape(k, L1_TN), tla.make_coord(c0, block_col))
            gm_c_by_core = tla.tile_view(
                gm_c,
                tla.make_shape(L1_TM, L1_TN),
                tla.make_coord(block_row, block_col),
            )

            k_block = gm_a_by_core.origin_shape[1]
            k_l1_count = (k_block + L1_TK - 1) // L1_TK
            k_l1_range = tla.range(c0, k_l1_count, c1)

            l0_c = tla.make_tensor_like(l0c_ptr, gm_c_by_core)

            for k_l1 in k_l1_range:
                gm_a_by_l1 = tla.tile_view(
                    gm_a_by_core,
                    tla.make_shape(L1_TM, L1_TK),
                    tla.make_coord(c0, k_l1),
                )
                gm_b_by_l1 = tla.tile_view(
                    gm_b_by_core,
                    tla.make_shape(L1_TK, L1_TN),
                    tla.make_coord(k_l1, c0),
                )

                l1_a = tla.make_tensor_like(l1a0_ptr if (l1_buf_idx == c0) else l1a1_ptr, gm_a_by_l1)
                l1_b = tla.make_tensor_like(l1b0_ptr if (l1_buf_idx == c0) else l1b1_ptr, gm_b_by_l1)
                if l1_buf_idx == c0:
                    tla.wait_flag(l1a0_available)
                else:
                    tla.wait_flag(l1a1_available)
                tla.copy(l1_a, gm_a_by_l1)
                if l1_buf_idx == c0:
                    tla.set_flag(l1a0_data_ready)
                else:
                    tla.set_flag(l1a1_data_ready)

                if l1_buf_idx == c0:
                    tla.wait_flag(l1b0_available)
                else:
                    tla.wait_flag(l1b1_available)
                tla.copy(l1_b, gm_b_by_l1)
                if l1_buf_idx == c0:
                    tla.set_flag(l1b0_data_ready)
                else:
                    tla.set_flag(l1b1_data_ready)

                k_l0_count = (l1_a.origin_shape[1] + L0_TK - 1) // L0_TK
                k_l0_range = tla.range(c0, k_l0_count, c1)

                for k_l0 in k_l0_range:
                    l1_a_by_l0 = tla.tile_view(
                        l1_a,
                        tla.make_shape(L0_TM, L0_TK),
                        tla.make_coord(c0, k_l0),
                    )
                    l1_b_by_l0 = tla.tile_view(
                        l1_b,
                        tla.make_shape(L0_TK, L0_TN),
                        tla.make_coord(k_l0, c0),
                    )

                    l0_a = tla.make_tensor_like(l0a0_ptr if (l0_buf_idx == c0) else l0a1_ptr, l1_a_by_l0)
                    l0_b = tla.make_tensor_like(l0b0_ptr if (l0_buf_idx == c0) else l0b1_ptr, l1_b_by_l0)
                    if k_l0 == 0:
                        if l1_buf_idx == c0:
                            tla.wait_flag(l1a0_data_ready)
                        else:
                            tla.wait_flag(l1a1_data_ready)

                    if l0_buf_idx == c0:
                        tla.wait_flag(l0a0_available)
                    else:
                        tla.wait_flag(l0a1_available)
                    tla.copy(l0_a, l1_a_by_l0)
                    if k_l0 == k_l0_count - 1:
                        if l1_buf_idx == c0:
                            tla.set_flag(l1a0_available)
                        else:
                            tla.set_flag(l1a1_available)

                    if k_l0 == 0:
                        if l1_buf_idx == c0:
                            tla.wait_flag(l1b0_data_ready)
                        else:
                            tla.wait_flag(l1b1_data_ready)
                    if l0_buf_idx == c0:
                        tla.wait_flag(l0b0_available)
                    else:
                        tla.wait_flag(l0b1_available)
                    tla.copy(l0_b, l1_b_by_l0)
                    if k_l0 == k_l0_count - 1:
                        if l1_buf_idx == c0:
                            tla.set_flag(l1b0_available)
                        else:
                            tla.set_flag(l1b1_available)

                    tla.set_flag(l0_ab_data_ready)
                    tla.wait_flag(l0_ab_data_ready)

                    unit_flag = 0b11 if (k_l1 == k_l1_count - 1) and (k_l0 == k_l0_count - 1) else 0b10
                    init_c = (k_l1 == 0) and (k_l0 == 0)
                    tla.mmad(l0_c, l0_a, l0_b, init_c=init_c, unit_flag=unit_flag)
                    if l0_buf_idx == c0:
                        tla.set_flag(l0a0_available)
                        tla.set_flag(l0b0_available)
                    else:
                        tla.set_flag(l0a1_available)
                        tla.set_flag(l0b1_available)
                    l0_buf_idx = c1 - l0_buf_idx
                l1_buf_idx = c1 - l1_buf_idx

            tla.copy(
                gm_c_by_core,
                l0_c,
                tla.params.CopyL0C2DstParams(unit_flag=0b11, relu_enable=False),
            )

        tla.wait_flag(l1a0_available)
        tla.wait_flag(l1a1_available)
        tla.wait_flag(l1b0_available)
        tla.wait_flag(l1b1_available)
        tla.wait_flag(l0a0_available)
        tla.wait_flag(l0a1_available)
        tla.wait_flag(l0b0_available)
        tla.wait_flag(l0b1_available)
