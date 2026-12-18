# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CATLASS Python helpers for data movement and hardware layouts."""

from __future__ import annotations

from catlass import tla


@tla.jit
def copy_ub_to_l1_bytes(
    src_ub: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    dst_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    block_count: tla.Int32,
    block_len_32b: tla.Int32,
    src_gap_32b: tla.Int32,
    dst_gap_32b: tla.Int32,
) -> None:
    """Express independent physical 32-byte DMA runs as matching zN views."""
    if block_count > 0 and block_len_32b > 0:
        packed = tla.make_shape((16, (block_len_32b + 15) // 16), (32, block_count))
        extent = tla.make_shape(block_len_32b, block_count * 32)
        source = tla.make_tensor(
            tla.recast_ptr(src_ub, dtype=tla.Int8),
            tla.make_layout(
                packed,
                tla.make_stride((32, 512), (1, (block_len_32b + src_gap_32b) * 32)),
                origin_shape=extent,
                layoutTag=tla.arch.zN,
            ),
        )
        destination = tla.make_tensor(
            tla.recast_ptr(dst_l1, dtype=tla.Int8),
            tla.make_layout(
                packed,
                tla.make_stride((32, 512), (1, (block_len_32b + dst_gap_32b) * 32)),
                origin_shape=extent,
                layoutTag=tla.arch.zN,
            ),
        )
        tla.copy(destination, source)


@tla.jit
def init_parity_pack(dst: tla.Pointer[tla.UInt8, tla.AddressSpace.ub]) -> None:
    """Generate the full MX bit permutation in one vector and one store."""
    indices = tla.make_tensor(
        tla.recast_ptr(dst, dtype=tla.Int8),
        tla.make_layout(tla.make_shape(256), tla.make_stride(1)),
    )
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)
        lane = tla.arange(0, dtype=tla.Int8)
        # Output bits [7..0] read input bits [7,4,3,2,1,6,5,0].
        middle = tla.shift_left(tla.bitwise_and(lane, tla.full(0x1E, dtype=tla.Int8)), 2)
        group = tla.shift_right(tla.bitwise_and(lane, tla.full(0x60, dtype=tla.Int8)), 4)
        endpoints = tla.bitwise_and(lane, tla.full(-127, dtype=tla.Int8))
        packed = tla.bitwise_or(tla.bitwise_or(middle, group), endpoints)
        indices.store(packed, mask=full)


@tla.jit
def copy_k_pair_gm_to_l1(
    src_k0_gm: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    src_scale0_gm: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst_k_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    dst_scale_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    token_delta: tla.Int32,
    rows: tla.Int32,
) -> None:
    """Copy paired K/KS with the batch mode carried entirely by layouts."""
    if rows > 0:
        k = tla.make_tensor(
            tla.recast_ptr(src_k0_gm, dtype=tla.Float8E4M3FN),
            tla.make_layout(
                tla.make_shape(2, rows, 128),
                tla.make_stride(token_delta.to(tla.Int64) * tla.Int64(128), 128, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        kl1 = tla.make_tensor(
            tla.recast_ptr(dst_k_l1, dtype=tla.Float8E4M3FN),
            tla.make_layout(
                tla.make_shape(2, (16, (rows + 15) // 16), (32, 4)),
                tla.make_stride(4096, (32, 512), (1, 8192)),
                origin_shape=tla.make_shape(2, rows, 128),
                layoutTag=tla.arch.zN,
            ),
        )
        ks = tla.make_tensor(
            tla.recast_ptr(src_scale0_gm, dtype=tla.Float8E8M0),
            tla.make_layout(
                tla.make_shape(2, (1, rows), (2, 2)),
                tla.make_stride(token_delta.to(tla.Int64) * tla.Int64(4), (1, 4), (1, 2)),
                origin_shape=tla.make_shape(2, rows, 4),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        ksl1 = tla.make_tensor(
            tla.recast_ptr(dst_scale_l1, dtype=tla.Float8E8M0),
            tla.make_layout(
                tla.make_shape(2, (16, (rows + 15) // 16), (2, 2)),
                tla.make_stride(512, (2, 64), (1, 32)),
                origin_shape=tla.make_shape(2, rows, 4),
                layoutTag=tla.arch.zZMxScale,
            ),
        )
        tla.copy(kl1, k)
        tla.copy(ksl1, ks)


@tla.jit
def load_v_pair_half_to_l0a_m144(
    src_v_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    src_scale_l1: tla.Pointer[tla.Float8E8M0, tla.AddressSpace.l1],
    dst_v_l0a: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
) -> None:
    """Load the 128-row payload while retaining the physical 144-row pitch."""
    source = tla.make_tensor(
        src_v_l1,
        tla.make_layout_with_tag((128, 256), tla.Float8E4M3FN, tla.arch.nZ),
    )
    scale = tla.make_tensor(
        src_scale_l1,
        tla.make_layout_with_tag((128, 8), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    destination = tla.make_tensor(
        dst_v_l0a,
        tla.make_layout(
            tla.make_shape((16, 8), (32, 8)),
            tla.make_stride((32, 512), (1, 144 * 32)),
            origin_shape=tla.make_shape(128, 256),
            layoutTag=tla.arch.zN,
        ),
    )
    tla.copy(destination, source, scale=scale)


@tla.jit
def load_p_pair_half_to_l0b(
    src_p_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    src_scale_l1: tla.Pointer[tla.Float8E8M0, tla.AddressSpace.l1],
    dst_p_l0b: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
) -> None:
    """Load the paired P payload and exponent tile with the public MX copy."""
    source = tla.make_tensor(
        src_p_l1,
        tla.make_layout_with_tag((256, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    scale = tla.make_tensor(
        src_scale_l1,
        tla.make_layout_with_tag((8, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    destination = tla.make_tensor(
        dst_p_l0b,
        tla.make_layout_with_tag((256, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    tla.copy(destination, source, scale=scale)


@tla.jit
def copy_v_scale_half_k256(
    src_gm: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    dst_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    half: tla.Int32,
    valid_groups: tla.Int32,
) -> None:
    """Transport adjacent exponent bytes as raw halfwords without conversion."""
    if valid_groups > 0:
        # Two exponent bytes share each halfword; positive ceil-div by two.
        rows = (valid_groups + 1) >> 1
        source = tla.make_tensor(
            tla.recast_ptr(src_gm, dtype=tla.Float16),
            tla.make_layout(
                tla.make_shape(rows, 128),
                tla.make_stride(128, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        destination = tla.make_tensor(
            tla.recast_ptr(dst_l1, dtype=tla.Float16) + half * 32,
            tla.make_layout(
                tla.make_shape((16, 1), (16, 8)),
                tla.make_stride((16, 256), (1, 64)),
                origin_shape=tla.make_shape(rows, 128),
                layoutTag=tla.arch.zN,
            ),
        )
        tla.copy(destination, source)


@tla.jit
def copy_v_pair_ndnum2(
    v0_gm: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    vs0_gm: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    v_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    vs_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    rows: tla.Int32,
    v_step: tla.Int64,
    vs_step: tla.Int64,
) -> None:
    """Copy paired V/VS through rank-3 views, refreshing VS for empty V."""
    if rows > 0:
        v = tla.make_tensor(
            tla.recast_ptr(v0_gm, dtype=tla.Float8E4M3FN),
            tla.make_layout(
                tla.make_shape(2, rows, 128),
                tla.make_stride(v_step, 128, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        vl1 = tla.make_tensor(
            tla.recast_ptr(v_l1, dtype=tla.Float8E4M3FN),
            tla.make_layout(
                tla.make_shape(2, (16, (rows + 15) // 16), (32, 4)),
                tla.make_stride(4096, (32, 512), (1, 8192)),
                origin_shape=tla.make_shape(2, rows, 128),
                layoutTag=tla.arch.zN,
            ),
        )
        tla.copy(vl1, v)
    vs = tla.make_tensor(
        tla.recast_ptr(vs0_gm, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape(2, (1, 128), (2, 2)),
            tla.make_stride(vs_step, (1, 2), (1, 256)),
            origin_shape=tla.make_shape(2, 128, 4),
            layoutTag=tla.arch.ColMajorMxScaleA,
        ),
    )
    vsl1 = tla.make_tensor(
        tla.recast_ptr(vs_l1, dtype=tla.Float8E8M0),
        tla.make_layout(
            tla.make_shape(2, (16, 8), (2, 2)),
            tla.make_stride(64, (2, 128), (1, 32)),
            origin_shape=tla.make_shape(2, 128, 4),
            layoutTag=tla.arch.zZMxScale,
        ),
    )
    tla.copy(vsl1, vs)


@tla.jit
def transpose_output_128x64_half(
    src: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
) -> None:
    """Transpose the bit-preserving output tile through the public copy route."""
    source = tla.make_tensor(
        src,
        tla.make_layout(
            tla.make_shape(128, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    destination = tla.make_tensor(
        dst,
        tla.make_layout(
            tla.make_shape(128, 64),
            tla.make_stride(1, 128),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(destination, source)


@tla.jit
def publish_worker_counts(
    src: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    count: tla.Int32,
    workers: tla.Int32,
) -> None:
    """Publish a nonempty batch of aligned UB records to strided GM records."""
    source = tla.make_tensor(
        src,
        tla.make_layout(
            tla.make_shape(count, 1),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    destination = tla.make_tensor(
        dst,
        tla.make_layout(
            tla.make_shape(count, 1),
            tla.make_stride(workers, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(destination, source)


@tla.jit
def append_mask_indices(
    src: tla.Pointer[tla.Int8, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    length: tla.Int32,
) -> None:
    """Stably compress mask indices with a compiler-managed stream."""
    # Unpack 128 raw mask bytes, then reinterpret the zero-filled byte pairs.
    source = tla.make_tensor(
        tla.recast_ptr(src, dtype=tla.UInt8),
        tla.make_layout(tla.make_shape(length + 128), tla.make_stride(1)),
    )
    destination = tla.make_tensor(
        dst,
        tla.make_layout(
            tla.make_shape(length + 128),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    bulk = length // 128 * 128
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        zeros = tla.full(0, dtype=tla.Int16).bitcast(tla.UInt16)
        for start in tla.range(0, bulk, 128):
            packet = tla.tile_view(source, tla.make_shape(128), tla.make_coord(start // 128))
            values = packet.load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B8)).bitcast(
                tla.UInt16
            )
            keep = tla.cmp(values, zeros, mode="ne", mask=full)
            positions = tla.arange(start.to(tla.Int16), dtype=tla.Int16)
            packed = tla.squeeze(positions, keep, record_nbytes=True)
            destination.store(
                packed,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
            )
        if bulk < length:
            tail_packet = tla.tile_view(source, tla.make_shape(128), tla.make_coord(bulk // 128))
            tail_values = tail_packet.load(
                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B8)
            ).bitcast(tla.UInt16)
            tail, _ = tla.update_mask(length - bulk, dtype=tla.UInt16)
            tail_keep = tla.bitwise_and(tla.cmp(tail_values, zeros, mode="ne", mask=full), tail)
            tail_positions = tla.arange(bulk.to(tla.Int16), dtype=tla.Int16)
            tail_packed = tla.squeeze(tail_positions, tail_keep, record_nbytes=True)
            destination.store(
                tail_packed,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
            )


@tla.jit
def widen_mask_indices(
    src: tla.Pointer[tla.Int16, tla.AddressSpace.ub],
    dst: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    length: tla.Int32,
    base: tla.Int32,
) -> None:
    """Widen one stream using packet coordinates and a masked final packet."""
    packets = (length + 63) // 64
    src_view = tla.make_tensor(
        src,
        tla.make_layout(
            tla.make_shape(packets, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    dst_view = tla.make_tensor(
        dst,
        tla.make_layout(
            tla.make_shape(packets, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    with tla.vec.func(mode="simd"):
        all_half = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int16)
        for packet in tla.range(packets):
            tail, _ = tla.update_mask(length - packet * 64, dtype=tla.Int32)
            value = tla.tile_view(src_view, tla.make_shape(1, 64), tla.make_coord(packet, 0)).load(
                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
            )
            widened = value.to(
                tla.Int32,
                tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=tla.params.SatMode.UNKNOWN,
                    round_mode=tla.params.RoundMode.CAST_NONE,
                ),
                mask=all_half,
            )
            value_out = tla.add(widened, base, mask=tail)
            tla.tile_view(dst_view, tla.make_shape(1, 64), tla.make_coord(packet, 0)).store(value_out, mask=tail)


@tla.jit
def clear_v_pair_interval(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    first_row: tla.Int32,
    count: tla.Int32,
) -> None:
    """Fill a non-empty interval; the caller guards count before issuing it."""
    interval = tla.make_tensor(
        tla.recast_ptr(
            dst + first_row.to(tla.Int64) * tla.Int64(32),
            dtype=tla.Float8E4M3FN,
        ),
        tla.make_layout(
            tla.make_shape((32, 8), (16, 8)),
            tla.make_stride((1, 128 * 32), (32, 512)),
            origin_shape=tla.make_shape(256, count),
            layoutTag=tla.arch.nZ,
        ),
    )
    interval.fill(0)


@tla.jit
def fixpipe_qpartition_prefix(
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    dst: tla.Pointer[tla.Float16, tla.AddressSpace.ub],
    sub_block: tla.Constexpr[int],
    q_rows: tla.Int32,
    scale: tla.Constexpr[float],
) -> None:
    """Export both N128 halves through the public quantized Fixpipe route."""
    if q_rows > 0:
        rows = q_rows
        if rows > 64:
            rows = tla.Int32(64)
        source_rows = ((rows + 15) // 16) * 16
        for kv_half in tla.range_constexpr(2):
            source = tla.make_tensor(
                src + source_rows.to(tla.Int64) * tla.Int64(kv_half * 128),
                tla.make_layout_with_tag((rows, 128), tla.Float32, tla.arch.L0Clayout),
            )
            destination = tla.make_tensor(
                dst + kv_half * 64,
                tla.make_layout(
                    tla.make_shape(rows, 128),
                    tla.make_stride(1, 128),
                    layoutTag=tla.arch.ColumnMajor,
                ),
            )
            tla.copy(
                destination,
                source,
                tla.params.CopyL0C2DstParams(
                    l0c2ub_mode=tla.params.L0C2UBMode(sub_block),
                    quant_mode=tla.params.QuantMode.PER_TENSOR,
                    quant_scale=scale,
                ),
            )
