# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stable mask compaction with SIMD append and pipelined input copies."""

# Keep explicit branches/scopes interpreted by the DSL frontend.
# ruff: noqa: PLR1730, SIM102
from __future__ import annotations

from catlass import tla

from .bsa_common import BSAConfig, access_slot_mutex, mutex_event
from .stage_memory import (
    append_mask_indices,
    publish_worker_counts,
    widen_mask_indices,
)

MAX_SEGMENT_COLUMNS = 8192


@tla.jit
def build_mask_stage(
    mask: tla.Tensor,
    indices: tla.Tensor,
    counts: tla.Tensor,
    cfg: BSAConfig,
    scratch: tla.Pointer[tla.UInt8, tla.AddressSpace.ub],
    worker: tla.Int32,
    workers: tla.Constexpr[int],
) -> None:
    # Fixed UB slices hold either two prefetched rows or one streamed segment.
    # Padding covers the SIMD tail read. All slices fit in the shared 48 KiB.
    vector_chunks = MAX_SEGMENT_COLUMNS // 128
    mask_bytes = ((MAX_SEGMENT_COLUMNS + 128 + 255) // 256) * 256
    mask_area = 2 * mask_bytes
    packed_bytes = (vector_chunks + 1) * 128 * 2
    mask_ptr = tla.recast_ptr(scratch, dtype=tla.Int8)
    packed_ptr = tla.recast_ptr(scratch + mask_area, dtype=tla.Int16)
    packed_flat = tla.make_tensor(
        packed_ptr,
        tla.make_layout(tla.make_shape((vector_chunks + 1) * 128), tla.make_stride(1)),
    )
    mask_input = (
        tla.mutex("mask_input0", id=0),
        tla.mutex("mask_input1", id=1),
    )
    mask_results = tla.mutex("mask_results", id=2)
    publish_ptr = tla.recast_ptr(scratch + mask_area + packed_bytes, dtype=tla.Int32)
    published = tla.make_tensor(publish_ptr, tla.make_layout(tla.make_shape(512), tla.make_stride(1)))
    cols = cfg.ck
    row_stride = cfg.row_cap.to(tla.Int64)
    total_rows = cfg.b * cfg.nq * cfg.cq
    rows_written = tla.Int32(0)
    count_batch_start = worker
    if cols <= MAX_SEGMENT_COLUMNS:
        if worker < total_rows:
            first_src = tla.make_tensor(
                mask.ptr + worker.to(tla.Int64) * cols.to(tla.Int64),
                tla.make_layout(tla.make_shape(cols), tla.make_stride(1)),
            )
            first_dst = tla.make_tensor(mask_ptr, tla.make_layout(tla.make_shape(cols), tla.make_stride(1)))
            mask_input[0].lock(pipe=tla.pipes.MTE2)
            tla.copy(first_dst, first_src)
            mask_input[0].unlock(pipe=tla.pipes.MTE2)
    for row in tla.range(worker, total_rows, workers):
        mask_slot = tla.Int32(0)
        current_mask_ptr = mask_ptr
        if cols <= MAX_SEGMENT_COLUMNS:
            mask_slot = rows_written % 2
            current_mask_ptr = mask_ptr + mask_slot * mask_bytes
            if row + workers < total_rows:
                next_slot = 1 - mask_slot
                next_src = tla.make_tensor(
                    mask.ptr + (row.to(tla.Int64) + tla.Int64(workers)) * cols.to(tla.Int64),
                    tla.make_layout(tla.make_shape(cols), tla.make_stride(1)),
                )
                next_dst = tla.make_tensor(
                    mask_ptr + next_slot * mask_bytes,
                    tla.make_layout(tla.make_shape(cols), tla.make_stride(1)),
                )
                access_slot_mutex(next_slot, mask_input, tla.pipes.MTE2, True)
                tla.copy(next_dst, next_src)
                access_slot_mutex(next_slot, mask_input, tla.pipes.MTE2, False)
        compact_ptr = tla.recast_ptr(current_mask_ptr, dtype=tla.Int32)
        running_count = tla.Int32(0)
        for segment_start in tla.range(0, cols, MAX_SEGMENT_COLUMNS):
            segment_len = cols - segment_start
            if segment_len > MAX_SEGMENT_COLUMNS:
                segment_len = MAX_SEGMENT_COLUMNS
            if cols > MAX_SEGMENT_COLUMNS:
                gm_segment = tla.make_tensor(
                    mask.ptr + row.to(tla.Int64) * cols.to(tla.Int64) + segment_start.to(tla.Int64),
                    tla.make_layout(tla.make_shape(segment_len), tla.make_stride(1)),
                )
                ub_segment = tla.make_tensor(
                    current_mask_ptr,
                    tla.make_layout(tla.make_shape(segment_len), tla.make_stride(1)),
                )
                mask_input[0].lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_segment, gm_segment)
                mask_input[0].unlock(pipe=tla.pipes.MTE2)
            access_slot_mutex(mask_slot, mask_input, tla.pipes.VECTOR, True)
            append_mask_indices(current_mask_ptr, packed_ptr, segment_len)
            access_slot_mutex(mask_slot, mask_input, tla.pipes.VECTOR, False)
            # Each compressed stream starts with AR cleared and writes Int16 indices.
            access_slot_mutex(mask_slot, mask_input, tla.pipes.SCALAR, True)
            segment_count = tla.arch.get_ar().to(tla.Int32) // 2
            access_slot_mutex(mask_slot, mask_input, tla.pipes.SCALAR, False)
            compact_in_ub = segment_count <= mask_bytes // 4
            index_base = indices.ptr + row.to(tla.Int64) * row_stride + running_count.to(tla.Int64)
            mask_results.lock(pipe=tla.pipes.VECTOR)
            if compact_in_ub:
                widen_mask_indices(packed_ptr, compact_ptr, segment_count, segment_start)
            else:
                # SIMT needs a static view. Only the first segment_count entries are stored.
                segment_indices = tla.make_tensor(
                    index_base, tla.make_layout(tla.make_shape(MAX_SEGMENT_COLUMNS), tla.make_stride(1))
                )
                with tla.vec.func(mode="simt", thread_block_dim=64):
                    scatter_tid, _, _ = tla.arch.thread_idx()
                    for scatter_j in tla.range(scatter_tid, segment_count, 64):
                        local_col = packed_flat[scatter_j].to(tla.Int32)
                        segment_indices[scatter_j] = segment_start + local_col
            mask_results.unlock(pipe=tla.pipes.VECTOR)
            if compact_in_ub and segment_count > 0:
                index_dst = tla.make_tensor(
                    index_base,
                    tla.make_layout(tla.make_shape(segment_count), tla.make_stride(1)),
                )
                index_src = tla.make_tensor(
                    compact_ptr,
                    tla.make_layout(tla.make_shape(segment_count), tla.make_stride(1)),
                )
                mask_results.lock(pipe=tla.pipes.MTE3)
                tla.copy(index_dst, index_src)
                mask_results.unlock(pipe=tla.pipes.MTE3)
            # Finish compacting and publishing before the next segment reuses UB.
            mutex_event(mask_results, tla.pipes.SCALAR)
            running_count = running_count + segment_count
        mask_results.lock(pipe=tla.pipes.SCALAR)
        published[(rows_written % 64) * 8] = running_count
        mask_results.unlock(pipe=tla.pipes.SCALAR)
        rows_written = rows_written + 1
        if rows_written % 64 == 0 or row + workers >= total_rows:
            count_batch_size = (rows_written - 1) % 64 + 1
            mask_results.lock(pipe=tla.pipes.MTE3)
            publish_worker_counts(
                published.ptr,
                counts.ptr + count_batch_start.to(tla.Int64),
                count_batch_size,
                tla.Int32(workers),
            )
            mask_results.unlock(pipe=tla.pipes.MTE3)
            mutex_event(mask_results, tla.pipes.SCALAR)
            count_batch_start = row + workers
