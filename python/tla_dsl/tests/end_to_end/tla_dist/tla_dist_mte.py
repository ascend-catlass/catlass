# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run MTE tile transfers and atomic modes with torchrun on two or more NPUs."""

from dataclasses import dataclass
from itertools import product

from catlass import tla, tla_dist

# (rows, columns, source row stride, destination row stride, dynamic ABI)
GEOMETRIES = {
    "aligned-static": (8, 16, 16, 16, False),
    "tail-padded-static": (5, 13, 24, 32, False),
    "tail-padded-dynamic": (5, 13, 24, 32, True),
}
SENTINEL = -1024.0
INITIAL = 7.0


@dataclass(frozen=True)
class CopyCase:
    rows: int
    columns: int
    route: str = "gm_to_gm"
    mode: str = "get"
    atomic: bool = False
    reset_atomic: bool = False
    repeats: int = 2
    bf16: bool = False
    compact: bool = False
    prefetch_core: str = ""
    mixed: bool = True


@tla.kernel
def remote_store_word(dst: tla.Tensor, rank: tla.Int32, pe: tla.Int32, count: tla.Int32):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            row = dst.ptr + rank * 16
            scalar = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
            tla_dist.p(tla.make_tensor(row, scalar), count, pe)
            tla_dist.p(tla.make_tensor(row + 1, scalar), -count, rank)
            tla_dist.p(tla.make_tensor(row + 2, scalar), count, pe)


@tla.kernel
def copy_kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[CopyCase]):
    # Bind compact physical buffers on the host and crop logical columns here,
    # retaining each buffer's distinct physical row stride in the tile descriptor.
    tile_shape = tla.make_shape(case.rows, case.columns)
    src = tla.tile_view(src, tile_shape, tla.make_coord(0, 0))
    dst = tla.tile_view(dst, tile_shape, tla.make_coord(0, 0))
    dtype = tla.BFloat16 if case.bf16 else tla.Float32
    per_block = 16 if case.bf16 else 8
    padded_columns = case.columns if case.compact else ((case.columns + per_block - 1) // per_block) * per_block
    scratch_elements = (case.rows * padded_columns + per_block - 1) // per_block * per_block
    scratch_ptr = tla.allocate(scratch_elements, dtype, tla.AddressSpace.ub, 32)
    scratch = tla.make_tensor(
        scratch_ptr,
        tla.make_layout(
            tla.make_shape(case.rows, padded_columns),
            tla.make_stride(padded_columns, 1),
            origin_shape=tla.make_shape(case.rows, case.columns),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    if tla.const_expr(case.route != "gm_to_gm"):
        submit = tla.flag("copy_submit", tla.pipes.MTE2, tla.pipes.MTE3, id=0)
    complete = tla.flag("copy_complete", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    params = tla_dist.params.MTERemoteCopyParams(
        ub_workspace=scratch if case.route == "gm_to_gm" else None,
        event_id=0 if case.route == "gm_to_gm" else None,
        compact=case.compact,
        atomic_mode=tla.params.AtomicMode.ADD if case.atomic else tla.params.AtomicMode.NONE,
    )
    if tla.const_expr(case.mixed):
        with tla.cube():
            if tla.const_expr(case.prefetch_core == "aic"):
                tla.arch.icache_prefetch(2)
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.const_expr(case.prefetch_core == "aiv"):
            tla.arch.icache_prefetch(2)
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            for _ in tla.range(case.repeats):
                if tla.const_expr(case.route == "gm_to_gm"):
                    if tla.const_expr(case.mode == "get"):
                        tla_dist.get_nbi(dst, src, pe, params)
                    else:
                        tla_dist.put_nbi(dst, src, pe, params)
                elif tla.const_expr(case.route == "gm_to_ub"):
                    tla_dist.get_nbi(scratch, src, pe, params)
                    tla.set_flag(submit)
                    tla.wait_flag(submit)
                    tla.copy(dst, scratch)
                else:
                    if tla.const_expr(case.compact):
                        # Load the contiguous packet once, then expose tight UB
                        # rows to compact PUT; ordinary GM->UB pads each row.
                        flat_layout = tla.make_layout(
                            tla.make_shape(1, case.rows * case.columns),
                            tla.make_stride(case.rows * case.columns, 1),
                            layoutTag=tla.arch.RowMajor,
                        )
                        flat_src = tla.make_tensor(src.ptr, flat_layout)
                        flat_ub = tla.make_tensor(scratch_ptr, flat_layout)
                        tla.copy(flat_ub, flat_src)
                    else:
                        tla.copy(scratch, src)
                    tla.set_flag(submit)
                    tla.wait_flag(submit)
                    tla_dist.put_nbi(dst, scratch, pe, params)
                # Wait for the final store before reusing this UB slot.
                tla.set_flag(complete)
                tla.wait_flag(complete)

            if tla.const_expr(case.reset_atomic):
                reset_params = tla_dist.params.MTERemoteCopyParams(ub_workspace=scratch, event_id=0)
                if tla.const_expr(case.mode == "get"):
                    tla_dist.get_nbi(dst, src, pe, reset_params)
                else:
                    tla_dist.put_nbi(dst, src, pe, reset_params)
                tla.set_flag(complete)
                tla.wait_flag(complete)


def _tensor(tensor, dynamic):
    result = tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)
    return result.mark_layout_dynamic() if dynamic else result


def _source(runtime, rank, rows, columns, bf16=False):
    if bf16:
        # Raw bits include signed zero, subnormals, infinities and NaN payloads.
        patterns = runtime.torch.tensor(
            [
                0,
                0x8000,
                0x3F80,
                0xBF80,
                1,
                0x007F,
                0x0080,
                0x7F7F,
                0xFF7F,
                0x7F80,
                0xFF80,
                0x7FC1,
                0xFFD5,
                0x3F81,
                0x1234,
            ],
            dtype=runtime.torch.int32,
        ).to(runtime.torch.int16)
        indices = (runtime.torch.arange(rows * columns) + rank * 3) % len(patterns)
        return patterns[indices].view(runtime.torch.bfloat16).reshape(rows, columns)
    # Exact integer FP32 values distinguish rank, row and column permutations.
    return runtime.torch.arange(rows * columns, dtype=runtime.torch.float32).reshape(rows, columns) + 256 * rank


def _run_copy(runtime, allocate, geometry, case):
    error = None
    try:
        rows, columns, src_stride, dst_stride, dynamic = geometry
        dtype = runtime.torch.bfloat16 if case.bf16 else runtime.torch.float32
        source = allocate((rows, src_stride), dtype)
        destination = allocate((rows, dst_stride), dtype)
        source.fill_(SENTINEL)
        source[:, :columns].copy_(_source(runtime, runtime.rank, rows, columns, case.bf16))
        destination.fill_(SENTINEL)
        destination[:, :columns].fill_(INITIAL)
        args = (
            _tensor(destination, dynamic),
            _tensor(source, dynamic),
            tla.Int32((runtime.rank + 1) % runtime.world_size),
            case,
        )
    except Exception as exc:
        error = f"input preparation failed: {type(exc).__name__}: {exc}"
    runtime.check_errors(error)
    artifact = runtime.compile(copy_kernel, *args)
    # CopyCase is a compile-time argument and has no launch ABI slot.
    runtime.launch(artifact, *args[:-1])

    # GET pulls from the next rank; PUT receives the previous rank's data.
    is_get = case.mode == "get"
    source_rank = (runtime.rank + (1 if is_get else -1)) % runtime.world_size
    expected = runtime.torch.full((rows, dst_stride), SENTINEL, dtype=dtype)
    values = _source(runtime, source_rank, rows, columns, case.bf16)
    expected[:, :columns] = INITIAL + 2 * values if case.atomic and not case.reset_atomic else values
    if case.bf16:
        destination = destination.view(runtime.torch.int16)
        expected = expected.view(runtime.torch.int16)
    runtime.assert_equal(destination, expected)
    # Detect accidental writes into either the source or the destination padding.
    expected_source = runtime.torch.full((rows, src_stride), SENTINEL, dtype=dtype)
    expected_source[:, :columns] = _source(runtime, runtime.rank, rows, columns, case.bf16)
    if case.bf16:
        source = source.view(runtime.torch.int16)
        expected_source = expected_source.view(runtime.torch.int16)
    runtime.assert_equal(source, expected_source)


def _run_remote_store(runtime, allocate):
    rank = runtime.rank
    pe = (rank + 1) % runtime.world_size
    previous = (rank - 1) % runtime.world_size
    shape = (runtime.world_size, 16)
    target = allocate(shape, runtime.torch.int32)
    target.fill_(-1)
    view = _tensor(target, dynamic=True)
    args = view, tla.Int32(rank), tla.Int32(pe)
    artifact = runtime.compile(remote_store_word, *args, tla.Int32(rank + 1))
    expected = runtime.torch.full(shape, -1, dtype=runtime.torch.int32)
    for round_start in (10, 20, 30):
        runtime.launch(artifact, *args, tla.Int32(round_start + rank))
        expected[previous, 0] = round_start + previous
        expected[rank, 1] = -(round_start + rank)
        expected[previous, 2] = round_start + previous
        runtime.assert_equal(target, expected)


@dataclass(frozen=True)
class RunCase:
    name: str
    geometry: tuple | None = None
    case: CopyCase | None = None


def iter_cases():
    for mode in ("get", "put"):
        yield RunCase(f"aiv/{mode}", (5, 16, 24, 32, False), CopyCase(5, 16, mode=mode, mixed=False))
        route = "gm_to_ub" if mode == "get" else "ub_to_gm"
        yield RunCase(f"aiv/direct/{mode}", (5, 13, 24, 32, False), CopyCase(5, 13, route, mode, mixed=False))
    yield RunCase(
        "aiv/compact-put", (5, 13, 13, 32, False), CopyCase(5, 13, "ub_to_gm", "put", compact=True, mixed=False)
    )
    for (layout, geometry), mode, atomic in product(GEOMETRIES.items(), ("get", "put"), (False, True)):
        operation = "atomic-add" if atomic else "copy"
        yield RunCase(
            f"gm-to-gm/{operation}/{mode}/{layout}",
            geometry,
            CopyCase(*geometry[:2], mode=mode, atomic=atomic),
        )
    for (layout, geometry), (route, mode) in product(GEOMETRIES.items(), (("gm_to_ub", "get"), ("ub_to_gm", "put"))):
        yield RunCase(
            f"{route.replace('_', '-')}/{mode}/{layout}",
            geometry,
            CopyCase(*geometry[:2], route=route, mode=mode),
        )
    geometry = GEOMETRIES["tail-padded-dynamic"]
    for mode in ("get", "put"):
        yield RunCase(
            f"atomic-reset/{mode}",
            geometry,
            CopyCase(*geometry[:2], mode=mode, atomic=True, reset_atomic=True),
        )
    for layout, geometry in (
        ("odd-tail-static", (5, 13, 24, 32, False)),
        ("odd-tail-dynamic", (3, 17, 24, 40, True)),
    ):
        for route, mode in (
            ("gm_to_gm", "get"),
            ("gm_to_gm", "put"),
            ("gm_to_ub", "get"),
            ("ub_to_gm", "put"),
        ):
            yield RunCase(
                f"bf16/{route}/{mode}/{layout}",
                geometry,
                CopyCase(*geometry[:2], route, mode, bf16=True),
            )
    geometry = (5, 13, 13, 24, True)
    yield RunCase(
        "bf16/compact-put",
        geometry,
        CopyCase(*geometry[:2], "ub_to_gm", "put", bf16=True, compact=True),
    )
    geometry = GEOMETRIES["tail-padded-dynamic"]
    for core in ("aic", "aiv"):
        yield RunCase(
            f"mix-icache/{core}",
            geometry,
            CopyCase(*geometry[:2], "gm_to_ub", "get", prefetch_core=core),
        )
    yield RunCase("remote-store")


def _run(runtime, allocate, test):
    if test.name == "remote-store":
        _run_remote_store(runtime, allocate)
    else:
        _run_copy(runtime, allocate, test.geometry, test.case)


if __name__ == "__main__":
    from tla_dist_runtime import run_cases

    run_cases(__doc__, lambda _: iter_cases(), _run, transports=("mte",))
