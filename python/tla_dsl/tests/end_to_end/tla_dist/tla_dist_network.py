# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise UDMA and RDMA submission and completion with torchrun on two or more NPUs."""

from dataclasses import dataclass

from catlass import tla, tla_dist

# (rows, columns, source row stride, destination row stride, dynamic ABI)
GEOMETRIES = {
    "tail-padded-static": (5, 13, 24, 32, False),
    "tail-padded-dynamic": (5, 13, 24, 32, True),
}
SENTINEL = -1024.0


@dataclass(frozen=True)
class RemoteCase:
    rows: int
    columns: int
    mode: str
    transport: str
    mixed_kernel: bool = False


@dataclass(frozen=True)
class MultiSubmitRemoteCase(RemoteCase):
    count: int = 2
    rounds: int = 3
    aggregate: bool = False


@tla.jit
def make_control(case: tla.Constexpr[RemoteCase], offset: tla.Constexpr[bool] = False):
    width = 32 if case.transport == "rdma" else 64
    rows = 2 if offset else 1
    ptr = tla.allocate(rows * width, tla.Float32, tla.AddressSpace.ub, 32)
    root = tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor)
    )
    if tla.const_expr(offset):
        return tla.tile_view(root, tla.make_shape(1, width), tla.make_coord(1, 0))
    return root


@tla.jit
def make_params(control, case: tla.Constexpr[RemoteCase], qp):
    if tla.const_expr(case.transport == "rdma"):
        return tla_dist.params.RDMARemoteCopyParams(qp_idx=qp, ub_workspace=control, event_id=0)
    return tla_dist.params.UDMARemoteCopyParams(qp_idx=qp, ub_workspace=control, event_id=0)


@tla.jit
def submit_remote(dst, src, pe, params, mode: tla.Constexpr[str]):
    if tla.const_expr(mode == "get"):
        tla_dist.get_nbi(dst, src, pe, params)
    else:
        tla_dist.put_nbi(dst, src, pe, params)


@tla.jit
def submit_batch(dst, src, pe, params, state, iteration, case: tla.Constexpr[MultiSubmitRemoteCase]):
    shape = tla.make_shape(case.rows, case.columns)
    if tla.const_expr(case.aggregate):
        defer = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=params.qp_idx,
            ub_workspace=params.ub_workspace,
            event_id=params.event_id,
            action=tla_dist.params.Action.DEFER,
            submit_state=state,
        )
        submit = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=params.qp_idx,
            ub_workspace=params.ub_workspace,
            event_id=params.event_id,
            action=tla_dist.params.Action.SUBMIT,
            submit_state=state,
        )
    for index in tla.range(case.count):
        coord = tla.make_coord(iteration * case.count + index, 0)
        source = tla.tile_view(src, shape, coord)
        target = tla.tile_view(dst, shape, coord)
        if tla.const_expr(case.aggregate):
            if index + 1 == case.count:
                submit_remote(target, source, pe, submit, case.mode)
            else:
                submit_remote(target, source, pe, defer, case.mode)
        else:
            submit_remote(target, source, pe, params, case.mode)


@tla.kernel
def copy_kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case)
    params = make_params(control, case, 0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    if tla.const_expr(case.mixed_kernel):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            submit_remote(target, source, pe, params, case.mode)
            tla_dist.quiet(pe, params)


@tla.kernel
def multi_qp(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case)
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        qp = tla.arch.sub_block_idx()
        params = make_params(control, case, qp)
        shape = tla.make_shape(case.rows, case.columns)
        source = tla.tile_view(src, shape, tla.make_coord(qp, 0))
        target = tla.tile_view(dst, shape, tla.make_coord(qp, 0))
        submit_remote(target, source, pe, params, case.mode)
        tla_dist.quiet(pe, params)


@tla.kernel
def remote_copy_ub_offset(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case, True)
    params = make_params(control, case, 0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            submit_remote(target, source, pe, params, case.mode)
            tla_dist.quiet(pe, params)


@tla.jit
def observe_batch(dst, observed, local, load, store, iteration, case: tla.Constexpr[MultiSubmitRemoteCase]):
    shape = tla.make_shape(case.rows, case.columns)
    for index in tla.range(case.count):
        coord = tla.make_coord(iteration * case.count + index, 0)
        tile = tla.tile_view(dst, shape, coord)
        output = tla.tile_view(observed, shape, coord)
        tla.copy(local, tile)
        tla.set_flag(load)
        tla.wait_flag(load)
        tla.copy(output, local)
        tla.set_flag(store)
        tla.wait_flag(store)


@tla.kernel
def batch_get_observe(
    dst: tla.Tensor, src: tla.Tensor, observed: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[MultiSubmitRemoteCase]
):
    control = make_control(case)
    params = make_params(control, case, 0)
    padded = ((case.columns + 7) // 8) * 8
    local_ptr = tla.allocate(case.rows * padded, tla.Float32, tla.AddressSpace.ub, 32)
    local = tla.make_tensor(
        local_ptr,
        tla.make_layout(
            tla.make_shape(case.rows, padded),
            tla.make_stride(padded, 1),
            origin_shape=tla.make_shape(case.rows, case.columns),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    # Observation uses separate scratch and event IDs from network submission.
    load = tla.flag("observe_load", tla.pipes.MTE2, tla.pipes.MTE3, id=1)
    store = tla.flag("observe_store", tla.pipes.MTE3, tla.pipes.MTE2, id=1)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            state = tla_dist.params.SubmitState() if tla.const_expr(case.aggregate) else None
            for iteration in tla.range(case.rounds):
                submit_batch(dst, src, pe, params, state, iteration, case)
                tla_dist.quiet(pe, params)
                observe_batch(dst, observed, local, load, store, iteration, case)


@tla.kernel
def batch_put(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[MultiSubmitRemoteCase]):
    control = make_control(case)
    params = make_params(control, case, 0)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            state = tla_dist.params.SubmitState() if tla.const_expr(case.aggregate) else None
            for iteration in tla.range(case.rounds):
                submit_batch(dst, src, pe, params, state, iteration, case)
                tla_dist.quiet(pe, params)
    # The receiver checks the destination after all ranks finish their kernels.


@tla.kernel
def get_then_put(
    dst: tla.Tensor, src: tla.Tensor, temporary: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]
):
    control = make_control(case)
    params = make_params(control, case, 0)
    shape = tla.make_shape(case.rows, case.columns)
    coord = tla.make_coord(0, 0)
    source = tla.tile_view(src, shape, coord)
    target = tla.tile_view(dst, shape, coord)
    tmp = tla.tile_view(temporary, shape, coord)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(tmp, source, pe, params)
            tla_dist.quiet(pe, params)
            tla_dist.put_nbi(target, tmp, pe, params)
            tla_dist.quiet(pe, params)


@tla.kernel
def mixed_get_put(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case)
    params = make_params(control, case, 0)
    shape = tla.make_shape(case.rows, case.columns)
    get_coord = tla.make_coord(0, 0)
    put_coord = tla.make_coord(1, 0)
    get_src = tla.tile_view(src, shape, get_coord)
    get_dst = tla.tile_view(dst, shape, get_coord)
    put_src = tla.tile_view(src, shape, put_coord)
    put_dst = tla.tile_view(dst, shape, put_coord)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(get_dst, get_src, pe, params)
            tla_dist.put_nbi(put_dst, put_src, pe, params)
            tla_dist.quiet(pe, params)


@tla.kernel
def empty_copy(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, empty_rows: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case)
    params = make_params(control, case, 0)
    layout = tla.make_layout(
        tla.make_shape(case.rows, case.columns),
        tla.make_stride(case.columns, 1),
        origin_shape=tla.make_shape(empty_rows, case.columns),
        layoutTag=tla.arch.RowMajor,
    )
    source = tla.make_tensor(src.ptr, layout)
    target = tla.make_tensor(dst.ptr, layout)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.get_nbi(target, source, pe, params)
            tla_dist.quiet(pe, params)


@tla.kernel
def repeated_quiet(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, case: tla.Constexpr[RemoteCase]):
    control = make_control(case)
    params = make_params(control, case, 0)
    shape = tla.make_shape(case.rows, case.columns)
    source = tla.tile_view(src, shape, tla.make_coord(0, 0))
    target = tla.tile_view(dst, shape, tla.make_coord(0, 0))
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            tla_dist.quiet(pe, params)
            tla_dist.get_nbi(target, source, pe, params)
            tla_dist.quiet(pe, params)
            tla_dist.quiet(pe, params)


def _tensor(tensor, dynamic):
    result = tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)
    return result.mark_layout_dynamic() if dynamic else result


def _source(runtime, rank, rows, columns):
    # Exact integer FP32 values distinguish rank, row and column permutations.
    return runtime.torch.arange(rows * columns, dtype=runtime.torch.float32).reshape(rows, columns) + 256 * rank


def _run(runtime, allocate, test):
    case = test.case
    rows, columns = case.rows, case.columns
    total_rows = test.total_rows
    prefix = 1 if test.offset else 0
    pe = (runtime.rank + 1) % runtime.world_size
    previous = (runtime.rank - 1) % runtime.world_size
    error = None
    observed, temporary = None, None
    try:
        source_root = allocate((total_rows + prefix, test.src_stride))
        destination_root = allocate((total_rows + prefix, test.dst_stride))
        source_root.fill_(SENTINEL)
        destination_root.fill_(SENTINEL)
        source, destination = source_root[prefix:], destination_root[prefix:]
        values = _source(runtime, runtime.rank, total_rows, columns)
        source[:, :columns].copy_(values)
        args = [_tensor(destination, test.dynamic), _tensor(source, test.dynamic)]
        if test.kernel is batch_get_observe:
            observed = runtime.torch.full_like(destination, SENTINEL)
            args.append(_tensor(observed, test.dynamic))
        elif test.kernel is get_then_put:
            temporary = allocate((total_rows, test.dst_stride))
            temporary.fill_(SENTINEL)
            args.append(_tensor(temporary, test.dynamic))
        args.append(tla.Int32(pe))
        if test.kernel is empty_copy:
            args.append(tla.Int32(0))
        args.append(case)
    except Exception as exc:
        error = f"input preparation failed: {type(exc).__name__}: {exc}"
    runtime.check_errors(error)
    artifact = runtime.compile(test.kernel, *args)
    runtime.launch(artifact, *args[:-1])

    expected = runtime.torch.full((total_rows, test.dst_stride), SENTINEL)
    if test.kernel is mixed_get_put:
        expected[:rows, :columns] = _source(runtime, pe, total_rows, columns)[:rows]
        expected[rows:, :columns] = _source(runtime, previous, total_rows, columns)[rows:]
    elif test.kernel is get_then_put:
        # The PE sends our own data back after completing its GET.
        expected[:, :columns] = values
    elif test.kernel is not empty_copy:
        source_rank = pe if case.mode == "get" else previous
        expected[:, :columns] = _source(runtime, source_rank, total_rows, columns)
    runtime.assert_equal(destination, expected)
    if observed is not None:
        runtime.assert_equal(observed, expected)
    if temporary is not None:
        expected_tmp = runtime.torch.full((total_rows, test.dst_stride), SENTINEL)
        expected_tmp[:, :columns] = _source(runtime, pe, total_rows, columns)
        runtime.assert_equal(temporary, expected_tmp)
    expected_source = runtime.torch.full((total_rows + prefix, test.src_stride), SENTINEL)
    expected_source[prefix:, :columns] = values
    runtime.assert_equal(source_root, expected_source)
    if prefix:
        runtime.assert_equal(destination_root[:prefix], runtime.torch.full((prefix, test.dst_stride), SENTINEL))


@dataclass(frozen=True)
class RunCase:
    name: str
    kernel: object
    case: RemoteCase
    src_stride: int
    dst_stride: int
    dynamic: bool = False
    offset: bool = False

    @property
    def total_rows(self):
        if isinstance(self.case, MultiSubmitRemoteCase):
            return self.case.rows * self.case.count * self.case.rounds
        if self.kernel in (mixed_get_put, multi_qp):
            return 2 * self.case.rows
        return self.case.rows


def iter_cases(transport):
    for mode in ("get", "put"):
        yield RunCase(f"multi-qp/{mode}", multi_qp, RemoteCase(8, 16, mode, transport, mixed_kernel=True), 16, 16)
    for mode in ("get", "put"):
        yield RunCase(f"basic/{mode}", copy_kernel, RemoteCase(8, 16, mode, transport), 16, 16)
    # Layout handling is shared by the submission paths.
    for name in ("tail-padded-static", "tail-padded-dynamic"):
        rows, columns, src_stride, dst_stride, dynamic = GEOMETRIES[name]
        yield RunCase(
            f"layout/{name}", copy_kernel, RemoteCase(rows, columns, "get", transport), src_stride, dst_stride, dynamic
        )
    yield RunCase("mixed-aiv/get", copy_kernel, RemoteCase(8, 16, "get", transport, mixed_kernel=True), 16, 16)
    # Two submissions per quiet, three rounds, with GM storage offsets.
    for mode in ("get", "put"):
        yield RunCase(
            f"batch-one-quiet/{mode}",
            batch_get_observe if mode == "get" else batch_put,
            MultiSubmitRemoteCase(8, 13, mode, transport),
            16,
            20,
            dynamic=True,
            offset=True,
        )
        if transport == "udma":
            # Two strided tiles of two rows each fill the 256-byte workspace with four WQEs.
            yield RunCase(
                f"defer-submit/{mode}",
                batch_get_observe if mode == "get" else batch_put,
                MultiSubmitRemoteCase(2, 13, mode, transport, aggregate=True),
                16,
                20,
                dynamic=True,
                offset=True,
            )
    yield RunCase("ordering/mixed", mixed_get_put, RemoteCase(5, 13, "get", transport), 24, 32, dynamic=True)
    yield RunCase("ordering/dependency", get_then_put, RemoteCase(5, 13, "get", transport), 24, 32, dynamic=True)
    yield RunCase("boundary/ub-offset", remote_copy_ub_offset, RemoteCase(8, 16, "get", transport), 16, 16)
    yield RunCase("boundary/empty", empty_copy, RemoteCase(8, 16, "get", transport), 16, 16)
    yield RunCase("boundary/repeated-quiet", repeated_quiet, RemoteCase(8, 16, "get", transport), 16, 16)


if __name__ == "__main__":
    from tla_dist_runtime import run_cases

    run_cases(__doc__, iter_cases, _run, transports=("udma", "rdma"))
