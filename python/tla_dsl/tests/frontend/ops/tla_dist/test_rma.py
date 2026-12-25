# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Scalar-region RMA operations, tile copy parameters and device calls."""

from __future__ import annotations


import pytest

from catlass import tla, tla_dist
from catlass.execution_lowering import TlaLoweringError
from catlass.runtime import TlaCoreAPIError


def _tensor(dtype=tla.Float32, space=tla.AddressSpace.gm, layout=tla.arch.RowMajor, stride=None):
    return tla.make_fake_tensor(
        dtype,
        (8, 16),
        stride if stride is not None else ((16, 1) if layout == tla.arch.RowMajor else (1, 8)),
        addrspace=space,
        origin_shape=(8, 16),
        coord=(0, 0),
        layout_tag=layout,
    )


_NETWORK_PARAMS = {"rdma": tla_dist.params.RDMARemoteCopyParams, "udma": tla_dist.params.UDMARemoteCopyParams}


def _ir(
    *,
    dst=None,
    src=None,
    scratch=True,
    scratch_dtype=tla.Float32,
    scratch_space=tla.AddressSpace.ub,
    mode="get",
    params_type=tla_dist.params.MTERemoteCopyParams,
    pe=1,
    event_id=2,
    in_vector=True,
    **options,
):
    copy = {"get": tla_dist.get_nbi, "put": tla_dist.put_nbi}[mode]

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, pe_arg):
        params = params_type(ub_workspace=workspace if scratch else None, event_id=event_id, **options)
        if in_vector:
            with tla.vector():
                copy(dst, src, pe_arg, params)
        else:
            copy(dst, src, pe_arg, params)

    return kernel.dump_mlir(
        type_args=(
            _tensor() if dst is None else dst,
            _tensor() if src is None else src,
            _tensor(scratch_dtype, scratch_space),
            tla.Int32(pe) if isinstance(pe, int) else pe,
        )
    )


def _copy_line(text):
    names = ("tla_dist.get_nbi ", "tla_dist.put_nbi ")
    return next(line for line in text.splitlines() if line.lstrip().startswith(names))


def _operands(line):
    operands = line.split(None, 1)[1].partition("{")[0]
    return [operand.strip() for operand in operands.split(",")]


def view(n, dtype=tla.Int32, space=tla.AddressSpace.gm, stride=1):
    return tla.make_fake_tensor(
        dtype,
        (n,),
        (stride,),
        addrspace=space,
        origin_shape=(n,),
        coord=(0,),
        layout_tag=tla.arch.RowMajor,
    )


@pytest.mark.parametrize("mode", ["get", "put"])
@pytest.mark.parametrize("event_id,expected", [(0, 0), (tla.Int32(2), 2), (7, 7)])
def test_mte_gm_to_gm_uses_explicit_event_id(mode, event_id, expected):
    text = _ir(mode=mode, event_id=event_id)
    line = _copy_line(text)
    assert f"tla_dist.{mode}_nbi " in line
    assert 'transport = "mte"' in line
    assert f"event_id = {expected} : i32" in line
    assert "operandSegmentSizes" not in text


@pytest.mark.parametrize("operand", ["src", "dst"])
@pytest.mark.parametrize(
    "src_space,dst_space,mode",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "get"),
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "put"),
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_remote_copy_rejects_nonunit_column_stride(operand, src_space, dst_space, mode):
    src_stride = (32, 2) if operand == "src" else (16, 1)
    dst_stride = (32, 2) if operand == "dst" else (16, 1)
    gm_to_gm = src_space == dst_space == tla.AddressSpace.gm
    with pytest.raises(TlaLoweringError, match=f"requires {operand} column stride of 1"):
        assert _ir(
            src=_tensor(space=src_space, stride=src_stride),
            dst=_tensor(space=dst_space, stride=dst_stride),
            mode=mode,
            scratch=gm_to_gm,
            event_id=2 if gm_to_gm else None,
        )


@pytest.mark.parametrize(
    "src_space,dst_space,mode",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "get"),
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "put"),
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_remote_copy_accepts_row_padding(src_space, dst_space, mode):
    gm_to_gm = src_space == dst_space == tla.AddressSpace.gm
    line = _copy_line(
        _ir(
            src=_tensor(space=src_space, stride=(32, 1)),
            dst=_tensor(space=dst_space, stride=(40, 1)),
            mode=mode,
            scratch=gm_to_gm,
            event_id=2 if gm_to_gm else None,
        )
    )
    assert "!tla.stride<32,1>" in line
    assert "!tla.stride<40,1>" in line


def test_remote_copy_accepts_dynamic_rows_with_unit_column_stride():
    text = _ir(
        src=_tensor(stride=(32, 1)).mark_layout_dynamic(),
        dst=_tensor(stride=(40, 1)).mark_layout_dynamic(),
        mode="get",
    )
    assert "!tla.stride<?,1>" in _copy_line(text)


@pytest.mark.parametrize(
    "src_space,dst_space,requested",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_mte_routes_accept_matching_explicit_mode(src_space, dst_space, requested):
    text = _ir(
        src=_tensor(space=src_space),
        dst=_tensor(space=dst_space),
        scratch=False,
        event_id=None,
        mode=requested,
    )
    line = _copy_line(text)
    assert f"tla_dist.{requested}_nbi " in line
    assert "event_id" not in line
    assert line.rstrip().endswith(", i32, i32")


@pytest.mark.parametrize(
    "src_space,dst_space,requested,message",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "put", "remote GM destination"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "get", "remote GM source"),
    ],
)
def test_mte_routes_reject_conflicting_explicit_mode(src_space, dst_space, requested, message):
    with pytest.raises(TlaLoweringError, match=message):
        assert _ir(
            src=_tensor(space=src_space),
            dst=_tensor(space=dst_space),
            scratch=False,
            event_id=None,
            mode=requested,
        )


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_non_mte_frontend_accepts_byte_workspace(transport):
    line = _copy_line(_ir(params_type=_NETWORK_PARAMS[transport], scratch_dtype=tla.UInt8))
    assert "event_id = 2 : i32" in line
    assert f'transport = "{transport}"' in line
    assert "!tla.ptr<ui8, ub" in line
    assert "action" not in line
    assert len(_operands(line)) == 5


@pytest.mark.parametrize("mode", ["get", "put"])
def test_udma_batch_shares_state_and_workspace(mode, compile_ir):
    copy = getattr(tla_dist, mode + "_nbi")

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, qp: tla.Int32):
        ptr = tla.allocate(32, tla.Float32, tla.AddressSpace.ub, 32)
        workspace = tla.make_tensor(
            ptr, tla.make_layout(tla.make_shape(2, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
        )
        with tla.vector():
            state = tla_dist.params.SubmitState()
            for i in tla.range_constexpr(2):
                params = tla_dist.params.UDMARemoteCopyParams(
                    qp_idx=qp,
                    ub_workspace=workspace,
                    event_id=3,
                    action=tla_dist.params.Action.DEFER if i == 0 else tla_dist.params.Action.SUBMIT,
                    submit_state=state,
                )
                shape = tla.make_shape(4, 16)
                coord = tla.make_coord(i, 0)
                copy(tla.tile_view(dst, shape, coord), tla.tile_view(src, shape, coord), pe, params)
            tla_dist.quiet(pe, params)

    text = kernel.dump_mlir(type_args=(_tensor(), _tensor(), tla.Int32(1), tla.Int32(0)))
    state = next(line.split()[0] for line in text.splitlines() if " = tla_dist.submit_state" in line)
    first, last = [line for line in text.splitlines() if f"tla_dist.{mode}_nbi " in line]
    assert 'action = "defer"' in first and 'action = "submit"' in last
    assert _operands(first)[2:] == _operands(last)[2:]
    assert _operands(first)[-1] == state
    lowered = compile_ir(text)
    calls = [line for line in lowered.splitlines() if "call @shmem_udma_" in line]
    assert [line.split("@")[1].split("(")[0] for line in calls] == [
        f"shmem_udma_{mode}_defer",
        f"shmem_udma_{mode}_submit",
        "shmem_udma_quiet",
    ]
    quiet = next(line for line in text.splitlines() if "tla_dist.quiet" in line)
    assert _operands(quiet) == _operands(last)[2:4]
    assert "action" not in quiet


def test_udma_submission_options_are_keyword_only_and_fixed():
    params = tla_dist.params
    args = (tla.params.AtomicMode.NONE, 1, None, None)
    ordinary = params.UDMARemoteCopyParams(*args)
    assert ordinary.action is params.Action.IMMEDIATE
    assert ordinary.submit_state is None
    with pytest.raises(TypeError):
        params.UDMARemoteCopyParams(*args, params.Action.IMMEDIATE)
    with pytest.raises(AttributeError, match="action is fixed"):
        ordinary.action = params.Action.SUBMIT
    with pytest.raises(AttributeError, match="submit_state is fixed"):
        ordinary.submit_state = None


@pytest.mark.parametrize("action", [None, "defer", "submit", 1, True, tla.Int32(1)])
def test_udma_requires_action_enum(action):
    with pytest.raises(TypeError, match="params.Action"):
        tla_dist.params.UDMARemoteCopyParams(action=action)


def test_udma_immediate_rejects_submit_state():
    with pytest.raises(ValueError, match="IMMEDIATE"):
        tla_dist.params.UDMARemoteCopyParams(submit_state=object())


@pytest.mark.parametrize("action", [tla_dist.params.Action.DEFER, tla_dist.params.Action.SUBMIT])
@pytest.mark.parametrize("state", [None, 0, tla.Int64(0)])
def test_udma_batch_requires_submit_state(action, state):
    with pytest.raises(TypeError, match="SubmitState"):
        tla_dist.params.UDMARemoteCopyParams(action=action, submit_state=state)


def test_udma_rejects_state_from_another_kernel():
    states = [None]

    @tla.kernel
    def producer():
        with tla.vector():
            states[0] = tla_dist.params.SubmitState()

    @tla.kernel
    def consumer(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor):
        with tla.vector():
            params = tla_dist.params.UDMARemoteCopyParams(
                ub_workspace=workspace, event_id=0, action=tla_dist.params.Action.SUBMIT, submit_state=states[0]
            )
            tla_dist.put_nbi(dst, src, 1, params)

    producer.dump_mlir(type_args=())
    with pytest.raises(TlaLoweringError, match="submit_state must be created in this kernel"):
        consumer.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub)))


def test_submit_state_requires_vector():
    @tla.kernel
    def kernel():
        tla_dist.params.SubmitState()

    with pytest.raises(TlaCoreAPIError, match="vector"):
        kernel.dump_mlir(type_args=())


def test_submit_state_requires_scalar_vector_body():
    @tla.kernel
    def kernel():
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla_dist.params.SubmitState()

    with pytest.raises(TlaLoweringError, match="scalar body"):
        kernel.dump_mlir(type_args=())


@pytest.mark.parametrize("scratch,event_id", [(False, None), (False, 2), (True, None)])
def test_gm_to_gm_requires_scratch_and_event_id(scratch, event_id):
    with pytest.raises(TlaLoweringError, match="requires both"):
        assert _ir(mode="get", scratch=scratch, event_id=event_id)


@pytest.mark.parametrize("event_id", [-1, 8])
def test_event_id_requires_valid_range(event_id):
    with pytest.raises(TlaLoweringError, match="event_id must be in range 0..7"):
        assert _ir(mode="get", event_id=event_id)


@pytest.mark.parametrize("event_id", [2.0, tla.Float32(2), True, "2"])
def test_event_id_rejects_nonintegers(event_id):
    with pytest.raises(TlaLoweringError, match="event_id must be a compile-time integer"):
        assert _ir(mode="get", event_id=event_id)


def test_get_nbi_rejects_runtime_event_id():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, event_id: tla.Int32):
        params = tla_dist.params.RDMARemoteCopyParams(ub_workspace=workspace, event_id=event_id)
        with tla.vector():
            tla_dist.get_nbi(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match="event_id must be a compile-time integer"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(0)))


@pytest.mark.parametrize("scratch,event_id", [(True, None), (False, 0)])
def test_routes_without_workspace_reject_extra_arguments(scratch, event_id):
    with pytest.raises(TlaLoweringError, match="does not accept"):
        _ir(dst=_tensor(space=tla.AddressSpace.ub), scratch=scratch, event_id=event_id)


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_non_mte_rejects_gm_to_ub(transport):
    with pytest.raises(TlaLoweringError, match="requires GM to GM"):
        assert _ir(dst=_tensor(space=tla.AddressSpace.ub), params_type=_NETWORK_PARAMS[transport])


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"src": _tensor(tla.Float16)}, "identical src/dst"),
        ({"src": _tensor(layout=tla.arch.ColumnMajor)}, "row-major"),
        ({"scratch_space": tla.AddressSpace.gm}, "UB workspace"),
        ({"scratch_dtype": tla.Float16}, "same dtype as src"),
        ({"src": _tensor(space=tla.AddressSpace.ub), "dst": _tensor(space=tla.AddressSpace.ub)}, "remote GM source"),
        ({"pe": tla.Float32(1.0)}, "integer rank"),
    ],
)
def test_invalid_operands_are_rejected(kwargs, message):
    with pytest.raises(TlaLoweringError, match=message):
        assert _ir(**kwargs)


@pytest.mark.parametrize("mode", ["get", "put"])
@pytest.mark.parametrize("transport", ["mte", "udma", "rdma"])
@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16,
        tla.BFloat16,
        tla.Float32,
        tla.Float64,
        tla.Int8,
        tla.Int16,
        tla.Int32,
        tla.Int64,
        tla.UInt8,
        tla.UInt16,
        tla.UInt32,
        tla.UInt64,
    ],
)
def test_remote_copy_data_types(dtype, transport, mode):
    params_type = _NETWORK_PARAMS.get(transport, tla_dist.params.MTERemoteCopyParams)
    line = _copy_line(
        _ir(mode=mode, params_type=params_type, src=_tensor(dtype), dst=_tensor(dtype), scratch_dtype=dtype)
    )
    assert line.lstrip().startswith(f"tla_dist.{mode}_nbi ")


@pytest.mark.parametrize("signed,unsigned", [(tla.Int8, tla.UInt8), (tla.Int64, tla.UInt64)])
def test_remote_copy_requires_identical_signedness(signed, unsigned):
    with pytest.raises(TlaLoweringError, match="identical src/dst dtypes"):
        _ir(mode="put", src=_tensor(signed), dst=_tensor(unsigned))


@pytest.mark.parametrize("transport", ["mte", "rdma", "udma"])
@pytest.mark.parametrize("dtype", [tla.Bool, tla.Float8E4M3FN])
def test_unsupported_data_types_are_rejected(dtype, transport):
    with pytest.raises(TlaLoweringError, match="does not support element type"):
        assert _ir(
            params_type=_NETWORK_PARAMS.get(transport, tla_dist.params.MTERemoteCopyParams),
            src=_tensor(dtype),
            dst=_tensor(dtype),
            scratch_dtype=dtype,
        )


@pytest.mark.parametrize("dtype", [tla.BFloat16, tla.Int32, tla.UInt32])
@pytest.mark.parametrize("route", ["get", "put", "gm_to_gm"])
def test_typed_remote_copy_routes(dtype, route):
    src_space = tla.AddressSpace.ub if route == "put" else tla.AddressSpace.gm
    dst_space = tla.AddressSpace.ub if route == "get" else tla.AddressSpace.gm
    text = _ir(
        src=_tensor(dtype, src_space),
        dst=_tensor(dtype, dst_space),
        scratch=route == "gm_to_gm",
        event_id=2 if route == "gm_to_gm" else None,
        scratch_dtype=dtype,
        mode="put" if route == "put" else "get",
    )
    direction = "put" if route == "put" else "get"
    assert f"tla_dist.{direction}_nbi " in text


@pytest.mark.parametrize("mode", ["get", "put"])
@pytest.mark.parametrize("transport", ["mte", "udma", "rdma"])
def test_non_atomic_bf16_gm_to_gm(mode, transport):
    tensor = _tensor(tla.BFloat16)
    copy = _copy_line(
        _ir(
            mode=mode,
            params_type=_NETWORK_PARAMS.get(transport, tla_dist.params.MTERemoteCopyParams),
            dst=tensor,
            src=tensor,
            scratch_dtype=tla.BFloat16 if transport == "mte" else tla.Float32,
        )
    )
    assert copy.count("!tla.ptr<bf16, gm") == 2
    assert f"tla_dist.{mode}_nbi " in copy
    assert f'transport = "{transport}"' in copy
    assert "atomic_add" not in copy
    assert ("!tla.ptr<bf16, ub" if transport == "mte" else "!tla.ptr<f32, ub") in copy


@pytest.mark.parametrize("dtype", [tla.BFloat16, tla.Float32, tla.Int32, tla.UInt32])
def test_compact_put(dtype):
    text = _ir(
        src=_tensor(dtype, tla.AddressSpace.ub),
        dst=_tensor(dtype),
        scratch=False,
        event_id=None,
        mode="put",
        compact=True,
    )
    assert "compact" in _copy_line(text)


def test_compact_rejects_other_routes():
    error = pytest.raises(TlaLoweringError, _ir, mode="get", compact=True)
    assert error.match("compact requires UB to GM")


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16,
        tla.BFloat16,
        tla.Float64,
        tla.Int8,
        tla.UInt8,
        tla.Int16,
        tla.UInt16,
        tla.Int32,
        tla.UInt32,
        tla.Int64,
        tla.UInt64,
    ],
)
def test_non_fp32_atomic_add_is_not_enabled_by_copy_extension(dtype):
    error = pytest.raises(
        TlaLoweringError,
        _ir,
        src=_tensor(dtype),
        dst=_tensor(dtype),
        scratch_dtype=dtype,
        mode="get",
        atomic_mode=tla.params.AtomicMode.ADD,
    )
    assert error.match("atomic ADD requires non-compact FP32")


@pytest.mark.parametrize("mode", ["get", "put"])
def test_mte_atomic_add(mode):
    assert "atomic_add" in _copy_line(_ir(mode=mode, atomic_mode=tla.params.AtomicMode.ADD))


def test_atomic_add_requires_gm_destination():
    with pytest.raises(TlaLoweringError, match="GM destination"):
        assert _ir(
            dst=_tensor(space=tla.AddressSpace.ub),
            scratch=False,
            event_id=None,
            atomic_mode=tla.params.AtomicMode.ADD,
        )


@pytest.mark.parametrize(
    "options,message",
    [
        ({"atomic_mode": "add"}, "AtomicMode.NONE"),
        (
            {"params_type": tla_dist.params.UDMARemoteCopyParams, "atomic_mode": tla.params.AtomicMode.ADD},
            "only supported for MTE",
        ),
        ({"compact": 1}, "bool compact"),
        ({"compact": True, "atomic_mode": tla.params.AtomicMode.ADD}, "does not support atomic"),
    ],
)
def test_invalid_params_are_rejected(options, message):
    with pytest.raises(TlaLoweringError, match=message):
        _ir(**options)


@pytest.mark.parametrize(
    "pe,cast",
    [
        (tla.Int16(1), "arith.extsi"),
        (tla.UInt16(1), "arith.extui"),
        (tla.Int64(1), "arith.trunci"),
        (tla.UInt64(1), "arith.trunci"),
        (tla.Int32(1), None),
        (tla.UInt32(1), "builtin.unrealized_conversion_cast"),
    ],
)
def test_pe_is_normalized_to_i32(pe, cast):
    text = _ir(mode="get", pe=pe)
    if cast:
        assert cast in text
    assert ", i32," in _copy_line(text)


def test_remote_copy_requires_vector():
    with pytest.raises(TlaLoweringError, match="tla.vector"):
        assert _ir(in_vector=False)


@pytest.mark.parametrize("transport", ["rdma", "udma"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_copy_and_quiet_select_the_same_qp(transport, dynamic):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, pe: tla.Int32, qp: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](qp_idx=qp + 1 if dynamic else 1, ub_workspace=workspace, event_id=0)
            tla_dist.get_nbi(dst, src, pe, params)
            tla_dist.quiet(pe, params)

    text = kernel.dump_mlir(
        type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(1), tla.Int32(0))
    )
    copy = _copy_line(text)
    qp_operand = _operands(copy)[3]
    quiet = next(line for line in text.splitlines() if "tla_dist.quiet" in line)
    quiet_qp = _operands(quiet)[1]
    if dynamic:
        assert quiet_qp == qp_operand
        assert "arith.addi" in text
    else:
        for value in (qp_operand, quiet_qp):
            definition = next(line for line in text.splitlines() if line.strip().startswith(value + " ="))
            assert "1 : i32" in definition


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "params_type,transport",
    [
        (tla_dist.params.MTERemoteCopyParams, "mte"),
        (tla_dist.params.UDMARemoteCopyParams, "udma"),
        (tla_dist.params.RDMARemoteCopyParams, "rdma"),
    ],
)
def test_nbi_selects_direction_and_transport(direction, params_type, transport):
    copy = getattr(tla_dist, direction + "_nbi")

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, buf: tla.Tensor, pe: tla.Int32, qp: tla.Int32):
        with tla.vector():
            if tla.const_expr(transport == "mte"):
                params = params_type(ub_workspace=buf, event_id=2)
            else:
                params = params_type(qp_idx=qp, ub_workspace=buf, event_id=2)
            copy(dst, src, pe=pe, params=params)

    ir = kernel.dump_mlir(
        type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(1), tla.Int32(0))
    )
    line = _copy_line(ir)
    assert f"tla_dist.{direction}_nbi " in line
    assert "mode =" not in line
    assert "wqe_pipe" not in line
    assert f'transport = "{transport}"' in line
    assert "event_id = 2 : i32" in line
    if transport != "mte":
        assert "%arg4" in line


@pytest.mark.parametrize("params", [tla_dist.params.RemoteCopyParams(), tla.params.CopyUbToGmParams()])
def test_nbi_requires_transport_specific_params(params):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.put_nbi(dst, src, 0, params)

    with pytest.raises(TlaLoweringError, match="requires MTERemoteCopyParams"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor()))


def test_nbi_mte_compact_put_without_workspace():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.put_nbi(dst, src, 1, tla_dist.params.MTERemoteCopyParams(compact=True))

    line = _copy_line(kernel.dump_mlir(type_args=(_tensor(), _tensor(space=tla.AddressSpace.ub))))
    assert "compact" in line
    assert "event_id" not in line


def test_nbi_udma_requires_mte3_workspace():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.get_nbi(dst, src, 1, tla_dist.params.UDMARemoteCopyParams())

    with pytest.raises(TlaLoweringError, match="requires both ub_workspace and event_id"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor()))


def test_scalar_rma_calls(compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.p(dst, tla_dist.g(src, 1), 1)

    args = (view(1), view(1))
    raw = kernel.dump_mlir(type_args=args)
    for mnemonic in ("g", "p"):
        line = next(line for line in raw.splitlines() if f'"tla_dist.{mnemonic}"' in line)
        assert line.count("!tla.tensor<") == 1
    assert "tla.tensor_ptr_with_coord" not in raw
    ir = compile_ir(kernel.dump_mlir(type_args=args))
    for name in ("g_int32", "p_int32"):
        assert f"call @dist_{name}" in ir


@pytest.mark.parametrize("dtype", [tla.UInt8, tla.UInt16, tla.UInt32, tla.UInt64])
@pytest.mark.parametrize("from_g", [False, True], ids=["literal", "from_g"])
def test_scalar_unsigned_p(dtype, from_g, compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            if tla.const_expr(from_g):
                tla_dist.p(dst, tla_dist.g(src, 1), 1)
            else:
                tla_dist.p(dst, 1, 1)

    ir = compile_ir(kernel.dump_mlir(type_args=(view(1, dtype), view(1, dtype))))
    width = dtype.width
    put = next(line for line in ir.splitlines() if f"call @dist_p_int{width}(" in line)
    assert f"(i64, i{width}, i32) -> ()" in put
    if from_g:
        get = next(line for line in ir.splitlines() if f"call @dist_g_int{width}(" in line)
        assert f"(i64, i32) -> i{width}" in get
        assert f", {get.split()[0]}," in put


@pytest.mark.parametrize("dtype,value", [(tla.Int8, 128), (tla.UInt8, -1)])
def test_p_rejects_out_of_range_integer(dtype, value):
    @tla.kernel
    def kernel(dst: tla.Tensor):
        with tla.vector():
            tla_dist.p(dst, value, 1)

    with pytest.raises(TlaCoreAPIError, match="integer scalar .* out of range"):
        kernel.dump_mlir(type_args=(view(1, dtype),))


def test_scalar_rma_view_offset(compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            word = tla.tile_view(src, tla.make_shape(1, 1), tla.make_coord(1, 3))
            tla_dist.p(dst, tla_dist.g(word, 1), 1)

    ir = compile_ir(kernel.dump_mlir(type_args=(view(1), _tensor(tla.Int32))))
    # (row 1 * stride 16 + column 3) * sizeof(i32)
    offset = next(line.split()[0] for line in ir.splitlines() if "llvm.mlir.constant(76 : i64)" in line)
    address = next(line.split()[0] for line in ir.splitlines() if "llvm.add" in line and f", {offset} :" in line)
    assert f"call @dist_g_int32({address}," in ir


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_scalar_nbi_requires_params(direction, explicit_none):
    op = getattr(tla_dist, direction + "_nbi")

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            if tla.const_expr(explicit_none):
                op(dst, src, 1, params=None)
            else:
                op(dst, src, 1)

    with pytest.raises(TlaLoweringError, match="requires MTERemoteCopyParams"):
        kernel.dump_mlir(type_args=(view(32), view(32)))


@pytest.mark.parametrize(
    "args,message",
    [
        ((view(3), view(3, stride=2)), "contiguous"),
        ((view(3), view(3, dtype=tla.Float32)), "identical"),
    ],
)
def test_invalid_view(args, message):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla_dist.put_warp(dst, src, 1)

    with pytest.raises(TlaLoweringError, match=message):
        kernel.dump_mlir(type_args=args)
