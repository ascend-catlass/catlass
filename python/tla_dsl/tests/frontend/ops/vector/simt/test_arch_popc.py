"""Frontend validation for the SIMT population-count helper."""

from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype):
    return make_fake_tensor(
        dtype,
        (32,),
        (1,),
        addrspace=tla.AddressSpace.gm,
        origin_shape=(32,),
    )


@tla.kernel
def _popc_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(src[tid])


@tla.kernel
def _popc_outside_simt(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        dst[0] = tla.arch.popc(src[0])


@tla.kernel
def _popc_small_literal(dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(0xF0F0)


@tla.kernel
def _popc_large_literal(dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(0xFFFF0000FFFF0000)


@tla.kernel
def _popc_bool(dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(True)


@tla.kernel
def _popc_negative(dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(-1)


@tla.kernel
def _popc_toolarge(dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.popc(1 << 64)


@pytest.mark.parametrize(
    ("dtype", "expected_operand_type"),
    [(tla.UInt32, "i32"), (tla.UInt64, "i64")],
)
def test_emits_i32_result_for_unsigned_width(dtype, expected_operand_type):
    mlir = _popc_kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Int32)))
    assert any(
        "tla.arch.popc " in line and line.rstrip().endswith(f": {expected_operand_type} -> i32")
        for line in mlir.splitlines()
    ), mlir


@pytest.mark.parametrize("dtype", [tla.Int32, tla.Int64, tla.UInt8, tla.UInt16, tla.Float32])
def test_rejects_non_unsigned_or_narrow_operand(dtype):
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"tla\.arch\.popc: value must be a UInt32 or UInt64 scalar",
    ):
        _popc_kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Int32)))


def test_rejects_calls_outside_simt():
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"tla\.arch\.popc: is only available inside a tla\.vec\.func with mode='simt'",
    ):
        _popc_outside_simt.dump_mlir(type_args=(_tensor(tla.UInt32), _tensor(tla.Int32)))


def test_accepts_python_int_literals_by_width():
    small = _popc_small_literal.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert any("tla.arch.popc " in line and line.rstrip().endswith(": i32 -> i32") for line in small.splitlines()), (
        small
    )
    large = _popc_large_literal.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert any("tla.arch.popc " in line and line.rstrip().endswith(": i64 -> i32") for line in large.splitlines()), (
        large
    )


def test_rejects_bool_and_out_of_range_literals():
    with pytest.raises(
        tla.TlaCoreAPIError, match=r"tla\.arch\.popc: value must be a UInt32 or UInt64 scalar, not bool"
    ):
        _popc_bool.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.arch\.popc: value must be a non-negative Python int"):
        _popc_negative.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.arch\.popc: value must be a non-negative Python int"):
        _popc_toolarge.dump_mlir(type_args=(_tensor(tla.Int32),))


def test_rejects_host_call():
    with pytest.raises(Exception, match=r"tla\.arch\.popc"):
        tla.arch.popc(tla.UInt32(1))
