"""Frontend validation for the SIMT f32 sign-bit test."""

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
def _signbit_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.signbit(src[tid])


@tla.kernel
def _signbit_in_simd(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        dst[0] = tla.math.signbit(src[0])


def test_emits_f32_to_i32_simt_op():
    mlir = _signbit_kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Int32)))
    assert any("tla.simt_signbit " in line and line.rstrip().endswith(": f32 -> i32") for line in mlir.splitlines()), (
        mlir
    )


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float64, tla.Int32, tla.UInt32, tla.UInt64])
def test_rejects_non_f32_operand(dtype):
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.signbit: requires tla\.Float32"):
        _signbit_kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Int32)))


def test_rejects_calls_outside_simt():
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"only available inside a tla\.vec\.func with mode='simt'",
    ):
        _signbit_in_simd.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Int32)))


def test_top_level_alias_is_the_same_function():
    assert tla.signbit is tla.math.signbit


def test_rejects_host_call():
    with pytest.raises(Exception, match=r"tla\.math\.signbit"):
        tla.math.signbit(1.0)
