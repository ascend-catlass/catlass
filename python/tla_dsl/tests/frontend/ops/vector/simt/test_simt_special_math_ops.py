"""Frontend validation for the FP32 SIMT special math functions."""

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor

_OPS = ("erfc", "erfinv", "expm1")


def _tensor(dtype):
    return make_fake_tensor(
        dtype,
        (32,),
        (1,),
        addrspace=tla.AddressSpace.gm,
        origin_shape=(32,),
    )


@pytest.mark.parametrize("op_name", _OPS)
def test_emits_f32_simt_op(op_name):
    operation = getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = operation(src[tid])

    mlir = kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))
    assert any(f"tla.simt_{op_name} " in line and line.rstrip().endswith(": f32") for line in mlir.splitlines()), mlir


@pytest.mark.parametrize("op_name", _OPS)
@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float64, tla.Int32])
def test_rejects_non_f32_operand(op_name, dtype):
    operation = getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                dst[0] = operation(src[0])

    with pytest.raises(tla.TlaCoreAPIError, match=rf"tla\.math\.{op_name}: requires tla\.Float32"):
        kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Float32)))


@pytest.mark.parametrize("op_name", _OPS)
def test_rejects_calls_outside_simt(op_name):
    operation = getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            dst[0] = operation(src[0])

    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"only available inside a tla\.vec\.func with mode='simt'",
    ):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))


def test_simt_special_math_top_level_aliases_stay_available() -> None:
    for op_name in _OPS:
        assert getattr(tla, op_name) is getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.erfc(x) + tla.erfinv(x) + tla.expm1(x)

    mlir = kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))
    for op_name in _OPS:
        assert any(f"tla.simt_{op_name} " in line for line in mlir.splitlines()), mlir
