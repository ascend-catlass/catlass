"""SIMT Float32 rem frontend validation."""

from itertools import product

import pytest

from catlass import tla
from catlass.execution_lowering import UnsupportedExecutionLowering
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype):
    return make_fake_tensor(dtype, (64,), (1,), addrspace=tla.AddressSpace.gm, origin_shape=(64,))


_FLOAT_TYPES = (tla.Float16, tla.BFloat16, tla.Float32, tla.Float64)
_INPUTS = ("load", "literal", "typed")


def _check_rem(mlir):
    assert any("tla.simt_rem " in line and line.endswith(": f32") for line in mlir.splitlines())
    assert "tla.simt_cast" not in mlir


@pytest.mark.parametrize("x_type, y_type", list(product(_FLOAT_TYPES, repeat=2)))
def test_rem_float_operand_types(x_type, y_type):
    @tla.kernel
    def kernel(x: tla.Tensor, y: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = tla.math.rem(x[0], y[0])

    tensors = (_tensor(x_type), _tensor(y_type), _tensor(tla.Float32))
    if x_type is y_type is tla.Float32:
        _check_rem(kernel.dump_mlir(type_args=tensors))
    else:
        position = 1 if x_type is not tla.Float32 else 2
        with pytest.raises(tla.TlaCoreAPIError, match=rf"math\.rem.*operand {position} requires tla.Float32"):
            kernel.dump_mlir(type_args=tensors)


@pytest.mark.parametrize("x_kind, y_kind", list(product(_INPUTS, repeat=2)))
def test_rem_keyword_operands(x_kind, y_kind):
    def operand(kind, src, value):
        if kind == "load":
            return src[0]
        return value if kind == "literal" else tla.Float32(value)

    @tla.kernel
    def kernel(x: tla.Tensor, y: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = tla.math.rem(x=operand(x_kind, x, -5.5), y=operand(y_kind, y, 2.0))

    _check_rem(kernel.dump_mlir(type_args=tuple(_tensor(tla.Float32) for _ in range(3))))


def test_rem_top_level_alias():
    assert tla.rem is tla.math.rem

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.rem(x, x)

    mlir = kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))
    assert "tla.simt_rem" in mlir


def test_rem_requires_simt():
    @tla.kernel
    def kernel(src: tla.Tensor):
        with tla.vector():
            src[0] = tla.math.rem(1.0, 2.0)

    with pytest.raises(tla.TlaCoreAPIError, match=r"math\.rem.*mode='simt'"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16, tla.BFloat16, tla.Float64,
        tla.Int8, tla.Int16, tla.Int32, tla.Int64,
        tla.UInt8, tla.UInt16, tla.UInt32, tla.UInt64,
    ],
)
@pytest.mark.parametrize("position", [1, 2])
def test_rem_rejects_non_f32_operand(dtype, position):
    def apply(value):
        args = [1.0] * 2
        args[position - 1] = value
        return tla.math.rem(*args)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src[0])

    with pytest.raises(tla.TlaCoreAPIError, match=rf"math\.rem.*operand {position} requires tla.Float32"):
        kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Float32)))


@pytest.mark.parametrize("kind", ["int", "large_int", "bool", "tensor", "list", "string", "none"])
@pytest.mark.parametrize("position", [1, 2])
def test_rem_rejects_invalid_argument(kind, position):
    def apply(src):
        values = {
            "int": 1, "large_int": 2**40, "bool": True, "tensor": src,
            "list": [1.0], "string": "1.0", "none": None,
        }
        args = [1.0, 2.0]
        args[position - 1] = values[kind]
        return tla.math.rem(*args)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src)

    if kind in ("int", "large_int", "bool"):
        error = tla.TlaCoreAPIError
        diagnostic = rf"math\.rem.*operand {position} requires tla.Float32"
    else:
        error = UnsupportedExecutionLowering
        diagnostic = "unable to convert .* to Numeric"
    with pytest.raises(error, match=diagnostic):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))


@pytest.mark.parametrize("count", [0, 1, 3])
def test_rem_requires_two_operands(count):
    def apply():
        return tla.math.rem(*([1.0] * count))

    @tla.kernel
    def kernel(dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply()

    with pytest.raises(UnsupportedExecutionLowering, match=r"TypeError: rem\(\).*positional"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
