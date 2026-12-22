"""SIMT fma frontend validation."""

from itertools import product

import pytest

from catlass import tla
from catlass.execution_lowering import UnsupportedExecutionLowering
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype):
    return make_fake_tensor(dtype, (64,), (1,), addrspace=tla.AddressSpace.gm, origin_shape=(64,))


_TYPES = (tla.Float16, tla.BFloat16, tla.Float32)


@pytest.mark.parametrize("x_type, y_type, z_type", list(product(_TYPES, repeat=3)))
def test_fma_operand_types(x_type, y_type, z_type):
    @tla.kernel
    def kernel(x: tla.Tensor, y: tla.Tensor, z: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = tla.math.fma(x[0], y[0], z[0])

    tensors = tuple(_tensor(t) for t in (x_type, y_type, z_type, x_type))
    if x_type == y_type == z_type:
        mlir = kernel.dump_mlir(type_args=tensors)
        assert "tla.simt_fma" in mlir
        assert "tla.simt_mul" not in mlir and "tla.simt_add" not in mlir
    else:
        with pytest.raises(tla.TlaCoreAPIError, match=r"math\.fma.*same type"):
            kernel.dump_mlir(type_args=tensors)


@pytest.mark.parametrize("dtype, ir_type", [(tla.Float16, "f16"), (tla.BFloat16, "bf16"), (tla.Float32, "f32")])
@pytest.mark.parametrize("mask", range(1, 8))
def test_fma_constants(dtype, ir_type, mask):
    def apply(value):
        # Each bit selects a constant instead of a loaded operand.
        constant = float if dtype is tla.Float32 else dtype
        args = [constant(v) if mask & (1 << i) else value for i, v in enumerate((1.5, 2.0, -1.0))]
        return tla.math.fma(x=args[0], y=args[1], z=args[2])

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src[0])

    mlir = kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    assert any("tla.simt_fma " in line and line.endswith(f": {ir_type}") for line in mlir.splitlines())
    assert "tla.simt_cast" not in mlir


@pytest.mark.parametrize("dtype", _TYPES)
def test_fma_top_level_alias(dtype):
    assert tla.fma is tla.math.fma

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.fma(x, x, x)

    mlir = kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    assert "tla.simt_fma" in mlir


def test_fma_requires_simt():
    @tla.kernel
    def kernel(src: tla.Tensor):
        with tla.vector():
            src[0] = tla.math.fma(1.0, 2.0, 3.0)

    with pytest.raises(tla.TlaCoreAPIError, match=r"math\.fma.*mode='simt'"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16, tla.BFloat16, tla.Float64,
        tla.Int8, tla.Int16, tla.Int32, tla.Int64,
        tla.UInt8, tla.UInt16, tla.UInt32, tla.UInt64,
    ],
)
@pytest.mark.parametrize("position", [1, 2, 3])
def test_fma_rejects_incompatible_operand(dtype, position):
    def apply(value):
        args = [1.0] * 3
        args[position - 1] = value
        return tla.math.fma(*args)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src[0])

    error = "same type" if dtype in (tla.Float16, tla.BFloat16) else f"operand {position} requires"
    with pytest.raises(tla.TlaCoreAPIError, match=rf"math\.fma.*{error}"):
        kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Float32)))


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16])
@pytest.mark.parametrize("position", [1, 2, 3])
def test_fma_rejects_untyped_float_with_low_precision(dtype, position):
    def apply(value):
        args = [value] * 3
        args[position - 1] = 1.0
        return tla.math.fma(*args)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src[0])

    with pytest.raises(tla.TlaCoreAPIError, match=r"math\.fma.*same type"):
        kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))


@pytest.mark.parametrize("literal", [1, True])
@pytest.mark.parametrize("position", [1, 2, 3])
def test_fma_rejects_non_float_literal(literal, position):
    def apply():
        args = [1.0] * 3
        args[position - 1] = literal
        return tla.math.fma(*args)

    @tla.kernel
    def kernel(dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply()

    with pytest.raises(tla.TlaCoreAPIError, match=rf"math\.fma.*operand {position} requires"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize("kind", ["tensor", "list", "string", "none"])
@pytest.mark.parametrize("position", [1, 2, 3])
def test_fma_rejects_non_numeric_operand(kind, position):
    def apply(src):
        args = [1.0] * 3
        args[position - 1] = {"tensor": src, "list": [1.0], "string": "1.0", "none": None}[kind]
        return tla.math.fma(*args)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply(src)

    with pytest.raises(UnsupportedExecutionLowering, match="unable to convert .* to Numeric"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32), _tensor(tla.Float32)))


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_fma_requires_three_operands(count):
    def apply():
        return tla.math.fma(*([1.0] * count))

    @tla.kernel
    def kernel(dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=64):
                dst[0] = apply()

    with pytest.raises(UnsupportedExecutionLowering, match=r"TypeError: fma\(\).*positional"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
