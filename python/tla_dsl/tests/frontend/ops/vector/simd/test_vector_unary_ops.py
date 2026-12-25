from __future__ import annotations

from catlass.tla.runtime import make_fake_tensor


from collections.abc import Callable

import pytest

import catlass.tla as tla
from catlass.execution_lowering import UnsupportedExecutionLowering
import catlass.runtime as runtime_mod


def _vector_tensor(dtype: type[tla.Numeric] = tla.Float32) -> tla.Tensor:
    return make_fake_tensor(
        dtype,
        (64,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(64,),
        layout_tag=tla.arch.RowMajor,
    )


def _vector_bf16_tensor() -> tla.Tensor:
    """A full 128-lane bf16 register (one 256-byte vector)."""
    return make_fake_tensor(
        tla.BFloat16,
        (128,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(128,),
        layout_tag=tla.arch.RowMajor,
    )


@tla.kernel
def vector_float_unary_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.exp(src_reg, mask=lane_mask)
            _ = tla.log(src_reg)
            _ = tla.sqrt(src_reg)
            _ = tla.floor(src_reg)
            _ = tla.floor(src_reg, mask=lane_mask)
            _ = tla.roundeven(src_reg)
            _ = tla.roundeven(src_reg, mask=lane_mask)
            _ = tla.round(src_reg)
            _ = tla.round(src_reg, mask=lane_mask)
            _ = tla.abs(src_reg)
            _ = tla.neg(src_reg, mask=lane_mask)


@tla.kernel
def vector_int_unary_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            _ = tla.abs(src_reg)
            _ = tla.neg(src_reg)


@tla.kernel
def vector_float16_unary_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            _ = tla.exp(src_reg)
            _ = tla.floor(src_reg)
            _ = tla.roundeven(src_reg)
            _ = tla.round(src_reg)
            _ = tla.abs(src_reg)
            _ = tla.neg(src_reg)


@tla.kernel
def vector_int16_unary_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            _ = tla.abs(src_reg)
            _ = tla.neg(src_reg)


@tla.kernel
def unary_float_on_int_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.exp(src_tile.load())


@tla.kernel
def unary_bf16_exp_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.exp(src_tile.load())


@tla.kernel
def unary_bf16_abs_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.abs(src_tile.load())


@tla.kernel
def unary_bf16_neg_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.neg(src_tile.load())


@tla.kernel
def unary_bf16_floor_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(128), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.floor(src_tile.load())


@tla.kernel
def unary_floor_on_int_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.floor(src_tile.load())


@tla.kernel
def unary_bf16_trunc_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(128), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.trunc(src_tile.load())


@tla.kernel
def unary_f16_trunc_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(128), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.trunc(src_tile.load())


@tla.kernel
def unary_trunc_on_int_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.trunc(src_tile.load())


@tla.kernel
def unary_round_on_int_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.round(src_tile.load())


@tla.kernel
def unary_bf16_round_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(128), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.round(src_tile.load())


@tla.kernel
def vector_math_floor_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.math.floor(src_reg)
            _ = tla.math.floor(src_reg, mask=lane_mask)


@tla.kernel
def vector_floor_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.floor(src_reg)
            _ = tla.floor(src_reg, mask=lane_mask)


@tla.kernel
def vector_math_trunc_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.math.trunc(src_reg)
            _ = tla.math.trunc(src_reg, mask=lane_mask)


@tla.kernel
def vector_trunc_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.trunc(src_reg)
            _ = tla.trunc(src_reg, mask=lane_mask)


@tla.kernel
def unary_roundeven_on_int_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.roundeven(src_tile.load())


@tla.kernel
def unary_bf16_roundeven_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(128), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.roundeven(src_tile.load())


@tla.kernel
def vector_math_roundeven_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.math.roundeven(src_tile.load())


@tla.kernel
def vector_math_round_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.math.round(src_reg)
            _ = tla.math.round(src_reg, mask=lane_mask)


@tla.kernel
def vector_round_kernel(src: tla.Tensor) -> None:
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            src_reg = src_tile.load()
            lane_mask = tla.create_mask(pattern=tla.mask.H)
            _ = tla.round(src_reg)
            _ = tla.round(src_reg, mask=lane_mask)


def test_vector_unary_public_exports_exist() -> None:
    for name in ("exp", "log", "sqrt", "floor", "trunc", "roundeven", "round", "abs", "neg"):
        assert callable(getattr(tla, name))


def test_vector_unary_math_namespace() -> None:
    from catlass.tla import math

    assert "math" in dir(tla)
    assert math is tla.math is runtime_mod.math
    assert tla.math.log2 is tla.log2
    assert tla.math.log10 is tla.log10


def test_vector_math_namespace_is_the_formal_floor_entry() -> None:
    assert tla.math.floor is tla.floor
    assert callable(tla.math.floor)


def test_vector_math_floor_emits_the_same_ir_as_floor() -> None:
    alias_mlir = vector_math_floor_kernel.dump_mlir(type_args=(_vector_tensor(),))
    direct_mlir = vector_floor_kernel.dump_mlir(type_args=(_vector_tensor(),))
    assert alias_mlir.replace("vector_math_floor_kernel", "floor_kernel") == direct_mlir.replace(
        "vector_floor_kernel", "floor_kernel"
    )
    assert alias_mlir.count("tla.cast") == 2
    assert alias_mlir.count("[0, 0, 1]") == 2
    assert "mask" in alias_mlir


def test_math_ceil_is_the_same_as_ceil() -> None:
    assert "math" in dir(tla)
    assert callable(tla.math.ceil)
    assert tla.math.ceil is tla.ceil


def test_vector_math_trunc_is_the_same_function_object() -> None:
    assert tla.math.trunc is tla.trunc


def test_vector_math_trunc_emits_the_same_ir_as_trunc() -> None:
    alias_mlir = vector_math_trunc_kernel.dump_mlir(type_args=(_vector_tensor(),))
    direct_mlir = vector_trunc_kernel.dump_mlir(type_args=(_vector_tensor(),))
    assert alias_mlir.replace("vector_math_trunc_kernel", "trunc_kernel") == direct_mlir.replace(
        "vector_trunc_kernel", "trunc_kernel"
    )
    assert alias_mlir.count("tla.cast") == 2
    assert alias_mlir.count("[0, 0, 3]") == 2
    casts = [line for line in alias_mlir.splitlines() if "tla.cast" in line]
    masked = [line for line in casts if "[0, 0, 3] mask " in line]
    assert len(masked) == 1
    assert "mask !tla.mask<64>" in masked[0]


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_vector_unary_trunc_forwards_mask_to_cast(dtype) -> None:
    @tla.kernel
    def masked(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                dst.store(tla.trunc(src.load(), mask=mask))

    lanes = 2048 // dtype.width
    tensor = make_fake_tensor(
        dtype,
        (lanes,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(lanes,),
        layout_tag=tla.arch.RowMajor,
    )
    mlir = masked.dump_mlir(type_args=(tensor, tensor))
    cast = next(line for line in mlir.splitlines() if "tla.cast" in line)
    assert "[0, 0, 3] mask " in cast
    assert f"mask !tla.mask<{lanes}>" in cast


def test_vector_unary_trunc_accepts_f16_and_bf16() -> None:
    f16_tensor = make_fake_tensor(
        tla.Float16,
        (128,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(128,),
        layout_tag=tla.arch.RowMajor,
    )
    f16_mlir = unary_f16_trunc_kernel.dump_mlir(type_args=(f16_tensor,))
    bf16_mlir = unary_bf16_trunc_kernel.dump_mlir(
        type_args=(_vector_bf16_tensor(),)
    )
    assert "tla.cast" in f16_mlir
    assert "[0, 0, 3]" in f16_mlir
    assert "!tla.vector<128xf16>" in f16_mlir
    assert "tla.cast" in bf16_mlir
    assert "[0, 0, 3]" in bf16_mlir
    assert "!tla.vector<128xbf16>" in bf16_mlir


def test_vector_unary_math_namespace_exposes_roundeven() -> None:
    assert tla.math.roundeven is tla.roundeven


def test_vector_math_namespace_round_is_the_same_function() -> None:
    assert tla.math.round is tla.round
    assert callable(tla.math.round)


def test_vector_math_round_emits_the_same_ir_as_round() -> None:
    alias_mlir = vector_math_round_kernel.dump_mlir(type_args=(_vector_tensor(),))
    direct_mlir = vector_round_kernel.dump_mlir(type_args=(_vector_tensor(),))
    assert alias_mlir.replace("vector_math_round_kernel", "round_kernel") == direct_mlir.replace(
        "vector_round_kernel", "round_kernel"
    )
    assert alias_mlir.count("tla.cast") == 2
    assert alias_mlir.count("[0, 0, 0]") == 2
    casts = [line for line in alias_mlir.splitlines() if "tla.cast" in line]
    masked = [line for line in casts if "[0, 0, 0] mask " in line]
    assert len(masked) == 1
    assert "mask !tla.mask<64>" in masked[0]


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_vector_unary_round_forwards_mask_to_cast(dtype) -> None:
    @tla.kernel
    def masked(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                dst.store(tla.round(src.load(), mask=mask))

    lanes = 2048 // dtype.width
    tensor = make_fake_tensor(
        dtype,
        (lanes,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(lanes,),
        layout_tag=tla.arch.RowMajor,
    )
    mlir = masked.dump_mlir(type_args=(tensor, tensor))
    cast = next(line for line in mlir.splitlines() if "tla.cast" in line)
    assert "[0, 0, 0] mask " in cast
    assert f"mask !tla.mask<{lanes}>" in cast


def test_vector_unary_round_accepts_bf16() -> None:
    mlir = unary_bf16_round_kernel.dump_mlir(type_args=(_vector_bf16_tensor(),))
    assert "tla.cast" in mlir
    assert "[0, 0, 0]" in mlir
    assert "!tla.vector<128xbf16>" in mlir


def test_vector_unary_ops_emit_tla_ops() -> None:
    float_mlir = vector_float_unary_kernel.dump_mlir(type_args=(_vector_tensor(),))
    float16_mlir = vector_float16_unary_kernel.dump_mlir(
        type_args=(_vector_tensor(tla.Float16),)
    )
    int_mlir = vector_int_unary_kernel.dump_mlir(type_args=(_vector_tensor(tla.Int32),))
    int16_mlir = vector_int16_unary_kernel.dump_mlir(
        type_args=(_vector_tensor(tla.Int16),)
    )

    for op_name in ("exp", "log", "sqrt", "abs", "neg"):
        assert f"tla.{op_name}" in float_mlir
    assert "tla.cast" in float_mlir
    assert "[0, 0, 0]" in float_mlir
    assert "[0, 0, 1]" in float_mlir
    assert "[0, 0, 5]" in float_mlir
    assert "tla.exp" in float16_mlir
    assert "tla.cast" in float16_mlir
    assert "[0, 0, 0]" in float16_mlir
    assert "[0, 0, 1]" in float16_mlir
    assert "[0, 0, 5]" in float16_mlir
    assert "tla.abs" in float16_mlir
    assert "tla.neg" in float16_mlir
    assert "tla.abs" in int_mlir
    assert "tla.neg" in int_mlir
    assert "tla.abs" in int16_mlir
    assert "tla.neg" in int16_mlir


def test_vector_unary_floor_accepts_bf16() -> None:
    mlir = unary_bf16_floor_kernel.dump_mlir(type_args=(_vector_bf16_tensor(),))
    assert "tla.cast" in mlir
    assert "[0, 0, 1]" in mlir


def test_vector_unary_roundeven_accepts_bf16() -> None:
    mlir = unary_bf16_roundeven_kernel.dump_mlir(type_args=(_vector_bf16_tensor(),))
    assert "tla.cast" in mlir
    assert "[0, 0, 5]" in mlir
    assert "!tla.vector<128xbf16>" in mlir


def test_vector_math_roundeven_emits_roundeven() -> None:
    mlir = vector_math_roundeven_kernel.dump_mlir(type_args=(_vector_tensor(),))
    assert "tla.cast" in mlir
    assert "[0, 0, 5]" in mlir


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_vector_unary_roundeven_forwards_mask_to_cast(dtype) -> None:
    @tla.kernel
    def masked(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                dst.store(tla.roundeven(src.load(), mask=mask))

    lanes = 2048 // dtype.width
    tensor = make_fake_tensor(
        dtype,
        (lanes,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(lanes,),
        layout_tag=tla.arch.RowMajor,
    )
    mlir = masked.dump_mlir(type_args=(tensor, tensor))
    cast = next(line for line in mlir.splitlines() if "tla.cast" in line)
    assert "[0, 0, 5] mask " in cast
    assert f"mask !tla.mask<{lanes}>" in cast


def test_vector_unary_mask_keyword_is_preserved() -> None:
    mlir = vector_float_unary_kernel.dump_mlir(type_args=(_vector_tensor(),))

    exp_line = next(line for line in mlir.splitlines() if "tla.exp" in line)
    neg_line = next(line for line in mlir.splitlines() if "tla.neg" in line)
    masked_floor = [
        line
        for line in mlir.splitlines()
        if "tla.cast" in line and "[0, 0, 1]" in line and "mask" in line
    ]
    masked_roundeven = [
        line
        for line in mlir.splitlines()
        if "tla.cast" in line and "[0, 0, 5]" in line and "mask" in line
    ]
    masked_round = [
        line
        for line in mlir.splitlines()
        if "tla.cast" in line and "[0, 0, 0]" in line and "mask" in line
    ]
    assert "mask" in exp_line
    assert "mask" in neg_line
    assert masked_floor
    assert masked_roundeven
    assert masked_round


def test_vector_unary_missing_operand_is_rejected() -> None:
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        tla.exp()


@pytest.mark.parametrize(
    "kernel, dtype, match",
    (
        (
            unary_float_on_int_kernel,
            tla.Int32,
            "tla.exp requires f16 or f32 element type",
        ),
        (
            unary_bf16_exp_kernel,
            tla.BFloat16,
            "tla.exp requires f16 or f32 element type",
        ),
        (
            unary_floor_on_int_kernel,
            tla.Int32,
            "tla.floor requires f16, f32, or bf16 element type",
        ),
        (
            unary_trunc_on_int_kernel,
            tla.Int32,
            "tla.trunc requires f16, f32, or bf16 element type",
        ),
        (
            unary_roundeven_on_int_kernel,
            tla.Int32,
            "tla.roundeven requires f16, f32, or bf16 element type",
        ),
        (
            unary_round_on_int_kernel,
            tla.Int32,
            "tla.round requires f16, f32, or bf16 element type",
        ),
        (
            unary_bf16_abs_kernel,
            tla.BFloat16,
            "requires f16/f32 or i8/i16/i32/i64 element type",
        ),
        (
            unary_bf16_neg_kernel,
            tla.BFloat16,
            "requires f16/f32 or i8/i16/i32/i64 element type",
        ),
    ),
)
def test_invalid_vector_unary_api_is_rejected(
    kernel: Callable[..., object],
    dtype: type[tla.Numeric],
    match: str,
) -> None:
    with pytest.raises(
        (TypeError, tla.TlaCoreAPIError, UnsupportedExecutionLowering), match=match
    ):
        kernel.dump_mlir(type_args=(_vector_tensor(dtype),))
