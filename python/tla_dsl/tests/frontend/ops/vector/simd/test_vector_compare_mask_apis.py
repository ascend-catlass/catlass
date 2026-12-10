from __future__ import annotations

from catlass.tla.runtime import make_fake_tensor


import pytest

import catlass.tla as tla
import catlass.runtime as runtime_mod  # noqa: F401
from catlass.core_api import MaskSSA


def _vector_tensor(shape: int = 64, dtype: object = tla.Float32) -> tla.Tensor:
    return make_fake_tensor(
        dtype,
        (shape,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(shape,),
        layout_tag=tla.arch.RowMajor,
    )


@tla.kernel
def cmp_kernel(lhs: tla.Tensor, rhs: tla.Tensor) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(64), tla.make_coord(0))
    rhs_tile = tla.tile_view(rhs, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            rhs_reg = rhs_tile.load()
            assert isinstance(tla.cmp(lhs_reg, rhs_reg, "lt"), MaskSSA)
            assert isinstance(tla.cmp(lhs_reg, rhs_reg, "le"), MaskSSA)
            assert isinstance(tla.cmp(lhs_reg, rhs_reg, "gt"), MaskSSA)
            assert isinstance(tla.cmp(lhs_reg, rhs_reg, "ge"), MaskSSA)


@tla.kernel
def scalar_cmp_kernel(lhs: tla.Tensor) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            assert isinstance(tla.cmp(lhs_reg, 0.0, "gt"), MaskSSA)


@tla.kernel
def scalar_cmp_f8_kernel(lhs: tla.Tensor) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(256), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            _ = tla.cmp(lhs_reg, 0, "gt")


@tla.kernel
def cmp_lane_kernel(
    lhs: tla.Tensor, rhs: tla.Tensor, lanes: tla.Constexpr[int]
) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(lanes), tla.make_coord(0))
    rhs_tile = tla.tile_view(rhs, tla.make_shape(lanes), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.cmp(lhs_tile.load(), rhs_tile.load(), "lt")


@tla.kernel
def scalar_cmp_lane_kernel(lhs: tla.Tensor, lanes: tla.Constexpr[int]) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(lanes), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.cmp(lhs_tile.load(), 0, "gt")


@tla.kernel
def runtime_threshold_cmp_kernel(lhs: tla.Tensor, threshold: tla.Numeric) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(32), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.cmp(lhs_tile.load(), threshold, "lt")


@tla.kernel
def masked_add_kernel(lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(64), tla.make_coord(0))
    rhs_tile = tla.tile_view(rhs, tla.make_shape(64), tla.make_coord(0))
    dst_tile = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            rhs_reg = rhs_tile.load()
            mask = tla.cmp(lhs_reg, rhs_reg, "lt")
            dst_tile.store(tla.add(lhs_reg, rhs_reg, mask=mask), mask=mask)


@tla.kernel
def masked_cmp_kernel(lhs: tla.Tensor, rhs: tla.Tensor) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(64), tla.make_coord(0))
    rhs_tile = tla.tile_view(rhs, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            rhs_reg = rhs_tile.load()
            active = tla.create_mask(pattern=tla.mask.H)
            assert isinstance(tla.cmp(lhs_reg, rhs_reg, "lt", mask=active), MaskSSA)


@tla.kernel
def static_vs_dynamic_tile_cmp_kernel(mem: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            static_tile = tla.tile_view(mem, tla.make_shape(64), tla.make_coord(0))
            ref = static_tile.load()
            for i in tla.range(4):
                dynamic_tile = tla.tile_view(mem, tla.make_shape(64), tla.make_coord(i))
                _ = tla.cmp(ref, dynamic_tile.load(), "lt")


@tla.kernel
def full_tensor_vs_tile_view_cmp_kernel(full: tla.Tensor, other: tla.Tensor) -> None:
    full_tile = tla.tile_view(full, tla.make_shape(64), tla.make_coord(0))
    other_tile = tla.tile_view(other, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.cmp(full_tile.load(), other_tile.load(), "lt")


@tla.kernel
def mask_widths_kernel() -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            _ = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64)
            _ = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            _ = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
            _ = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int8)


@tla.kernel
def mismatched_mask_add_kernel(
    lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor
) -> None:
    lhs_tile = tla.tile_view(lhs, tla.make_shape(64), tla.make_coord(0))
    rhs_tile = tla.tile_view(rhs, tla.make_shape(64), tla.make_coord(0))
    dst_tile = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            lhs_reg = lhs_tile.load()
            rhs_reg = rhs_tile.load()
            mask = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float16)
            dst_tile.store(tla.add(lhs_reg, rhs_reg, mask=mask))


@tla.kernel
def mismatched_mask_bitwise_kernel() -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            mask64 = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
            mask128 = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float16)
            _ = tla.bitwise_or(mask64, mask128)


def test_cmp_symbol_is_exported() -> None:
    assert callable(tla.cmp)


def _assert_cmp_mode(mlir: str, mode: str) -> None:
    assert f'mode = "{mode}"' in mlir or f'tla.cmp "{mode}"' in mlir


def test_cmp_api_emits_cmp_and_returns_mask() -> None:
    tensor = _vector_tensor()
    mlir = cmp_kernel.dump_mlir(type_args=(tensor, tensor))

    assert mlir.count("tla.cmp") == 4
    for mode in ("lt", "le", "gt", "ge"):
        _assert_cmp_mode(mlir, mode)


def test_cmp_accepts_scalar_rhs() -> None:
    tensor = _vector_tensor()
    mlir = scalar_cmp_kernel.dump_mlir(type_args=(tensor,))

    _assert_cmp_mode(mlir, "gt")
    assert "!tla.mask<64>" in mlir


def test_cmp_accepts_input_mask() -> None:
    tensor = _vector_tensor()
    mlir = masked_cmp_kernel.dump_mlir(type_args=(tensor, tensor))

    _assert_cmp_mode(mlir, "lt")
    assert "mask" in mlir


@pytest.mark.parametrize("double_vl", [False, True], ids=["single-vl", "double-vl"])
def test_cmp_rejects_vector_as_mask(double_vl: bool) -> None:
    load_params = tla.params.NormalLoadParams(length=tla.arch.VLx2 if double_vl else None)
    tensor = _vector_tensor(shape=64 if double_vl else 32, dtype=tla.Int64)

    @tla.kernel
    def invalid_mask_kernel(src: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                reg = src.load(load_params)
                _ = tla.cmp(reg, reg, "eq", mask=reg)

    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.cmp: invalid argument 'mask' \(position 3\): expected mask_ssa"):
        invalid_mask_kernel.dump_mlir(type_args=(tensor,))


def test_cmp_result_can_mask_vector_op_and_store() -> None:
    tensor = _vector_tensor()
    mlir = masked_add_kernel.dump_mlir(type_args=(tensor, tensor, tensor))

    assert mlir.count("tla.cmp") == 1
    assert "tla.add" in mlir
    assert "tla.store" in mlir


def test_create_mask_encodes_physical_predicate_lanes() -> None:
    mlir = mask_widths_kernel.dump_mlir()

    for lanes in (32, 64, 128, 256):
        assert f"!tla.mask<{lanes}>" in mlir


def test_masked_vector_op_rejects_mismatched_predicate_lanes() -> None:
    tensor = _vector_tensor()
    with pytest.raises(
        Exception,
        match=r"mask has 128 predicate lanes, expected 64 for f32 VectorSSA",
    ):
        mismatched_mask_add_kernel.dump_mlir(type_args=(tensor, tensor, tensor))


def test_mask_bitwise_rejects_mismatched_mask_types() -> None:
    with pytest.raises(
        Exception,
        match=r"src1_reg has type !tla\.mask<128>, expected !tla\.mask<64>",
    ):
        mismatched_mask_bitwise_kernel.dump_mlir()


def test_cmp_rejects_unsupported_dtype() -> None:
    tensor = _vector_tensor(shape=256, dtype=tla.Float8E4M3FN)
    with pytest.raises(Exception, match="unsupported compare element type"):
        scalar_cmp_f8_kernel.dump_mlir(type_args=(tensor,))


@pytest.mark.parametrize(
    "dtype,shape",
    [
        (tla.Int8, 256),
        (tla.Int16, 128),
        (tla.BFloat16, 128),
        (tla.Int64, 32),
        (tla.UInt64, 32),
    ],
)
def test_cmp_accepts_extended_element_types(dtype, shape: int) -> None:
    tensor = _vector_tensor(shape=shape, dtype=dtype)
    mlir = cmp_lane_kernel.dump_mlir(type_args=(tensor, tensor, shape))
    assert mlir.count("tla.cmp") == 1


@pytest.mark.parametrize(
    "dtype,shape",
    [
        (tla.Int8, 256),
        (tla.Int16, 128),
        (tla.BFloat16, 128),
        (tla.Int64, 32),
        (tla.UInt64, 32),
    ],
)
def test_scalar_cmp_accepts_extended_element_types(dtype, shape: int) -> None:
    tensor = _vector_tensor(shape=shape, dtype=dtype)
    mlir = scalar_cmp_lane_kernel.dump_mlir(type_args=(tensor, shape))
    assert "tla.cmp" in mlir


def test_scalar_cmp_unsigned_literal_uses_signless_carrier() -> None:
    tensor = _vector_tensor(shape=32, dtype=tla.UInt64)
    mlir = scalar_cmp_lane_kernel.dump_mlir(type_args=(tensor, 32))
    (cmp_line,) = [line for line in mlir.splitlines() if "tla.cmp" in line]
    assert "!tla.vector<32xui64>, i64" in cmp_line


@pytest.mark.parametrize(
    "threshold,op,source_type",
    (
        (tla.Int32(1), "arith.extsi", "i32"),
        (tla.UInt32(1 << 31), "arith.extui", "i32"),
        (tla.Bool(True), "arith.extsi", "i1"),
    ),
)
def test_uint64_scalar_cmp_preserves_runtime_threshold_extension(
    threshold, op, source_type
) -> None:
    tensor = _vector_tensor(shape=32, dtype=tla.UInt64)
    mlir = runtime_threshold_cmp_kernel.dump_mlir(type_args=(tensor, threshold))
    (cmp_line,) = [line for line in mlir.splitlines() if "tla.cmp" in line]
    assert "!tla.vector<32xui64>, i64" in cmp_line
    (cast_line,) = [line for line in mlir.splitlines() if op in line]
    assert cast_line.endswith(f": {source_type} to i64")


@pytest.mark.parametrize(
    "dtype,shape", [(tla.UInt8, 256), (tla.UInt16, 128), (tla.UInt32, 64)]
)
def test_cmp_accepts_unsigned_element_types(dtype, shape: int) -> None:
    tensor = _vector_tensor(shape=shape, dtype=dtype)
    mlir = cmp_kernel.dump_mlir(type_args=(tensor, tensor))
    assert mlir.count("tla.cmp") == 4


def test_cmp_accepts_static_tile_with_dynamic_tile_view() -> None:
    tensor = _vector_tensor(shape=256)
    mlir = static_vs_dynamic_tile_cmp_kernel.dump_mlir(type_args=(tensor,))

    assert mlir.count("tla.cmp") == 1
    _assert_cmp_mode(mlir, "lt")
    assert "scf.for" in mlir


def test_cmp_accepts_two_tensor_tile_views() -> None:
    tensor = _vector_tensor()
    mlir = full_tensor_vs_tile_view_cmp_kernel.dump_mlir(type_args=(tensor, tensor))

    assert mlir.count("tla.cmp") == 1
    _assert_cmp_mode(mlir, "lt")
