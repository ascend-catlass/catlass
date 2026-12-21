from __future__ import annotations

from catlass.execution_lowering import UnsupportedExecutionLowering
from catlass.tla.runtime import make_fake_tensor


import pytest

import catlass.tla as tla
import catlass.runtime as runtime_mod  # noqa: F401


def _ub_tensor(dtype: type[tla.Numeric] = tla.Float32) -> tla.Tensor:
    return make_fake_tensor(
        dtype,
        (64,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(64,),
        layout_tag=tla.arch.RowMajor,
    )


@tla.kernel
def gather_vector_kernel(src: tla.Tensor, idx_mem: tla.Tensor, dst: tla.Tensor) -> None:
    """Kernel exercising tla.gather: per-lane indexed load from a UB tile."""
    src_tile = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
    idx_tile = tla.tile_view(idx_mem, tla.make_shape(64), tla.make_coord(0))
    dst_tile = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            indices = idx_tile.load()
            gathered = tla.gather(src_tile, indices)
            dst_tile.store(gathered)


@tla.kernel
def gather_i64_vector_kernel(
    src: tla.Tensor, idx_mem: tla.Tensor, dst: tla.Tensor
) -> None:
    """Kernel used to reach gather validation with the 32-lane i64 capacity."""
    src_tile = tla.tile_view(src, tla.make_shape(32), tla.make_coord(0))
    idx_tile = tla.tile_view(idx_mem, tla.make_shape(32), tla.make_coord(0))
    dst_tile = tla.tile_view(dst, tla.make_shape(32), tla.make_coord(0))
    with tla.vector():
        with tla.vec.func(mode="simd"):
            indices = idx_tile.load()
            dst_tile.store(tla.gather(src_tile, indices))


def test_gather_op_emits_mlir() -> None:
    """tla.gather produces expected MLIR with proper operands and region nesting."""
    src = _ub_tensor()
    idx_mem = _ub_tensor(tla.Int32)
    dst = _ub_tensor()
    mlir = gather_vector_kernel.dump_mlir(type_args=(src, idx_mem, dst))

    assert "tla.gather" in mlir
    assert "tla.store" in mlir
    assert "tla.vector" in mlir
    assert mlir.index("tla.vector") < mlir.index("tla.gather")
    gather_lines = [line for line in mlir.splitlines() if "tla.gather" in line]
    assert len(gather_lines) == 1


@pytest.mark.parametrize("index_dtype", [tla.Int16, tla.Int64])
def test_gather_rejects_non_i32_indices(index_dtype: type[tla.Numeric]) -> None:
    """tla.gather accepts only i32 index vectors."""
    kernel = (
        gather_vector_kernel if index_dtype is tla.Int16 else gather_i64_vector_kernel
    )
    lanes = 64 if index_dtype is tla.Int16 else 32
    with pytest.raises(tla.TlaCoreAPIError, match="gather indices must be i32"):
        kernel.dump_mlir(
            type_args=(
                _ub_tensor(),
                make_fake_tensor(
                    index_dtype,
                    (lanes,),
                    (1,),
                    addrspace=tla.AddressSpace.ub,
                    origin_shape=(lanes,),
                    layout_tag=tla.arch.RowMajor,
                ),
                _ub_tensor(),
            )
        )


def test_gather_rejects_non_ub_src() -> None:
    """tla.gather raises when the source tile is not in ub address space."""

    @tla.kernel
    def bad_src(l0c_mem: tla.Tensor, idx_mem: tla.Tensor, dst: tla.Tensor) -> None:
        src_tile = tla.tile_view(l0c_mem, tla.make_shape(64), tla.make_coord(0))
        idx_tile = tla.tile_view(idx_mem, tla.make_shape(64), tla.make_coord(0))
        dst_tile = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
        with tla.vector():
            with tla.vec.func(mode="simd"):
                indices = idx_tile.load()
                dst_tile.store(tla.gather(src_tile, indices))

    l0c_mem = make_fake_tensor(
        tla.Float32,
        (64,),
        (1,),
        origin_shape=(64,),
        layout_tag=tla.arch.RowMajor,
    )
    idx_mem = _ub_tensor(tla.Int32)
    dst = _ub_tensor()

    with pytest.raises(
        tla.TlaCoreAPIError, match="invalid argument 'x'.*expected addrspace ub"
    ):
        bad_src.dump_mlir(type_args=(l0c_mem, idx_mem, dst))


@tla.kernel
def gather_u16_offsets(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            offsets = tla.arange(base=0, dtype=tla.Int16).bitcast(tla.UInt16)
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
            dst.store(tla.gather(src, offsets, mask=mask), mask=mask)


@pytest.mark.parametrize("source_dtype", [tla.UInt8, tla.UInt16])
def test_gather_u16_offsets(source_dtype: type[tla.Numeric]) -> None:
    def tensor(dtype):
        return make_fake_tensor(
            dtype, (128,), (1,), addrspace=tla.AddressSpace.ub,
            origin_shape=(128,), layout_tag=tla.arch.RowMajor,
        )

    ir = gather_u16_offsets.dump_mlir(type_args=(tensor(source_dtype), tensor(tla.UInt16)))
    gather = next(line for line in ir.splitlines() if " = tla.gather " in line)
    assert gather.endswith("-> !tla.vector<128xui16>")


def test_gather_u16_rejects_short_indices() -> None:
    src = _ub_tensor(tla.UInt8)
    indices = _ub_tensor(tla.UInt16)
    dst = _ub_tensor(tla.UInt16)

    with pytest.raises(tla.TlaCoreAPIError, match="exactly 128 valid index lanes, got 64"):
        gather_vector_kernel.dump_mlir(type_args=(src, indices, dst))


def _tensor(dtype, count):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub,
        origin_shape=(count,), layout_tag=tla.arch.RowMajor,
    )


@pytest.mark.parametrize("dtype, capacity", [(tla.UInt8, 256), (tla.UInt16, 128)])
def test_gather_u16_offsets_preserve_source_capacity(dtype, capacity):
    dst = _tensor(tla.UInt16, 128)
    ir = gather_u16_offsets.dump_mlir(type_args=(_tensor(dtype, capacity), dst))
    gather = next(line for line in ir.splitlines() if " = tla.gather " in line)
    assert gather.endswith("-> !tla.vector<128xui16>")

    with pytest.raises(UnsupportedExecutionLowering, match=f"valid_lanes must be <= {capacity}"):
        gather_u16_offsets.dump_mlir(type_args=(_tensor(dtype, capacity + 1), dst))


@tla.kernel
def gather_blocks(src: tla.Tensor, offsets: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.VL4, dtype=tla.UInt32)
            dst.store(tla.gather(x=src, y=offsets.load(), mode=tla.GatherMode.BLOCK, mask=mask))


@pytest.mark.parametrize(
    "dtype, token, lanes",
    [
        (tla.Int8, "i8", 256), (tla.UInt8, "ui8", 256),
        (tla.Int16, "i16", 128), (tla.UInt16, "ui16", 128),
        (tla.Float16, "f16", 128), (tla.BFloat16, "bf16", 128),
        (tla.Int32, "i32", 64), (tla.UInt32, "ui32", 64),
        (tla.Float32, "f32", 64), (tla.Int64, "i64", 32), (tla.UInt64, "ui64", 32),
    ],
)
def test_gather_block_returns_one_register(dtype, token, lanes):
    ir = gather_blocks.dump_mlir(
        type_args=(_tensor(dtype, 2 * lanes), _tensor(tla.UInt32, 8), _tensor(dtype, lanes))
    )
    line = next(line for line in ir.splitlines() if " = tla.gather " in line)
    assert "{block}" in line
    assert f"!tla.vector<8xui32> mask !tla.mask<64> -> !tla.vector<{lanes}x{token}>" in line


def test_gather_block_rejects_single_batch_view():
    @tla.kernel
    def invalid():
        ptr = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        src = tla.make_tensor(ptr, tla.make_layout(tla.make_shape(4, 8, 8), tla.make_stride(64, 8, 1)))
        view = tla.get_tile(src, tla.make_coord(1, 0, 0), tla.make_shape(1, 8, 8))
        with tla.vector():
            with tla.vec.func(mode="simd"):
                offsets = (tla.arange(0, dtype=tla.Int32) * 32).bitcast(tla.UInt32)
                tla.gather(view, offsets, mode=tla.GatherMode.BLOCK)

    with pytest.raises(tla.TlaCoreAPIError, match="block gather does not support batched source views"):
        invalid.dump_mlir(type_args=())


def _gather_block_matrix(layout):
    @tla.kernel
    def kernel():
        ptr = tla.allocate(1024, tla.Float16, tla.AddressSpace.ub, 256)
        src = tla.make_tensor(ptr, tla.make_layout_with_tag((32, 32), tla.Float16, layout))
        with tla.vector():
            with tla.vec.func(mode="simd"):
                offsets = (tla.arange(0, dtype=tla.Int32) * 32).bitcast(tla.UInt32)
                tla.gather(src, offsets, mode=tla.GatherMode.BLOCK)

    return kernel


def _gather_x2_kernel(index_length, data_dtype, mask_length=tla.arch.VLx2):
    @tla.kernel
    def kernel(src: tla.Tensor, idx: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117
            with tla.vec.func(mode="simd"):
                indices = idx.load(tla.params.NormalLoadParams(length=index_length))
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=data_dtype, length=mask_length)
                result = tla.gather(src, indices, mask=mask, length=tla.arch.VLx2)
                dst.store(result, mask=mask)

    return kernel


@pytest.mark.parametrize("layout", [tla.arch.RowMajor, tla.arch.ColumnMajor, tla.arch.zN, tla.arch.zNUnAlign])
def test_gather_block_accepts_matrix_layout(layout):
    assert "tla.gather " in _gather_block_matrix(layout).dump_mlir(type_args=())


def test_gather_block_accepts_vector_layout():
    src = make_fake_tensor(
        tla.Float32, (64,), (1,), addrspace=tla.AddressSpace.ub,
        origin_shape=(64,), layout_tag=tla.arch.VectorLayout,
    )
    ir = gather_blocks.dump_mlir(type_args=(src, _tensor(tla.UInt32, 8), _ub_tensor()))
    assert "tla.gather " in ir


@pytest.mark.parametrize("layout", [tla.arch.nZ, tla.arch.L0Clayout])
def test_gather_block_rejects_unsupported_layout(layout):
    with pytest.raises(tla.TlaCoreAPIError, match="block gather does not support source layout"):
        _gather_block_matrix(layout).dump_mlir(type_args=())


@pytest.mark.parametrize("dtype, count", [(tla.Int32, 64), (tla.UInt16, 128), (tla.UInt32, 7)])
def test_gather_block_rejects_invalid_offsets(dtype, count):
    with pytest.raises(tla.TlaCoreAPIError, match="at least 8 valid u32 byte offsets"):
        gather_blocks.dump_mlir(type_args=(_ub_tensor(), _tensor(dtype, count), _ub_tensor()))


def test_gather_block_rejects_dynamic_offset_count():
    offsets = _tensor(tla.UInt32, 64).mark_layout_dynamic()
    with pytest.raises(tla.TlaCoreAPIError, match="statically known number of valid u32 byte offsets"):
        gather_blocks.dump_mlir(type_args=(_ub_tensor(), offsets, _ub_tensor()))


def test_gather_block_rejects_register_source():
    @tla.kernel
    def invalid(src: tla.Tensor, offsets: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.gather(src.load(), offsets.load(), mode=tla.GatherMode.BLOCK)

    with pytest.raises(tla.TlaCoreAPIError, match="tensor|Tensor"):
        invalid.dump_mlir(type_args=(_ub_tensor(), _ub_tensor(tla.UInt32)))


def test_gather_block_rejects_element_mask():
    @tla.kernel
    def invalid(src: tla.Tensor, offsets: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float16)
                tla.gather(src, offsets.load(), mode=tla.GatherMode.BLOCK, mask=mask)

    with pytest.raises(tla.TlaCoreAPIError, match="expected 64"):
        invalid.dump_mlir(type_args=(_ub_tensor(tla.Float16), _ub_tensor(tla.UInt32)))


def test_gather_mode_requires_enum():
    @tla.kernel
    def invalid(src: tla.Tensor, index: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.gather(src, index.load(), mode="block")

    with pytest.raises(tla.TlaCoreAPIError, match="expected GatherMode"):
        invalid.dump_mlir(type_args=(_ub_tensor(), _ub_tensor(tla.UInt32)))


def test_gather_element_preserves_default_and_keywords():
    @tla.kernel
    def elements(src: tla.Tensor, index: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                idx = index.load()
                tla.gather(src, idx)
                tla.gather(x=src, y=idx, mode=tla.GatherMode.ELEMENT)
                tla.gather(src.load(), idx, mode=tla.GatherMode.ELEMENT)

    ir = elements.dump_mlir(type_args=(_ub_tensor(), _ub_tensor(tla.Int32)))
    calls = [line.split(" = ")[-1] for line in ir.splitlines() if " = tla.gather " in line]
    assert len(calls) == 3
    assert calls[0] == calls[1]
    assert all("block" not in line for line in calls)


def test_gather_block_rejects_bool_source():
    with pytest.raises(tla.TlaCoreAPIError, match="Bool VectorSSA is move-only"):
        gather_blocks.dump_mlir(type_args=(_ub_tensor(tla.Bool), _ub_tensor(tla.UInt32), _ub_tensor()))


def test_gather_block_rejects_non_ub_source():
    gm = make_fake_tensor(tla.Float32, (128,), (1,), layout_tag=tla.arch.RowMajor)
    with pytest.raises(tla.TlaCoreAPIError, match="expected addrspace ub"):
        gather_blocks.dump_mlir(type_args=(gm, _ub_tensor(tla.UInt32), _ub_tensor()))


def test_gather_block_requires_explicit_mode_for_u32_offsets():
    with pytest.raises(tla.TlaCoreAPIError, match="gather indices must be i32"):
        gather_vector_kernel.dump_mlir(type_args=(_ub_tensor(), _ub_tensor(tla.UInt32), _ub_tensor()))


@pytest.mark.parametrize(
    ("dtype", "element", "index_dtype", "length"),
    [(tla.Int64, "i64", tla.UInt32, None), (tla.UInt64, "ui64", tla.UInt64, tla.arch.VLx2)],
)
def test_gather_x2(compiler_tlair, dtype, element, index_dtype, length) -> None:
    ir = compiler_tlair(
        _gather_x2_kernel(length, dtype),
        type_args=(_ub_tensor(dtype), _ub_tensor(index_dtype), _ub_tensor(dtype)),
    )
    assert f"!tla.vector_x2<{element}>" in ir
    assert '"tla.gather"' in ir


def test_gather_x2_rejects_single_vl_mask(compiler_tlair) -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="requires a 64-lane MaskSSA"):
        compiler_tlair(
            _gather_x2_kernel(None, tla.Int64, mask_length=None),
            type_args=(_ub_tensor(tla.Int64), _ub_tensor(tla.UInt32), _ub_tensor(tla.Int64)),
        )


def test_gather_x2_rejects_partial_single_vl_indices(compiler_tlair) -> None:
    idx = make_fake_tensor(
        tla.UInt32,
        (32,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(32,),
        layout_tag=tla.arch.RowMajor,
    )
    with pytest.raises(tla.TlaCoreAPIError, match="indices must be a full UInt32 register"):
        compiler_tlair(
            _gather_x2_kernel(None, tla.Int64),
            type_args=(_ub_tensor(tla.Int64), idx, _ub_tensor(tla.Int64)),
        )
