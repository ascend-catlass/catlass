from __future__ import annotations

import pytest

import catlass.tla as tla
from catlass.execution_lowering import TlaLoweringError


def _make_slots(count, dtype, *, view_size=None):
    ptr = tla.allocate(count, dtype, tla.AddressSpace.ssbuf, byte_alignment=32)
    shape = tla.make_shape(count if view_size is None else view_size)
    return tla.make_tensor(ptr, tla.make_layout(shape, tla.make_stride(1), layoutTag=tla.arch.VectorLayout))


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Bool,
        tla.Int8,
        tla.UInt8,
        tla.Int16,
        tla.UInt16,
        tla.Int32,
        tla.UInt32,
        tla.Int64,
        tla.UInt64,
        tla.Float16,
        tla.BFloat16,
        tla.Float32,
        tla.Float64,
    ],
)
def test_ssbuf_slot(dtype):
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        slot = _make_slots(1, dtype)
        with tla.vector():
            slot[tla.Int32(0)] = dtype(1)
        with tla.cube():
            slot[0] = slot[tla.Int64(0)]

    ir = kernel.dump_mlir()
    assert "ssbuf, 32>" in ir
    assert "tla.scalar_load" in ir
    assert ir.count("tla.scalar_store") == 2
    assert "arith.index_cast" not in ir


@pytest.mark.parametrize("value", [True, False])
def test_ssbuf_stores_bool_constant(value):
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        slot = _make_slots(1, tla.Bool)
        with tla.vector():
            slot[0] = value
            slot[0] = tla.Bool(value)
        with tla.cube():
            slot[0] = slot[0]

    ir = kernel.dump_mlir()
    assert f"arith.constant {str(value).lower()}" in ir
    assert ir.count("tla.scalar_store") == 3


@pytest.mark.parametrize(
    "shape,dtype,alignment,match",
    [
        ((2, 2), tla.Int32, 32, "rank-1 allocation shape"),
        (1, tla.Float8E4M3FN, 32, "unsupported SSBuf dtype"),
        (1, tla.Int32, 64, "byte_alignment=32"),
    ],
)
def test_invalid_ssbuf_allocation(shape, dtype, alignment, match):
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        tla.allocate(shape, dtype, tla.AddressSpace.ssbuf, byte_alignment=alignment)

    with pytest.raises(tla.TlaCoreAPIError, match=match):
        kernel.dump_mlir()


def test_ssbuf_capacity():
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        tla.allocate(96, tla.Int32, tla.AddressSpace.ssbuf, byte_alignment=32)
        tla.allocate(1, tla.Int32, tla.AddressSpace.ssbuf, byte_alignment=32)

    with pytest.raises(tla.TlaCoreAPIError, match="exceeds SSBUF capacity"):
        kernel.dump_mlir()


def test_ssbuf_rejects_dynamic_allocation_shape():
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel(slot_count: tla.Int32):
        tla.allocate(slot_count, tla.Int32, tla.AddressSpace.ssbuf, byte_alignment=32)

    with pytest.raises(TlaLoweringError, match="requires a static shape"):
        kernel.dump_mlir(type_args=(tla.Int32(3),))


def test_ssbuf_rejects_allocation_inside_core_region():
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        with tla.vector():
            tla.allocate(1, tla.Int32, tla.AddressSpace.ssbuf, byte_alignment=32)

    with pytest.raises(tla.TlaCoreAPIError, match="top level"):
        kernel.dump_mlir()


def test_ssbuf_dynamic_index():
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel(index: tla.Int32):
        slots = _make_slots(3, tla.Int8)
        with tla.vector():
            slots[index] = 42
        with tla.cube():
            slots[0] = slots[index]

    ir = kernel.dump_mlir(type_args=(tla.Int32(2),))
    assert "size_bytes = 96" in ir
    assert "arith.index_cast" in ir
    assert "tla.scalar_load" in ir
    assert ir.count("tla.scalar_store") == 2


@pytest.mark.parametrize("index", [-1, 3])
def test_ssbuf_rejects_out_of_bounds_constant_index(index):
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        slots = _make_slots(3, tla.Int32)
        with tla.vector():
            slots[index] = 42

    with pytest.raises(TlaLoweringError, match="out of bounds for length 3"):
        kernel.dump_mlir()


def test_ssbuf_rejects_view_larger_than_allocation():
    @tla.kernel(core_ratio=tla.arch.C1V2)
    def kernel():
        _make_slots(2, tla.Int32, view_size=3)

    with pytest.raises(tla.TlaCoreAPIError, match="SSBuf view exceeds its allocation"):
        kernel.dump_mlir()
