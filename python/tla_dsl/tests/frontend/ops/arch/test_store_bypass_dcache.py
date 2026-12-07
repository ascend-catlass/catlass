import pytest

from catlass import tla


@tla.kernel
def bypass_store(
    offset: tla.Int32,
    value: tla.Numeric,
    dtype: tla.Constexpr,
    space: tla.Constexpr,
    alignment: tla.Constexpr,
) -> None:
    with tla.vector():
        ptr = tla.make_ptr(dtype, 0, mem_space=space, assumed_align=alignment)
        tla.arch.store_bypass_dcache(ptr=ptr + offset, value=value)


@pytest.mark.parametrize("width", (8, 16, 32, 64))
@pytest.mark.parametrize("signed", (True, False))
def test_bypass_store_emits_pointer_offset_and_scalar_store(width, signed):
    dtype = getattr(tla, f"{'Int' if signed else 'UInt'}{width}")
    ir = bypass_store.dump_mlir(
        type_args=(tla.Int32(0), tla.Int64(0), dtype, tla.AddressSpace.gm, width // 8)
    )
    assert "tla.ptr_add" in ir
    assert "tla.ptrtoint" in ir
    if width < 64:
        assert "arith.trunci" in ir
    store = next(line for line in ir.splitlines() if "tla.arch.store_bypass_dcache" in line)
    assert store.endswith(f": i{width}")


def test_bypass_store_zero_extends_runtime_bool_to_int32():
    ir = bypass_store.dump_mlir(
        type_args=(tla.Int32(0), tla.Bool(True), tla.Int32, tla.AddressSpace.gm, 4)
    )
    assert "arith.extui" in ir and ": i1 to i32" in ir


@tla.kernel
def bypass_store_literal(dtype: tla.Constexpr, value: tla.Constexpr) -> None:
    with tla.vector():
        ptr = tla.make_ptr(dtype, 0)
        tla.arch.store_bypass_dcache(ptr, value)


@pytest.mark.parametrize(
    "dtype,value,expected",
    (
        (tla.UInt8, 200, -56),
        (tla.UInt16, 1 << 15, -(1 << 15)),
        (tla.UInt32, 1 << 31, -(1 << 31)),
        (tla.UInt64, (1 << 64) - 1, -1),
        (tla.UInt8, -1, -1),
        (tla.UInt8, 256, 0),
    ),
)
def test_bypass_store_emits_unsigned_literal_as_signless_constant(
    dtype, value, expected
):
    ir = bypass_store_literal.dump_mlir(type_args=(dtype, value))
    lines = ir.splitlines()
    expected_constant = f"arith.constant {expected} : i{dtype.width}"
    (constant,) = [line for line in lines if expected_constant in line]
    (store,) = [line for line in lines if "tla.arch.store_bypass_dcache" in line]
    constant_name = constant.split(" = ", 1)[0].strip()
    assert store.endswith(f", {constant_name} : i{dtype.width}")
    assert "unrealized_conversion_cast" not in ir


@tla.kernel
def bypass_store_u64(value: tla.UInt8) -> None:
    with tla.cube():
        ptr = tla.make_ptr(tla.UInt64, 0, assumed_align=8)
        tla.arch.store_bypass_dcache(ptr, value)
        tla.arch.store_bypass_dcache(ptr + 1, (1 << 64) - 1)


def test_bypass_store_preserves_unsigned_bits():
    ir = bypass_store_u64.dump_mlir(type_args=(tla.UInt8(0),))
    assert "arith.extui" in ir
    assert "arith.constant -1 : i64" in ir
    assert ir.count("tla.arch.store_bypass_dcache") == 2


@pytest.mark.parametrize(
    "dtype,space,alignment,diagnostic",
    (
        (tla.Int32, tla.AddressSpace.ub, 4, "ptr must point to GM"),
        (tla.Float32, tla.AddressSpace.gm, 4, "ptr must point to an 8-"),
        (tla.UInt16, tla.AddressSpace.gm, 1, "ptr must be naturally aligned"),
        (tla.Int32, tla.AddressSpace.gm, 2, "ptr must be naturally aligned"),
        (tla.UInt64, tla.AddressSpace.gm, 4, "ptr must be naturally aligned"),
    ),
)
def test_bypass_store_rejects_invalid_pointer(dtype, space, alignment, diagnostic):
    with pytest.raises(tla.TlaCoreAPIError, match=diagnostic):
        bypass_store.dump_mlir(
            type_args=(tla.Int32(0), tla.Int64(0), dtype, space, alignment)
        )
