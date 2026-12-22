import pytest

from catlass import tla
from catlass.base_dsl import BaseDSL
from catlass.compiler_bridge import lower_tlair_module_to_mlir
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _query(src: tla.Tensor, out: tla.Tensor) -> None:
    with tla.vector():
        out[0] = tla.arch.bfind(src[0])


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32, tla.Int64, tla.UInt64])
def test_bfind_preserves_input_width_and_signedness(dtype):
    src = make_fake_tensor(dtype, (8,), (1,))
    out = make_fake_tensor(tla.UInt32, (8,), (1,))
    ir = _query.dump_mlir(type_args=(src, out))
    query = next(line for line in ir.splitlines() if "tla.scalar_bfind" in line)
    assert f"is_unsigned = {str(not dtype.signed).lower()}" in query
    assert f": i{dtype.width} -> i32" in query


@tla.kernel
def _runtime(out: tla.Tensor, a: tla.Int32, b: tla.UInt32, c: tla.Int64, d: tla.UInt64) -> None:
    with tla.cube():
        out[0] = tla.arch.bfind(a)
        out[1] = tla.arch.bfind(b)
        out[2] = tla.arch.bfind(c)
        out[3] = tla.arch.bfind(d)
        out[4] = tla.arch.bfind(tla.UInt64(0xFFFFFFFFFFFFFFFF))
        out[5] = tla.arch.bfind(tla.arch.bfind(tla.Int32(-1)))


def test_runtime_arguments_literals_and_unsigned_result():
    out = make_fake_tensor(tla.UInt32, (8,), (1,))
    args = out, tla.Int32(-1), tla.UInt32(1), tla.Int64(-2), tla.UInt64(0)
    ir = _runtime.dump_mlir(type_args=args)
    queries = [line for line in ir.splitlines() if "tla.scalar_bfind" in line]
    assert len(queries) == 7
    assert ["is_unsigned = true" in line for line in queries] == [False, True, False, True, True, False, True]
    assert "arith.constant -1 : i64" in ir


@tla.kernel
def _lookup(bits: tla.Tensor, table: tla.Tensor, out: tla.Tensor) -> None:
    with tla.vector():
        pos = tla.arch.bfind(bits[0])
        if pos != tla.UInt32(0xFFFFFFFF):
            out[0] = table[pos.to(tla.Int32)]


@tla.kernel
def _highest_bit_mask(bits: tla.Tensor, out: tla.Tensor) -> None:
    with tla.vector():
        pos = tla.arch.bfind(bits[0])
        if pos != tla.UInt32(0xFFFFFFFF):
            out[0] = tla.UInt64(1) << pos.to(tla.UInt64)


@pytest.mark.parametrize(
    "kernel, dtypes",
    [
        (_lookup, (tla.UInt64, tla.Int32, tla.Int32)),
        (_highest_bit_mask, (tla.UInt64, tla.UInt64)),
    ],
)
def test_bfind_result_lowers_as_index_or_shift_amount(kernel, dtypes):
    args = tuple(make_fake_tensor(dtype, (64,), (1,)) for dtype in dtypes)
    lowered = BaseDSL()._lower(
        kernel.fn,
        kind=kernel.kind,
        options=dict(kernel.options),
        type_args=args,
        location=kernel.decorator_location,
    )
    assert lowered.module.operation.verify()
    assert "memref.store" in lower_tlair_module_to_mlir(lowered.module).lowered_mlir


@pytest.mark.parametrize("dtype", [tla.Bool, tla.Int8, tla.UInt16, tla.Float32])
def test_rejects_unsupported_types(dtype):
    src = make_fake_tensor(dtype, (8,), (1,))
    out = make_fake_tensor(tla.UInt32, (8,), (1,))
    with pytest.raises(tla.TlaCoreAPIError, match="Int32, UInt32, Int64 or UInt64"):
        _query.dump_mlir(type_args=(src, out))


@tla.kernel
def _outside_core(out: tla.Tensor) -> None:
    out[0] = tla.arch.bfind(tla.Int32(1))


@tla.kernel
def _inside_vec_func(out: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            out[0] = tla.arch.bfind(tla.Int32(1))


def test_requires_scalar_region():
    out = make_fake_tensor(tla.UInt32, (8,), (1,))
    with pytest.raises(tla.TlaCoreAPIError, match="must be nested inside"):
        _outside_core.dump_mlir(type_args=(out,))
    with pytest.raises(tla.TlaCoreAPIError, match="outside tla.vec.func"):
        _inside_vec_func.dump_mlir(type_args=(out,))
