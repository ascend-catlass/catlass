from __future__ import annotations

import pytest

from catlass import _tla_type_bridge, tla
from catlass._mlir import ir
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _local_table(out: tla.Tensor, extent: tla.Int32, col: tla.Int64) -> None:
    local = tla.make_rmem_tensor((2, 4, 8), tla.Int32)
    local[1, 0, col] = 0
    for i in tla.range(0, extent):
        local[1, i, col] = i
    out[0] = local[1, 0, col]


def test_rmem_scalar_access_in_dynamic_control_flow() -> None:
    out = make_fake_tensor(tla.Int32, (1,), (1,))
    mlir = _local_table.dump_mlir(type_args=(out, tla.Int32(0), tla.Int64(0)))
    assert "tla.make_rmem_tensor" in mlir
    assert "!tla.shape<2,4,8>, !tla.stride<32,8,1>, !tla.shape<2,4,8>, RowMajor>" in mlir
    assert "!tla.coord<0,0,0>, !tla.ptr<i32, rmem, 4>" in mlir
    assert "scf.for" in mlir
    assert "tla.scalar_store" in mlir
    assert "tla.scalar_load" in mlir


@pytest.mark.parametrize("dtype", [tla.UInt8, tla.UInt16, tla.UInt32, tla.UInt64])
def test_rmem_and_gm_unsigned_scalar_ops(dtype) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, out: tla.Tensor, index: tla.Int32) -> None:
        local = tla.make_rmem_tensor(4, dtype)
        value = src[0]
        local[index] = value
        loaded = local[index]
        out[0] = loaded + loaded + loaded
        out[1] = value + value
        if loaded > dtype(1):
            out[2] = (loaded // dtype(2)) >> dtype(1)

    tensor = make_fake_tensor(dtype, (3,), (1,))
    mlir = kernel.dump_mlir(type_args=(tensor, tensor, tla.Int32(0)))
    with ir.Context() as ctx:
        _tla_type_bridge.load_tla_dialect(ctx)
        assert ir.Module.parse(mlir).operation.verify()
    assert "arith.cmpi ugt" in mlir
    assert "arith.divui" in mlir
    assert "arith.shrui" in mlir


@tla.kernel
def _nested_layout(out: tla.Tensor, i: tla.Int32) -> None:
    shape = tla.make_shape((2, 3), 4)
    layout = tla.make_layout(shape, tla.make_stride((1, 4), 16))
    left = tla.make_rmem_tensor(layout, tla.Int32)
    right = tla.make_rmem_tensor(layout, tla.Int32)
    left[(i, 1), 2] = 7
    right[(i, 1), 2] = 9
    chosen = left
    if i == 0:
        chosen = right
    out[0] = chosen[(i, 1), 2]


def test_rmem_custom_layout_can_be_selected_and_indexed() -> None:
    out = make_fake_tensor(tla.Int32, (1,), (1,))
    mlir = _nested_layout.dump_mlir(type_args=(out, tla.Int32(0)))
    assert mlir.count("tla.make_rmem_tensor") == 2
    assert "!tla.shape<(2,3),4>, !tla.stride<(1,4),16>" in mlir
    assert "!tla.coord<(0,0),0>" in mlir
    assert "scf.if" in mlir
    assert "tla.scalar_load" in mlir


@tla.kernel
def _local_flags(out: tla.Tensor) -> None:
    flags = tla.make_rmem_tensor(tla.make_shape(2), tla.Bool)
    flags[0] = True
    flags[1] = tla.Bool(False)
    if flags[0]:
        out[0] = flags[1]


def test_rmem_bool_load_remains_a_predicate() -> None:
    out = make_fake_tensor(tla.Bool, (1,), (1,))
    mlir = _local_flags.dump_mlir(type_args=(out,))
    assert "!tla.ptr<i1, rmem, 1>" in mlir
    assert mlir.count("tla.scalar_store") == 3
    assert mlir.count("tla.scalar_load") == 2
    assert "scf.if" in mlir


def test_rmem_allocation_is_kernel_only() -> None:
    with pytest.raises(tla.TlaIRNotExecutableError, match="make_rmem_tensor"):
        tla.make_rmem_tensor(4, tla.Int32)


@pytest.mark.parametrize(
    ("shape", "diagnostic"),
    [
        (0, "static positive integers"),
        ((2, -1), "static positive integers"),
        ((True,), "static positive integers"),
        ((), "non-empty tuple"),
        ((2**62,), "allocation size in bytes exceeds signed 64-bit range"),
    ],
)
def test_rmem_rejects_invalid_static_shape(shape, diagnostic) -> None:
    @tla.kernel
    def kernel() -> None:
        _ = tla.make_rmem_tensor(shape, tla.Int32)

    with pytest.raises(tla.TlaCoreAPIError, match=diagnostic):
        kernel.dump_mlir()


def test_rmem_rejects_dynamic_layout_stride() -> None:
    @tla.kernel
    def kernel(stride: tla.Int32) -> None:
        layout = tla.make_layout(tla.make_shape(2, 3), tla.make_stride(stride, 1))
        _ = tla.make_rmem_tensor(layout, tla.Int32)

    with pytest.raises(tla.TlaCoreAPIError, match="strides must be static"):
        kernel.dump_mlir(type_args=(tla.Int32(0),))


def test_rmem_rejects_layout_with_different_origin() -> None:
    @tla.kernel
    def kernel() -> None:
        layout = tla.make_layout(
            tla.make_shape(2, 3),
            tla.make_stride(3, 1),
            origin_shape=tla.make_shape(1, 3),
        )
        _ = tla.make_rmem_tensor(layout, tla.Int32)

    with pytest.raises(tla.TlaCoreAPIError, match="origin shape must equal its shape"):
        kernel.dump_mlir()


def test_rmem_rejects_packed_dtype() -> None:
    @tla.kernel
    def kernel() -> None:
        _ = tla.make_rmem_tensor(4, tla.Int4x2)

    with pytest.raises(tla.TlaCoreAPIError, match="supported scalar Numeric element type"):
        kernel.dump_mlir()


@pytest.mark.parametrize(
    ("indices", "diagnostic"),
    [
        ((0, 0, 0), "index grouping must match"),
        (((2, 0), 0), "index 2 is out of bounds for length 2"),
        (((0, None), 0), "expected index"),
    ],
)
def test_rmem_rejects_invalid_indices(indices, diagnostic) -> None:
    @tla.kernel
    def kernel() -> None:
        local = tla.make_rmem_tensor(((2, 3), 4), tla.Int32)
        local[indices] = 1

    with pytest.raises((tla.TlaCoreAPIError, TlaLoweringError), match=diagnostic):
        kernel.dump_mlir()


def test_rmem_tensor_address_is_private() -> None:
    @tla.kernel
    def kernel() -> None:
        local = tla.make_rmem_tensor(4, tla.Int32)
        _ = local.ptr

    with pytest.raises(tla.TlaCoreAPIError, match="rmem tensors support only scalar element access"):
        kernel.dump_mlir()
