import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype=tla.UInt32):
    return make_fake_tensor(dtype, (128,), (1,), addrspace=tla.AddressSpace.gm, origin_shape=(128,))


@tla.kernel
def _mul_hi(lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.mul_hi(lhs[tid], rhs[tid])


@tla.kernel
def _mul_hi_with_literal(src: tla.Tensor, dst: tla.Tensor, multiplier: tla.Constexpr):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.arch.mul_hi(src[tid], multiplier)


@tla.kernel
def _mul_hi_outside_simt(src: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        dst[0] = tla.arch.mul_hi(src[0], src[1])


def test_mul_hi_is_only_exported_under_arch():
    assert callable(tla.arch.mul_hi)
    assert not hasattr(tla, "mul_hi")


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32, tla.Int64, tla.UInt64])
def test_simt_mul_hi_emits_matching_type_and_signedness(dtype):
    mlir = _mul_hi.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype), _tensor(dtype)))
    op = next(line for line in mlir.splitlines() if "tla.simt_mul_hi" in line)
    assert op.endswith(f" : i{dtype.width}")
    assert ("isUnsigned" in op) == (not dtype.signed)


@pytest.mark.parametrize(
    ("dtype", "literal"), [(tla.Int32, -1), (tla.UInt32, 2**32 - 1), (tla.Int64, -(2**63)), (tla.UInt64, 2**64 - 1)]
)
def test_simt_mul_hi_accepts_explicit_typed_literal(dtype, literal):
    mlir = _mul_hi_with_literal.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype), dtype(literal)))
    assert "tla.simt_mul_hi" in mlir


@pytest.mark.parametrize(
    ("lhs", "rhs"),
    [
        (tla.UInt32, tla.Int32),
        (tla.UInt32, tla.UInt64),
        (tla.Int64, tla.UInt64),
        (tla.UInt16, tla.UInt16),
        (tla.Float32, tla.Float32),
    ],
)
def test_simt_mul_hi_rejects_mismatched_or_unsupported_types(lhs, rhs):
    with pytest.raises(tla.TlaCoreAPIError, match="two scalar operands of the same"):
        _mul_hi.dump_mlir(type_args=(_tensor(lhs), _tensor(rhs), _tensor(lhs)))


def test_simt_mul_hi_rejects_bare_literal():
    with pytest.raises(tla.TlaCoreAPIError, match="two scalar operands of the same"):
        _mul_hi_with_literal.dump_mlir(type_args=(_tensor(), _tensor(), 1))


def test_simt_mul_hi_rejects_scalar_path_outside_simt():
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.arch\.mul_hi: .*mode='simt'"):
        _mul_hi_outside_simt.dump_mlir(type_args=(_tensor(), _tensor()))
