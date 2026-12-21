import pytest

from catlass import tla
from catlass._mlir.dialects import tla as tla_ops_gen
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype=tla.Float32):
    return make_fake_tensor(dtype, (128,), (1,), addrspace=tla.AddressSpace.gm, origin_shape=(128,))


@tla.kernel
def _ceil(src: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.ceil(src[tid])


@tla.kernel
def _ceil_literal(dst: tla.Tensor, value: tla.Constexpr):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.ceil(value)


@tla.kernel
def _ceil_outside_simt(src: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        dst[0] = tla.math.ceil(src[0])


def test_ceil_in_short_circuit_condition():
    @tla.kernel
    def guarded(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=128):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                if tid < 64 and tla.math.ceil(x) > 1.0:
                    dst[tid] = x

    mlir = guarded.dump_mlir(type_args=(_tensor(), _tensor()))
    assert "tla.simt_ceil " in mlir


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_ceil_emits_typed_simt_op(dtype):
    assert hasattr(tla_ops_gen, "simt_ceil")
    mlir = _ceil.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    assert any(f": {dtype.dtype}" in line for line in mlir.splitlines() if "tla.simt_ceil " in line)


@pytest.mark.parametrize("literal", [tla.Float32(-0.25), -0.25])
def test_ceil_accepts_f32_literal(literal):
    mlir = _ceil_literal.dump_mlir(type_args=(_tensor(), literal))
    assert any(": f32" in line for line in mlir.splitlines() if "tla.simt_ceil " in line)


@pytest.mark.parametrize("dtype", [tla.Int32, tla.Bool])
def test_ceil_rejects_other_types(dtype):
    with pytest.raises(tla.TlaCoreAPIError, match="requires a Float16, BFloat16, or Float32 scalar"):
        _ceil.dump_mlir(type_args=(_tensor(dtype), _tensor()))


@pytest.mark.parametrize("literal", [1, True])
def test_ceil_rejects_non_float_literals(literal):
    with pytest.raises(tla.TlaCoreAPIError, match="requires a Float16, BFloat16, or Float32 scalar"):
        _ceil_literal.dump_mlir(type_args=(_tensor(), literal))


def test_ceil_scalar_rejects_outside_simt():
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: .*mode='simt'"):
        _ceil_outside_simt.dump_mlir(type_args=(_tensor(), _tensor()))


def test_ceil_scalar_rejects_mask():
    @tla.kernel
    def masked(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=128):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = tla.math.ceil(src[tid], mask=tla.mask.ALL)

    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: mask is not supported"):
        masked.dump_mlir(type_args=(_tensor(), _tensor()))
