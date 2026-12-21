import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, lanes):
    return make_fake_tensor(dtype, (lanes,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(lanes,))


@tla.kernel
def _ceil(src: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simd"):
            x = src.load()
            dst.store(tla.math.ceil(x))


def test_ceil_alias_emits_same_ir():
    @tla.kernel
    def _ceil_alias(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                x = src.load()
                dst.store(tla.ceil(x))

    ub = _ub(tla.Float32, 64)
    primary = _ceil.dump_mlir(type_args=(ub, ub))
    alias = _ceil_alias.dump_mlir(type_args=(ub, ub))
    assert alias.replace("_ceil_alias", "_ceil") == primary


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
@pytest.mark.parametrize("lanes", [32, 64])
def test_ceil_emits_same_type_cast(dtype, lanes):
    ub = _ub(dtype, lanes)
    mlir = _ceil.dump_mlir(type_args=(ub, ub))
    cast = next(line for line in mlir.splitlines() if "tla.cast" in line)
    assert ", [0, 0, 2] :" in cast
    vector_type = f"!tla.vector<{lanes}x{dtype.dtype}>"
    assert cast.count(vector_type) == 2


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_ceil_forwards_mask_to_cast(dtype):
    @tla.kernel
    def masked(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                dst.store(tla.math.ceil(x=src.load(), mask=mask))

    lanes = 2048 // dtype.width
    ub = _ub(dtype, lanes)
    mlir = masked.dump_mlir(type_args=(ub, ub))
    cast = next(line for line in mlir.splitlines() if "tla.cast" in line)
    assert "[0, 0, 2] mask " in cast
    assert f"mask !tla.mask<{lanes}>" in cast


def test_ceil_rejects_mismatched_mask():
    @tla.kernel
    def mismatched(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float16)
                tla.ceil(src.load(), mask=mask)

    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: mask has 128 predicate lanes, expected 64"):
        mismatched.dump_mlir(type_args=(_ub(tla.Float32, 64),))


def test_ceil_rejects_raw_mask_pattern():
    @tla.kernel
    def invalid(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.math.ceil(src.load(), mask=tla.mask.H)

    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: invalid argument 'mask'"):
        invalid.dump_mlir(type_args=(_ub(tla.Float32, 64),))


def test_ceil_vector_rejects_integer():
    ub = _ub(tla.Int32, 64)
    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: requires f16, bf16, or f32 vector elements"):
        _ceil.dump_mlir(type_args=(ub, ub))


def test_ceil_rejects_register_pair():
    @tla.kernel
    def paired(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                x = src.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
                tla.math.ceil(x)

    with pytest.raises(tla.TlaCoreAPIError, match=r"tla\.math\.ceil: invalid argument 'x'"):
        paired.dump_mlir(type_args=(_ub(tla.Int64, 64),))
