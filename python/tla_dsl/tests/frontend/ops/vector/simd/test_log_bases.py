"""Dispatch, result types, and validation for base-2 and base-10 logarithms."""

import pytest

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor


def _tensor(dtype, space):
    return make_fake_tensor(dtype, (64,), (1,), addrspace=space, origin_shape=(64,), layout_tag=tla.arch.RowMajor)


@tla.kernel
def _simd(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            value = src.load()
            mask = tla.create_mask(pattern=tla.mask.H, dtype=src.element_type)
            dst.store(tla.math.log2(operand=value, mask=mask))
            dst.store(tla.math.log10(value, mode=tla.params.LogAlgo.SUBNORMAL))


@tla.kernel
def _simd_alias(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            value = src.load()
            mask = tla.create_mask(pattern=tla.mask.H, dtype=src.element_type)
            dst.store(tla.log2(operand=value, mask=mask))
            dst.store(tla.log10(value, mode=tla.params.LogAlgo.SUBNORMAL))


@tla.kernel
def _simt(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            value = src[tid]
            dst[tid] = tla.math.log10(tla.math.log2(value))


@tla.kernel
def _simt_alias(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            value = src[tid]
            dst[tid] = tla.log10(tla.log2(value))


@tla.kernel
def _simt_invalid_mode(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.log10(src[tid], mode=tla.params.LogAlgo.SUBNORMAL)


@pytest.mark.parametrize("dtype", [tla.Float16, tla.Float32])
def test_log_bases_simd(dtype):
    tensor = _tensor(dtype, tla.AddressSpace.ub)
    ir = _simd.dump_mlir(type_args=(tensor, tensor))
    alias_ir = _simd_alias.dump_mlir(type_args=(tensor, tensor))
    assert alias_ir.replace("_simd_alias", "_simd") == ir
    assert "tla.log2" in ir
    assert "tla.log10" in ir
    assert "#tla.log_algo<subnormal>" in ir


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Float32])
def test_log_bases_simt(dtype):
    tensor = _tensor(dtype, tla.AddressSpace.gm)
    ir = _simt.dump_mlir(type_args=(tensor, tensor))
    alias_ir = _simt_alias.dump_mlir(type_args=(tensor, tensor))
    assert alias_ir.replace("_simt_alias", "_simt") == ir
    assert "tla.simt_log2" in ir
    assert "tla.simt_log10" in ir


@pytest.mark.parametrize("operation", [tla.math.log2, tla.math.log10])
def test_log_bases_reject_bf16_vector(operation):
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                dst.store(operation(src.load()))

    tensor = _tensor(tla.BFloat16, tla.AddressSpace.ub)
    with pytest.raises(tla.TlaCoreAPIError, match="requires f16 or f32 element type"):
        kernel.dump_mlir(type_args=(tensor, tensor))


def test_log_bases_reject_scalar_subnormal_mode():
    tensor = _tensor(tla.Float32, tla.AddressSpace.gm)
    with pytest.raises(tla.TlaCoreAPIError, match="only supported for the SIMD vector form"):
        _simt_invalid_mode.dump_mlir(type_args=(tensor, tensor))
