"""Frontend validation for per-thread SIMT inverse trigonometric ops.

``tla.math.asin`` / ``acos`` / ``atan`` are SIMT-only scalar APIs that accept
only Float32.
"""

from __future__ import annotations

import inspect

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _simt_inverse_trig_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            dst[tid] = tla.math.asin(x) + tla.math.acos(x) + tla.math.atan(x)


def _tensors(dtype=tla.Float32):
    def _fake():
        return make_fake_tensor(
            dtype,
            (64,),
            (1,),
            addrspace=tla.AddressSpace.gm,
            origin_shape=(64,),
        )

    return _fake(), _fake()


def test_simt_region_emits_simt_inverse_trig_ops() -> None:
    src, dst = _tensors()
    mlir = _simt_inverse_trig_kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_asin", "tla.simt_acos", "tla.simt_atan"):
        assert op_name in mlir, f"{op_name} not emitted inside a SIMT region"
    for op_name in ("math.asin", "math.acos", "math.atan"):
        assert op_name not in mlir, f"{op_name} leaked into a SIMT region"


def test_simt_inverse_trig_public_signature_is_single_argument() -> None:
    # Single-argument surface: one operand plus the internal keyword-only ``loc``.
    for op_name in ("asin", "acos", "atan"):
        params = list(inspect.signature(getattr(tla.math, op_name)).parameters)
        assert params == ["operand", "loc"], params


def test_simt_inverse_trig_top_level_aliases_stay_available() -> None:
    for op_name in ("asin", "acos", "atan"):
        assert getattr(tla, op_name) is getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.asin(x) + tla.acos(x) + tla.atan(x)

    src, dst = _tensors()
    mlir = kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_asin", "tla.simt_acos", "tla.simt_atan"):
        assert op_name in mlir, f"{op_name} not emitted through the top-level alias"


def test_simt_inverse_trig_outside_region_rejected() -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            dst[0] = tla.math.asin(src[0])

    src, dst = _tensors()
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"tla\.math\.asin: on a scalar is only available inside a tla\.vec\.func with mode='simt'$",
    ) as excinfo:
        kernel.dump_mlir(type_args=(src, dst))
    assert "VectorSSA" not in str(excinfo.value)


@pytest.mark.parametrize("op_name", ["asin", "acos", "atan"])
@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Int32, tla.Float64])
def test_simt_inverse_trig_rejects_non_f32_types(op_name, dtype) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve DSL region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                dst[0] = getattr(tla.math, op_name)(src[0])

    src, dst = _tensors(dtype)
    with pytest.raises(tla.TlaCoreAPIError, match=r"requires tla\.Float32"):
        kernel.dump_mlir(type_args=(src, dst))
