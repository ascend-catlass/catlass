"""Frontend validation for per-thread SIMT hyperbolic ops.

``tla.math.sinh`` / ``cosh`` / ``tanh`` are SIMT-only f32 scalar APIs. Their
top-level aliases are the same function objects and emit the same IR ops.
"""

from __future__ import annotations

import inspect

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _simt_hyperbolic_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            dst[tid] = tla.math.sinh(x) + tla.math.cosh(x) + tla.math.tanh(x)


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


def test_simt_region_emits_simt_hyperbolic_ops() -> None:
    src, dst = _tensors()
    mlir = _simt_hyperbolic_kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_sinh", "tla.simt_cosh", "tla.simt_tanh"):
        assert op_name in mlir, f"{op_name} not emitted inside a SIMT region"
    for op_name in ("math.sinh", "math.cosh", "math.tanh"):
        assert op_name not in mlir, f"{op_name} leaked into a SIMT region"


def test_simt_hyperbolic_public_signature_is_single_argument() -> None:
    # Single-argument surface: one operand plus the internal keyword-only ``loc``.
    for op_name in ("sinh", "cosh", "tanh"):
        params = list(inspect.signature(getattr(tla.math, op_name)).parameters)
        assert params == ["operand", "loc"], params


def test_simt_hyperbolic_top_level_aliases_stay_available() -> None:
    for op_name in ("sinh", "cosh", "tanh"):
        assert getattr(tla, op_name) is getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.sinh(x) + tla.cosh(x) + tla.tanh(x)

    src, dst = _tensors()
    mlir = kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_sinh", "tla.simt_cosh", "tla.simt_tanh"):
        assert op_name in mlir, f"{op_name} not emitted through the top-level alias"


def test_simt_hyperbolic_outside_region_rejected() -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            dst[0] = tla.math.sinh(src[0])

    src, dst = _tensors()
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"tla\.math\.sinh: on a scalar is only available inside a tla\.vec\.func with mode='simt'$",
    ) as excinfo:
        kernel.dump_mlir(type_args=(src, dst))
    assert "VectorSSA" not in str(excinfo.value)


@pytest.mark.parametrize("op_name", ["sinh", "cosh", "tanh"])
@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Int32, tla.Float64])
def test_simt_hyperbolic_rejects_non_f32_types(op_name, dtype) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve DSL region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                dst[0] = getattr(tla.math, op_name)(src[0])

    src, dst = _tensors(dtype)
    with pytest.raises(tla.TlaCoreAPIError, match=r"requires tla\.Float32"):
        kernel.dump_mlir(type_args=(src, dst))
