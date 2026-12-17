"""Frontend validation for per-thread SIMT trigonometric ops.

``tla.math.sin`` / ``cos`` / ``tan`` are SIMT-only scalar APIs; ``tan`` accepts
only Float32, while ``sin`` and ``cos`` also accept Float16 and BFloat16.
"""

from __future__ import annotations

import inspect

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _simt_trig_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            dst[tid] = tla.math.sin(x) + tla.math.cos(x) + tla.math.tan(x)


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


def test_simt_region_emits_simt_trig_ops() -> None:
    src, dst = _tensors()
    mlir = _simt_trig_kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_sin", "tla.simt_cos", "tla.simt_tan"):
        assert op_name in mlir, f"{op_name} not emitted inside a SIMT region"
    for op_name in ("math.sin", "math.cos", "math.tan"):
        assert op_name not in mlir, f"{op_name} leaked into a SIMT region"


def test_simt_trig_public_signature_is_single_argument() -> None:
    # Single-argument surface: one operand plus the internal keyword-only ``loc``.
    for op_name in ("sin", "cos", "tan"):
        params = list(inspect.signature(getattr(tla.math, op_name)).parameters)
        assert params == ["operand", "loc"], params


def test_simt_trig_top_level_aliases_stay_available() -> None:
    for op_name in ("sin", "cos", "tan"):
        assert getattr(tla, op_name) is getattr(tla.math, op_name)

    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                x = src[tid]
                dst[tid] = tla.sin(x) + tla.cos(x) + tla.tan(x)

    src, dst = _tensors()
    mlir = kernel.dump_mlir(type_args=(src, dst))
    for op_name in ("tla.simt_sin", "tla.simt_cos", "tla.simt_tan"):
        assert op_name in mlir, f"{op_name} not emitted through the top-level alias"


@pytest.mark.parametrize("op_name", ["sin", "cos"])
@pytest.mark.parametrize(("dtype", "mlir_type"), [(tla.Float16, "f16"), (tla.BFloat16, "bf16")])
def test_simt_trig_low_precision_types(op_name, dtype, mlir_type) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve DSL region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = getattr(tla.math, op_name)(src[tid])

    src, dst = _tensors(dtype)
    mlir = kernel.dump_mlir(type_args=(src, dst))
    assert any(
        f"tla.simt_{op_name} " in line and line.rstrip().endswith(f": {mlir_type}")
        for line in mlir.splitlines()
    ), mlir


def test_simt_trig_outside_region_rejected() -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            dst[0] = tla.math.sin(src[0])

    src, dst = _tensors()
    with pytest.raises(
        tla.TlaCoreAPIError,
        match=r"tla\.math\.sin: on a scalar is only available inside a tla\.vec\.func with mode='simt'$",
    ) as excinfo:
        kernel.dump_mlir(type_args=(src, dst))
    assert "VectorSSA" not in str(excinfo.value)


@pytest.mark.parametrize("op_name", ["sin", "cos"])
@pytest.mark.parametrize("dtype", [tla.Int32, tla.Float64])
def test_simt_trig_rejects_unsupported_types(op_name, dtype) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve DSL region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                dst[0] = getattr(tla.math, op_name)(src[0])

    src, dst = _tensors(dtype)
    with pytest.raises(
        tla.TlaCoreAPIError,
        match="requires tla.Float16, tla.BFloat16, or tla.Float32",
    ):
        kernel.dump_mlir(type_args=(src, dst))


@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16, tla.Int32, tla.Float64])
def test_simt_trig_tan_rejects_non_f32_types(dtype) -> None:
    @tla.kernel
    def kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117 - preserve DSL region nesting
            with tla.vec.func(mode="simt", thread_block_dim=32):
                dst[0] = tla.math.tan(src[0])

    src, dst = _tensors(dtype)
    with pytest.raises(tla.TlaCoreAPIError, match=r"requires tla\.Float32"):
        kernel.dump_mlir(type_args=(src, dst))
