"""Frontend coverage for SIMT log1p and rsqrt."""

import pytest

from catlass import tla
from catlass.base_dsl import BaseDSL
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _log1p_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1):
            dst[0] = tla.math.log1p(x=src[0])
            dst[1] = tla.log1p(0.25)


@tla.kernel
def _rsqrt_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1):
            dst[0] = tla.math.rsqrt(x=src[0])
            dst[1] = tla.rsqrt(4.0)


def _tensor(dtype):
    return make_fake_tensor(dtype, (2,), (1,), addrspace=tla.AddressSpace.gm, origin_shape=(2,))


def test_simt_math_public_exports():
    assert "math" in tla.__all__
    assert tla.log1p is tla.math.log1p
    assert tla.rsqrt is tla.math.rsqrt


@pytest.mark.parametrize(("kernel", "op"), [(_log1p_kernel, "log1p"), (_rsqrt_kernel, "rsqrt")])
def test_simt_math_emits_f32_for_scalar_and_python_float(kernel, op):
    lowered = BaseDSL()._lower(
        kernel.fn,
        kind=kernel.kind,
        options=dict(kernel.options),
        type_args=(_tensor(tla.Float32), _tensor(tla.Float32)),
        location=kernel.decorator_location,
    )
    assert lowered.module.operation.verify()
    ops = [line for line in lowered.asm().splitlines() if f"tla.simt_{op}" in line]
    assert len(ops) == 2
    assert all(": f32" in line for line in ops)


@pytest.mark.parametrize(
    ("dtype", "message"),
    [
        (tla.Float16, "requires a Float32 scalar"),
        (tla.BFloat16, "requires a Float32 scalar"),
        (tla.Int32, "is float-only"),
    ],
)
def test_log1p_rejects_unsupported_dtype(dtype, message):
    with pytest.raises(tla.TlaCoreAPIError, match=message):
        _log1p_kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Float32)))


@tla.kernel
def _log1p_outside_simt(dst: tla.Tensor) -> None:
    with tla.vector():
        dst[0] = tla.math.log1p(0.25)


@tla.kernel
def _rsqrt_outside_simt(dst: tla.Tensor) -> None:
    with tla.vector():
        dst[0] = tla.math.rsqrt(4.0)


@pytest.mark.parametrize("kernel", [_log1p_outside_simt, _rsqrt_outside_simt])
def test_simt_math_requires_simt(kernel):
    with pytest.raises(tla.TlaCoreAPIError, match="only available inside") as error:
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
    assert "VectorSSA" not in str(error.value)


def test_log1p_rejects_invalid_location():
    with pytest.raises(TypeError, match="loc must be mlir.ir.Location or None"):
        tla.math.log1p(0.25, loc="bad")


def test_log1p_requires_frontend_state():
    with pytest.raises(tla.TlaIRNotExecutableError, match="only available in lowered Tla IR"):
        tla.math.log1p(0.25)


@pytest.mark.parametrize(("dtype", "ir_type"), [(tla.Float16, "f16"), (tla.BFloat16, "bf16")])
def test_rsqrt_low_precision_scalar(dtype, ir_type):
    @tla.kernel
    def low_precision(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                dst[0] = tla.math.rsqrt(src[0])

    ir = low_precision.dump_mlir(type_args=(_tensor(dtype), _tensor(dtype)))
    ops = [line for line in ir.splitlines() if "tla.simt_rsqrt" in line]
    assert len(ops) == 1
    assert f": {ir_type}" in ops[0]
