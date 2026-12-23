"""Frontend API for the SIMT atomic bitwise OR.

``tla.arch.atomic_or(ptr, value)`` is SIMT-only and lowers to
``tla.simt_atomic_or``; the lowering itself is covered by the lit test
``lit/vector/simt/simt-atomic-or-lowering.mlir`` and the verifier rules by
``lit/vector/simt/simt-atomic-or-diagnostics.mlir``.
"""

from __future__ import annotations

import inspect
import pathlib
import subprocess
import tempfile

import pytest

from catlass._mlir.dialects import tla as tla_ops_gen
from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _run_tla_compile(mlir_text: str, pass_name: str) -> str:
    """Run the native pipeline and return the IR printed after `pass_name`."""
    repo_root = pathlib.Path(__file__).resolve().parents[5]
    tla_compile = repo_root / "csrc" / "mlir" / "build" / "tools" / "tla-compile" / "TlaCompile"
    if not tla_compile.exists():
        raise AssertionError("TlaCompile binary not found. Build csrc/mlir first.")
    with tempfile.TemporaryDirectory() as tmpdir:
        source = pathlib.Path(tmpdir) / "kernel.mlir"
        output = pathlib.Path(tmpdir) / "kernel.out"
        source.write_text(mlir_text)
        result = subprocess.run(
            [str(tla_compile), str(source), "-o", str(output), f"--mlir-print-ir-after={pass_name}"],
            check=False,
            capture_output=True,
            text=True,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def _tensor(dtype, *, addrspace=tla.AddressSpace.gm, shape=(64,)):
    stride = tuple(shape[index + 1] for index in range(len(shape) - 1)) + (1,)
    return make_fake_tensor(
        dtype,
        shape,
        stride,
        addrspace=addrspace,
        origin_shape=shape,
        layout_tag=tla.arch.RowMajor,
    )


def test_generated_binding_exists_for_atomic_or() -> None:
    assert hasattr(tla_ops_gen, "simt_atomic_or")
    assert hasattr(tla.arch, "atomic_or")
    # The public entry is single: no top-level alias and no simt-specific name.
    assert not hasattr(tla, "atomic_or")
    assert not hasattr(tla.arch, "simt_atomic_or")


def test_atomic_or_signature() -> None:
    sig = inspect.signature(tla.arch.atomic_or)
    assert list(sig.parameters) == ["ptr", "value", "loc"]
    assert sig.parameters["loc"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    ("dtype", "addrspace"),
    [
        (tla.Int32, tla.AddressSpace.gm),
        (tla.UInt32, tla.AddressSpace.gm),
        (tla.Int32, tla.AddressSpace.ub),
        (tla.UInt32, tla.AddressSpace.ub),
        (tla.Int64, tla.AddressSpace.gm),
        (tla.UInt64, tla.AddressSpace.gm),
    ],
)
def test_atomic_or_emits_simt_atomic_or(dtype, addrspace) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_or(dst.ptr + tid, dtype(1))

    ir = kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=addrspace),))
    assert "tla.simt_atomic_or" in ir
    assert "tla.simt_store" not in ir
    # The address is built inside the region from the tensor's backing pointer.
    assert "tla.tensor_ptr" in ir
    assert "tla.ptr_add" in ir


def test_atomic_or_accepts_constant_element_offset() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr + 3, 1)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32, shape=(8, 8)),))
    assert "tla.simt_atomic_or" in ir
    assert "arith.constant 3 : index" in ir


def test_atomic_or_accepts_python_literal() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, 5)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert "tla.simt_atomic_or" in ir
    assert "arith.constant 5 : i32" in ir


def test_atomic_or_accepts_non_tensor_pointer() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                p = tla.arch.get_dyn_ub(tla.Int32)
                tla.arch.atomic_or(p + 4, tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert "tla.dynamic_ub_base" in ir
    assert "tla.simt_atomic_or" in ir


def test_atomic_or_outside_simt_is_rejected() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_or(dst.ptr, 1)

    with pytest.raises(Exception, match="SIMD/scalar form of atomic_or is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


def test_atomic_or_in_simd_region_is_rejected() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.arch.atomic_or(dst.ptr, 1)

    with pytest.raises(Exception, match="SIMD/scalar form of atomic_or is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


def test_atomic_or_at_kernel_top_level_is_rejected() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        tla.arch.atomic_or(dst.ptr, 1)

    with pytest.raises(Exception, match="SIMD/scalar form of atomic_or is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


def test_atomic_or_rejects_pointer_built_outside_region() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(p, 1)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_or_rejects_tensor_argument() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst, 1)

    with pytest.raises(Exception, match="expected pointer"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Int8,
        tla.Int16,
        tla.UInt8,
        tla.Float32,
        tla.Float16,
        tla.BFloat16,
    ],
)
def test_atomic_or_rejects_unsupported_element_type(dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, dtype(1))

    with pytest.raises(Exception, match="unsupported pointee type"):
        kernel.dump_mlir(type_args=(_tensor(dtype),))


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
def test_atomic_or_rejects_64bit_on_ub(dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, dtype(1))

    with pytest.raises(Exception, match="only supported on gm"):
        kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=tla.AddressSpace.ub),))


def test_atomic_or_rejects_implicit_type_conversion() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, src[0])

    with pytest.raises(Exception, match="cast explicitly"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(tla.Float32)))


def test_atomic_or_returns_previous_value() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = tla.arch.atomic_or(dst.ptr, tla.Int32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(tla.Int64)))
    assert "tla.simt_atomic_or" in ir
    assert "arith.constant 3 : i32" in ir
    # The previous value rides the op result and the store consumes it.
    assert "tla.simt_store" in ir


def test_atomic_or_returns_unsigned_previous_value() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = tla.arch.atomic_or(dst.ptr, tla.UInt32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt32), _tensor(tla.Int64)))
    assert "tla.simt_atomic_or" in ir
    # The ui32 result is fed through the signless cast before Numeric use.
    assert "builtin.unrealized_conversion_cast" in ir


def test_atomic_or_unsigned_literals_compile_natively() -> None:
    """Host literals on unsigned pointees must survive the whole pipeline."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_or(dst.ptr + tid, 1)

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.OR.G.u32" in ir


def test_atomic_or_uint64_literal_above_sign_bit() -> None:
    """A uint64 literal past 2**63 must arrive as its bit pattern."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_or(dst.ptr + tid, 2**63)

    frontend_ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt64),))
    assert "arith.constant -9223372036854775808 : i64" in frontend_ir
    ir = _run_tla_compile(frontend_ir, "tla-vector-region-simt")
    assert "llvm.hivm.atom.OR.G.u64" in ir


def test_atomic_or_accepts_out_of_region_inttoptr_pointer() -> None:
    """An inttoptr-backed pointer outside the region is rebuilt by the pass."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(p, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.OR.G.s32" in ir


def test_atomic_or_accepts_pointer_defined_in_enclosing_simt_block() -> None:
    """A pointer built in the SIMT body can be used in a nested runtime if."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                p = dst.ptr + tid
                if tid > 0:
                    tla.arch.atomic_or(p, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.OR.G.s32" in ir


def test_atomic_or_rejects_unsigned_literal_out_of_range() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, 2**32)

    with pytest.raises(Exception, match="out of range"):
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),))


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32])
def test_atomic_or_rejects_outside_pointer_offset_inside_region(dtype) -> None:
    """An in-region ptr_add must not launder an outside non-inttoptr base."""

    for offset in ("zero", "thread"):
        @tla.kernel
        def kernel(dst: tla.Tensor) -> None:
            with tla.vector():
                p = dst.ptr + 1
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    if offset == "zero":
                        tla.arch.atomic_or(p + 0, dtype(1))
                    else:
                        tid, _, _ = tla.arch.thread_idx()
                        tla.arch.atomic_or(p + tid, dtype(1))

        ir = kernel.dump_mlir(type_args=(_tensor(dtype),))
        with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
            _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_or_rejects_recast_of_outside_pointer_inside_region() -> None:
    """An in-region recast_ptr must not launder an outside non-inttoptr base."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                q = tla.recast_ptr(p, dtype=tla.UInt32)
                tla.arch.atomic_or(q, tla.UInt32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_or_accepts_out_of_region_inttoptr_pointer_with_in_region_offset() -> None:
    """The inttoptr exception still allows pointer arithmetic inside the region."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_or(p + tid, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.OR.G.s32" in ir


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32])
def test_atomic_or_literal_error_names_argument_and_position(dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_or(dst.ptr, 1.5)

    with pytest.raises(
        Exception,
        match=r"invalid argument 'value' \(position 1\): expected integer scalar",
    ):
        kernel.dump_mlir(type_args=(_tensor(dtype),))
