"""Frontend API for the SIMT atomic compare-and-swap.

``tla.arch.atomic_cas(ptr, compare, value)`` is SIMT-only and lowers to
``tla.simt_atomic_cas``; the lowering itself is covered by the lit test
``lit/vector/simt/simt-atomic-cas-lowering.mlir`` and the verifier rules by
``lit/vector/simt/simt-atomic-cas-diagnostics.mlir``.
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


def test_generated_binding_exists_for_atomic_cas() -> None:
    assert hasattr(tla_ops_gen, "simt_atomic_cas")
    assert hasattr(tla.arch, "atomic_cas")
    # The public entry is single: no top-level alias and no simt-specific name.
    assert not hasattr(tla, "atomic_cas")
    assert not hasattr(tla.arch, "simt_atomic_cas")


def test_atomic_cas_signature() -> None:
    sig = inspect.signature(tla.arch.atomic_cas)
    assert list(sig.parameters) == ["ptr", "compare", "value", "loc"]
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
        (tla.Float32, tla.AddressSpace.gm),
        (tla.Float32, tla.AddressSpace.ub),
    ],
)
def test_atomic_cas_emits_simt_atomic_cas(dtype, addrspace) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_cas(dst.ptr + tid, dtype(0), dtype(1))

    ir = kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=addrspace),))
    assert "tla.simt_atomic_cas" in ir
    assert "tla.simt_store" not in ir
    # The address is built inside the region from the tensor's backing pointer.
    assert "tla.tensor_ptr" in ir
    assert "tla.ptr_add" in ir


def test_atomic_cas_accepts_constant_element_offset() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr + 3, tla.Float32(1.0), tla.Float32(2.0))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32, shape=(8, 8)),))
    assert "tla.simt_atomic_cas" in ir
    assert "arith.constant 3 : index" in ir


def test_atomic_cas_accepts_python_literals() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, 1, 2.5)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
    assert "tla.simt_atomic_cas" in ir
    assert "arith.constant 1.000000e+00 : f32" in ir
    assert "arith.constant 2.500000e+00 : f32" in ir


def test_atomic_cas_accepts_non_tensor_pointer() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                p = tla.arch.get_dyn_ub(tla.Int32)
                tla.arch.atomic_cas(p + 4, tla.Int32(0), tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert "tla.dynamic_ub_base" in ir
    assert "tla.simt_atomic_cas" in ir


def test_atomic_cas_outside_simt_is_rejected() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            tla.arch.atomic_cas(dst.ptr, tla.Float32(0.0), tla.Float32(1.0))

    with pytest.raises(Exception, match="SIMD/scalar form of atomic_cas is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


def test_atomic_cas_in_simd_region_is_rejected() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla.arch.atomic_cas(dst.ptr, tla.Float32(0.0), tla.Float32(1.0))

    with pytest.raises(Exception, match="SIMD/scalar form of atomic_cas is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


def test_atomic_cas_rejects_pointer_built_outside_region() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(p, tla.Int32(0), tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_cas_rejects_tensor_argument() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst, tla.Float32(0.0), tla.Float32(1.0))

    with pytest.raises(Exception, match="expected pointer"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize("dtype", [tla.Int8, tla.Int16, tla.UInt8, tla.Float16, tla.BFloat16])
def test_atomic_cas_rejects_unsupported_element_type(dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, dtype(0), dtype(1))

    with pytest.raises(Exception, match="unsupported pointee type"):
        kernel.dump_mlir(type_args=(_tensor(dtype),))


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
def test_atomic_cas_rejects_64bit_on_ub(dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, dtype(0), dtype(1))

    with pytest.raises(Exception, match="only supported on gm"):
        kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=tla.AddressSpace.ub),))


@pytest.mark.parametrize("argument", ["compare", "value"])
def test_atomic_cas_rejects_implicit_type_conversion(argument) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                if argument == "compare":
                    tla.arch.atomic_cas(dst.ptr, src[0], tla.Int32(1))
                else:
                    tla.arch.atomic_cas(dst.ptr, tla.Int32(0), src[0])

    with pytest.raises(Exception, match="cast explicitly"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(tla.Float32)))


def test_atomic_cas_returns_previous_value() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = tla.arch.atomic_cas(dst.ptr, tla.Int32(0), tla.Int32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(tla.Int64)))
    assert "tla.simt_atomic_cas" in ir
    assert "arith.constant 3 : i32" in ir
    # The previous value rides the op result and the store consumes it.
    assert "tla.simt_store" in ir


def test_atomic_cas_returns_unsigned_previous_value() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = tla.arch.atomic_cas(dst.ptr, tla.UInt32(0), tla.UInt32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt32), _tensor(tla.Int64)))
    assert "tla.simt_atomic_cas" in ir
    # The ui32 result is fed through the signless cast before Numeric use.
    assert "builtin.unrealized_conversion_cast" in ir


def test_atomic_cas_unsigned_literals_compile_natively() -> None:
    """Host literals on unsigned pointees must survive the whole pipeline."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_cas(dst.ptr + tid, 0, 1)

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.CAS.G.u32" in ir


def test_atomic_cas_uint64_literal_above_sign_bit() -> None:
    """A uint64 literal past 2**63 must arrive as its bit pattern."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_cas(dst.ptr + tid, 2**64 - 1, 0)

    frontend_ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt64),))
    assert "arith.constant -1 : i64" in frontend_ir
    ir = _run_tla_compile(frontend_ir, "tla-vector-region-simt")
    assert "llvm.hivm.atom.CAS.G.u64" in ir


def test_atomic_cas_accepts_out_of_region_inttoptr_pointer() -> None:
    """An inttoptr-backed pointer outside the region is rebuilt by the pass."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(p, tla.Int32(0), tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.CAS.G.s32" in ir


def test_atomic_cas_accepts_pointer_defined_in_enclosing_simt_block() -> None:
    """A pointer built in the SIMT body can be used in a nested runtime if."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                p = dst.ptr + tid
                if tid > 0:
                    tla.arch.atomic_cas(p, tla.Int32(0), tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.CAS.G.s32" in ir


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32, tla.Int64, tla.UInt64])
def test_atomic_cas_result_compared_with_typed_compare(dtype) -> None:
    """The documented pattern compares old against a pointee-typed compare."""

    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                compare = dtype(0)
                old = tla.arch.atomic_cas(dst.ptr + tid, compare, dtype(1))
                out[tid] = (old == compare).to(tla.Int32)

    ir = kernel.dump_mlir(type_args=(_tensor(dtype), _tensor(tla.Int32)))
    assert "tla.simt_atomic_cas" in ir
    assert "tla.simt_cmp" in ir


@pytest.mark.parametrize("compare,value", [(2**32, 0), (0, 2**32)])
def test_atomic_cas_rejects_unsigned_literal_out_of_range(compare, value) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, compare, value)

    with pytest.raises(Exception, match="out of range"):
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),))


@pytest.mark.parametrize("offset", ["zero", "thread"])
def test_atomic_cas_rejects_outside_pointer_offset_inside_region(offset: str) -> None:
    """An in-region ptr_add must not launder an outside non-inttoptr base."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                if offset == "zero":
                    tla.arch.atomic_cas(p + 0, tla.Int32(0), tla.Int32(1))
                else:
                    tid, _, _ = tla.arch.thread_idx()
                    tla.arch.atomic_cas(p + tid, tla.Int32(0), tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_cas_rejects_recast_of_outside_pointer_inside_region() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                q = tla.recast_ptr(p, dtype=tla.Float32)
                tla.arch.atomic_cas(q, tla.Float32(0), tla.Float32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


def test_atomic_cas_accepts_out_of_region_inttoptr_pointer_with_in_region_offset() -> None:
    """The inttoptr exception still allows pointer arithmetic inside the region."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_cas(p + tid, tla.Int32(0), tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.CAS.G.s32" in ir


@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32])
@pytest.mark.parametrize(
    ("compare", "value", "argument", "position"),
    [(1.5, 1, "compare", 1), (1, 1.5, "value", 2)],
)
def test_atomic_cas_literal_error_reports_argument_and_position(
    dtype, compare, value, argument, position
) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla.arch.atomic_cas(dst.ptr, compare, value)

    with pytest.raises(
        Exception,
        match=rf"invalid argument '{argument}' \(position {position}\): expected integer scalar",
    ):
        kernel.dump_mlir(type_args=(_tensor(dtype),))
