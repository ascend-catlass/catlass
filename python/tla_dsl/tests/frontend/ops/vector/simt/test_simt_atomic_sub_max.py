"""``tla.arch.atomic_sub(ptr, value)`` and ``tla.arch.atomic_max(ptr, value)``
are SIMT-only and lower to ``tla.simt_atomic_sub`` / ``tla.simt_atomic_max``;
the lowering itself is covered by
``lit/vector/simt/simt-atomic-sub-lowering.mlir`` and
``lit/vector/simt/simt-atomic-max-lowering.mlir``, and the verifier rules by
the matching ``-diagnostics.mlir`` files.
"""

from __future__ import annotations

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


OPS = [
    pytest.param("atomic_sub", "simt_atomic_sub", id="sub"),
    pytest.param("atomic_max", "simt_atomic_max", id="max"),
]


def _atomic(op: str):
    return getattr(tla.arch, op)


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_generated_binding_exists_for_atomic_op(op: str, op_name: str) -> None:
    assert hasattr(tla_ops_gen, op_name)
    assert hasattr(tla.arch, op)
    # The interface lives under tla.arch only, like atomic_add.
    assert not hasattr(tla, op)


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize(
    ("dtype", "addrspace"),
    [
        (tla.Int32, tla.AddressSpace.gm),
        (tla.UInt32, tla.AddressSpace.gm),
        (tla.Int64, tla.AddressSpace.gm),
        (tla.UInt64, tla.AddressSpace.gm),
        (tla.Float32, tla.AddressSpace.gm),
        (tla.Float32, tla.AddressSpace.ub),
        (tla.Float16, tla.AddressSpace.gm),
        (tla.BFloat16, tla.AddressSpace.ub),
        (tla.Int32, tla.AddressSpace.ub),
        (tla.UInt32, tla.AddressSpace.ub),
    ],
)
def test_atomic_op_emits_simt_op(op: str, op_name: str, dtype, addrspace) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                _atomic(op)(dst.ptr + tid, dtype(1))

    ir = kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=addrspace),))
    assert f"tla.{op_name}" in ir
    assert "tla.tensor_ptr" in ir
    assert "tla.ptr_add" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_constant_element_offset(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr + 3, tla.Float32(1.0))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32, shape=(8, 8)),))
    assert f"tla.{op_name}" in ir
    assert "arith.constant 3 : index" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_python_literal(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, 1.5)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
    assert f"tla.{op_name}" in ir
    assert "arith.constant 1.500000e+00 : f32" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_non_tensor_pointer(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                p = tla.arch.get_dyn_ub(tla.Int32)
                _atomic(op)(p + 4, tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    assert "tla.dynamic_ub_base" in ir
    assert f"tla.{op_name}" in ir


@pytest.mark.parametrize("op", ["atomic_sub", "atomic_max"])
def test_atomic_op_in_vector_region(op: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            _atomic(op)(dst.ptr, 1.0)

    if op == "atomic_max":
        ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
        assert "tla.arch.atomic_max" in ir and "tla.simt_atomic_max" not in ir
        return
    with pytest.raises(Exception, match=f"SIMD/scalar form of {op} is not implemented yet.*tla.vec.func"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize("op", ["atomic_sub", "atomic_max"])
def test_atomic_op_at_kernel_top_level(op: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        _atomic(op)(dst.ptr, 1.0)

    if op == "atomic_max":
        ir = kernel.dump_mlir(type_args=(_tensor(tla.Float32),))
        assert "tla.arch.atomic_max" in ir and "tla.simt_atomic_max" not in ir
        return
    with pytest.raises(Exception, match=f"SIMD/scalar form of {op} is not implemented yet"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_rejects_pointer_built_outside_region(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(p, tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize("offset", ["zero", "thread"])
def test_atomic_op_rejects_outside_pointer_offset_inside_region(op: str, op_name: str, offset: str) -> None:
    """An in-region ptr_add must not launder an outside non-inttoptr base."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                if offset == "zero":
                    _atomic(op)(p + 0, tla.Int32(1))
                else:
                    tid, _, _ = tla.arch.thread_idx()
                    _atomic(op)(p + tid, tla.Int32(1))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_rejects_recast_of_outside_pointer_inside_region(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = dst.ptr + 1
            with tla.vec.func(mode="simt", thread_block_dim=32):
                q = tla.recast_ptr(p, dtype=tla.Float32)
                _atomic(op)(q, tla.Float32(1.0))

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    with pytest.raises(Exception, match="ptr must be built inside the SIMT region"):
        _run_tla_compile(ir, "tla-vector-region-simt")


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_out_of_region_inttoptr_pointer_with_in_region_offset(op: str, op_name: str) -> None:
    """The inttoptr exception still allows pointer arithmetic inside the region."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                _atomic(op)(p + tid, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    intrinsic = "SUB" if op == "atomic_sub" else "MAX"
    assert f"llvm.hivm.atom.{intrinsic}.G.s32" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_pointer_defined_in_enclosing_simt_block(op: str, op_name: str) -> None:
    """A pointer built in the SIMT body can be used in a nested runtime if."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                p = dst.ptr + tid
                if tid > 0:
                    _atomic(op)(p, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    intrinsic = "SUB" if op == "atomic_sub" else "MAX"
    assert f"llvm.hivm.atom.{intrinsic}.G.s32" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_accepts_out_of_region_inttoptr_pointer(op: str, op_name: str) -> None:
    """An inttoptr-backed pointer outside the region is rebuilt by the pass."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            p = tla.make_ptr(tla.Int32, 0)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(p, tla.Int32(1))

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),)), "tla-vector-region-simt"
    )
    intrinsic = "SUB" if op == "atomic_sub" else "MAX"
    assert f"llvm.hivm.atom.{intrinsic}.G.s32" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_rejects_tensor_argument(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst, tla.Float32(1.0))

    with pytest.raises(Exception, match="expected pointer"):
        kernel.dump_mlir(type_args=(_tensor(tla.Float32),))


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize("dtype", [tla.Int8, tla.Int16, tla.UInt8])
def test_atomic_op_rejects_unsupported_element_type(op: str, op_name: str, dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, dtype(1))

    with pytest.raises(Exception, match="unsupported pointee type"):
        kernel.dump_mlir(type_args=(_tensor(dtype),))


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
def test_atomic_op_rejects_64bit_on_ub(op: str, op_name: str, dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, dtype(1))

    with pytest.raises(Exception, match="only supported on gm"):
        kernel.dump_mlir(type_args=(_tensor(dtype, addrspace=tla.AddressSpace.ub),))


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_rejects_implicit_type_conversion(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, src[0])

    with pytest.raises(Exception, match="cast explicitly"):
        kernel.dump_mlir(
            type_args=(_tensor(tla.Int32), _tensor(tla.Float32)),
        )


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_returns_previous_value(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = _atomic(op)(dst.ptr, tla.Int32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(tla.Int64)))
    assert f"tla.{op_name}" in ir
    assert "arith.constant 3 : i32" in ir
    assert "tla.simt_store" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
def test_atomic_op_returns_unsigned_previous_value(op: str, op_name: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = _atomic(op)(dst.ptr, tla.UInt32(3))
                out[0] = old.to(tla.Int64)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt32), _tensor(tla.Int64)))
    assert f"tla.{op_name}" in ir
    assert "builtin.unrealized_conversion_cast" in ir


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize("dtype", [tla.Float16, tla.BFloat16])
def test_atomic_op_returns_none_for_f16_bf16(op: str, op_name: str, dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor, out: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                old = _atomic(op)(dst.ptr, dtype(1.0))
                assert old is None, f"{op} returned {old!r} for {dtype}"
                out[0] = tla.Float32(0.0)

    ir = kernel.dump_mlir(
        type_args=(_tensor(dtype, addrspace=tla.AddressSpace.gm), _tensor(tla.Float32))
    )
    assert f"tla.{op_name}" in ir
    assert "f16x2" not in ir and "bf16x2" not in ir


def test_atomic_sub_unsigned_literal_compiles_natively() -> None:
    """Unsigned SUB uses the signed token; literals must survive the pipeline."""

    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_sub(dst.ptr + tid, 1)

    ir = _run_tla_compile(
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),)), "tla-vector-region-simt"
    )
    assert "llvm.hivm.atom.SUB.G.s32" in ir


def test_atomic_max_signed_unsigned_tokens() -> None:
    """MAX must pick s32/s64 for signed pointees and u32/u64 for unsigned."""

    def compile_for(dtype):
        @tla.kernel
        def kernel(dst: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    tid, _, _ = tla.arch.thread_idx()
                    tla.arch.atomic_max(dst.ptr + tid, dtype(1))

        ir = _run_tla_compile(
            kernel.dump_mlir(type_args=(_tensor(dtype),)), "tla-vector-region-simt"
        )
        return ir

    assert "llvm.hivm.atom.MAX.G.s32" in compile_for(tla.Int32)
    assert "llvm.hivm.atom.MAX.G.u32" in compile_for(tla.UInt32)
    assert "llvm.hivm.atom.MAX.G.s64" in compile_for(tla.Int64)
    assert "llvm.hivm.atom.MAX.G.u64" in compile_for(tla.UInt64)


def test_atomic_max_uint64_literal_above_sign_bit() -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                tla.arch.atomic_max(dst.ptr + tid, 2**64 - 1)

    frontend_ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt64),))
    assert "arith.constant -1 : i64" in frontend_ir
    ir = _run_tla_compile(frontend_ir, "tla-vector-region-simt")
    assert "llvm.hivm.atom.MAX.G.u64" in ir


@pytest.mark.parametrize("op", ["atomic_sub", "atomic_max"])
def test_atomic_op_rejects_unsigned_literal_out_of_range(op: str) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, 2**32)

    with pytest.raises(Exception, match="out of range"):
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32),))


@pytest.mark.parametrize(("op", "op_name"), OPS)
@pytest.mark.parametrize("dtype", [tla.Int32, tla.UInt32])
def test_atomic_op_literal_error_reports_value_parameter(op: str, op_name: str, dtype) -> None:
    @tla.kernel
    def kernel(dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                _atomic(op)(dst.ptr, 1.5)

    with pytest.raises(Exception, match=r"invalid argument 'value' \(position 1\): expected integer scalar"):
        kernel.dump_mlir(type_args=(_tensor(dtype),))
