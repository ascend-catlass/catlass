from __future__ import annotations

import pytest

import catlass.tla as tla
from catlass import core_api
from catlass.core_api import TlaCoreAPIError
from catlass.execution_lowering import TlaLoweringError


@tla.kernel
def nop_vector_kernel() -> None:
    with tla.vector():
        tla.nop()
        tla.nop(4)


@tla.kernel
def nop_cube_kernel() -> None:
    with tla.cube():
        tla.nop(2)


@tla.kernel
def nop_non_positive_kernel() -> None:
    with tla.vector():
        tla.nop(0)
        tla.nop(-2)


@tla.kernel
def nop_outside_region_kernel() -> None:
    tla.nop()


@tla.kernel
def nop_return_value_kernel() -> None:
    with tla.vector():
        result = tla.nop(4)
        if result is not None:
            tla.nop(7)


@tla.kernel
def nop_string_count_kernel() -> None:
    with tla.vector():
        tla.nop("4")


@tla.kernel
def nop_bool_count_kernel() -> None:
    with tla.vector():
        tla.nop(True)


@tla.kernel
def nop_float_count_kernel() -> None:
    with tla.vector():
        tla.nop(1.5)


@tla.kernel
def nop_runtime_count_kernel(count: tla.Int32) -> None:
    with tla.vector():
        tla.nop(count)


@tla.kernel
def nop_simd_vec_func_kernel() -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            tla.nop()


@tla.kernel
def nop_simt_vec_func_kernel() -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tla.nop()


def test_nop_emits_count_attribute_and_defaults_to_one() -> None:
    mlir = nop_vector_kernel.dump_mlir()

    assert mlir.count("tla.nop 1") == 1
    assert mlir.count("tla.nop 4") == 1


def test_nop_supports_cube_region() -> None:
    assert "tla.nop 2" in nop_cube_kernel.dump_mlir()


def test_nop_preserves_non_positive_counts_until_lowering() -> None:
    mlir = nop_non_positive_kernel.dump_mlir()

    assert "tla.nop 0" in mlir
    assert "tla.nop -2" in mlir


def test_nop_requires_cube_or_vector_region() -> None:
    with pytest.raises((TlaCoreAPIError, TlaLoweringError), match="must be nested inside tla.cube"):
        nop_outside_region_kernel.dump_mlir()


def test_nop_returns_none() -> None:
    mlir = nop_return_value_kernel.dump_mlir()

    assert mlir.count("tla.nop 4") == 1
    assert "tla.nop 7" not in mlir


@pytest.mark.parametrize("kernel", [nop_string_count_kernel, nop_bool_count_kernel, nop_float_count_kernel])
def test_nop_rejects_non_integer_count(kernel) -> None:
    with pytest.raises((TlaCoreAPIError, TlaLoweringError), match="compile-time Python int"):
        kernel.dump_mlir()


def test_nop_rejects_runtime_count() -> None:
    with pytest.raises((TlaCoreAPIError, TlaLoweringError), match="compile-time Python int"):
        nop_runtime_count_kernel.dump_mlir(type_args=(tla.Int32(0),))


@pytest.mark.parametrize("kernel", [nop_simd_vec_func_kernel, nop_simt_vec_func_kernel])
def test_nop_rejects_vec_func(kernel) -> None:
    with pytest.raises((TlaCoreAPIError, TlaLoweringError), match=r"must not be called inside tla\.vec\.func"):
        kernel.dump_mlir()


def test_nop_is_callable_and_exported() -> None:
    assert tla.nop is core_api.nop
    assert "nop" in core_api.__all__


def test_nop_rejects_host_execution() -> None:
    with pytest.raises((tla.TlaIRNotExecutableError, TlaLoweringError)):
        tla.nop()
