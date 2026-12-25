# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Frontend, native lowering and device linkage coverage for SHMEM PE queries."""

import pytest

from catlass import tla, tla_dist
from catlass.execution_lowering import TlaLoweringError
from catlass.runtime import TlaCoreAPIError
from end_to_end.tla_dist.tla_dist_pe import read_pe_queries

QUERIES = ("my_pe", "n_pes", "team_my_pe", "team_n_pes")


def _args(mixed, simt):
    out = tla.make_fake_tensor(tla.Int32, (1, 8), (8, 1), layout_tag=tla.arch.RowMajor)
    return out, tla.Int32(0), mixed, simt


def test_pe_query_exports():
    for name in QUERIES:
        assert name in tla_dist.direct.__all__ and name in tla_dist.__all__
        assert getattr(tla_dist.direct, name) is getattr(tla_dist, name)


def test_pe_queries_reject_cube():
    @tla.kernel
    def kernel():
        with tla.cube():
            tla_dist.my_pe()

    with pytest.raises(TlaCoreAPIError, match="vector"):
        kernel.dump_mlir(type_args=())


def test_pe_queries_reject_simd():
    @tla.kernel
    def kernel():
        with tla.vector():
            with tla.vec.func(mode="simd"):
                tla_dist.n_pes()

    with pytest.raises(TlaLoweringError, match="SIMT vector function"):
        kernel.dump_mlir(type_args=())


def test_team_query_rejects_non_integer():
    @tla.kernel
    def kernel(team: tla.Float32):
        with tla.vector():
            tla_dist.team_n_pes(team)

    with pytest.raises(TlaLoweringError, match="integer|i32-like"):
        kernel.dump_mlir(type_args=(tla.Float32(0),))


@pytest.mark.parametrize("mixed", [False, True], ids=["aiv", "mix"])
@pytest.mark.parametrize("simt", [False, True], ids=["scalar", "simt"])
def test_pe_query_lowering(compile_ir, mixed, simt):
    ir = read_pe_queries.dump_mlir(type_args=_args(mixed, simt))
    prefix = "simt_" if simt else ""
    for name in QUERIES:
        operands = "i32" if name.startswith("team_") else ""
        assert any(
            f'"tla_dist.{prefix}{name}"' in line and f": ({operands}) -> i32" in line for line in ir.splitlines()
        )
    lowered = compile_ir(ir)
    for name in QUERIES:
        assert f"tla_dist.{prefix}{name}" not in lowered
        signature = "(i32) -> i32" if name.startswith("team_") else "() -> i32"
        assert any(f"call @tla_dist_{prefix}{name}(" in line and signature in line for line in lowered.splitlines())


@pytest.mark.parametrize("simt", [False, True], ids=["scalar", "simt"])
def test_pe_query_rejects_wrong_native_region(compile_ir, simt):
    ir = read_pe_queries.dump_mlir(type_args=_args(False, simt))
    scalar, vector = '"tla_dist.my_pe"', '"tla_dist.simt_my_pe"'
    original, replacement = (vector, scalar) if simt else (scalar, vector)
    assert original in ir
    compile_ir(ir.replace(original, replacement, 1), error="requires a scalar body" if simt else "requires a SIMT body")


@pytest.mark.parametrize("mixed", [False, True], ids=["aiv", "mix"])
@pytest.mark.parametrize("simt", [False, True], ids=["scalar", "simt"])
def test_pe_queries_link_device_bitcode(isolated_compile_cache, mixed, simt):
    artifact = tla.compile(read_pe_queries, *_args(mixed, simt))
    assert artifact.kernel_binary_path.is_file()
