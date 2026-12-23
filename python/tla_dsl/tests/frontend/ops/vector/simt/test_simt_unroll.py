# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT loop hints belong to the loop that consumes a range."""

import pytest
from catlass import tla


@pytest.mark.parametrize(
    "count, full, expected",
    [
        (-1, False, None),
        (1, False, "tla.unroll_count = 1 : i32"),
        (4, False, "tla.unroll_count = 4 : i32"),
        (2147483647, False, "tla.unroll_count = 2147483647 : i32"),
        (-1, True, "tla.unroll_full"),
    ],
)
def test_saved_range_hints(count, full, expected):
    @tla.kernel
    def kernel(n: tla.Int32):
        saved = tla.range(n, unroll=count, unroll_full=full)
        with tla.vector():  # noqa: SIM117 - preserve nested kernel regions
            with tla.vec.func(mode="simt", thread_block_dim=32):
                for i in saved:
                    tla.make_coord(i)

    mlir = kernel.dump_mlir(type_args=(tla.Int32(9),))
    assert mlir.count("scf.for") == 1
    if expected is None:
        assert "tla.unroll" not in mlir
    else:
        assert expected in mlir


def test_unroll_on_descending_range():
    @tla.kernel
    def kernel():
        with tla.vector():  # noqa: SIM117 - preserve nested kernel regions
            with tla.vec.func(mode="simt", thread_block_dim=32):
                for i in tla.range(7, -1, -1, unroll=4):
                    tla.make_coord(i)

    mlir = kernel.dump_mlir(type_args=())
    assert "tla.unroll_count = 4 : i32" in mlir
    assert "tla.simt_sub" in mlir


@pytest.mark.parametrize(
    "count, full, error",
    [
        (True, False, "compile-time integer"),
        (0, False, "compile-time integer"),
        (-2, False, "compile-time integer"),
        (1 << 31, False, "compile-time integer"),
        (2.0, False, "compile-time integer"),
        (-1, 1, "compile-time bool"),
        (1, True, "requires unroll=-1"),
        (4, True, "requires unroll=-1"),
    ],
)
def test_invalid_hint(count, full, error):
    @tla.kernel
    def kernel():
        tla.range(8, unroll=count, unroll_full=full)

    with pytest.raises(tla.TlaCoreAPIError, match=error):
        kernel.dump_mlir(type_args=())


def test_runtime_unroll_count():
    @tla.kernel
    def kernel(n: tla.Int32):
        tla.range(8, unroll=n)

    with pytest.raises(tla.TlaCoreAPIError, match="compile-time integer"):
        kernel.dump_mlir(type_args=(tla.Int32(2),))


def test_range_scope_checked_at_use():
    @tla.kernel
    def kernel():
        saved = tla.range(8, unroll=2)
        with tla.vector():  # noqa: SIM117 - preserve nested kernel regions
            with tla.vec.func(mode="simd"):
                for i in saved:
                    tla.make_coord(i)

    with pytest.raises(tla.TlaCoreAPIError, match="unroll hints require a loop inside"):
        kernel.dump_mlir(type_args=())


def test_builtin_range_does_not_accept_hints():
    @tla.kernel
    def kernel():
        with tla.vector():  # noqa: SIM117 - preserve nested kernel regions
            with tla.vec.func(mode="simt", thread_block_dim=32):
                for i in range(8, unroll=2):
                    tla.make_coord(i)

    with pytest.raises(SyntaxError, match="use tla.range"):
        kernel.dump_mlir(type_args=())


def test_control_flow_pass_only_annotates_reachable_loops():
    from catlass import _tla_type_bridge
    from catlass._mlir import ir, passmanager

    # Register the passes, then exercise SCF lowering without earlier dead-code elimination.
    native = _tla_type_bridge._load_bridge_extension()
    with ir.Context():
        native.lower_to_mlir(ir.Module.parse("module {}"), [], [], False, False)
    with ir.Context():
        module = ir.Module.parse("""
            #hint = #llvm.loop_annotation<unroll = <count = 4 : i32>>
            module {
              func.func @loops(%n: i32) {
                %zero = arith.constant 0 : i32
                %one = arith.constant 1 : i32
                scf.for %i = %zero to %n step %one : i32 {
                  func.call @consume(%i) : (i32) -> ()
                } {tla.simt_loop_annotation = #hint}
                return
              ^dead:
                scf.for %j = %zero to %n step %one : i32 {
                  func.call @consume(%j) : (i32) -> ()
                } {tla.simt_loop_annotation = #hint}
                return
              }
              func.func private @consume(i32)
            }
        """)
        passmanager.PassManager.parse("builtin.module(tla-lower-control-flow)").run(module.operation)
        branches = [line for line in str(module).splitlines() if "cf.br " in line]
        assert sum("loop_annotation =" in line for line in branches) == 1
