# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""SIMT RMA scopes, operand validation and device calls."""

# The DSL traces one region per with statement.
# ruff: noqa: SIM117

from __future__ import annotations


import pytest

from catlass import tla, tla_dist
from catlass.execution_lowering import TlaLoweringError


def view(n, dtype=tla.Int32, space=tla.AddressSpace.gm, stride=1):
    return tla.make_fake_tensor(
        dtype,
        (n,),
        (stride,),
        addrspace=space,
        origin_shape=(n,),
        coord=(0,),
        layout_tag=tla.arch.RowMajor,
    )


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize(
    "scope,nbi", [("thread", True), ("warp", False), ("warp", True), ("block", False), ("block", True)]
)
def test_mte_copy(scope, direction, nbi, compile_ir):
    name = direction + ("_nbi" if nbi else "") + ("" if scope == "thread" else "_" + scope)
    op = getattr(tla_dist, name)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                if tla.const_expr(nbi and scope != "thread"):
                    op(dst, src, 1, tla_dist.params.MTERemoteCopyParams())
                else:
                    op(dst, src, 1)

    args = (view(64), view(47))
    mnemonic = "simt_" + direction + ("_nbi" if nbi else "")
    line = next(line for line in kernel.dump_mlir(type_args=args).splitlines() if f'"tla_dist.{mnemonic}"' in line)
    assert line.count("!tla.tensor<") == 2
    assert f'scope = "{scope}"' in line
    assert "direction =" not in line
    ir = compile_ir(kernel.dump_mlir(type_args=args))
    assert f"call @dist_simt_{name}_gm_int32" in ir
    assert "47 : i32" in ir


@pytest.mark.parametrize("dtype,extension", [(tla.Int8, "arith.extsi"), (tla.UInt8, "arith.extui")])
def test_simt_p_widens_using_logical_source_type(dtype, extension, compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                tla_dist.p(dst, tla_dist.g(src, 1), 1)

    raw = kernel.dump_mlir(type_args=(view(1), view(1, dtype)))
    assert any(extension in line and "i8 to i32" in line for line in raw.splitlines())
    assert "call @dist_simt_p_int32" in compile_ir(raw)


def test_simt_copy_keeps_uint32_count():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla_dist.get_warp(dst, src, 1)

    tensor = view(0xFFFFFFFF, tla.UInt8)
    raw = kernel.dump_mlir(type_args=(tensor, tensor))
    assert "arith.constant -1 : i32" in raw


def test_simt_scalar_calls(compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                v = tla_dist.g(src, 1)
                tla_dist.p(dst, v, 1)

    args = (view(1), view(1))
    raw = kernel.dump_mlir(type_args=args)
    for mnemonic in ("simt_g", "simt_p"):
        assert f"tla_dist.{mnemonic}" in raw
    ir = compile_ir(kernel.dump_mlir(type_args=args))
    for name in ("g_int32", "p_int32"):
        assert f"call @dist_simt_{name}" in ir


@pytest.mark.parametrize("scope", ["warp", "block"])
@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize("qp_idx", [0, 55])
def test_udma(scope, direction, qp_idx, compile_ir):
    submit = getattr(tla_dist, f"{direction}_nbi_{scope}")
    quiet = getattr(tla_dist, "quiet_" + scope)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                params = tla_dist.params.UDMARemoteCopyParams(qp_idx=qp_idx)
                submit(dst, src, 1, params)
                quiet(1, params)

    args = (view(31), view(64))
    raw = kernel.dump_mlir(type_args=args)
    assert "arith.constant 31 : i32" in raw
    ir = compile_ir(kernel.dump_mlir(type_args=args))
    # The UDMA call takes the shorter view's 31 int32 elements in bytes.
    assert "124 : i32" in ir
    qp = next(line.split()[0] for line in ir.splitlines() if f"llvm.mlir.constant({qp_idx} : i32)" in line)
    for name in (f"udma_{direction}_nbi_{scope}", f"quiet_{scope}"):
        call = next(line for line in ir.splitlines() if f"call @dist_simt_{name}(" in line)
        assert f", {qp})" in call


@pytest.mark.parametrize("scope", ["warp", "block"])
@pytest.mark.parametrize("operation", ["put_nbi", "get_nbi", "quiet"])
@pytest.mark.parametrize("qp_idx", [-1, 56])
def test_invalid_udma_qp(scope, operation, qp_idx):
    op = getattr(tla_dist, f"{operation}_{scope}")

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                params = tla_dist.params.UDMARemoteCopyParams(qp_idx=qp_idx)
                if tla.const_expr(operation == "quiet"):
                    op(1, params)
                else:
                    op(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match=f"invalid QP index {qp_idx}"):
        kernel.dump_mlir(type_args=(view(32), view(32)))


@pytest.mark.parametrize("direction", ["put", "get"])
def test_thread_explicit_none_is_mte(direction, compile_ir):
    name = direction + "_nbi"
    op = getattr(tla_dist, name)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                op(dst, src, 1, None)

    assert f"call @dist_simt_{name}_gm_int32" in compile_ir(kernel.dump_mlir(type_args=(view(7), view(7))))


@pytest.mark.parametrize("scope", ["warp", "block"])
@pytest.mark.parametrize("direction", ["put", "get"])
def test_grouped_nbi_requires_params(direction, scope):
    op = getattr(tla_dist, f"{direction}_nbi_{scope}")
    with pytest.raises(TypeError, match="params"):
        op(view(1), view(1), 1)


@pytest.mark.parametrize("direction", ["put", "get"])
@pytest.mark.parametrize(
    "name,kind,diagnostic",
    [
        ("_nbi", "mte", "requires params to be omitted or None"),
        ("_nbi", "udma", "requires params to be omitted or None"),
        ("_nbi", "rdma", "requires params to be omitted or None"),
        ("_nbi_block", "none", "MTERemoteCopyParams or UDMARemoteCopyParams"),
        ("_nbi_warp", "none", "MTERemoteCopyParams or UDMARemoteCopyParams"),
        ("_nbi_block", "compact", "only default MTERemoteCopyParams fields"),
        ("_nbi_warp", "rdma", "MTERemoteCopyParams or UDMARemoteCopyParams"),
        ("_nbi_block", "event", "only qp_idx"),
        ("_nbi_block", "short", "2 bytes to 256 MiB"),
        ("_nbi_block", "ub", "GM-to-GM"),
    ],
)
def test_invalid_params(direction, name, kind, diagnostic):
    op = getattr(tla_dist, direction + name)
    params = {
        "none": None,
        "compact": tla_dist.params.MTERemoteCopyParams(compact=True),
        "udma": tla_dist.params.UDMARemoteCopyParams(),
        "mte": tla_dist.params.MTERemoteCopyParams(),
        "rdma": tla_dist.params.RDMARemoteCopyParams(),
        "event": tla_dist.params.UDMARemoteCopyParams(event_id=0),
    }.get(kind, tla_dist.params.UDMARemoteCopyParams())

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                op(dst, src, 1, params)

    gm = view(1, tla.Int8) if kind == "short" else view(32)
    local = view(32, space=tla.AddressSpace.ub) if kind == "ub" else gm
    with pytest.raises(TlaLoweringError, match=diagnostic):
        kernel.dump_mlir(type_args=(gm, local) if direction == "put" else (local, gm))


@pytest.mark.parametrize("action", [tla_dist.params.Action.DEFER, tla_dist.params.Action.SUBMIT])
@pytest.mark.parametrize("scope", ["warp", "block"])
def test_simt_rejects_udma_batch(action, scope):
    copy = getattr(tla_dist, "put_nbi_" + scope)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            params = tla_dist.params.UDMARemoteCopyParams(action=action, submit_state=tla_dist.params.SubmitState())
            with tla.vec.func(mode="simt", thread_block_dim=32):
                copy(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match="only qp_idx"):
        kernel.dump_mlir(type_args=(view(32), view(32)))


@pytest.mark.parametrize(
    "dtype,suffix",
    [
        (tla.UInt8, "int8"),
        (tla.Int16, "int16"),
        (tla.UInt64, "int64"),
        (tla.Float16, "half"),
        (tla.BFloat16, "bfloat16"),
        (tla.Float32, "float"),
    ],
)
def test_scalar_typed_calls(dtype, suffix, compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                tla_dist.p(dst, tla_dist.g(src, 1), 1)

    ir = compile_ir(kernel.dump_mlir(type_args=(view(1, dtype), view(1, dtype))))
    assert f"call @dist_simt_p_{suffix}" in ir
    assert f"call @dist_simt_g_{suffix}" in ir


@pytest.mark.parametrize(
    ("original", "replacement", "diagnostic"),
    [
        ('"tla_dist.p"', '"tla_dist.simt_p"', "requires a SIMT body"),
        ('"tla_dist.simt_g"', '"tla_dist.g"', "requires a scalar body"),
        (
            'scope = "warp"',
            'scope = "thread"',
            "UDMA requires grouped SIMT GM-to-GM NBI",
        ),
    ],
)
def test_native_rma_verifier(original, replacement, diagnostic, compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.p(dst, 1, 1)
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla_dist.g(src, 1)
                tla_dist.put_nbi_warp(dst, src, 1, tla_dist.params.UDMARemoteCopyParams())

    raw = kernel.dump_mlir(type_args=(view(1), view(1)))
    assert original in raw
    compile_ir(raw.replace(original, replacement, 1), error=diagnostic)
