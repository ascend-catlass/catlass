# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Frontend, IR, ABI, and launch tests for get_arch_version, dynamic_ub_size, and get_program_counter."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from catlass import execution, tla
from catlass._mlir import ir as mlir_ir
from catlass.base_dsl import arch as arch_mod
from catlass.base_dsl.core import BaseDSL
from catlass.base_dsl.jit_executor import (
    ExecutionArgs,
    JitExecutor,
    JitModule,
    _resolved_dyn_ubuf_bytes,
)
from catlass.base_dsl.op import _frontend_emission
from catlass.base_dsl.runtime.print_config import _PrintLaunchConfig
from catlass.execution_lowering import (
    TlaLoweringError,
    lower_jit_to_tlair_module_by_execution,
)


def _gm(dtype):
    return tla.runtime.make_fake_tensor(dtype, (8,), stride=(1,))


def _dump(kernel, *type_args, **options) -> str:
    return kernel.dump_mlir(type_args=type_args, **options)


# --- tla.arch.get_arch_version ---------------------------------------------


def test_get_arch_version_scopes_pruning_and_validation(monkeypatch):
    with pytest.raises(tla.TlaIRNotExecutableError):
        tla.arch.get_arch_version()

    with mlir_ir.Context():
        with _frontend_emission(npu_arch="3510"):
            ver = tla.arch.get_arch_version()
            assert type(ver) is int and ver == 3510

    @tla.kernel
    def all_scopes(out_gm: tla.Tensor) -> None:
        ub = tla.make_tensor(
            tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
        )
        ver_top = tla.arch.get_arch_version()
        with tla.vector():
            with tla.vec.func(mode="simd"):
                ub[0] = tla.Int32(ver_top) if tla.arch.get_arch_version() == 3510 else tla.Int32(-999)
            out_gm[0] = ub[0]
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                if tid == 0:
                    out_gm[1] = (
                        tla.Int32(tla.arch.get_arch_version())
                        if tla.arch.get_arch_version() == 3510
                        else tla.Int32(-888)
                    )
        with tla.cube():
            out_gm[2] = tla.Int32(tla.arch.get_arch_version())

    mlir = _dump(all_scopes, _gm(tla.Int32))
    assert "3510" in mlir and "-999" not in mlir and "-888" not in mlir

    @tla.kernel
    def simple(out_gm: tla.Tensor) -> None:
        with tla.vector():
            out_gm[0] = tla.Int32(tla.arch.get_arch_version())

    with pytest.raises((ValueError, TlaLoweringError)):
        tla.compile(simple, _gm(tla.Int32), options="--npu-arch 9999")

    monkeypatch.setattr(
        arch_mod,
        "get_current_arch",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected fallback")),
    )
    lowered = lower_jit_to_tlair_module_by_execution(
        simple.fn,
        kind="kernel",
        type_args=(_gm(tla.Int32),),
        options={"npu_arch": "3510"},
    )
    assert "3510" in str(lowered.module)


# --- tla.arch.dynamic_ub_size ----------------------------------------------


def test_dynamic_ub_size_scopes_and_host_rejection():
    with pytest.raises(tla.TlaIRNotExecutableError):
        tla.arch.dynamic_ub_size()

    @tla.kernel
    def all_scopes(out_aiv: tla.Tensor, out_aic: tla.Tensor) -> None:
        _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
        ub = tla.make_tensor(
            tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
        )
        top_sz = tla.arch.dynamic_ub_size()
        with tla.vector():
            vec_sz = tla.arch.dynamic_ub_size()
            with tla.vec.func(mode="simd"):
                ub[0] = tla.arch.dynamic_ub_size()
            out_aiv[0] = top_sz
            out_aiv[1] = vec_sz
            out_aiv[2] = ub[0]
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                if tid == 0:
                    out_aiv[3] = tla.arch.dynamic_ub_size()
        with tla.cube():
            out_aic[0] = tla.arch.dynamic_ub_size()

    mlir = _dump(all_scopes, _gm(tla.Int32), _gm(tla.Int32))
    assert mlir.count("tla.arch.dynamic_ub_size") == 5


def test_dynamic_ub_size_lowering_abi_and_metadata(tmp_path: Path):
    @tla.kernel
    def no_dyn_kernel(out_gm: tla.Tensor) -> None:
        with tla.vector():
            out_gm[0] = tla.arch.dynamic_ub_size()

    @tla.kernel
    def with_dyn_kernel(out_gm: tla.Tensor, tag: tla.Int32) -> None:
        _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
        with tla.vector():
            out_gm[0] = tla.arch.dynamic_ub_size() + tag

    @tla.kernel
    def mix_dyn_kernel(out_aiv: tla.Tensor, out_aic: tla.Tensor) -> None:
        _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
        with tla.vector():
            out_aiv[0] = tla.arch.dynamic_ub_size()
        with tla.cube():
            out_aic[0] = tla.arch.dynamic_ub_size()

    def _lower_to_ir(kernel, *type_args):
        lowered = BaseDSL()._lower(kernel.fn, kind="kernel", type_args=type_args)
        return execution._run_tla_lowering_to_mlir(
            lowered_module=lowered.module,
            mlir_path=tmp_path / "lowered.mlir",
            compile_option=execution.compile_option_from_kwargs({"options": "--npu-arch 3510"}),
        )

    res_no_dyn = _lower_to_ir(no_dyn_kernel, _gm(tla.Int32))
    assert res_no_dyn.ub_dynamic_base == -1
    assert res_no_dyn.uses_dynamic_ub_size is False
    assert "tla.dynamic_ub_size" not in res_no_dyn.lowered_mlir
    assert res_no_dyn.kernel_abi is not None
    assert len(res_no_dyn.kernel_abi.arguments) == 1

    res_with_dyn = _lower_to_ir(with_dyn_kernel, _gm(tla.Int32), tla.Int32(7))
    assert res_with_dyn.ub_dynamic_base == 0
    assert res_with_dyn.uses_dynamic_ub_size is True
    assert "tla.dynamic_ub_size" in res_with_dyn.lowered_mlir
    assert res_with_dyn.kernel_abi is not None
    # Hidden i64 launch argument must stay out of user kernel_abi arguments.
    assert len(res_with_dyn.kernel_abi.arguments) == 2
    assert res_with_dyn.kernel_abi.total_size == 16

    res_mix = _lower_to_ir(mix_dyn_kernel, _gm(tla.Int32), _gm(tla.Int32))
    assert res_mix.ub_dynamic_base == 0
    assert res_mix.uses_dynamic_ub_size is True
    assert res_mix.lowered_mlir.count("tla.dynamic_ub_size") == 2
    assert res_mix.kernel_abi is not None
    assert len(res_mix.kernel_abi.arguments) == 2


def test_dynamic_ub_size_launch_payload_and_validation(tmp_path: Path, monkeypatch):
    stub = SimpleNamespace(ub_static_bytes=0, ub_dynamic_base=0, ub_programmable_bytes=248 * 1024)
    assert _resolved_dyn_ubuf_bytes(stub, 0) == 0
    assert _resolved_dyn_ubuf_bytes(stub, 248 * 1024) == 248 * 1024
    with pytest.raises(execution.TlaExecutionError, match="non-negative"):
        _resolved_dyn_ubuf_bytes(stub, -16)
    with pytest.raises(execution.TlaExecutionError, match="at most 253952 bytes"):
        _resolved_dyn_ubuf_bytes(stub, 250 * 1024)

    @tla.kernel
    def dyn_kernel(out_gm: tla.Tensor, tag: tla.Int32) -> None:
        _ = tla.arch.get_dyn_ub(tla.Int32, byte_alignment=256)
        with tla.vector():
            out_gm[0] = tla.arch.dynamic_ub_size() + tag

    out = _gm(tla.Int32)
    out.data_ptr = 0x2000
    out._external_binding = True
    lowered = BaseDSL()._lower(dyn_kernel.fn, kind="kernel", type_args=(out, tla.Int32(9)))
    res = execution._run_tla_lowering_to_mlir(
        lowered_module=lowered.module,
        mlir_path=tmp_path / "launch_lowered.mlir",
        compile_option=execution.compile_option_from_kwargs({"options": "--npu-arch 3510"}),
    )
    assert res.kernel_abi is not None
    packer = execution._prepare_abi_packer(res.kernel_abi)
    jit_module = JitModule(
        kernel_binary_path=Path("/tmp/fake_kernel.o"),
        entrypoint=res.kernel_abi.entrypoint,
        kernel_mode="aiv",
        execution_args=ExecutionArgs(
            kernel_abi=res.kernel_abi,
            abi_packer=packer,
            argument_trees=None,
            original_signature=None,
        ),
        print_config=_PrintLaunchConfig(),
        ub_static_bytes=res.ub_static_bytes,
        ub_programmable_bytes=res.ub_programmable_bytes,
        ub_dynamic_base=res.ub_dynamic_base,
        uses_dynamic_ub_size=res.uses_dynamic_ub_size,
    )

    from catlass.base_dsl.runtime import ascend_stream_adapter

    monkeypatch.setattr(ascend_stream_adapter, "current_device", lambda: 0)
    monkeypatch.setattr(ascend_stream_adapter, "current_stream", lambda _dev: 42)
    monkeypatch.setattr(execution, "load_acl", lambda: None)
    monkeypatch.setattr(execution, "load_binary", lambda **_kwargs: (1, 2))
    launched: list[tuple[bytes, int]] = []
    monkeypatch.setattr(
        execution,
        "launch_kernel",
        lambda **kwargs: launched.append((kwargs["payload"], kwargs["dyn_ubuf_bytes"])),
    )

    executor = JitExecutor(jit_module)
    # The fast and general launch paths must pack the same hidden i64 slot.
    for requested in (1000, 0, np.int64(4096), np.uint64(16384)):
        executor(out, tla.Int32(9), block_num=1, ub=requested)
        payload, dyn_ubuf_bytes = launched.pop()
        assert type(dyn_ubuf_bytes) is int and dyn_ubuf_bytes == requested
        # ptr + i32 tag + 4B padding + hidden i64.
        assert payload == struct.pack("<QI4xQ", 0x2000, 9, requested)
    assert not launched

    with pytest.raises(execution.TlaExecutionError, match="non-negative"):
        executor(out, tla.Int32(9), block_num=1, ub=np.int64(-1))
    for invalid in (True, False, np.bool_(True), 0.0, 1.5):
        with pytest.raises(execution.TlaExecutionError, match="must be an int"):
            executor(out, tla.Int32(9), block_num=1, ub=invalid)


# --- tla.arch.get_program_counter ------------------------------------------


def test_get_program_counter_scopes_and_rejections():
    with pytest.raises(tla.TlaIRNotExecutableError):
        tla.arch.get_program_counter()

    @tla.kernel
    def valid_scopes(out_aiv: tla.Tensor, out_aic: tla.Tensor) -> None:
        pc_top = tla.arch.get_program_counter()
        with tla.vector():
            out_aiv[0] = pc_top
            out_aiv[1] = tla.arch.get_program_counter()
        with tla.cube():
            out_aic[0] = pc_top
            out_aic[1] = tla.arch.get_program_counter()

    assert _dump(valid_scopes, _gm(tla.Int64), _gm(tla.Int64)).count("tla.arch.get_program_counter") == 3

    @tla.kernel
    def in_simd(out_gm: tla.Tensor) -> None:
        ub = tla.make_tensor(
            tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
        )
        with tla.vector():
            with tla.vec.func(mode="simd"):
                ub[0] = tla.arch.get_program_counter()
            out_gm[0] = ub[0]

    @tla.kernel
    def in_simt(out_gm: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tid, _, _ = tla.arch.thread_idx()
                if tid == 0:
                    out_gm[0] = tla.arch.get_program_counter()

    with pytest.raises((tla.TlaCoreAPIError, TlaLoweringError), match="simd|scalar PC"):
        _dump(in_simd, _gm(tla.Int64))
    with pytest.raises((tla.TlaCoreAPIError, TlaLoweringError), match="simt|SIMT"):
        _dump(in_simt, _gm(tla.Int64))
