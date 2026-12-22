# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MTE frontend contracts and public compilation of one-sided copies."""

import json
from pathlib import Path

import pytest

from catlass import execution, tla, tla_dist
from catlass.execution_lowering import TlaLoweringError
from catlass.tla_dist import _bc_compile, _pipeline


def _view(dtype=tla.Float32, space=tla.AddressSpace.gm, stride=(24, 1), layout=tla.arch.RowMajor):
    return tla.make_fake_tensor(
        dtype, (5, 13), stride, addrspace=space, origin_shape=(5, 13), coord=(0, 0), layout_tag=layout
    )


def _ir(direction="get", *, src=None, dst=None, workspace=True, scratch=None, pe=None, event=2, **options):
    copy = tla_dist.get_nbi if direction == "get" else tla_dist.put_nbi

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, ub: tla.Tensor, peer):
        with tla.vector():
            params = tla_dist.params.MTERemoteCopyParams(
                ub_workspace=ub if workspace else None, event_id=event, **options
            )
            copy(dst, src, peer, params)

    return kernel.dump_mlir(
        type_args=(
            dst if dst is not None else _view(),
            src if src is not None else _view(),
            scratch if scratch is not None else _view(space=tla.AddressSpace.ub),
            pe if pe is not None else tla.Int32(1),
        )
    )


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16,
        tla.BFloat16,
        tla.Float32,
        tla.Float64,
        tla.Int8,
        tla.Int16,
        tla.Int32,
        tla.Int64,
        tla.UInt8,
        tla.UInt16,
        tla.UInt32,
        tla.UInt64,
    ],
)
def test_gm_tiles(direction, dtype):
    text = _ir(direction, src=_view(dtype), dst=_view(dtype), scratch=_view(dtype, tla.AddressSpace.ub), event=7)
    assert f"tla_dist.{direction}_nbi" in text
    assert 'transport = "mte"' in text
    assert "event_id = 7 : i32" in text


@pytest.mark.parametrize("dtype", [tla.Int16, tla.Int32, tla.Int64, tla.UInt16, tla.UInt32, tla.UInt64])
def test_runtime_rank(dtype):
    text = _ir(pe=dtype(1))
    assert ", i32, i32," in next(line for line in text.splitlines() if "tla_dist.get_nbi" in line)


def test_direct_transfers():
    ub = _view(space=tla.AddressSpace.ub)
    get = _ir(dst=ub, workspace=False, event=None)
    put = _ir("put", src=ub, workspace=False, event=None, compact=True)
    assert "tla_dist.get_nbi" in get and "event_id" not in get
    assert "tla_dist.put_nbi" in put and "event_id" not in put and "compact" in put


@pytest.mark.parametrize(
    ("kwargs", "diagnostic"),
    [
        ({"event": None}, "both ub_workspace and event_id"),
        ({"workspace": False}, "both ub_workspace and event_id"),
        ({"event": 8}, "event_id"),
        ({"event": -1}, "event_id"),
        ({"event": True}, "event_id"),
        ({"compact": True}, "compact requires UB to GM"),
        ({"compact": 1}, "bool compact"),
        ({"atomic_mode": tla.params.AtomicMode.MAX}, "AtomicMode.NONE"),
        ({"pe": tla.Float32(1.5)}, "integer rank"),
        ({"pe": tla.Bool(True)}, "integer rank"),
    ],
)
def test_invalid_parameters(kwargs, diagnostic):
    with pytest.raises(TlaLoweringError, match=diagnostic):
        _ir(**kwargs)


def test_requires_vector_scope():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        tla_dist.get_nbi(dst, src, 1, tla_dist.params.MTERemoteCopyParams())

    with pytest.raises(TlaLoweringError, match="tla.vector"):
        kernel.dump_mlir(type_args=(_view(space=tla.AddressSpace.ub), _view()))


def test_invalid_tensor_routes():
    ub = _view(space=tla.AddressSpace.ub)
    with pytest.raises(TlaLoweringError, match="remote GM source"):
        _ir(src=ub)
    with pytest.raises(TlaLoweringError, match="remote GM destination"):
        _ir("put", dst=ub)
    with pytest.raises(TlaLoweringError, match="direct UB transfers"):
        _ir(dst=ub)
    with pytest.raises(TlaLoweringError, match="32-byte aligned UB row stride"):
        _ir(dst=_view(space=tla.AddressSpace.ub, stride=(13, 1)), workspace=False, event=None)
    with pytest.raises(TlaLoweringError, match="atomic ADD"):
        _ir(dst=ub, workspace=False, event=None, atomic_mode=tla.params.AtomicMode.ADD)
    with pytest.raises(TlaLoweringError, match="atomic ADD"):
        _ir("put", src=ub, workspace=False, event=None, compact=True, atomic_mode=tla.params.AtomicMode.ADD)
    with pytest.raises(TlaLoweringError, match="identical"):
        _ir(src=_view(tla.UInt32), dst=_view(tla.Int32))
    with pytest.raises(TlaLoweringError, match="UB workspace"):
        _ir(scratch=_view())
    with pytest.raises(TlaLoweringError, match="UB workspace"):
        _ir(scratch=_view(tla.Int32, tla.AddressSpace.ub))
    with pytest.raises(TlaLoweringError, match="row-major"):
        _ir(src=_view(stride=(1, 5), layout=tla.arch.ColumnMajor))
    with pytest.raises(TlaLoweringError, match="column stride"):
        _ir(dst=_view(stride=(32, 2)))


@tla.kernel
def _transfer(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, direction: tla.Constexpr, mixed: tla.Constexpr):
    if tla.const_expr(mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.const_expr(direction != "local"):
            buf = tla.allocate(80, tla.Float32, tla.AddressSpace.ub, 32)
            tile = tla.make_tensor(
                buf, tla.make_layout(tla.make_shape(5, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
            )
            params = tla_dist.params.MTERemoteCopyParams(ub_workspace=tile, event_id=2)
            if tla.const_expr(direction == "get"):
                tla_dist.get_nbi(dst, src, pe, params)
            else:
                tla_dist.put_nbi(dst, src, pe, params)
        tla.pipe_barrier(tla.pipes.ALL)


def _compile(direction, mixed=False, kernel=_transfer):
    return tla.compile(kernel, _view(stride=(32, 1)), _view(), tla.Int32(1), direction, mixed)


@pytest.mark.parametrize(("direction", "mixed", "suffix"), [("get", False, "aiv"), ("put", True, "mix_aiv")])
def test_compile_and_reuse_communication_binary(direction, mixed, suffix, monkeypatch, isolated_compile_cache):
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    compiled = _compile(direction, mixed)
    assert compiled.kernel_binary_path.read_bytes().startswith(b"\x7fELF")
    manifest = json.loads((compiled.artifacts.cache_dir / "manifest.json").read_text())
    helpers = [Path(p).name for p in manifest["helper_bitcode_files"] if Path(p).name.startswith("shmem.")]
    assert helpers == [f"shmem.{suffix}.c310.bc"]
    assert f"call @shmem_remote_{direction}_gm_row_major_to_gm_row_major_float" in compiled.artifacts.LLVM

    def unexpected(*args, **kwargs):
        pytest.fail("a warm cache must not recompile the kernel")

    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    monkeypatch.setattr(execution, "_run_tla_lowering_to_mlir", unexpected)
    assert _compile(direction, mixed).cache_key == compiled.cache_key
    execution._MEMORY_COMPILE_CACHE.clear()
    assert _compile(direction, mixed).cache_key == compiled.cache_key


def test_cache_identity_and_compute_specialization(monkeypatch, isolated_compile_cache):
    compiled = _compile("get")
    local = _compile("local")
    fingerprint = execution._tool_fingerprint
    for name in (Path(_pipeline.__file__).name, "shmem.aiv.c310.bc", "shmem.mix_aiv.c310.bc"):
        with monkeypatch.context() as patch:
            patch.setattr(
                execution, "_tool_fingerprint", lambda p, name=name: "changed" if p.name == name else fingerprint(p)
            )
            assert _compile("get").cache_key != compiled.cache_key
            assert _compile("local").cache_key == local.cache_key

    def missing():
        raise RuntimeError("missing communication inputs")

    monkeypatch.setattr(_bc_compile, "get_bitcodes", missing)
    assert _compile("local").cache_key == local.cache_key
    with pytest.raises(execution.TlaKernelCompileError, match="missing communication inputs"):
        _compile("get")


def test_auto_sync_checks_specialized_kernel():
    kernel = tla.kernel(auto_sync="v0")(_transfer.fn)
    _compile("local", kernel=kernel)
    with pytest.raises(execution.TlaKernelCompileError, match="auto_sync cannot be combined"):
        _compile("put", kernel=kernel)
