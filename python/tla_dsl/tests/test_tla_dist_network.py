# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the actual UDMA and RDMA kernels without initializing an NPU."""

import hashlib
import json
import multiprocessing
from unittest.mock import Mock, patch

import pytest
from end_to_end.tla_dist import tla_dist_network as net
from end_to_end.tla_dist.tla_dist_runtime import Runtime

from catlass import execution, tla
from catlass.tla_dist import _bc_compile, _rdma


def kernel_args(test):
    def tensor(stride):
        value = tla.make_fake_tensor(
            tla.Float32,
            (test.total_rows, stride),
            (stride, 1),
            addrspace=tla.AddressSpace.gm,
            layout_tag=tla.arch.RowMajor,
        )
        return value.mark_layout_dynamic() if test.dynamic else value

    args = [tensor(test.dst_stride), tensor(test.src_stride)]
    if test.kernel is net.credit_order:
        args.append(
            tla.make_fake_tensor(
                tla.Int32,
                (1, 5),
                (5, 1),
                addrspace=tla.AddressSpace.gm,
                layout_tag=tla.arch.RowMajor,
            )
        )
    elif test.kernel in (net.batch_get_observe, net.get_then_put):
        args.append(tensor(test.dst_stride))
    args.append(tla.Int32(1))
    if test.kernel is net.empty_copy:
        args.append(tla.Int32(0))
    args.append(test.case)
    return tuple(args)


def _rank_runtime(rank):
    torch = Mock()
    torch.distributed.get_rank.return_value = rank
    torch.distributed.get_world_size.return_value = 2
    return Runtime(torch)


def _compile_get(runtime):
    test = next(case for case in net.iter_cases("udma") if case.name == "basic/get")
    return runtime.compile(test.kernel, *kernel_args(test))


def _compile_on_rank(rank, barrier):
    runtime = _rank_runtime(rank)
    compile_module = execution.compile_module_to_kernel

    def compile_together(*args, **kwargs):
        # Both ranks must miss the cache before either can publish its binary.
        barrier.wait()
        return compile_module(*args, **kwargs)

    with patch.object(execution, "compile_module_to_kernel", compile_together):
        artifact = _compile_get(runtime)
    runtime.dist.all_gather_object.assert_called_once_with([None, None], None)
    assert artifact.jit_module.kernel_binary_data.startswith(b"\x7fELF")


def test_ranks_compile_into_shared_cache(isolated_compile_cache, monkeypatch):
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=60)
    ranks = [ctx.Process(target=_compile_on_rank, args=(rank, barrier)) for rank in range(2)]
    for process in ranks:
        process.start()
    try:
        for process in ranks:
            process.join(timeout=120)
            assert process.exitcode == 0
    finally:
        for process in ranks:
            if process.is_alive():
                process.kill()
                process.join()

    (manifest_path,) = isolated_compile_cache.glob("*/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert {"kernel.o", "lowered.mlir"} <= manifest["artifact_sha256"].keys()
    for name, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((manifest_path.parent / name).read_bytes()).hexdigest() == digest

    # Require disk reuse even if another test compiled the same kernel.
    monkeypatch.setattr(execution, "_MEMORY_COMPILE_CACHE", {})
    with patch.object(execution, "compile_module_to_kernel", side_effect=AssertionError("unexpected rebuild")):
        restored = _compile_get(_rank_runtime(0))
    assert restored.jit_module.kernel_binary_data == (manifest_path.parent / "kernel.o").read_bytes()


@pytest.mark.parametrize("rank", [0, 1])
def test_compile_failure_reaches_all_ranks(rank, monkeypatch):
    runtime = _rank_runtime(rank)
    message = "compilation failed: ValueError: invalid kernel"

    def gather(errors, local_error):
        assert local_error == (message if rank == 1 else None)
        errors[1] = message

    runtime.dist.all_gather_object.side_effect = gather
    monkeypatch.setattr(tla, "compile", Mock(side_effect=ValueError("invalid kernel") if rank == 1 else None))
    with pytest.raises(RuntimeError, match=f"rank 1: {message}"):
        runtime.compile(net.copy_kernel)
    runtime.dist.all_gather_object.assert_called_once()


@pytest.mark.parametrize(
    "transport,test",
    [
        pytest.param(transport, test, id=f"{transport}/{test.name}")
        for transport in ("rdma", "udma")
        for test in net.iter_cases(transport)
    ],
)
def test_e2e_kernel_compiles(compile_ir, transport, test):
    raw = test.kernel.dump_mlir(type_args=kernel_args(test))
    lowered = compile_ir(raw, backend="XSCALE" if transport == "rdma" else None)
    assert "tla_dist." not in lowered
    quiet_count = (
        2
        if test.kernel in (net.get_then_put, net.credit_order)
        else 3
        if test.kernel is net.repeated_quiet
        else 1
    )
    assert lowered.count(f"call @shmem_{transport}_quiet(") == quiet_count
    if isinstance(test.case, net.MultiSubmitRemoteCase) and test.case.aggregate:
        # Both the round and tile loops must run on device with a single shared state.
        assert raw.count("tla_dist.submit_state") == 1
        batch = raw.split("tla_dist.submit_state")[1].split("tla_dist.quiet")[0]
        assert batch.count("scf.for") == 2
        assert "scf.if" in batch
        suffixes = ("_ro", "_so_fence") if test.case.ordered else ("", "")
        for action, suffix in zip(("defer", "submit"), suffixes, strict=True):
            assert lowered.count(f"call @shmem_udma_{test.case.mode}_{action}{suffix}(") == 1
        return
    if test.kernel is net.credit_order:
        assert lowered.count("call @shmem_udma_put_ro(") == 1
        assert lowered.count("call @shmem_udma_put_so_fence(") == 1
        return
    expected = {"get", "put"} if test.kernel in (net.mixed_get_put, net.get_then_put) else {test.case.mode}
    directions = {direction for direction in ("get", "put") if f"call @shmem_{transport}_{direction}(" in lowered}
    assert directions == expected


@pytest.fixture
def shmem_backend(request, monkeypatch):
    # Select an offline target without replacing the installed SHMEM headers.
    config = _rdma.RdmaConfig(request.param, 1 if request.param == "HNS_1825" else None)
    monkeypatch.setattr(_rdma, "get_rdma_config", lambda: config)
    monkeypatch.setattr(_bc_compile, "get_rdma_config", lambda: config)


@pytest.mark.parametrize(
    ("shmem_backend", "test"),
    [
        pytest.param(backend, test, id=f"{backend}/{test.name}")
        for backend, transport in (("NONE", "udma"), ("XSCALE", "rdma"), ("HNS_1825", "rdma"))
        for test in net.iter_cases(transport)
        if transport == "rdma" or test.name.startswith(("basic/", "multi-qp/", "defer-submit/"))
    ],
    indirect=["shmem_backend"],
)
def test_e2e_kernel_links(isolated_compile_cache, shmem_backend, test):
    artifact = tla.compile(test.kernel, *kernel_args(test))
    assert artifact.kernel_binary_path.read_bytes().startswith(b"\x7fELF")


@pytest.mark.parametrize("shmem_backend", ["NONE"], indirect=True)
def test_rdma_requires_enabled_backend(isolated_compile_cache, shmem_backend):
    test = next(net.iter_cases("rdma"))
    with pytest.raises(execution.TlaKernelCompileError, match="RDMA is not enabled"):
        tla.compile(test.kernel, *kernel_args(test))
