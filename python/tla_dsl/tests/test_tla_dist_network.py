# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the actual UDMA and RDMA kernels without initializing an NPU."""

import pytest

from catlass import execution, tla
from catlass.tla_dist import _bc_compile, _rdma
from end_to_end.tla_dist import tla_dist_network as net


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
    if test.kernel in (net.batch_get_observe, net.get_then_put):
        args.append(tensor(test.dst_stride))
    args.append(tla.Int32(1))
    if test.kernel is net.empty_copy:
        args.append(tla.Int32(0))
    args.append(test.case)
    return tuple(args)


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
    quiet_count = 2 if test.kernel is net.get_then_put else 3 if test.kernel is net.repeated_quiet else 1
    assert lowered.count(f"call @shmem_{transport}_quiet(") == quiet_count
    if isinstance(test.case, net.MultiSubmitRemoteCase) and test.case.aggregate:
        # Both the round and tile loops must run on device with a single shared state.
        assert raw.count("tla_dist.submit_state") == 1
        batch = raw.split("tla_dist.submit_state")[1].split("tla_dist.quiet")[0]
        assert batch.count("scf.for") == 2
        assert "scf.if" in batch
        for action in ("defer", "submit"):
            assert lowered.count(f"call @shmem_udma_{test.case.mode}_{action}(") == 1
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
