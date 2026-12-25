# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Multi-rank SHMEM test utilities for torchrun on Ascend 950."""

import argparse
import os
from contextlib import contextmanager
from datetime import timedelta

from catlass import tla


class Runtime:
    def __init__(self, torch):
        self.torch = torch
        self.dist = torch.distributed
        self.shmem = None
        self.rank = self.dist.get_rank()
        self.world_size = self.dist.get_world_size()

    def check_errors(self, error):
        errors = [None] * self.world_size
        self.dist.all_gather_object(errors, error)
        failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
        if failures:
            raise RuntimeError("\n".join(failures))

    def compile(self, kernel, *args):
        # Serialize writers to the shared kernel cache in this test harness.
        for rank in range(self.world_size):
            error = None
            if self.rank == rank:
                try:
                    artifact = tla.compile(kernel, *args)
                except Exception as exc:
                    error = f"compilation failed: {type(exc).__name__}: {exc}"
            self.check_errors(error)
        return artifact

    def launch(self, artifact, *args):
        error = None
        try:
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"input synchronization failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        self.shmem.aclshmem_barrier_all()
        error = None
        try:
            artifact(*args, block_num=1)
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"kernel execution failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        # All ranks have completed their kernels before receivers inspect remote writes.
        self.shmem.aclshmem_barrier_all()

    def assert_equal(self, actual, expected):
        error = None
        try:
            self.torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        except Exception as exc:
            error = f"result comparison failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)

    @contextmanager
    def allocations(self):
        tensors = []

        def allocate(shape, dtype=None):
            tensor = self.shmem.aclshmem_create_tensor(
                shape, dtype=dtype or self.torch.float32, device_id=self.device_id
            )
            tensors.append(tensor)
            return tensor

        try:
            yield allocate
        finally:
            # All kernels and comparisons finish before any rank frees memory.
            self.torch.npu.synchronize()
            self.dist.barrier()
            for tensor in reversed(tensors):
                self.shmem.aclshmem_free_tensor(tensor)


def _init_shmem(runtime, shmem, uid, transport):
    size = 64 * 1024 * 1024
    if transport == "mte":
        status = shmem.aclshmem_init_using_unique_id(runtime.rank, runtime.world_size, size, uid)
    else:
        engine = {"udma": shmem.OpEngineType.UDMA, "rdma": shmem.OpEngineType.ROCE}[transport]
        attr = shmem.InitAttr()
        status = shmem.aclshmemx_set_attr_uniqueid_args(
            runtime.rank, runtime.world_size, size, shmem.UniqueId.from_bytes(uid), attr
        )
        if status != 0:
            raise RuntimeError(f"aclshmemx_set_attr_uniqueid_args failed with status {status}")
        status = shmem.aclshmemx_set_qp_num(engine, 2)
        if status != 0:
            raise RuntimeError(f"aclshmemx_set_qp_num failed with status {status}")
        attr.option_attr.data_op_engine_type = engine
        status = shmem.aclshmemx_init_attr(shmem.InitMode.UNIQUEID, attr)
    if status != 0:
        raise RuntimeError(f"SHMEM initialization failed with status {status}")


@contextmanager
def initialized_runtime(transport="mte"):
    import torch
    import torch_npu  # noqa: F401

    torch.distributed.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
    try:
        runtime = Runtime(torch)
        error = None
        try:
            runtime.device_id = int(os.environ["LOCAL_RANK"])
            torch.npu.set_device(runtime.device_id)
            import shmem

            status = shmem.set_conf_store_tls(False, "")
            if status != 0:
                raise RuntimeError(f"set_conf_store_tls failed with status {status}")
            uid = [shmem.aclshmem_get_unique_id() if runtime.rank == 0 else None]
        except Exception as exc:
            error = f"setup failed: {type(exc).__name__}: {exc}"
        runtime.check_errors(error)
        runtime.dist.broadcast_object_list(uid, src=0)
        try:
            _init_shmem(runtime, shmem, uid[0], transport)
        except Exception as exc:
            error = f"SHMEM initialization failed: {type(exc).__name__}: {exc}"
        runtime.check_errors(error)
        runtime.shmem = shmem
        try:
            yield runtime
        finally:
            torch.npu.synchronize()
            status = shmem.aclshmem_finalize()
            if status != 0:
                raise RuntimeError(f"aclshmem_finalize failed with status {status}")
    finally:
        torch.distributed.destroy_process_group()


def run_cases(description, iter_cases, run, *, transports):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--transport", choices=transports, default=transports[0])
    parser.add_argument("--list", action="store_true", help="list cases without initializing SHMEM or an NPU")
    parser.add_argument("--case", default="", help="run cases whose names contain this substring")
    args = parser.parse_args()
    cases = [case for case in iter_cases(args.transport) if args.case in case.name]
    if not cases:
        parser.error(f"no cases match {args.case!r}")
    if args.list:
        for case in cases:
            print(case.name)
        return
    if int(os.environ.get("WORLD_SIZE", "1")) < 2 or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2 (or more ranks)")
    with initialized_runtime(args.transport) as runtime:
        for test in cases:
            if runtime.rank == 0:
                print(f"RUN  {test.name}", flush=True)
            with runtime.allocations() as allocate:
                run(runtime, allocate, test)
            if runtime.rank == 0:
                print(f"PASS {test.name}", flush=True)
        if runtime.rank == 0:
            print(f"{len(cases)} passed", flush=True)
