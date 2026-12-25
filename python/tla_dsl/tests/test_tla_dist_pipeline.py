# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the optional native pipeline with the same live context as a TLA kernel."""

import subprocess
from importlib import import_module
from pathlib import Path

import pytest

from catlass import compiler_bridge, tla
from catlass.base_dsl import BaseDSL


def _make_kernel():
    from catlass import tla_dist

    @tla.kernel
    def kernel(communicate: tla.Constexpr):
        with tla.vector():
            tla.pipe_barrier(tla.pipes.ALL)
            if communicate:
                tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams())

    return kernel


def test_dist_plugin_matches_compiler_and_lowers_live_module():
    compiler = Path(__file__).resolve().parents[1] / "csrc/mlir/build/tools/tla-compile/TlaCompile"
    enabled = "--rdma-backend" in subprocess.check_output([compiler, "--help"], text=True)
    if not enabled:
        with pytest.raises(ImportError, match="--enable-dist"):
            import_module("catlass.tla_dist")
        return

    from catlass.tla_dist import _pipeline

    kernel = _make_kernel()
    for communicate in (False, True):
        lowered = BaseDSL()._lower(kernel.fn, kind=kernel.kind, type_args=(communicate,))
        cli = subprocess.run(
            [compiler, "-", "-o", "-"], input=lowered.asm(generic=True), text=True, capture_output=True, check=True
        )
        native = compiler_bridge.lower_tlair_module_to_mlir(
            lowered.module, pipeline_extension=_pipeline.extension if communicate else None
        )
        assert native.runtime_metadata.kernel_mode == "aiv"
        for output in (native.lowered_mlir, cli.stdout):
            assert ("call @shmem_udma_quiet(" in output) == communicate
            assert "tla_dist.quiet" not in output


def test_auto_sync_rejects_only_specializations_with_communication():
    pipeline = pytest.importorskip("catlass.tla_dist._pipeline", exc_type=ImportError)
    kernel = tla.kernel(auto_sync="v0")(_make_kernel().fn)

    def lower(communicate):
        lowered = BaseDSL()._lower(kernel.fn, kind=kernel.kind, options=kernel.options, type_args=(communicate,))
        return compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=pipeline.extension)

    assert lower(False).runtime_metadata.kernel_mode == "aiv"
    with pytest.raises(
        compiler_bridge.BridgeLoweringError, match="auto_sync cannot be combined with tla_dist operations"
    ):
        lower(True)
