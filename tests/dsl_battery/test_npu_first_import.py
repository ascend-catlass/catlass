# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""On-device regression: initialize torch.npu before first catlass import."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.npu

_PROBE_SCRIPT = """
import sys

import torch
import torch_npu  # noqa: F401

device = int(sys.argv[1])
torch.npu.set_device(device)
src = torch.arange(64, dtype=torch.float32, device=f"npu:{device}")
dst = torch.zeros_like(src)

assert "catlass" not in sys.modules, "catlass must be imported after NPU initialization"

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def add_one(source: tla.Tensor, destination: tla.Tensor):
    pointer = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
    local = tla.make_tensor_like(pointer, source, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(local, source)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            local.store(local.load() + 1.0)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(destination, local)
        tla.pipe_barrier(tla.pipes.ALL)


compiled = tla.compile(
    add_one,
    from_dlpack(src, layout_tag=tla.arch.RowMajor),
    from_dlpack(dst, layout_tag=tla.arch.RowMajor),
    options="--npu-arch 3510",
)
compiled(
    from_dlpack(src, layout_tag=tla.arch.RowMajor),
    from_dlpack(dst, layout_tag=tla.arch.RowMajor),
    block_num=1,
)
torch.npu.synchronize()
torch.testing.assert_close(dst.cpu(), src.cpu() + 1.0, rtol=0, atol=0)
print("NPU_FIRST_OK", flush=True)
""".lstrip()


def test_npu_init_before_catlass_import(device: int, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    existing_cache = Path(os.environ.get("CATLASS_DSL_CACHE_DIR", Path.home() / ".cache" / "catlass"))
    existing_bc = existing_cache / "bc"
    if existing_bc.is_dir():
        (cache_dir / "bc").symlink_to(existing_bc, target_is_directory=True)

    probe = tmp_path / "npu_first_probe.py"
    probe.write_text(_PROBE_SCRIPT, encoding="utf-8")

    env = os.environ.copy()
    env.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
    env["CATLASS_DSL_CACHE_DIR"] = str(cache_dir)
    env["CATLASS_DSL_FORCE_RECOMPILE"] = "1"

    result = subprocess.run(
        [sys.executable, str(probe), str(device)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NPU_FIRST_OK" in result.stdout
