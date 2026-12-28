# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile with both native modules loaded; run only in a fresh subprocess."""

import ctypes
import faulthandler
from pathlib import Path
import resource
import sys

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
faulthandler.enable()
sys.path.insert(0, sys.argv[2])

mode = sys.argv[1]
if mode == "torch-first":
    import torch
    import catlass.tla as tla

    tag = torch.__version__
elif mode == "catlass-first":
    import catlass.tla as tla
    import torch

    tag = torch.__version__
elif mode == "preload-global":
    ctypes.CDLL(sys.argv[3], mode=ctypes.RTLD_GLOBAL)
    import catlass.tla as tla

    tag = Path(sys.argv[3]).name
else:
    raise ValueError(f"Unsupported mode: {mode}")


@tla.kernel
def empty_kernel():
    pass


compiled = tla.compile(empty_kernel, options="--npu-arch 3510")
assert Path(compiled.artifacts.BINARY).read_bytes().startswith(b"\x7fELF")
print("COMPILE_OK", tag, flush=True)
