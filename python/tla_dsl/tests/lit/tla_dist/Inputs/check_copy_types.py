# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the exact integer and FP64 copy symbols selected by lowering."""

import subprocess
import sys
from pathlib import Path

fixtures = Path(__file__).resolve().parents[1]
types = [(f"{p}i{bits}", f"{p}int{bits}_t") for bits in (8, 16, 32, 64) for p in ("", "u")]
types.append(("f64", "float64_bits_t"))
for route in ("mte", "rdma", "udma"):
    if route == "mte":
        ir = (
            (fixtures / "remote-copy.mlir")
            .read_text()
            .replace(", atomic_add", "")
            .replace("size_bytes = 512", "size_bytes = 2048")
        )
        stems = [
            "remote_get_gm_row_major_to_gm_row_major",
            "remote_put_gm_row_major_to_gm_row_major",
            "remote_get_gm_row_major_to_ub_row_major",
            "remote_put_ub_row_major_to_gm_row_major",
        ]
    else:
        ir = (fixtures / f"{route}.test").read_text().split("//--- copy.mlir", 1)[1].split("//---", 1)[0]
        stems = [f"{route}_{mode}" for mode in ("get", "put")]
    for name, symbol in types:
        typed = (
            ir.replace("ptr<f32,", f"ptr<{name},") if route == "mte" else ir.replace("ptr<f32, gm", f"ptr<{name}, gm")
        )
        output = subprocess.run(
            [sys.argv[1], "-", "-o", "-"], input=typed, text=True, stdout=subprocess.PIPE, check=True
        ).stdout
        for stem in stems:
            call = f"call @shmem_{stem}_{symbol}("
            if call not in output:
                raise ValueError(f"{name} {route}: missing {call}")
