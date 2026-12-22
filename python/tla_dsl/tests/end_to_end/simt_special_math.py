# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check FP32 SIMT special math against float64 CPU references on Ascend 950."""

import argparse
import math

import catlass.tla as tla

_INPUTS = (
    -math.inf,
    -20.0,
    -8.0,
    -1.0000001192092896,
    -1.0,
    -0.9999999403953552,
    -0.75,
    -0.25,
    -1e-8,
    -0.0,
    0.0,
    1e-8,
    0.25,
    0.75,
    0.9999999403953552,
    1.0,
    1.0000001192092896,
    4.0,
    8.0,
    9.0,
    20.0,
    88.0,
    math.inf,
    math.nan,
)


@tla.kernel
def _kernel(src: tla.Tensor, erfc: tla.Tensor, erfinv: tla.Tensor, expm1: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            erfc[tid] = tla.math.erfc(x)
            erfinv[tid] = tla.math.erfinv(x)
            expm1[tid] = tla.math.expm1(x)


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    inputs = torch.zeros(32, dtype=torch.float32)
    inputs[: len(_INPUTS)] = torch.tensor(_INPUTS, dtype=torch.float32)
    src = inputs.to("npu")
    outputs = tuple(torch.full_like(src, -123.0) for _ in range(3))
    bound = tuple(from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, *outputs))
    artifact = tla.compile(_kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()

    for name, output in zip(("erfc", "erfinv", "expm1"), outputs, strict=True):
        expected = getattr(torch, name)(inputs.double()).float()
        torch.testing.assert_close(
            output.cpu(),
            expected,
            rtol=1e-6,
            atol=0,
            equal_nan=True,
            msg=lambda message: f"{name}\n{message}",
        )
        print(f"SIMT {name}: {len(inputs)} FP32 inputs passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
