# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the SIMT f32 sign-bit test against float32 bit patterns on Ascend 950."""

import argparse

import catlass.tla as tla

_THREADS = 64
_FLOAT_BITS = (
    0x00000000,  # +0
    0x80000000,  # -0
    0x7F800000,  # +inf
    0xFF800000,  # -inf
    0x7FC00001,  # quiet NaN, positive
    0xFFC00001,  # quiet NaN, negative
    0x7F800001,  # signaling NaN, positive
    0xFF800001,  # signaling NaN, negative
    0x00000001,  # smallest positive subnormal
    0x80000001,  # smallest negative subnormal
    0x007FFFFF,  # largest positive subnormal
    0x807FFFFF,  # largest negative subnormal
    0x00800000,  # smallest positive normal
    0x80800000,  # smallest negative normal
    0x7F7FFFFF,  # largest finite float
    0xFF7FFFFF,  # negative largest finite float
    0x3F800000,  # +1
    0xBF800000,  # -1
    0x40490FDB,  # +pi
    0xC0490FDB,  # -pi
)


@tla.kernel
def _kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.signbit(src[tid])


def run(device: int) -> None:
    import numpy as np
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    bits = (list(_FLOAT_BITS) + list(range(0x3F800000, 0x3F800000 + _THREADS)))[:_THREADS]
    raw = np.asarray(bits, dtype=np.uint32)
    expected = torch.from_numpy(((raw >> 31) & 1).astype(np.int32))
    inputs = torch.from_numpy(raw.view(np.float32).copy())
    src = inputs.to("npu")
    output = torch.full((_THREADS,), -123, dtype=torch.int32, device="npu")
    bound = (
        from_dlpack(src, layout_tag=tla.arch.RowMajor),
        from_dlpack(output, layout_tag=tla.arch.RowMajor),
    )
    artifact = tla.compile(_kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    actual = output.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda m: f"tla.math.signbit\n{m}")
    print(f"SIMT tla.math.signbit: {_THREADS} float32 bit patterns passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
