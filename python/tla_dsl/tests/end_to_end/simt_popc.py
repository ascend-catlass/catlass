# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the SIMT population count for uint32 and uint64 inputs on Ascend 950."""

import argparse
import random

import catlass.tla as tla

_THREADS = 128
_U32_EDGES = (
    0,
    1,
    2,
    0xF,
    0xFF,
    0xFFFF,
    0x7FFFFFFF,
    0x80000000,
    0xFFFFFFFF,
    0xF0F0F0F0,
    0xAAAAAAAA,
    0x55555555,
    0x00010001,
)
_U64_EDGES = (
    0,
    1,
    2,
    0xFFFFFFFF,
    0x100000000,
    0x8000000000000000,
    0xFFFFFFFFFFFFFFFF,
    0xAAAAAAAAAAAAAAAA,
    0x5555555555555555,
    0x0F0F0F0F0F0F0F0F,
    0xFFFF0000FFFF0000,
)


@tla.kernel
def _kernel(src32: tla.Tensor, src64: tla.Tensor, dst32: tla.Tensor, dst64: tla.Tensor) -> None:
    with tla.vector():  # noqa: SIM117 - preserve region nesting
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst32[tid] = tla.arch.popc(src32[tid])
            dst64[tid] = tla.arch.popc(src64[tid])


def _values(edges, rng, width):
    values = list(edges)
    values.extend(rng.randrange(0, 1 << width) for _ in range(_THREADS - len(values)))
    return values


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    rng = random.Random(_THREADS)
    values32 = _values(_U32_EDGES, rng, 32)
    values64 = _values(_U64_EDGES, rng, 64)
    # Signed Torch storage transports the full unsigned range bit-exactly.
    host32 = torch.tensor([v if v < (1 << 31) else v - (1 << 32) for v in values32], dtype=torch.int32)
    host64 = torch.tensor([v if v < (1 << 63) else v - (1 << 64) for v in values64], dtype=torch.int64)
    src32 = host32.view(torch.uint32).to("npu")
    src64 = host64.view(torch.uint64).to("npu")
    dst32 = torch.full((_THREADS,), -123, dtype=torch.int32, device="npu")
    dst64 = torch.full((_THREADS,), -123, dtype=torch.int32, device="npu")
    bound = (
        from_dlpack(src32, layout_tag=tla.arch.RowMajor),
        from_dlpack(src64, layout_tag=tla.arch.RowMajor),
        from_dlpack(dst32, layout_tag=tla.arch.RowMajor),
        from_dlpack(dst64, layout_tag=tla.arch.RowMajor),
    )
    artifact = tla.compile(_kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()

    expected32 = torch.tensor([v.bit_count() for v in values32], dtype=torch.int32)
    expected64 = torch.tensor([v.bit_count() for v in values64], dtype=torch.int32)
    torch.testing.assert_close(dst32.cpu(), expected32, rtol=0, atol=0, msg=lambda m: f"uint32\n{m}")
    torch.testing.assert_close(dst64.cpu(), expected64, rtol=0, atol=0, msg=lambda m: f"uint64\n{m}")
    print(f"SIMT tla.arch.popc: {_THREADS} uint32 and {_THREADS} uint64 inputs passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
