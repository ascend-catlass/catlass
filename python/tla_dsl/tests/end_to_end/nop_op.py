# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile and execute scalar NOP sequences on AIC and AIV.

For instruction-level inspection, run `llvm-objdump -d` on a printed
kernel_binary_path. With --count 4, each core's object should contain 4 NOPs
between the 2 BAR.ALL instructions.
"""

import argparse

import catlass.tla as tla


@tla.kernel
def nop_kernel(out: tla.Tensor, cube: tla.Constexpr, count: tla.Constexpr) -> None:
    if cube:
        with tla.cube():
            tla.nop(count)
            out[0] = count
    else:
        with tla.vector():
            tla.nop(count)
            out[0] = count


def main():
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--count", type=int, default=None, help="Run only this NOP count on each core")
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    counts = (-2, 0, 1, 4) if args.count is None else (args.count,)
    for cube in (False, True):
        for count in counts:
            output = torch.full((1,), -100, dtype=torch.int32, device="npu")
            tensor = from_dlpack(output, layout_tag=tla.arch.RowMajor)
            artifact = tla.compile(nop_kernel, tensor, cube, count, options="--npu-arch 3510")
            artifact(tensor, block_num=1)
            torch.npu.synchronize()
            actual = output.cpu().item()
            if actual != count:
                raise AssertionError(f"NOP kernel mismatch on cube={cube}, count={count}: {actual}")
            print(f"PASS: cube={cube}, count={count}: {artifact.kernel_binary_path}", flush=True)


if __name__ == "__main__":
    main()
