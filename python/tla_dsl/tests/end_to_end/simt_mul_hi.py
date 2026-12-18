# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check SIMT high integer products and output guards on Ascend 950."""

import argparse
from itertools import product
import random

import catlass.tla as tla

_THREADS = 128
_GUARD = 16
_SENTINEL = -13


def _make_kernel(count):
    @tla.kernel
    def mul_hi(lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
                tid, _, _ = tla.arch.thread_idx()
                for i in tla.range(tid, count, _THREADS):
                    dst[_GUARD + i] = tla.arch.mul_hi(lhs[i], rhs[i])

    return mul_hi


def _operands(width, signed, count):
    high_bit = 1 << (width - 1)
    if signed:
        low, high = -high_bit, high_bit - 1
        edges = (low, low + 1, -(1 << (width // 2)), -2, -1, 0, 1, 2, high)
    else:
        low, high = 0, 2 * high_bit - 1
        edges = (0, 1, 2, 1 << (width // 2), high_bit - 1, high_bit, high_bit + 1, high - 1, high)
    pairs = list(product(edges, repeat=2))
    rng = random.Random(width)
    pairs.extend((rng.randint(low, high), rng.randint(low, high)) for _ in range(count - len(pairs)))
    return pairs


def _signed_bits(value, width):
    return value - (1 << width) if value >= (1 << (width - 1)) else value


def _check_case(torch, from_dlpack, width, signed, count):
    label = f"{'i' if signed else 'u'}{width} count={count}"
    print(f"Checking simt_mul_hi {label}")
    pairs = _operands(width, signed, count)
    # Use signed Torch storage for bit-exact transport of the full unsigned range.
    storage_type = getattr(torch, f"int{width}")
    input_type = storage_type if signed else getattr(torch, f"uint{width}")
    lhs = torch.tensor([_signed_bits(a, width) for a, _ in pairs], dtype=storage_type, device="npu")
    rhs = torch.tensor([_signed_bits(b, width) for _, b in pairs], dtype=storage_type, device="npu")
    output = torch.full((count + 2 * _GUARD,), _SENTINEL, dtype=storage_type, device="npu")
    tensors = [from_dlpack(buffer.view(input_type), layout_tag=tla.arch.RowMajor) for buffer in (lhs, rhs, output)]

    artifact = tla.compile(_make_kernel(count), *tensors, options="--npu-arch 3510")
    artifact(*tensors, block_num=1)
    torch.npu.synchronize()

    # Python integers retain the entire product, including 128-bit results.
    expected = [_signed_bits((a * b) >> width, width) for a, b in pairs]
    reference = [_SENTINEL] * _GUARD + expected + [_SENTINEL] * _GUARD
    torch.testing.assert_close(output.cpu(), torch.tensor(reference, dtype=storage_type), rtol=0, atol=0)
    print(f"PASS simt_mul_hi {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(args.device)
    for width in (32, 64):
        for signed in (True, False):
            for count in (_THREADS, _THREADS + 1):
                _check_case(torch, from_dlpack, width, signed, count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
