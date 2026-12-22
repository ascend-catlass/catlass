# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run SIMT rem against libm on Ascend 950 with --device N."""

import argparse
import ctypes
import math
import random
from itertools import product

import catlass.tla as tla

_THREADS = 256


@tla.kernel
def _rem(x: tla.Tensor, y: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.rem(x[tid], y[tid])


def _samples():
    sub = 2.0**-149
    tiny = 2.0**-126
    maximum = float.fromhex("0x1.fffffep+127")
    zeros = (0.0, -0.0)
    infinities = (math.inf, -math.inf)
    cases = [
        # Non-integer quotients, exact multiples and equal magnitudes.
        *product((5.5, -5.5), (2.0, -2.0)),
        *product((6.0, -6.0, 3.0, -3.0), (3.0, -3.0)),
        # A smaller dividend must be returned unchanged.
        *product((0.25, -0.25), (1.0, -1.0)),
        (1.0, 2.0), (1 + 2**-13, 1 - 2**-13),
        # Adjacent f32 values on both sides of a multiple of the divisor.
        *product((6.0 - 2**-21, 6.0 + 2**-21), (3.0, -3.0)),
        (-6.0 + 2**-21, 3.0), (-6.0 - 2**-21, 3.0),
        # Signed zero, zero divisors, infinite operands and NaN.
        *product(zeros, (3.0, -2.0)),
        *product((3.0, -3.0, *zeros), zeros),
        *product((4.0, -4.0, *zeros), infinities),
        *product(infinities, (2.0, -2.0, *zeros, *infinities)),
        (math.nan, 1.0), (1.0, math.nan), (math.nan, math.nan),
        # Normal/subnormal boundary and very different operand exponents.
        (sub, 1.0), (-sub, 1.0), (tiny, 3 * sub), (-tiny, 3 * sub),
        (tiny - sub, tiny), (tiny, tiny - sub), (3 * sub, 2 * sub), (-sub, sub),
        (3.4e38, 2.0), (3.4e38, 7.0), (maximum, 7.0), (-maximum, 7.0),
        (maximum, sub), (-maximum, 3 * sub), (tiny, maximum),
    ]
    rng = random.Random(3510)

    # Sample across the full range of normal f32 exponents.
    def random_normal():
        return math.ldexp(rng.choice((-1, 1)) * rng.randrange(2**23, 2**24), rng.randint(-126, 127) - 23)

    cases.extend((random_normal(), random_normal()) for _ in range(64))
    assert len(cases) <= _THREADS
    while len(cases) < _THREADS:
        cases.append((rng.uniform(-100, 100), rng.uniform(-100, 100)))
    return cases


def _check_constants(torch, from_dlpack, reference):
    @tla.kernel
    def rem_constants(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                x, y = src[0], src[1]
                a, b = tla.Float32(-8.125), tla.Float32(4.5)
                dst[0] = tla.math.rem(x=x, y=2.0)
                dst[1] = tla.math.rem(x=x, y=b)
                dst[2] = tla.math.rem(x=-5.5, y=y)
                dst[3] = tla.math.rem(x=-5.5, y=2.0)
                dst[4] = tla.math.rem(x=-5.5, y=b)
                dst[5] = tla.math.rem(x=a, y=y)
                dst[6] = tla.math.rem(x=a, y=2.0)
                dst[7] = tla.math.rem(x=a, y=b)

    # Cover every pairing of loads, literals and typed constants except load/load.
    values = (-8.25, 3.0)
    src = torch.tensor(values, dtype=torch.float32, device="npu")
    pairs = list(product((values[0], -5.5, -8.125), (values[1], 2.0, 4.5)))
    expected = torch.tensor([reference(x, y) for x, y in pairs[1:]], dtype=torch.float32)
    dst = torch.full_like(expected, math.nan, device="npu")
    bound = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (src, dst)]
    artifact = tla.compile(rem_constants, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    print(f"fmodf constants: {len(expected)} passed")


def run(device):
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    libm = ctypes.CDLL("libm.so.6")
    rows = torch.tensor(_samples(), dtype=torch.float32)
    reference = libm.fmodf
    reference.argtypes = [ctypes.c_float] * 2
    reference.restype = ctypes.c_float
    expected = torch.tensor([reference(*row) for row in rows.tolist()], dtype=torch.float32)
    inputs = [column.contiguous().to("npu") for column in rows.unbind(1)]
    output = torch.full_like(inputs[0], 12345.0)
    bound = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (*inputs, output)]
    artifact = tla.compile(_rem, *bound, options="--npu-arch 3510")
    print(f"{reference.__name__} kernel={artifact.kernel_binary_path}", flush=True)
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    actual = output.cpu()
    same_bits = actual.view(torch.int32) == expected.view(torch.int32)
    matches = same_bits | (torch.isnan(actual) & torch.isnan(expected))
    for i in torch.where(~matches)[0].tolist()[:5]:
        print(f"inputs={rows[i].tolist()} expected={expected[i].item()} actual={actual[i].item()}")
    assert matches.all(), f"{reference.__name__}: {int((~matches).sum())} mismatches"
    print(f"{reference.__name__}: {len(rows)} passed")
    _check_constants(torch, from_dlpack, reference)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
