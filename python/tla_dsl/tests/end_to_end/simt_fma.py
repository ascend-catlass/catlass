# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check SIMT fma for f32, f16 and bf16 on Ascend 950 with --device N."""

import argparse
import ctypes
import math
import random
from itertools import product

import catlass.tla as tla

_THREADS = 256


@tla.kernel
def _fma(x: tla.Tensor, y: tla.Tensor, z: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.fma(x[tid], y[tid], z[tid])


def _samples(info):
    # The first product rounds to 1 before addition in a non-fused implementation.
    delta = info.eps
    subnormal = info.tiny * info.eps
    cases = [
        # Fusion, a near-midpoint and two exact ties with different even neighbors.
        (1 + delta, 1 - delta, -1.0),
        (1.5, 1 + delta, -(2**-24)),
        (1.0, 1.0, delta / 2), (1.0, 1.0, 3 * delta / 2),
        # All sign combinations and exact cancellation.
        *product((-5.5, 5.5), (-2.0, 2.0), (-1.0, 1.0)),
        (-5.5, -2.0, -11.0), (0.25, 1.0, -1.0),
        # Signed zeros in each position, including a negative zero result.
        (-6.0, 3.0, 0.0), (6.0, -3.0, -0.0),
        (-0.0, 3.0, -0.0), (0.0, -2.0, 0.0), (3.0, 0.0, 7.0),
        (-3.0, -0.0, -7.0), (0.0, 0.0, 0.0), (-0.0, 0.0, -0.0),
        # Infinities, invalid operations and NaN in each position.
        (math.inf, 2.0, -math.inf), (math.inf, 0.0, 1.0), (0.0, -math.inf, 1.0),
        (-math.inf, 2.0, -math.inf), (-4.0, math.inf, 1.0),
        (1.0, 2.0, math.inf), (1.0, 2.0, -math.inf),
        (math.nan, 1.0, 0.0), (1.0, math.nan, 2.0), (1.0, 2.0, math.nan),
        # Normal/subnormal boundary and signed underflow.
        (subnormal, 1.0, 0.0), (info.tiny, 0.5, subnormal),
        (1.0, -subnormal, 0.0), (subnormal, 0.5, 0.0), (-subnormal, 0.5, 0.0),
        (info.tiny, 1.0, -subnormal),
        # The product alone overflows, but the fused result can remain finite.
        (info.max, 2.0, -info.max), (-info.max, 2.0, info.max),
        (info.max, 7.0, 1.0), (-info.max, 7.0, -1.0),
    ]
    assert len(cases) <= _THREADS
    rng = random.Random(3510)
    while len(cases) < _THREADS:
        cases.append(tuple(rng.uniform(-100, 100) for _ in range(3)))
    return cases


def _reference(libm, rows, info):
    if info.bits == 32:
        libm.fmaf.argtypes = [ctypes.c_float] * 3
        libm.fmaf.restype = ctypes.c_float
        return [libm.fmaf(*row) for row in rows]

    # Round the exact finite result directly to the target grid. Going through
    # f32 can double-round a value just below a low-precision midpoint.
    from fractions import Fraction

    def lowp(x, y, z):
        if not all(map(math.isfinite, (x, y, z))):
            return x * y + z
        value = Fraction(x) * Fraction(y) + Fraction(z)
        if not value:
            return x * y + z  # Preserve the sign of zero.
        magnitude = abs(value)
        exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
        scale = Fraction(2) ** exponent
        if scale > magnitude:
            scale /= 2
        step = max(scale, Fraction(info.tiny)) * Fraction(info.eps)
        rounded = round(magnitude / step) * step
        return math.copysign(math.inf if rounded > info.max else float(rounded), float(value))

    return [lowp(*row) for row in rows]


def _check(torch, from_dlpack, dtype, label):
    info = torch.finfo(dtype)
    rows = torch.tensor(_samples(info), dtype=dtype)
    expected = torch.tensor(_reference(ctypes.CDLL("libm.so.6"), rows.tolist(), info), dtype=dtype)
    inputs = [column.contiguous().to("npu") for column in rows.unbind(1)]
    output = torch.full_like(inputs[0], 12345.0)
    bound = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (*inputs, output)]
    artifact = tla.compile(_fma, *bound, options="--npu-arch 3510")
    print(f"{label} kernel={artifact.kernel_binary_path}", flush=True)
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    actual = output.cpu()
    storage = torch.int32 if info.bits == 32 else torch.int16
    same_bits = actual.view(storage) == expected.view(storage)
    matches = same_bits | (torch.isnan(actual) & torch.isnan(expected))
    for i in torch.where(~matches)[0].tolist()[:5]:
        print(f"inputs={rows[i].tolist()} expected={expected[i].item()} actual={actual[i].item()}")
    assert matches.all(), f"{label}: {int((~matches).sum())} mismatches"
    print(f"{label}: {len(rows)} passed")


def _check_constants(torch, from_dlpack, dtype, label):
    constant = {torch.float32: float, torch.float16: tla.Float16, torch.bfloat16: tla.BFloat16}[dtype]

    @tla.kernel
    def fma_constants(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=1):
                x, y, z = src[0], src[1], src[2]
                a, b, c = constant(1.5), constant(2.0), constant(-1.0)
                dst[0] = tla.math.fma(a, y, z)
                dst[1] = tla.math.fma(x, b, z)
                dst[2] = tla.math.fma(x, y, c)
                dst[3] = tla.math.fma(a, b, z)
                dst[4] = tla.math.fma(a, y, c)
                dst[5] = tla.math.fma(x, b, c)
                dst[6] = tla.math.fma(a, b, c)

    # All results are distinct and exactly representable in each format.
    src = torch.tensor([4.0, 5.0, 7.0], dtype=dtype, device="npu")
    expected = torch.tensor([14.5, 15.0, 19.0, 10.0, 6.5, 7.0, 2.0], dtype=dtype)
    dst = torch.full_like(expected, math.nan, device="npu")
    bound = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (src, dst)]
    artifact = tla.compile(fma_constants, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    print(f"{label} constants: {len(expected)} passed")


def run(device):
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    for dtype, label in ((torch.float32, "fmaf"), (torch.float16, "fma_f16"), (torch.bfloat16, "fma_bf16")):
        _check(torch, from_dlpack, dtype, label)
        _check_constants(torch, from_dlpack, dtype, label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
