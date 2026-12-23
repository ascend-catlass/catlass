# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT inverse trigonometric functions end-to-end sample.

Runs ``tla.math.asin`` / ``tla.math.acos`` / ``tla.math.atan`` for f32 inside a
SIMT region, checking domain boundaries, special values, the torch float64
reference rounded to float32, and signed zeros.

Run on device:

    python tests/end_to_end/simt_inverse_trig.py --device 0
"""

from __future__ import annotations

import argparse
import math
import struct

import catlass.tla as tla

_THREADS = 64


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


# f32 samples: signed zero, subnormals, the domain edges of asin/acos on both
# sides, out-of-domain values, common angles, infinities and NaNs, followed by
# an interior sweep.
_SPECIAL_SAMPLES = (
    # signed zero, subnormals, minimum normal
    0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
    # interior values and domain edges of asin/acos
    _f32_bits(0.25), _f32_bits(-0.5), _f32_bits(0.75), _f32_bits(-0.999999),
    _f32_bits(1.0), _f32_bits(-1.0),
    0x3F7FFFFF, 0xBF7FFFFF,  # 1 - 1 ULP / -1 + 1 ULP: last in-domain values
    0x3F800001, 0xBF800001,  # 1 + 1 ULP / -1 - 1 ULP: just outside the domain
    _f32_bits(1.5), _f32_bits(-2.0),
    # +/-pi/2 and common angles
    _f32_bits(math.pi / 2.0), _f32_bits(-math.pi / 2.0),
    _f32_bits(math.pi / 4.0), _f32_bits(-math.pi / 4.0),
    _f32_bits(math.sqrt(0.5)), _f32_bits(-math.sqrt(0.5)),
    # largest finite, infinities and NaNs
    0x7F7FFFFF, 0xFF7FFFFF,
    0x7F800000, 0xFF800000,
    0x7FC00000, 0xFFC00000, 0x7F800001,
)
_SWEEP_SIZE = _THREADS - len(_SPECIAL_SAMPLES)
_F32_SAMPLES = _SPECIAL_SAMPLES + tuple(
    _f32_bits(-0.95 + 1.9 * index / max(1, _SWEEP_SIZE - 1))
    for index in range(_SWEEP_SIZE)
)


@tla.kernel
def _simt_inverse_trig_kernel(
    src: tla.Tensor, out_asin: tla.Tensor, out_acos: tla.Tensor, out_atan: tla.Tensor
) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_asin[tid] = tla.math.asin(x)
            out_acos[tid] = tla.math.acos(x)
            out_atan[tid] = tla.math.atan(x)


def _assert_zeros(torch, src, dst, name, label):
    zero = src == 0
    actual = dst[zero]
    if name == "acos":
        torch.testing.assert_close(actual, torch.full_like(actual, math.pi / 2.0), rtol=0, atol=0, msg=label)
    else:
        torch.testing.assert_close(actual, src[zero], rtol=0, atol=0, msg=label)
        torch.testing.assert_close(torch.signbit(actual), torch.signbit(src[zero]), msg=label)


def check(torch, from_dlpack) -> None:
    raw = struct.pack(f"<{_THREADS}I", *_F32_SAMPLES)
    x_cpu = torch.frombuffer(bytearray(raw), dtype=torch.int32).view(torch.float32)
    src = x_cpu.to("npu")
    names = ("asin", "acos", "atan")
    outputs = tuple(torch.full_like(src, math.inf) for _ in names)
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, *outputs)
    )
    artifact = tla.compile(_simt_inverse_trig_kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()

    reference = x_cpu.double()
    for name, output in zip(names, outputs, strict=True):
        actual = output.cpu()
        expected = getattr(torch, name)(reference).float()
        case = f"simt_inverse_trig f32/{name}"
        torch.testing.assert_close(
            actual, expected, rtol=1e-6, atol=0, equal_nan=True,
            msg=lambda message: f"{case}\n{message}",
        )
        _assert_zeros(torch, x_cpu, actual, name, case)
        print(
            f"simt_inverse_trig dtype=f32 function={name} samples={len(_F32_SAMPLES)} "
            f"checked={len(x_cpu)} passed=True"
        )
    print(f"simt_inverse_trig dtype=f32 kernel.o path={artifact.kernel_binary_path}")


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    check(torch, from_dlpack)
    print("simt_inverse_trig summary passed=True")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
