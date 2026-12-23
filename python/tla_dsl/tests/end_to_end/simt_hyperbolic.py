# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT hyperbolic functions end-to-end sample.

Runs ``tla.math.sinh`` / ``tla.math.cosh`` / ``tla.math.tanh`` for f32 inside a SIMT
region, checking signed zeros, special values and saturation
against a PyTorch float64 reference rounded to float32.

Run on device:

    python tests/end_to_end/simt_hyperbolic.py --device 0
"""

from __future__ import annotations

import argparse
import struct

import catlass.tla as tla

_THREADS = 64


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


_F32_SAMPLES = (
    # Signed zero, subnormals and minimum normal.
    0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
    # Infinities and NaNs.
    0x7F800000, 0xFF800000,
    0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001,
    # tanh first rounds to +/-1 at magnitude 0x41102CB4.
    0x41102CB1, 0x41102CB2, 0x41102CB3, 0x41102CB4, 0x41102CB5, 0x41102CB6,
    0xC1102CB1, 0xC1102CB2, 0xC1102CB3, 0xC1102CB4, 0xC1102CB5, 0xC1102CB6,
) + tuple(
    _f32_bits(value)
    for value in (
        0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
        4.0, -4.0, 8.0, -8.0, 9.0, -9.0, 10.0, -10.0,
        20.0, -20.0, 50.0, -50.0, 80.0, -80.0, 89.0, -89.0,
        1.0e-6, -1.0e-6, 0.123, -0.456,
    )
)


@tla.kernel
def _simt_hyperbolic_kernel(
    src: tla.Tensor, out_sinh: tla.Tensor, out_cosh: tla.Tensor, out_tanh: tla.Tensor
) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_sinh[tid] = tla.math.sinh(x)
            out_cosh[tid] = tla.math.cosh(x)
            out_tanh[tid] = tla.math.tanh(x)


def _assert_zeros(torch, src, dst, name, label):
    zero = src == 0
    actual = dst[zero]
    if name == "cosh":
        torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0, msg=label)
    else:
        torch.testing.assert_close(actual, src[zero], rtol=0, atol=0, msg=label)
        torch.testing.assert_close(torch.signbit(actual), torch.signbit(src[zero]), msg=label)


def check(torch, from_dlpack) -> None:
    samples = _F32_SAMPLES + (0,) * (_THREADS - len(_F32_SAMPLES))
    raw = struct.pack(f"<{_THREADS}I", *samples)
    x_cpu = torch.frombuffer(bytearray(raw), dtype=torch.int32).view(torch.float32)
    src = x_cpu.to("npu")
    names = ("sinh", "cosh", "tanh")
    # NaN and both infinities are valid results. No selected sample produces -2.
    outputs = tuple(torch.full_like(src, -2.0) for _ in names)
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, *outputs)
    )
    artifact = tla.compile(_simt_hyperbolic_kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()

    reference = x_cpu.double()
    for name, output in zip(names, outputs, strict=True):
        actual = output.cpu()
        expected = getattr(torch, name)(reference).float()
        case = f"simt_hyperbolic f32/{name}"
        torch.testing.assert_close(
            actual, expected, rtol=1e-6, atol=0, equal_nan=True,
            msg=lambda message: f"{case}\n{message}",
        )
        _assert_zeros(torch, x_cpu, actual, name, case)
        if name == "tanh":
            # A tolerance alone cannot distinguish saturation from its nearest neighbour.
            if (actual.abs() > 1).any():
                raise AssertionError("tanh result outside [-1, 1]")
            torch.testing.assert_close(actual.abs() == 1, expected.abs() == 1, msg=case)
        print(
            f"simt_hyperbolic dtype=f32 function={name} samples={len(_F32_SAMPLES)} "
            f"checked={len(x_cpu)} passed=True"
        )
    print(f"simt_hyperbolic dtype=f32 kernel.o path={artifact.kernel_binary_path}")


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    check(torch, from_dlpack)
    print("simt_hyperbolic summary passed=True")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
