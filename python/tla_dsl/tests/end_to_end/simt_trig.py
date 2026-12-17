# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT trigonometric functions end-to-end sample.

Runs ``tla.math.sin`` / ``tla.math.cos`` / ``tla.math.tan`` for f32 and
``tla.math.sin`` / ``tla.math.cos`` for f16/bf16 inside a SIMT region, checking
special values and signed zeros against a PyTorch float64 reference rounded to the output dtype.

Run on device:

    python tests/end_to_end/simt_trig.py --device 0
"""

from __future__ import annotations

import argparse
import math
import struct

import catlass.tla as tla

_THREADS = 64
_HALF_CORRECTIONS = {
    "sin": (0x32B3, 0xB2B3, 0x5CB0, 0xDCB0),
    "cos": (0x2B7C, 0xAB7C),
}


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _lowp_bits(value: float, kind: str) -> int:
    if kind == "f16":
        # PyTorch converts double -> half via f32 and can double-round inputs
        # such as 0x32B3; struct converts directly with one rounding.
        return struct.unpack("<H", struct.pack("<e", value))[0]
    bits = _f32_bits(value)
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


_PI_2_BITS = _f32_bits(math.pi / 2.0)
_NEG_PI_2_BITS = _f32_bits(-math.pi / 2.0)

# f32 samples: signed zero, subnormals, special values, large reduction
# arguments, the neighbourhood of the tangent pole, and ordinary angles.
_F32_SAMPLES = (
    # signed zero, subnormals, minimum normal
    0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
    # neighbourhood of +/-pi/2 and common angles
    _f32_bits(math.pi / 4.0),
    _PI_2_BITS - 1, _PI_2_BITS, _PI_2_BITS + 1,
    _NEG_PI_2_BITS - 1, _NEG_PI_2_BITS, _NEG_PI_2_BITS + 1,
    _f32_bits(math.pi), _f32_bits(-math.pi),
    _f32_bits(2.0 * math.pi),
    _f32_bits(0.5), _f32_bits(-0.5),
    # large reduction arguments
    _f32_bits(1.0e7), _f32_bits(-1.0e7),
    _f32_bits(2.0**23), _f32_bits(2.0**24 - 2.0),
    _f32_bits(2.0**24), _f32_bits(2.0**24 + 2.0),
    _f32_bits(1.0e10), _f32_bits(-1.0e10),
    _f32_bits(1.0e20), _f32_bits(-1.0e20),
    _f32_bits(3.0e38), _f32_bits(-3.0e38),
    0x7F7FFFFF, 0xFF7FFFFF,
    # infinities and NaNs
    0x7F800000, 0xFF800000,
    0x7FC00000, 0xFFC00000, 0x7F800001,
    # Known Ascend 950DT SDK deviations: sin/cos reach 3 ULP (including the
    # symmetric pairs 0xDCBE7099/0x5CBE7099 and 0xDFA3F645/0x5FA3F645); tan 2-3.
    0xE3DD81E6, 0xE0DE734E, 0xE6C085D3, 0xEFF61752,
    0xDCBE7099, 0x5CBE7099, 0xDFA3F645, 0x5FA3F645,
) + tuple(
    _f32_bits(value)
    for value in (
        0.123, -0.456, 0.789, -1.234,
        2.345, -3.456, 1.5707, -1.5707,
        3.0e7, -3.0e7, 0.999999, 1.0e8,
    )
)


def _lowp_samples(kind: str) -> tuple[int, ...]:
    pi2 = _lowp_bits(math.pi / 2.0, kind)
    neg_pi2 = _lowp_bits(-math.pi / 2.0, kind)
    common = (
        _lowp_bits(0.25, kind), _lowp_bits(-0.5, kind),
        _lowp_bits(math.pi / 4.0, kind),
        pi2 - 1, pi2, pi2 + 1,
        neg_pi2 - 1, neg_pi2, neg_pi2 + 1,
        _lowp_bits(math.pi, kind), _lowp_bits(-math.pi, kind),
        _lowp_bits(2.0 * math.pi, kind),
        _lowp_bits(100.0, kind), _lowp_bits(-100.0, kind),
    )
    if kind == "f16":
        specials = (
            0x0000, 0x8000, 0x0001, 0x8001,
            0x03FF, 0x83FF, 0x0400, 0x8400,
            *common,
            # SDK half hsin/hcos correction inputs.
            *_HALF_CORRECTIONS["sin"],
            *_HALF_CORRECTIONS["cos"],
            0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0xFC01,
        )
    else:
        specials = (
            0x0000, 0x8000, 0x0001, 0x8001,
            0x007F, 0x807F, 0x0080, 0x8080,
            *common,
            _lowp_bits(1.0e7, kind), _lowp_bits(-1.0e7, kind),
            _lowp_bits(1.0e10, kind), _lowp_bits(-1.0e10, kind),
            0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81,
        )
    extra = tuple(
        _lowp_bits(value, kind)
        for value in (-20.0, -7.0, -0.25, 0.75, 7.0, 20.0)
    )
    return specials + extra


def _padded(bits: tuple[int, ...]) -> tuple[int, ...]:
    if len(bits) > _THREADS:
        raise ValueError(f"sample count {len(bits)} exceeds thread capacity {_THREADS}")
    return bits + (0,) * (_THREADS - len(bits))


@tla.kernel
def _simt_trig_kernel(src: tla.Tensor, out_sin: tla.Tensor, out_cos: tla.Tensor, out_tan: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_sin[tid] = tla.math.sin(x)
            out_cos[tid] = tla.math.cos(x)
            out_tan[tid] = tla.math.tan(x)


@tla.kernel
def _simt_trig_lowp_kernel(src: tla.Tensor, out_sin: tla.Tensor, out_cos: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_sin[tid] = tla.math.sin(x)
            out_cos[tid] = tla.math.cos(x)


def _tensor_from_bits(torch, bits, dtype):
    fmt, storage = ("I", torch.int32) if dtype == torch.float32 else ("H", torch.int16)
    raw = struct.pack(f"<{len(bits)}{fmt}", *bits)
    return torch.frombuffer(bytearray(raw), dtype=storage).view(dtype)


def _assert_zeros(torch, src, dst, name, label):
    zero = src == 0
    actual = dst[zero]
    if name == "cos":
        torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0, msg=label)
    else:
        torch.testing.assert_close(actual, src[zero], rtol=0, atol=0, msg=label)
        torch.testing.assert_close(torch.signbit(actual), torch.signbit(src[zero]), msg=label)


def _assert_half_corrections(torch, samples, src, dst, name):
    # Round directly to binary16 to avoid double rounding through float32.
    for bits in _HALF_CORRECTIONS[name]:
        index = samples.index(bits)
        expected = _lowp_bits(getattr(math, name)(src[index].item()), "f16")
        actual = dst.view(torch.int16)[index].item() & 0xFFFF
        if actual != expected:
            raise AssertionError(
                f"f16 {name}(0x{bits:04x}): expected 0x{expected:04x}, got 0x{actual:04x}"
            )


def check(torch, from_dlpack, dtype, label, kernel, samples, names, rtol):
    x_cpu = _tensor_from_bits(torch, _padded(samples), dtype)
    src = x_cpu.to("npu")
    outputs = tuple(torch.full_like(src, math.inf) for _ in names)
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, *outputs)
    )
    artifact = tla.compile(kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()

    reference = x_cpu.double()
    for name, output in zip(names, outputs, strict=True):
        actual = output.cpu()
        expected = getattr(torch, name)(reference).to(dtype)
        case = f"simt_trig {label}/{name}"
        torch.testing.assert_close(
            actual, expected, rtol=rtol, atol=0, equal_nan=True,
            msg=lambda message: f"{case}\n{message}",
        )
        _assert_zeros(torch, x_cpu, actual, name, case)
        if dtype == torch.float16:
            _assert_half_corrections(torch, samples, x_cpu, actual, name)
        print(
            f"simt_trig dtype={label} function={name} samples={len(samples)} "
            f"checked={len(x_cpu)} passed=True"
        )
    print(f"simt_trig dtype={label} kernel.o path={artifact.kernel_binary_path}")


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    check(
        torch, from_dlpack, torch.float32, "f32", _simt_trig_kernel,
        _F32_SAMPLES, ("sin", "cos", "tan"), 1e-6,
    )
    for dtype, label, rtol in (
        (torch.float16, "f16", 2e-3),
        (torch.bfloat16, "bf16", 1e-6),
    ):
        check(
            torch, from_dlpack, dtype, label, _simt_trig_lowp_kernel,
            _lowp_samples(label), ("sin", "cos"), rtol,
        )
    print("simt_trig summary passed=True")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    run(args.device)


if __name__ == "__main__":
    main()
