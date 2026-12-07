# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SIMT fast ``divmod`` end-to-end sample.

``fd = tla.fast_div_get_divisor(divisor)`` is precomputed outside the vector
function on the scalar unit. Inside ``tla.vec.func(mode="simt")`` the reflected
operators lower to ``tla.simt_fast_{div,mod}``, i.e. the per-thread
``__umulhi`` / ``__umul64hi`` path, with ``(magic, shift)`` captured into the
region.

Run on device:

    python tests/end_to_end/fast_divmod_simt.py --device 0
"""

from __future__ import annotations

import argparse

import catlass.tla as tla

_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1
_THREADS = 64
_DIVISOR = 7

_VALUES32 = (0, 1, 6, 7, 8, 13, 100, 1000003, 1234567890, _INT32_MAX)
_VALUES64 = (0, 1, 6, 7, 8, 100, (1 << 40) + 3, 1234567890123, _INT64_MAX)


@tla.kernel
def _simt32(src: tla.Tensor, out_q: tla.Tensor, out_r: tla.Tensor) -> None:
    with tla.vector():
        fd = tla.fast_div_get_divisor(_DIVISOR)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_q[tid] = x // fd
            out_r[tid] = x % fd
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def _simt64(src: tla.Tensor, out_q: tla.Tensor, out_r: tla.Tensor) -> None:
    with tla.vector():
        fd = tla.fast_div_get_divisor(tla.UInt64(_DIVISOR))
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            x = src[tid]
            out_q[tid] = x // fd
            out_r[tid] = x % fd
        tla.pipe_barrier(tla.pipes.ALL)


def _run_variant(torch, from_dlpack, width: int) -> bool:
    if width == 32:
        samples = _VALUES32
        signed, unsigned, kernel = torch.int32, torch.uint32, _simt32
    else:
        samples = _VALUES64
        signed, unsigned, kernel = torch.int64, torch.uint64, _simt64
    values = [samples[i % len(samples)] for i in range(_THREADS)]

    x_bits = torch.tensor(values, dtype=signed, device="npu")
    q_bits = torch.zeros((_THREADS,), dtype=signed, device="npu")
    r_bits = torch.zeros((_THREADS,), dtype=signed, device="npu")
    src = from_dlpack(x_bits.view(unsigned), layout_tag=tla.arch.RowMajor)
    out_q = from_dlpack(q_bits.view(unsigned), layout_tag=tla.arch.RowMajor)
    out_r = from_dlpack(r_bits.view(unsigned), layout_tag=tla.arch.RowMajor)

    artifact = tla.compile(kernel, src, out_q, out_r, options="--npu-arch 3510")
    artifact(src, out_q, out_r, block_num=1)
    torch.npu.synchronize()

    expected_q = [v // _DIVISOR for v in values]
    expected_r = [v % _DIVISOR for v in values]
    ok = q_bits.cpu().tolist() == expected_q and r_bits.cpu().tolist() == expected_r
    print(f"simt_fast_divmod width={width} threads={_THREADS} passed={ok}")
    print(f"simt_fast_divmod width={width} kernel.o path={artifact.kernel_binary_path}")
    if not ok:
        aq = q_bits.cpu().tolist()
        ar = r_bits.cpu().tolist()
        for v, eq, er, gq, gr in zip(values, expected_q, expected_r, aq, ar):
            if (eq, er) != (gq, gr):
                print(f"  x={v} expected=({eq},{er}) actual=({gq},{gr})")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(args.device)
    failed = 0
    for width in (32, 64):
        failed += not _run_variant(torch, from_dlpack, width)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
