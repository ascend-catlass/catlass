# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check SIMT floating-point predicates on raw IEEE encodings."""

from __future__ import annotations

import argparse

import numpy as np

from catlass import tla

ELEMENTS = 1 << 16
THREADS = 128
GUARD = 64


@tla.kernel
def classify(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for i in tla.range(tid, ELEMENTS, THREADS):
                x = src[i]
                # Keep a separate bit for each predicate so overlaps also fail.
                nan = tla.where(tla.math.isnan(x), 1, 0)
                inf = tla.where(tla.math.isinf(x), 2, 0)
                if tla.const_expr(src.element_type is tla.Float32):
                    finite = tla.where(tla.math.isfinite(x, mask=None), 4, 0)
                    dst[i] = nan + inf + finite
                else:
                    dst[i] = nan + inf


def _input_bits(width: int) -> np.ndarray:
    if width == 16:
        return np.arange(ELEMENTS, dtype=np.uint16)

    if width != 32:
        raise ValueError(f"unsupported input width: {width}")
    rng = np.random.default_rng(3510)
    bits = np.frombuffer(rng.bytes(ELEMENTS * 4), dtype=np.uint32).copy()
    normal = 1 << 23
    inf = 0x7F800000
    # Include zeros, subnormal and normal boundaries, infinities, sNaNs and qNaNs.
    edges = [0, 1, normal - 1, normal, inf - 1, inf, inf + 1, inf + normal // 2]
    signed_edges = edges + [x | (1 << 31) for x in edges]
    bits[: len(signed_edges)] = signed_edges
    return bits


def _reference(bits: np.ndarray, dtype) -> np.ndarray:
    if dtype is tla.BFloat16:
        values = (bits.astype(np.uint32) << 16).view(np.float32)
    else:
        values = bits.view(f"f{bits.itemsize}")
    expected = np.isnan(values) + 2 * np.isinf(values)
    if dtype is tla.Float32:
        expected += 4 * np.isfinite(values)
    return expected.astype(np.int32)


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    for dtype in (tla.Float16, tla.BFloat16, tla.Float32):
        bits = _input_bits(dtype.width)
        # Integer storage preserves NaN payloads during transfer.
        src = torch.from_numpy(bits.view(f"i{bits.itemsize}")).npu()
        dst = torch.full((ELEMENTS + 2 * GUARD,), -1, dtype=torch.int32, device="npu")
        bound_src = tla.from_dlpack(src, layout_tag=tla.arch.RowMajor, element_type=dtype)
        bound_dst = tla.from_dlpack(dst[GUARD:-GUARD], layout_tag=tla.arch.RowMajor)
        artifact = tla.compile(classify, bound_src, bound_dst, options="--npu-arch 3510")
        artifact(bound_src, bound_dst, block_num=1)
        torch.npu.synchronize()

        expected = np.pad(_reference(bits, dtype), GUARD, constant_values=-1)
        np.testing.assert_array_equal(dst.cpu().numpy(), expected, err_msg=dtype.__name__)
        print(f"{dtype.__name__}: {ELEMENTS} elements, classification and both guards passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
