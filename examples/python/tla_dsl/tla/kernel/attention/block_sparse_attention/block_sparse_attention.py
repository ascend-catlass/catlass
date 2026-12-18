# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run and check block-sparse attention with BNSD MXFP8 inputs on Ascend 950."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

if not __package__:
    examples_root = str(Path(__file__).resolve().parents[4])
    if examples_root not in sys.path:
        sys.path.append(examples_root)

from tla.kernel.attention.block_sparse_attention.bsa_runtime import (
    BSAInputs,
    BSARunner,
)
from tla.kernel.attention.block_sparse_attention.golden import (
    reference_rows,
    valid_query_mask,
)

HEAD_DIM = 128
OUTPUT_NRMSE_LIMIT = 0.04
LSE_ATOL = 0.04


@dataclass(frozen=True)
class RunResult:
    passed: bool
    nrmse: float | None = None
    max_lse_error: float | None = None


def _prepare(
    inputs: BSAInputs,
    *,
    block_shape: tuple[int, int],
    block_num: int,
    output_dtype: torch.dtype,
    lse: bool,
    scale_value: float | None = None,
    sentinel: float | None = None,
) -> BSARunner:
    if not isinstance(inputs.q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    device = inputs.q.device
    if device.type != "npu":
        raise ValueError("Block-sparse attention requires NPU tensors")
    full_device_blocks = int(torch.npu.get_device_properties(device.index).cube_core_num)
    if block_num == -1:
        block_num = full_device_blocks
    if not 1 <= block_num <= full_device_blocks:
        raise ValueError(f"block_num must be -1 or in [1, {full_device_blocks}]")
    output = torch.full(
        inputs.q.shape,
        0.0 if sentinel is None else sentinel,
        dtype=output_dtype,
        device=device,
    )
    lse_output = (
        torch.full(
            (*inputs.q.shape[:-1], 1),
            -math.inf if sentinel is None else sentinel,
            dtype=torch.float32,
            device=device,
        )
        if lse
        else None
    )
    return BSARunner(
        inputs,
        block_shape=block_shape,
        scale_value=scale_value,
        output_dtype=output_dtype,
        output=output,
        lse=lse,
        lse_output=lse_output,
        attention_blocks=block_num,
        mask_blocks=2 * block_num,
    ).prepare_execution()


def block_sparse_attention(
    inputs: BSAInputs,
    *,
    block_shape: tuple[int, int] = (128, 128),
    block_num: int = -1,
    output_dtype: torch.dtype = torch.float16,
    lse: bool = False,
    scale_value: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run BNSD MXFP8 attention and return BNSD output and optional log-sum-exp."""
    runner = _prepare(
        inputs,
        block_shape=block_shape,
        block_num=block_num,
        output_dtype=output_dtype,
        lse=lse,
        scale_value=scale_value,
    )
    return runner.run_prepared()


def _build_inputs(args: argparse.Namespace) -> BSAInputs:
    generator = torch.Generator().manual_seed(args.seed)
    batch = args.batch
    sq, skv = args.qseqlen, args.kvseqlen
    qlens, klens = None, None
    if args.varlen:
        qlens = torch.randint(1, sq + 1, (batch,), generator=generator)
        klens = torch.randint(1, skv + 1, (batch,), generator=generator)

    def fp8(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)

    def e8m0(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(126, 129, shape, dtype=torch.uint8, generator=generator)

    mask_shape = (
        batch,
        args.headnum,
        (sq + args.q_block - 1) // args.q_block,
        (skv + args.kv_block - 1) // args.kv_block,
    )
    mask = (torch.rand(mask_shape, generator=generator) < args.keep_probability).to(torch.int8)
    effective = None
    if args.effective_x is not None or args.effective_y is not None:
        x = 128 if args.effective_x is None else args.effective_x
        y = 128 if args.effective_y is None else args.effective_y
        effective = (
            torch.tensor([x, y], dtype=torch.int32).expand(batch, args.headnum, max(mask_shape[2:]), 2).contiguous()
        )
    q_shape = (batch, args.headnum, sq, HEAD_DIM)
    kv_shape = (batch, args.kvheadnum, skv, HEAD_DIM)
    return BSAInputs(
        q=fp8(q_shape),
        k=fp8(kv_shape),
        v=fp8(kv_shape),
        qs=e8m0((*q_shape[:-1], 2, 2)),
        ks=e8m0((*kv_shape[:-1], 2, 2)),
        vs=e8m0((batch, args.kvheadnum, (skv + 63) // 64, HEAD_DIM, 2)),
        mask=mask,
        effective=effective,
        qlens=qlens,
        klens=klens,
    )


def _validate(
    inputs: BSAInputs,
    output: torch.Tensor,
    lse_output: torch.Tensor | None,
    args: argparse.Namespace,
) -> RunResult:
    output = output.cpu()
    if lse_output is not None:
        lse_output = lse_output.cpu()
    block_shape = (args.q_block, args.kv_block)
    valid = valid_query_mask(inputs, block_shape)
    passed = bool((output[~valid] == args.sentinel).all())
    if lse_output is not None:
        passed &= bool((lse_output[~valid] == args.sentinel).all())
    queries = torch.arange(inputs.q.shape[2])
    max_nrmse, max_lse_error = 0.0, 0.0
    for batch in range(inputs.q.shape[0]):
        for head in range(inputs.q.shape[1]):
            keep = valid[batch, head]
            if not keep.any():
                continue
            expected, expected_lse = reference_rows(
                inputs, batch, head, queries, block_shape=block_shape, valid_queries=keep
            )
            observed = output[batch, head, keep].double()
            expected = expected[keep]
            nrmse = float(((observed - expected).square().mean() / expected.square().mean().clamp_min(1e-30)).sqrt())
            max_nrmse = max(max_nrmse, nrmse if math.isfinite(nrmse) else math.inf)
            empty = keep & torch.isneginf(expected_lse)
            passed &= bool((output[batch, head, empty] == 0).all())
            if lse_output is not None:
                passed &= bool(torch.isneginf(lse_output[batch, head, empty]).all())
                finite = keep & torch.isfinite(expected_lse)
                if finite.any():
                    error = float((lse_output[batch, head, finite, 0].double() - expected_lse[finite]).abs().max())
                    max_lse_error = max(max_lse_error, error if math.isfinite(error) else math.inf)
    passed &= max_nrmse < OUTPUT_NRMSE_LIMIT and max_lse_error <= LSE_ATOL
    return RunResult(passed, max_nrmse, max_lse_error if lse_output is not None else None)


def run(args: argparse.Namespace) -> RunResult:
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    host = _build_inputs(args)
    inputs = BSAInputs(**{name: value.to(device) if value is not None else None for name, value in vars(host).items()})
    runner = _prepare(
        inputs,
        block_shape=(args.q_block, args.kv_block),
        block_num=args.block_num,
        output_dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype],
        lse=args.lse,
        sentinel=args.sentinel,
    )
    output, lse_output = runner.run_prepared()
    torch.npu.synchronize()
    if args.perf_only:
        return RunResult(True)
    return _validate(host, output, lse_output, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Block-sparse attention inference with BNSD MXFP8 inputs")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--qseqlen", type=int, default=117)
    parser.add_argument("--kvseqlen", type=int, default=512)
    parser.add_argument("--headnum", type=int, default=8)
    parser.add_argument("--kvheadnum", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16", help="output dtype")
    parser.add_argument("--block-num", type=int, default=-1, help="-1 uses all cube cores")
    parser.add_argument("--varlen", action="store_true", help="generate per-batch Q and KV lengths")
    parser.add_argument("--keep-probability", type=float, default=0.5)
    parser.add_argument("--q-block", type=int, default=128)
    parser.add_argument("--kv-block", type=int, default=128)
    parser.add_argument("--effective-x", type=int)
    parser.add_argument("--effective-y", type=int)
    parser.add_argument(
        "--lse",
        action="store_true",
        help="return log-sum-exp along each valid query row",
    )
    parser.add_argument("--sentinel", type=float, default=-7.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--perf-only",
        action="store_true",
        help="launch once without checking precision",
    )
    args = parser.parse_args()
    if min(args.batch, args.headnum, args.kvheadnum, args.qseqlen, args.kvseqlen) <= 0:
        parser.error("batch, head counts and sequence lengths must be positive")
    if args.headnum % args.kvheadnum:
        parser.error("headnum must be a multiple of kvheadnum")
    if min(args.q_block, args.kv_block) <= 0 or args.q_block % 64 or args.kv_block % 64:
        parser.error("--q-block and --kv-block must be positive multiples of 64")
    if (args.effective_x is not None or args.effective_y is not None) and (
        args.q_block,
        args.kv_block,
    ) != (128, 128):
        parser.error("effective prefixes require 128-element Q and KV blocks")
    if not 0.0 <= args.keep_probability <= 1.0:
        parser.error("--keep-probability must be in [0, 1]")
    if not math.isfinite(args.sentinel):
        parser.error("--sentinel must be finite")
    return args


def main() -> int:
    args = parse_args()
    print(
        f"host=torch_npu BATCH={args.batch} Q_SEQ={args.qseqlen} KV_SEQ={args.kvseqlen} "
        f"HEAD_NUM={args.headnum} KV_HEAD_NUM={args.kvheadnum} HEAD_DIM={HEAD_DIM} "
        f"format=BNSD output_dtype={args.dtype}"
    )
    result = run(args)
    if result.nrmse is not None:
        print(f"output_nrmse={result.nrmse:.6f}")
    if result.max_lse_error is not None:
        print(f"max_lse_error={result.max_lse_error:.6f}")
    print(f"passed={result.passed}")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
