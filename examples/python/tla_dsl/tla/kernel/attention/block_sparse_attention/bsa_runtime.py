# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Torch host API for the CATLASS DSL BlockSparseAttention V3 MXFP8 path.

Every call compresses the current dense sparse mask and computes attention
in one mixed kernel on the current Torch NPU stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import Lock

import torch
from catlass import tla

from .bsa_common import BSAConfig, align_up


_I32_MAX = 2**31 - 1
_compile_lock = Lock()
_compiled_kernels: dict[tuple, tla.JitCompiledFunction] = {}


@dataclass
class BSAInputs:
    """Raw FP8/E8M0 inputs and block metadata. The device runner expects BNSD."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qs: torch.Tensor
    ks: torch.Tensor
    vs: torch.Tensor
    mask: torch.Tensor
    effective: torch.Tensor | None = None
    qlens: torch.Tensor | None = None
    klens: torch.Tensor | None = None


def _tensor(name: str, value: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if value.device != device:
        raise ValueError(f"{name} must be on {device}, got {value.device}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _sequence_lengths(
    name: str,
    lengths: torch.Tensor | None,
    b: int,
    maximum: int,
    device: torch.device,
) -> int:
    if lengths is None:
        return maximum
    _tensor(name, lengths, torch.int64, device)
    if tuple(lengths.shape) != (b,):
        raise ValueError(f"{name} must have shape [{b}]")
    low = int(lengths.min().item())
    high = int(lengths.max().item())
    if low < 0 or high > maximum:
        raise ValueError(f"{name} must contain lengths in [0,{maximum}]")
    return high


def validate_bnsd(
    inputs: BSAInputs,
    *,
    block_shape: tuple[int, int] = (128, 128),
    scale_value: float | None = None,
    output_dtype: torch.dtype = torch.float16,
    lse: bool = False,
) -> BSAConfig:
    """Validate V3 quantMode=4 geometry and return its runtime geometry and static options.

    ``BSARunner`` additionally requires NPU tensors for execution.
    """
    if not isinstance(inputs, BSAInputs):
        raise TypeError("inputs must be BSAInputs")
    if not isinstance(inputs.q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    device = inputs.q.device
    for name in ("q", "k", "v", "qs", "ks", "vs"):
        _tensor(name, getattr(inputs, name), torch.uint8, device)
    _tensor("mask", inputs.mask, torch.int8, device)
    if inputs.effective is not None:
        _tensor("effective", inputs.effective, torch.int32, device)
    if any(t.ndim != 4 for t in (inputs.q, inputs.k, inputs.v, inputs.mask)):
        raise ValueError("q/k/v and mask must be rank-4 BNSD/block-mask tensors")
    b, nq, sq, d = (int(x) for x in inputs.q.shape)
    bk, nkv, skv, dk = (int(x) for x in inputs.k.shape)
    if min(b, nq, nkv, sq, skv) <= 0 or d != 128:
        raise ValueError("B, heads and sequence lengths must be positive; this DSL path requires D=128")
    if (bk, dk) != (b, d) or tuple(inputs.v.shape) != tuple(inputs.k.shape):
        raise ValueError("K/V must have matching BNSD dimensions and Q/K/V must share D")
    if nq < nkv or nq % nkv:
        raise ValueError("Nq must be a positive multiple of Nkv")
    if not isinstance(block_shape, tuple) or len(block_shape) != 2:
        raise TypeError("block_shape must be a tuple of two integers")
    bx, by = block_shape
    if not all(isinstance(x, int) and x > 0 and (x % 64 == 0) for x in (bx, by)):
        raise ValueError("MXFP8 block X/Y must be positive multiples of 64")
    if inputs.effective is not None and (bx, by) != (128, 128):
        raise ValueError("effectiveX/Y require block_shape=(128,128)")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("output_dtype must be torch.float16 or torch.bfloat16")
    if not isinstance(lse, bool):
        raise TypeError("lse must be bool")
    if scale_value is None:
        scale_value = 1.0 / math.sqrt(d)
    if not isinstance(scale_value, (float, int)) or not math.isfinite(float(scale_value)):
        raise ValueError("scale_value must be finite")
    if (inputs.qlens is None) != (inputs.klens is None):
        raise ValueError("qlens and klens must be supplied together or both omitted")
    qmax = _sequence_lengths("qlens", inputs.qlens, b, sq, device)
    kmax = _sequence_lengths("klens", inputs.klens, b, skv, device)
    expected_scales = {
        "qs": (b, nq, sq, d // 64, 2),
        "ks": (b, nkv, skv, d // 64, 2),
        "vs": (b, nkv, (skv + 63) // 64, d, 2),
    }
    for name, shape in expected_scales.items():
        if tuple(getattr(inputs, name).shape) != shape:
            raise ValueError(f"{name} shape must be {shape}")
    if tuple(inputs.mask.shape[:2]) != (b, nq):
        raise ValueError("mask leading dimensions must be [B,Nq]")
    cq, ck = (int(x) for x in inputs.mask.shape[2:4])
    if min(cq, ck) <= 0 or cq * bx < qmax or ck * by < kmax:
        raise ValueError("physical block mask must cover all actual Q/KV lengths")
    if inputs.effective is not None and (
        inputs.effective.ndim != 4
        or tuple(inputs.effective.shape[:2]) != (b, nq)
        or inputs.effective.shape[2] < max(cq, ck)
        or inputs.effective.shape[3] != 2
    ):
        raise ValueError("effective must be [B,Nq,maxBlockNum>=max(Cq,Ck),2]")
    row_cap = align_up(ck, 32)
    effective_blocks = int(inputs.effective.shape[2]) if inputs.effective is not None else 0
    # Scale tile coordinates include the flattened head index. The last mask
    # block may extend past Sq/Skv, and its full 128-token tile end is tested.
    q_tile_end = (cq - 1) * bx + align_up(bx, 128)
    kv_tile_end = (ck - 1) * by + align_up(by, 128)
    if max(b * nq * sq, b * nkv * skv, q_tile_end, kv_tile_end, effective_blocks) > _I32_MAX:
        raise ValueError("BSA scale coordinates and padded mask extents must fit signed int32")
    return BSAConfig(
        b=b,
        nq=nq,
        nkv=nkv,
        sq=sq,
        skv=skv,
        d=d,
        cq=cq,
        ck=ck,
        row_cap=row_cap,
        block_x=bx,
        block_y=by,
        scale_value=float(scale_value),
        output_dtype="fp16" if output_dtype == torch.float16 else "bf16",
        lse_enabled=lse,
        has_effective=inputs.effective is not None,
        effective_blocks=effective_blocks,
    )


class BSARunner:
    """Own the buffers for repeated launches with fixed shapes and storage.

    Update tensor contents in place. Create a new runner for different buffers.
    """

    def __init__(
        self,
        inputs: BSAInputs,
        *,
        block_shape: tuple[int, int] = (128, 128),
        scale_value: float | None = None,
        output_dtype: torch.dtype = torch.float16,
        lse: bool = False,
        output: torch.Tensor | None = None,
        lse_output: torch.Tensor | None = None,
        mask_blocks: int = 56,
        attention_blocks: int = 28,
        indices: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
    ):
        self.cfg = validate_bnsd(
            inputs,
            block_shape=block_shape,
            scale_value=scale_value,
            output_dtype=output_dtype,
            lse=lse,
        )
        if inputs.q.device.type != "npu":
            raise ValueError("CATLASS BSA execution requires NPU tensors; no CPU fallback is provided")
        if min(mask_blocks, attention_blocks) <= 0:
            raise ValueError("block counts must be positive")
        self.mask_blocks = int(mask_blocks)
        self.attention_blocks = int(attention_blocks)
        cfg = self.cfg
        device = self._device = inputs.q.device
        mask_rows = cfg.b * cfg.nq * cfg.cq
        tasks = mask_rows * ((cfg.block_x + 127) // 128)
        # Each i32 loop also forms its first index past the final iteration.
        if (
            max(
                mask_rows - 1 + self.mask_blocks,
                tasks - 1 + self.attention_blocks,
                self.mask_blocks - 1 + 2 * self.attention_blocks,
            )
            > _I32_MAX
        ):
            raise ValueError("BSA worker and task indices must fit signed int32")
        qlens = (
            inputs.qlens if inputs.qlens is not None else torch.full((cfg.b,), cfg.sq, dtype=torch.int64, device=device)
        )
        klens = (
            inputs.klens
            if inputs.klens is not None
            else torch.full((cfg.b,), cfg.skv, dtype=torch.int64, device=device)
        )
        effective = (
            inputs.effective if inputs.effective is not None else torch.empty((1,), dtype=torch.int32, device=device)
        )
        out_shape = (cfg.b, cfg.nq, cfg.sq, cfg.d)
        if output is None:
            output = torch.empty(out_shape, dtype=output_dtype, device=device)
        _tensor("output", output, output_dtype, device)
        if tuple(output.shape) != out_shape:
            raise ValueError(f"output must have shape {out_shape}")
        self.output = output
        lse_shape = (cfg.b, cfg.nq, cfg.sq, 1)
        if lse:
            if lse_output is None:
                lse_output = torch.empty(lse_shape, dtype=torch.float32, device=device)
            _tensor("lse_output", lse_output, torch.float32, device)
            if tuple(lse_output.shape) != lse_shape:
                raise ValueError(f"lse_output must have shape {lse_shape}")
        elif lse_output is not None:
            raise ValueError("lse_output must be None when lse=False")
        self.lse_output = lse_output
        lse_buffer = lse_output if lse else torch.empty((1,), dtype=torch.float32, device=device)
        index_shape = (mask_rows * cfg.row_cap,)
        count_shape = (mask_rows,)
        if indices is None:
            indices = torch.empty(index_shape, dtype=torch.int32, device=device)
        if counts is None:
            counts = torch.empty(count_shape, dtype=torch.int32, device=device)
        _tensor("indices", indices, torch.int32, device)
        _tensor("counts", counts, torch.int32, device)
        if tuple(indices.shape) != index_shape:
            raise ValueError(f"indices must have shape {index_shape}")
        if tuple(counts.shape) != count_shape:
            raise ValueError(f"counts must have shape {count_shape}")
        self.indices = indices
        self.counts = counts
        # Hold the original tensors in kernel argument order for the runner's lifetime.
        self._source_tensors = (
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.qs,
            inputs.ks,
            inputs.vs,
            inputs.mask,
            effective,
            qlens,
            klens,
            indices,
            counts,
            output,
            lse_buffer,
        )
        self._compiled_attention = None
        self._prepared_tensors = None

    def _bind(self):
        (
            q,
            k,
            v,
            qs,
            ks,
            vs,
            mask,
            effective,
            qlens,
            klens,
            indices,
            counts,
            output,
            lse,
        ) = self._source_tensors

        def row_major(tensor):
            return tla.from_dlpack(tensor.view(-1), layout_tag=tla.arch.RowMajor)

        cfg = self.cfg
        q_tokens = cfg.b * cfg.nq * cfg.sq
        kv_tokens = cfg.b * cfg.nkv * cfg.skv
        scale_groups = cfg.d // 32
        v_token_groups = cfg.b * cfg.nkv * ((cfg.skv + 63) // 64)
        q_scale = tla.from_dlpack(
            qs.view(q_tokens, scale_groups),
            layout_tag=tla.arch.RowMajorMxScaleA,
            origin_shape=(q_tokens, scale_groups),
            element_type=tla.Float8E8M0,
        )
        k_scale = tla.from_dlpack(
            ks.view(kv_tokens, scale_groups),
            layout_tag=tla.arch.ColMajorMxScaleB,
            origin_shape=(scale_groups, kv_tokens),
            element_type=tla.Float8E8M0,
        )
        v_scale = tla.from_dlpack(
            vs.view(v_token_groups, cfg.d, 2),
            layout_tag=tla.arch.RowMajorMxScaleB,
            origin_shape=(2 * v_token_groups, cfg.d),
            element_type=tla.Float8E8M0,
        )
        tensor_args = (
            row_major(q),
            row_major(k),
            row_major(v),
            q_scale,
            k_scale,
            v_scale,
            row_major(mask),
            row_major(effective),
            row_major(qlens),
            row_major(klens),
            row_major(indices),
            row_major(counts),
            row_major(output),
            row_major(lse),
        )
        return tuple(tensor.mark_layout_dynamic() for tensor in tensor_args)

    def prepare_execution(self) -> BSARunner:
        """Bind this runner's buffers and obtain the compiled kernel."""
        with torch.npu.device(self._device), _compile_lock:
            if self._prepared_tensors is not None:
                return self

            tensors = self._bind()
            cfg = self.cfg
            # Physical extents and tensor addresses are supplied at launch.
            key = (
                self._device,
                self.mask_blocks,
                cfg.d,
                cfg.block_x,
                cfg.block_y,
                cfg.scale_value,
                cfg.output_dtype,
                cfg.lse_enabled,
                cfg.has_effective,
            )
            compiled = _compiled_kernels.get(key)
            if compiled is None:
                from .kernel import block_sparse_attention

                compiled = tla.compile(
                    block_sparse_attention,
                    *tensors,
                    cfg,
                    self.mask_blocks,
                    options="--npu-arch 3510",
                )
                _compiled_kernels[key] = compiled

            self._compiled_attention = compiled
            self._prepared_tensors = tensors
        return self

    def run_prepared(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Launch only previously prepared kernels; do not bind or compile."""
        tensors = self._prepared_tensors
        if tensors is None:
            raise RuntimeError("call prepare_execution() before run_prepared()")
        with torch.npu.device(self._device):
            self._compiled_attention(*tensors, self.cfg, block_num=self.attention_blocks)
        return (self.output, self.lse_output)
