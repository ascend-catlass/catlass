#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate CATLASS Python Kernel API reference docs from ``core_api.py``.

Signatures, parameters and the `Directory:` path come from the source AST. The
docstrings come from the imported module instead, because an op can append to
its own docstring at import time (`mmad` / `mmad_mx` add the table of dtypes they
accept), which the source text does not show. Importing needs the MLIR python
bindings on the path.
Section order and blurbs live in ``DIRECTORY_SECTIONS`` below.
Writes split English Markdown under ``docs/en/api/language/``.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

from common import (
    APIEntry,
    PACKAGE_ROOT,
    ParamInfo,
    const_str,
    MissingAPIDocError,
    directory_path,
    function_entry,
    has_dsl_user_op,
    parse_all_names,
    published_wording,
    render_reference,
    run_cli_pages,
    split_reference_document,
)


CORE_API_PATH = PACKAGE_ROOT / "catlass" / "core_api.py"
CORE_API_QUALNAME_PREFIX = "catlass.core_api."
TENSOR_API_PATH = PACKAGE_ROOT / "catlass" / "tla" / "tensor.py"
TYPING_API_PATH = PACKAGE_ROOT / "catlass" / "base_dsl" / "typing.py"
EXPERIMENTAL_API_PATH = PACKAGE_ROOT / "catlass" / "tla" / "experimental" / "__init__.py"
OUTPUT_PATH = PACKAGE_ROOT / "docs" / "en" / "api" / "language" / "index.md"
GENERATED_BY = "python/tla_dsl/tools/generate_kernel_api_reference.py"

KERNEL_PAGE_FILES: dict[str, str] = {
    "1": "language/layout_tensor.md",
    "2": "language/values_types.md",
    "3": "language/data_movement.md",
    "4": "language/matrix.md",
    "5": "language/simd/index.md",
    "5.1": "language/simd/mask.md",
    "5.2": "language/simd/arithmetic.md",
    "5.3": "language/simd/logical.md",
    "5.4": "language/simd/compare_select.md",
    "5.5": "language/simd/fill.md",
    "5.6": "language/simd/discrete_aggregate.md",
    "5.7": "language/simd/rearrange.md",
    "5.8": "language/simd/compress.md",
    "5.9": "language/simd/type_conversion.md",
    "5.10": "language/simd/histogram.md",
    "6": "language/simt.md",
    "7": "language/sync.md",
    "8": "language/system.md",
    "9": "language/resources.md",
    "10": "language/debug.md",
    "11": "language/scopes.md",
    "12": "language/experimental.md",
}

KERNEL_PAGE_TITLES: dict[str, str] = {
    "1": "Layout and Tensor",
    "2": "Values and Data Types",
    "3": "Data Movement",
    "4": "Matrix Compute",
    "5": "SIMD Vector Compute",
    "6": "SIMT Vector Compute",
    "7": "Synchronization",
    "8": "System Variable Access",
    "9": "Resource Management",
    "10": "Debug and Printing",
    "11": "Scopes and Control Flow",
    "12": "Experimental APIs",
}

DIRECTORY_SECTIONS: list[tuple[str, str]] = [
    (
        "Basic Data Types and Operations",
        "Construction and views for front-end structured values such as "
        "Shape / Coord / Stride / Layout / Tensor, plus pointer helpers.",
    ),
    (
        "Scalar Compute",
        "`Numeric` is the base of CATLASS Python **scalar** types and values used "
        "inside `@tla.kernel`. Concrete types include integers "
        "(`tla.Int8` / `Int16` / `Int32` / `Int64` and unsigned variants), "
        "floats (`tla.Float16` / `BFloat16` / `Float32`, plus narrower "
        "formats), and `tla.Bool`. Construct values with the type, for "
        "example `tla.Int32(0)` or `tla.Float32(1.5)`.\n"
        "\n"
        "Use `Numeric` values for loop indices, coordinates, and other "
        "single-element state updated under runtime `if` / `tla.range` / "
        "`while`. Promote Python literals with `as_numeric`; change type "
        "with `Numeric.to`; reinterpret bits with `Numeric.bitcast`; "
        "bitwise / math ops such as `~Integer` and `Float.sqrt`.\n"
        "\n"
        "The operators `+` `-` `*` `/` `//` `**` and the comparisons are\n"
        "evaluated on the core's own scalar unit, except inside a\n"
        '`tla.vec.func(mode="simt")` region, where each becomes the\n'
        "corresponding per-thread op (`tla.simt_add`, `tla.simt_cmp`, …). See\n"
        "**SIMT Vector Compute**.\n"
        "\n"
        "Constraints:\n"
        "\n"
        "- Prefer concrete types (`Int32`, `Float32`, …). The abstract bases "
        "`Numeric` / `Integer` / `Float` are not constructible.\n"
        "- Must be used inside a `@tla.kernel` body when the value "
        "participates in device-side control flow or computation.\n"
        "- A name reassigned under runtime `if` / `tla.range` / `while` must "
        "hold a `Numeric` (from `as_numeric` or a concrete type such as "
        "`tla.Int32(...)`). Plain Python `int` / `float` / `bool` cannot be "
        "carried as runtime state across that control flow.",
    ),
    (
        "Data Movement",
        "Tensor copies between on-chip and global memory, and UB register "
        "load/store. The route reference is maintained by hand under "
        "[Data Movement](language/data_movement/index.md), in Chinese and English. "
        "Do not treat the `Directory: Data Movement` docstring as that reference.",
    ),
    ("Matrix Compute", "Cube-side matrix multiply-accumulate (`tla.mmad`)."),
    (
        "SIMD Vector Compute",
        "The default vector execution mode, entered with "
        '`tla.vec.func(mode="simd")`. The body operates on whole vector '
        "registers: data is staged into UB, viewed as tiles, loaded into "
        "`VectorSSA` values, and operated on under an optional lane mask. "
        "This is the path for regular, dense work, and the one every op below belongs to. "
        "See [RegTensor](../kernel_development/core_concepts/reg_tensor.md) for the register layout.\n"
        "\n"
        "Several entries here also have a per-thread form, used when the "
        'enclosing region is `tla.vec.func(mode="simt")`; each says so under '
        "`Constraints:`, and **SIMT Vector Compute** documents that mode.",
    ),
    (
        "SIMD Vector Compute / Mask Compute",
        "Mask creation and tail-mask updates. A complex mask lane applies to both components of one complex element. "
        "[Complex register layout](../kernel_development/core_concepts/reg_tensor.md#complex-register-layout)",
    ),
    (
        "SIMD Vector Compute / Basic Arithmetic",
        "Element-wise arithmetic and unary math ops. `VectorSSA` overloads "
        "`+` / `-` / `*` / `/` for `add` / `sub` / `mul` / `div` when no "
        "`mask=` is needed.",
    ),
    (
        "SIMD Vector Compute / Logical Compute",
        "Bitwise and logical ops on Mask / Vector.",
    ),
    (
        "SIMD Vector Compute / Compare and Select",
        "Vector compares that produce masks, and masked select.",
    ),
    (
        "SIMD Vector Compute / Data Fill",
        "Constant fill and lane-index sequence construction.",
    ),
    (
        "SIMD Vector Compute / Discrete and Aggregate",
        "Gather elements by index, scatter register values into UB, and perform "
        "masked reductions (`VectorSSA.reduce`).",
    ),
    (
        "SIMD Vector Compute / Data Rearrange",
        "Interleave / deinterleave and related lane reshuffles.",
    ),
    (
        "SIMD Vector Compute / Data Compress",
        "Compress valid lanes under a mask.",
    ),
    (
        "SIMD Vector Compute / Type Conversion",
        "Element-type conversion on the register-vector path.",
    ),
    (
        "SIMD Vector Compute / Histogram Compute",
        "Histogram accumulation on register-vector data.",
    ),
    (
        "SIMT Vector Compute",
        "The per-thread vector execution mode, entered with "
        '`tla.vec.func(mode="simt", thread_block_dim=...)`. The body describes the '
        "code executed by each thread. A thread gets its index with "
        "`tla.arch.thread_idx()`, reads and writes GM/UB elements with "
        "`tensor[index]`, and computes on scalar values. Supported operations "
        "and restrictions are listed below.\n"
        "\n"
        "```python\n"
        "with tla.vector():\n"
        '    with tla.vec.func(mode="simt", thread_block_dim=400):\n'
        "        tid, _, _ = tla.arch.thread_idx()\n"
        "        nthreads, _, _ = tla.arch.thread_block_dim()\n"
        "        for i in tla.range(tid, 400, nthreads):\n"
        "            gm_c[i] = gm_a[i] + gm_b[i]\n"
        "    tla.pipe_barrier(tla.pipes.ALL)\n"
        "```\n"
        "\n"
        "The subsections below follow the same order as **SIMD Vector "
        "Compute**: what the region is and what may appear in it, then how a "
        "thread moves data and computes. Thread index / block geometry / "
        "`sync_threads` live under **System Variable Access**.",
    ),
    (
        "SIMT Vector Compute / Region Scope",
        "The region is declared by `tla.vec.func` (see **Scopes and Control "
        "Flow**), which owns the geometry rules, the 2048 threads-per-block "
        "limit and the capture rule: scalar runtime values, plus tensor "
        "pointers read through `t.ptr` / `t.ptr_with_coord`. "
        "On-chip scratch is allocated with `tla.allocate` (see **Resource "
        "Management**): when the region accesses it through `tensor[i]`, "
        "allocate it and build the view outside the region; a raw pointer may "
        "also be allocated inside. A pipe barrier goes after the allocation, "
        "inside `tla.vector()`, as the example above does.\n"
        "\n"
        "**What a SIMT region may contain**\n"
        "\n"
        "The body is per-thread scalar code. These are available:\n"
        "\n"
        "- Element access on a `gm` or `ub` tensor (`tensor[i]`, "
        "`tensor[i] = value`) -- see **Element Access** below.\n"
        "- Tensor pointers `tensor.ptr` (raw storage base) and "
        "`tensor.ptr_with_coord` (view-start address), with element offset "
        "arithmetic -- see **Pointer Access** below.\n"
        "- Atomic add, subtract, maximum, compare-and-swap, bitwise-or and "
        "exchange on a `gm` or `ub` element (`tla.arch.atomic_add(ptr, value)`, "
        "`tla.arch.atomic_sub(ptr, value)`, "
        "`tla.arch.atomic_max(ptr, value)`, "
        "`tla.arch.atomic_cas(ptr, compare, value)`, "
        "`tla.arch.atomic_or(ptr, value)`, "
        "`tla.arch.atomic_exch(ptr, value)`) -- see "
        "**System Variable Access**.\n"
        "- Scalar arithmetic, comparison, selection and conversion on "
        "`Numeric` values, each emitting its per-thread op -- see **Basic "
        "Arithmetic**, **Compare and Select** and **Type Conversion** below.\n"
        "- `tla.range` loops and runtime `if`.\n"
        "- `tla.print` for per-thread scalars, formatted strings, and GM/UB "
        "prefixes -- see [Debug and Printing](language/debug.md).\n"
        "- `tla.arch.warp_reduce_sync` for add/max/min reductions over the "
        "active lanes of a warp -- see **System Variable Access**.\n"
        "- Warp data exchange `tla.arch.shuffle_sync` / `shuffle_sync_up` / "
        "`shuffle_sync_down` / `shuffle_sync_bfly` for exchanging register data "
        "by Lane ID within a warp -- see **System Variable Access**.\n"
        "- Warp queries `tla.arch.warpsize` / `lane_idx` / `lanemask_eq` / "
        "`lanemask_lt` / `lanemask_le` / `lanemask_gt` / `lanemask_ge` / `activemask` / `vote_ballot_sync` / `vote_all_sync` / `vote_any_sync` -- see "
        "**System Variable Access**.\n"
        "- `tla.arch.thread_idx` / `thread_block_dim` / `sync_threads`, and "
        "the launch-level `tla.arch.block_idx` / `block_num` -- see "
        "**System Variable Access**.\n"
        "\n"
        "These are not, and are rejected when the kernel is compiled:\n"
        "\n"
        "- Register-vector and mask ops -- `VectorSSA` / `MaskSSA` values, the "
        "arithmetic and mask APIs under **SIMD Vector Compute**, "
        "`Tensor.load` / `Tensor.store`, `tla.full`, `tla.create_mask`. These "
        "APIs operate on SIMD register-vector values.\n"
        "- `tla.copy`: a DMA needs the tensor itself, and a SIMT region may "
        "capture only scalar runtime values and tensor pointers. Stage "
        "data before the region, or "
        "let each thread address global memory directly.\n"
        "- `tla.local_mem_bar`, `tla.data_sync_barrier`, `tla.pipe_barrier` and `tla.nop`.\n"
        "- `tla.arch.atomic_min`: scalar PIPE_S atomic. "
        "Use `tla.vector()` or `tla.cube()` in MIX kernels. Only non-MIX kernels "
        "allow top-level calls. Calls inside `tla.vec.func` are rejected, "
        "including `mode=\"simt\"`. "
        "See **System Variable Access**.\n"
        "- `while` loops, in any `tla.vec.func`; carry the iteration through "
        "`tla.range` instead.\n"
        "- A nested `tla.vec.func`.",
    ),
    (
        "SIMT Vector Compute / Element Access",
        "A thread moves data by element access on a `gm` or `ub` tensor: "
        "`value = tensor[i]` and `tensor[i] = value`, which emit the "
        "per-thread `tla.simt_load` / `tla.simt_store`. The layout must be "
        "`RowMajor`, `ColumnMajor` or `VectorLayout`, the logical rank 1 or 2, and sub-byte "
        "element types other than `Bool` are not supported. `rmem` tensors "
        "use the same element access. Both are documented as `tensor[i]` / "
        "`tensor[i] = value` in "
        "[scalar read](language/data_movement/scalar_get.md) and "
        "[scalar write](language/data_movement/scalar_set.md).\n"
        "\n"
        "```python\n"
        'with tla.vec.func(mode="simt", thread_block_dim=256):\n'
        "    tid, _, _ = tla.arch.thread_idx()\n"
        "    gm_out[tid] = gm_in[tid]\n"
        "```",
    ),
    (
        "SIMT Vector Compute / Pointer Access",
        "`tensor.ptr` returns the tensor's raw storage base as a `Pointer`; "
        "`tensor.ptr_with_coord` returns the view-start address, "
        "`coord[0]*stride[0] + coord[1]*stride[1]` elements past that base. "
        "Both are available in kernel scalar code and inside a SIMT "
        "region, and both support element offset arithmetic (`t.ptr + "
        "offset`). A Dynamic-GM Tensor argument exposes the same two "
        "properties as `arg.ptr` / `arg.ptr_with_coord`.\n"
        "\n"
        "`tla.tile_view` takes its coordinate at tile granularity, so "
        "`tla.make_coord(block, 0)` over an 8-row shape starts the view at row "
        "`block*8`. A runtime coordinate -- `tla.arch.block_idx()` or a loop "
        "variable -- is supported: the offset is computed from the view's "
        "`tile_view` / `tla.make_tensor` operands. A view selected by runtime "
        "control flow has no single producer: take `t.ptr_with_coord` on each "
        "branch's view first (or `t.ptr` for the raw base), then select the "
        "resulting pointers (for example "
        "`va.ptr_with_coord if cond else vb.ptr_with_coord`), rather than "
        "selecting the tensor.\n"
        "\n"
        "`ptr_with_coord` requires a linear layout (`RowMajor`, `ColumnMajor` "
        "or `VectorLayout`) and logical rank 1 or 2, because the offset covers "
        "exactly two dimensions. Inside a SIMT region, reading `t.ptr` adds the "
        "tensor's storage as one bare-pointer launch argument (GM or UB, "
        "statically shaped), while `ptr_with_coord` reuses the view pointer "
        "that the region's element accesses already carry and costs no extra "
        "argument.\n"
        "\n"
        "Packed sub-byte element types such as `tla.Float4E2M1` keep the offset "
        "in logical elements: two fp4 elements share one byte, so the address "
        "advances by half a byte per element and a view start must be a multiple "
        "of two elements. A statically known start in the middle of a byte is "
        "rejected when the kernel is compiled; a runtime start must be even as "
        "well, and is divided by the packing factor like Ascend C's FP4 address "
        "conversion.\n"
        "\n"
        "```python\n"
        "row = tla.arch.block_idx()\n"
        "tail = tla.tile_view(gm_out, tla.make_shape(8, 16), "
        "tla.make_coord(row, 0))\n"
        "\n"
        'with tla.vec.func(mode="simt", thread_block_dim=256):\n'
        "    tid, _, _ = tla.arch.thread_idx()\n"
        "    view_ptr = tail.ptr_with_coord  # raw base + row*8 rows\n"
        "    raw_ptr = tail.ptr              # raw storage base\n"
        "```",
    ),
    (
        "SIMT Vector Compute / Basic Arithmetic",
        "Arithmetic and unary math on `Numeric` values keep their SIMD "
        "spelling inside a SIMT region but emit the per-thread op: `+` / `-` / "
        "`*` / `/` become `tla.simt_add` / `simt_sub` / `simt_mul` / "
        "`simt_div`, and `tla.exp` / `log` / `abs` / `sqrt` / `floor` / "
        "`tla.math.trunc` / `tla.math.roundeven` / `tla.math.round` / `max` / `min` become their `simt_` forms. "
        "`tla.math.ceil` and its alias `tla.ceil` both emit `tla.simt_ceil`. "
        "`tla.math.round` and its alias `tla.round` both emit `tla.simt_round`. "
        "The entries are shared with **SIMD "
        "Vector Compute / Basic Arithmetic**, where each one states its SIMT "
        "form under `Constraints:`.\n"
        "\n"
        "The scalar forms of `tla.exp`, `tla.log`, `tla.math.floor` (alias "
        "`tla.floor`), `tla.math.ceil` (alias `tla.ceil`), `tla.math.trunc` "
        "(alias `tla.trunc`), `tla.math.roundeven` (alias `tla.roundeven`), "
        "`tla.math.round` (alias `tla.round`), `tla.math.log1p`, and "
        "`tla.math.rsqrt` are only supported inside "
        "`tla.vec.func(mode=\"simt\")`. "
        "`tla.math.sin`, `tla.math.cos`, `tla.math.tan`, `tla.math.asin`, "
        "`tla.math.acos`, `tla.math.atan`, `tla.math.sinh`, `tla.math.cosh`, "
        "and `tla.math.tanh` also require a SIMT region.\n"
        "\n"
        "`tla.math.erfc`, `tla.math.erfinv`, and `tla.math.expm1` require a SIMT region "
        "and take and return a `Float32` scalar per thread.\n"
        "\n"
        "`tla.math.signbit` (compatibility alias `tla.signbit`) requires a SIMT region, "
        "takes a `Float32` scalar per thread, and returns an `Int32` sign bit.\n"
        "\n"
        "[`tla.math.fma`](language/simd/arithmetic.md#tlamathfma) computes a fused multiply-add "
        "on three scalars of the same type (f16, bf16 or f32) and returns that type. "
        "[`tla.math.rem`](language/simd/arithmetic.md#tlamathrem) computes an f32 remainder with the sign "
        "of the dividend. Both require a SIMT region. "
        "Their top-level aliases are `tla.fma` and `tla.rem`, respectively.\n"
        "\n"
        "The scalar forms of [`tla.math.log2`](language/simd/arithmetic.md#tlamathlog2) and "
        "[`tla.math.log10`](language/simd/arithmetic.md#tlamathlog10) require a SIMT region. "
        "They accept f16, bf16 or f32 and return the same type. "
        "Omit `mask` and use the default `mode`. "
        "The compatibility aliases are `tla.log2` and `tla.log10`, respectively.\n"
        "\n"
        "```python\n"
        'with tla.vec.func(mode="simt", thread_block_dim=256):\n'
        "    tid, _, _ = tla.arch.thread_idx()\n"
        "    x = gm_in[tid]\n"
        "    gm_out[tid] = tla.sqrt(tla.exp(x) + tla.abs(x))\n"
        "```",
    ),
    (
        "SIMT Vector Compute / Compare and Select",
        "Scalar comparisons emit `tla.simt_cmp` and return a `Bool`. Passing that "
        "`Bool` to `tla.where` emits `tla.simt_where`. See **SIMD Vector Compute "
        "/ Compare and Select** for the shared selection API.\n"
        "\n"
        "`tla.math.isnan`, `tla.math.isinf` and `tla.math.isfinite` each test a "
        "floating-point scalar and return a `Bool` for each thread.\n"
        "\n"
        "```python\n"
        'with tla.vec.func(mode="simt", thread_block_dim=256):\n'
        "    tid, _, _ = tla.arch.thread_idx()\n"
        "    a = gm_a[tid]\n"
        "    gm_out[tid] = tla.where(a > 0.0, a, -a)\n"
        "```",
    ),
    (
        "SIMT Vector Compute / Type Conversion",
        "`Numeric.to` emits the per-thread `tla.simt_cast` inside a SIMT "
        "region and the core's own scalar conversion outside one; the entry "
        "is under **Scalar Compute**. There is no per-thread equivalent of "
        "the register-vector `tla.cast`.\n"
        "\n"
        "```python\n"
        'with tla.vec.func(mode="simt", thread_block_dim=256):\n'
        "    tid, _, _ = tla.arch.thread_idx()\n"
        "    gm_f32[tid] = gm_f16[tid].to(tla.Float32)\n"
        "```",
    ),
    (
        "Sync Control",
        "In-core / cross-core flags, pipe barriers, mutexes, and local-memory barriers.",
    ),
    (
        "System Variable Access",
        "Layout tags, vector length selection, and block helpers on `tla.arch`, "
        "pipe identifiers on `tla.pipes`, and on-chip address spaces on "
        "`tla.AddressSpace`.",
    ),
    (
        "System Variable Access / Layout Tags",
        "Layout tags under `tla.arch` (`_LayoutTag`), used by `make_layout` / "
        "`make_tensor` / `make_tensor_like` / `copy`. Pass as `layoutTag=` / "
        "`layout_tag=`.\n"
        "\n"
        "**Source:** [`catlass.core_api.arch`](../../../catlass/core_api.py)\n"
        "\n"
        "| Tag | Role |\n"
        "|---|---|\n"
        "| `tla.arch.RowMajor` | ND row-major |\n"
        "| `tla.arch.ColumnMajor` | ND column-major |\n"
        "| `tla.arch.VectorLayout` | Rank-1 contiguous run |\n"
        "| `tla.arch.zN` | Fractal zN (Cube A/B staging) |\n"
        "| `tla.arch.nZ` | Fractal nZ |\n"
        "| `tla.arch.zNSmallC0` | Compact L1 rows for a row-major GM source |\n"
        "| `tla.arch.nZSmallC0` | Compact L1 columns for a column-major GM source |\n"
        "| `tla.arch.L0Clayout` | L0C accumulator layout |\n"
        "| `tla.arch.zNUnAlign` | zN without M-axis fractal blocking |\n"
        "| `tla.arch.zZMxScale` | On-chip MX scale for L0A |\n"
        "| `tla.arch.nNMxScale` | On-chip MX scale for L0B |\n"
        "| `tla.arch.RowMajorMxScaleA` | GM MX scale A, row-major |\n"
        "| `tla.arch.ColMajorMxScaleA` | GM MX scale A, column-major |\n"
        "| `tla.arch.RowMajorMxScaleB` | GM MX scale B, row-major |\n"
        "| `tla.arch.ColMajorMxScaleB` | GM MX scale B, column-major |\n"
        "\n"
        "Constraints:\n"
        "\n"
        "- Tokens are ordinary attributes on `tla.arch`; they do not emit ops.\n"
        "- Individual APIs may accept only a subset; see each entry's Constraints.\n"
        "\n"
        "Example:\n"
        "\n"
        "```python\n"
        "tag = tla.arch.RowMajor\n"
        "```",
    ),
    (
        "System Variable Access / Vector Length",
        "Pass `tla.arch.VLx2` as `length=` to select two vector lengths "
        "(`RegTraitNumTwo`) for `Int64`, `UInt64`, `ComplexFloat16`, or `ComplexFloat32` in SIMD. "
        "`tla.params.NormalLoadParams` uses it to load a `VectorSSA[dtype, 2]`. "
        "`tla.create_mask` and `tla.update_mask` produce a 128-lane `MaskSSA` for `ComplexFloat16` "
        "and a 64-lane `MaskSSA` for `Int64`, `UInt64`, or `ComplexFloat32`. "
        "[Complex register layout](../kernel_development/core_concepts/reg_tensor.md#complex-register-layout)\n"
        "\n"
        "Use `length=None` and single-VL `VectorSSA` values for integer SIMD with CANN toolkit 9.2.0. "
        "A SIMD loop that performs two aligned double-VL integer loads before a runtime conditional can fail on "
        "BiSheng build `20261015_201912253` when the branches select between "
        "the loaded values or store them separately. The device compiler "
        "reports `Unsupported Inst must be hoisted`. The `timestamp` field "
        "in `$ASCEND_HOME_PATH/share/info/bisheng-compiler/version.info` "
        "identifies the compiler build.\n"
        "\n"
        "`VectorSSA[dtype]` and `VectorSSA[dtype, 1]` describe one vector register.\n"
        "\n"
        "In `tla.create_mask`, `pattern=tla.mask.VL2` makes the lowest two "
        "lanes valid. The `length=` argument selects the mask width.\n"
        "\n"
        "```python\n"
        "load_params = tla.params.NormalLoadParams(length=tla.arch.VLx2)\n"
        "mask = tla.create_mask(\n"
        "    pattern=tla.mask.VL2, dtype=tla.Int64, length=tla.arch.VLx2\n"
        ")\n"
        "```",
    ),
    (
        "System Variable Access / Pipes",
        "Pipe identifiers under `tla.pipes`, used by `flag` / `pipe_barrier` / "
        "`mutex_*` / cross-core sync.\n"
        "\n"
        "**Source:** [`catlass.runtime.pipes`](../../../catlass/runtime.py)\n"
        "\n"
        "| Pipe | Role |\n"
        "|---|---|\n"
        "| `tla.pipes.SCALAR` | Scalar pipe |\n"
        "| `tla.pipes.VECTOR` | Vector pipe |\n"
        "| `tla.pipes.CUBE` | Cube pipe |\n"
        "| `tla.pipes.MTE1` | MTE1 |\n"
        "| `tla.pipes.MTE2` | MTE2 |\n"
        "| `tla.pipes.MTE3` | MTE3 |\n"
        "| `tla.pipes.FIX` | Fixpipe |\n"
        "| `tla.pipes.ALL` | All pipes for `pipe_barrier` |\n"
        "\n"
        "Constraints:\n"
        "\n"
        "- Available pipes depend on the enclosing `tla.cube()` / `tla.vector()` "
        "region; see each sync API's Constraints.\n"
        "\n"
        "Example:\n"
        "\n"
        "```python\n"
        "pipe = tla.pipes.MTE2\n"
        "```",
    ),
    (
        "System Variable Access / On-chip Address Spaces",
        "On-chip members of `tla.AddressSpace`, used by `allocate` / "
        "`get_capacity_in_bytes`.\n"
        "\n"
        "**Source:** [`catlass.address_space.AddressSpace`]"
        "(../../../catlass/address_space.py)\n"
        "\n"
        "| Address space | Role |\n"
        "|---|---|\n"
        "| `tla.AddressSpace.l1` | L1 |\n"
        "| `tla.AddressSpace.l0a` | L0A |\n"
        "| `tla.AddressSpace.l0b` | L0B |\n"
        "| `tla.AddressSpace.l0c` | L0C |\n"
        "| `tla.AddressSpace.ub` | UB |\n"
        "| `tla.AddressSpace.biasbuf` | Bias table (C2) for `mmad` / `mmad_mx` "
        "`bias` |\n"
        "| `tla.AddressSpace.ssbuf` | "
        "[Scalar handoff storage for Ascend 950 C1V2 MIX kernels](language/resources.md#tlaallocate) |\n"
        "\n"
        "Constraints:\n"
        "\n"
        "- `allocate` / `get_capacity_in_bytes` reject `gm` and `generic`.\n"
        "- Stage bias with `GM`→`L1`→`biasbuf` `tla.copy`, then pass the "
        "`biasbuf` tile to `mmad` / `mmad_mx` as `bias=`.\n"
        "- `make_ptr` may also use `tla.AddressSpace.gm` / `generic`; see that "
        "entry.\n"
        "\n"
        "Example:\n"
        "\n"
        "```python\n"
        "scope = tla.AddressSpace.ub\n"
        "```",
    ),
    (
        "System Variable Access / Architecture Helpers",
        "Callable helpers on `tla.arch`: block / thread indexing, SIMT "
        "`sync_threads`, on-chip capacity, and dynamic UB.",
    ),
    (
        "System Variable Access / Instruction-Cache Prefetch",
        "Instruction-cache requests and status observations on Ascend 950.",
    ),
    (
        "System Variable Access / Warp Functions",
        "Intra-warp data exchange on `tla.arch`, for SIMT regions only.\n"
        "\n"
        "A warp is 32 threads, partitioned out of the thread block in linear "
        "order. These interfaces move a value between the registers of one "
        "warp's lanes, so unlike a UB staging tensor plus "
        "`tla.arch.sync_threads()` they issue no memory traffic and no "
        "block-wide barrier. What distinguishes them is only which lane each "
        "one reads from.\n"
        "\n"
        "Every interface takes a `width` that splits the warp into contiguous "
        "groups of that many lanes, so a kernel can run several independent "
        "reductions per warp. It does not change which threads execute the op. "
        "Each mode bounds only the one edge its arithmetic can cross, and a "
        "lane whose source falls outside in that direction keeps its own "
        "value. `bfly` can cross either edge but is checked against its "
        "group's last lane only, so a mask of `width` or more reads a "
        "lower-numbered group instead; keep the index below `width` to confine "
        "an exchange to one group.\n"
        "\n"
        "Supported products: Ascend 950PR&950DT series products. Atlas A2 "
        "series products and Atlas A3 series products have no warp shuffle "
        "instruction.",
    ),
    (
        "System Variable Access / Counters",
        "Read the issuing core’s system counter from the Scalar pipeline.",
    ),
    ("Resource Management", "On-chip scratch allocation via `allocate`."),
    (
        "Debug APIs",
        "Print scalars and tensors, terminate a kernel with an exception, collect profiling data, or trace intervals on a pipeline.",
    ),
    (
        "Scopes and Control Flow",
        "Cube / Vector / `vec.func` regions and kernel-side loop ranges.",
    ),
    (
        "Experimental APIs",
        "APIs under `tla.experimental` may change or be removed without "
        "backward-compatibility guarantees. Use the ordinary `tla.kernel` and "
        "`tla.jit` decorators; this namespace does not select another compiler.",
    ),
]
DIRECTORY_ORDER = [path for path, _ in DIRECTORY_SECTIONS]
DIRECTORY_INTROS = dict(DIRECTORY_SECTIONS)


DISTRIBUTION_REFERENCE_LINES = [
    "- [Distributed Communication](distribution/index.md)",
    "    - [Atomic and Signal Operations](distribution/amo.md)",
    "    - [Collective Synchronization](distribution/collective.md)",
    "    - [PE Queries and Completion Waits](distribution/direct.md)",
    "    - [Symmetric-Memory Views](distribution/mem.md)",
    "    - [One-Sided Remote Memory Access](distribution/rma.md)",
]

# Display name for the reference heading / prototype (source link keeps
# ``qualified_name``). Prefer frontend spelling over dunder method names.
KERNEL_DISPLAY_NAMES: dict[str, str] = {
    "Integer.__invert__": "tla.Integer.__invert__",
    # Frontend indexing spellings; source links keep Tensor.__getitem__/__setitem__.
    "Tensor.__getitem__": "tla.Tensor.__getitem__",
    "Tensor.__setitem__": "tla.Tensor.__setitem__",
}


_MAKE_UNARY_HELPERS = frozenset({"_make_unary_op", "_make_scalar_aware_unary_op", "_make_simt_helper_unary_op"})


def _unary_op_template(tree: ast.Module) -> APIEntry | None:
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != "_make_unary_op":
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.FunctionDef) and child.name == "_unary" and has_dsl_user_op(child.decorator_list):
                return function_entry("_unary", child)
    return None


def _doc_from_make_unary_call(call: ast.Call) -> str:
    for kw in call.keywords:
        if kw.arg == "doc":
            return const_str(kw.value) or ""
    if len(call.args) >= 2:
        return const_str(call.args[1]) or ""
    return ""


def _function_defs_by_name(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _collect_typing_helpers() -> dict[str, APIEntry]:
    """Collect typing.py free helpers and types that carry ``Directory:``.

    Opt-in via docstring (same rule as documented class methods); no name allowlist.
    Private ``_``-prefixed names are skipped. Class entries are marked ``is_class``.
    """
    if not TYPING_API_PATH.is_file():
        raise FileNotFoundError(f"typing module not found: {TYPING_API_PATH}")
    tree = ast.parse(TYPING_API_PATH.read_text(encoding="utf-8"), filename=str(TYPING_API_PATH))
    entries: dict[str, APIEntry] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            doc = ast.get_docstring(node) or ""
            if directory_path(doc) is None:
                continue
            entries[node.name] = APIEntry(
                name=node.name,
                qualified_name=f"catlass.base_dsl.typing.{node.name}",
                source_line=node.lineno,
                docstring=doc,
                is_class=True,
                source_path=TYPING_API_PATH,
            )
            continue
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        doc = ast.get_docstring(node) or ""
        if directory_path(doc) is None:
            continue
        entries[node.name] = function_entry(
            node.name,
            node,
            qualified_name=f"catlass.base_dsl.typing.{node.name}",
            source_path=TYPING_API_PATH,
        )
    return entries


def _collect_core_functions(tree: ast.Module, exported: set[str]) -> dict[str, APIEntry]:
    entries: dict[str, APIEntry] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "_vec_func" and has_dsl_user_op(node.decorator_list):
            entry = function_entry("vec.func", node)
            entry.qualified_name = "catlass.core_api._vec_func"
            entries["vec.func"] = entry
            continue
        if node.name not in exported:
            continue
        if (
            node.name == "print"
            or has_dsl_user_op(node.decorator_list)
            or directory_path(ast.get_docstring(node) or "") is not None
        ):
            entries[node.name] = function_entry(node.name, node)
    return entries


def _collect_unary_aliases(tree: ast.Module, exported: set[str], template: APIEntry | None) -> dict[str, APIEntry]:
    if template is None:
        return {}
    entries: dict[str, APIEntry] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target, value = node.targets[0], node.value
        if not isinstance(target, ast.Name) or target.id not in exported:
            continue
        if not (
            isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in _MAKE_UNARY_HELPERS
        ):
            continue
        name = target.id
        scalar_aware = value.func.id == "_make_scalar_aware_unary_op"
        params = list(template.params)
        returns = template.returns
        if scalar_aware:
            # The public wrapper accepts a VectorSSA or a Numeric. The vector
            # helper's narrower signature does not describe the SIMT form.
            params = [
                ParamInfo("operand", "VectorSSA | Numeric", "positional", None),
                ParamInfo("mask", "MaskSSA | None", "keyword_only", "None"),
            ]
            returns = "VectorSSA | Numeric"
        elif value.func.id == "_make_simt_helper_unary_op":
            # SIMT-only scalar operations accept a single operand.
            params = [ParamInfo("operand", "Numeric", "positional", None)]
            returns = "Numeric"
        entries[name] = APIEntry(
            name=name,
            qualified_name=f"catlass.core_api.{name}",
            source_line=node.lineno,
            params=params,
            returns=returns,
            docstring=_doc_from_make_unary_call(value),
        )
    return entries


def _collect_scalar_aware_binary_aliases(tree: ast.Module, exported: set[str]) -> dict[str, APIEntry]:
    """Public names built by ``_make_scalar_aware_binary_op`` (e.g. ``max`` / ``min``).

    Docs and signatures live on the vector-form helper (``_vector_max`` / ``_vector_min``);
    the Assign line is the public symbol users import.
    """
    defs = _function_defs_by_name(tree)
    entries: dict[str, APIEntry] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target, value = node.targets[0], node.value
        if not isinstance(target, ast.Name) or target.id not in exported:
            continue
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "_make_scalar_aware_binary_op"
        ):
            continue
        if len(value.args) < 2 or not isinstance(value.args[1], ast.Name):
            continue
        vector_def = defs.get(value.args[1].id)
        if vector_def is None:
            continue
        name = target.id
        entry = function_entry(
            name,
            vector_def,
            qualified_name=f"catlass.core_api.{name}",
        )
        entry.returns = "VectorSSA | Numeric"
        entry.source_line = node.lineno
        entries[name] = entry
    return entries


# The ``arch`` helpers hang off the ``arch`` namespace object rather than being
# exported names of their own, so ``_collect_core_functions`` skips them. Their
# public spelling is not hand-listed here: it is read from the
# ``arch._set("<public>", <function>)`` calls at the end of ``core_api.py``, the
# same source of truth the runtime uses.


def _namespace_set_bindings(tree: ast.Module, variable: str, public_prefix: str) -> dict[str, str]:
    """Map ``<variable>._set("public", func)`` to ``{func_name: "<public_prefix>.public"}``."""
    bindings: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Expr):
            continue
        call = node.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "_set"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == variable
            and len(call.args) == 2
        ):
            continue
        public, target = call.args
        public_name = const_str(public)
        if public_name is None or not isinstance(target, ast.Name):
            continue
        bindings[target.id] = f"{public_prefix}.{public_name}"
    return bindings


def _arch_set_bindings(tree: ast.Module) -> dict[str, str]:
    """Map ``arch._set("public", func)`` to ``{func_name: "arch.public"}``."""
    return _namespace_set_bindings(tree, "arch", "arch")


def _collect_arch_documented_functions(tree: ast.Module) -> dict[str, APIEntry]:
    """Document ``arch._set`` helpers that carry a full ``Directory:`` docstring.

    Includes host-only helpers (no ``@dsl_user_op``), e.g. ``get_capacity_in_bytes``.
    """
    bindings = _arch_set_bindings(tree)
    entries: dict[str, APIEntry] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        public = bindings.get(node.name)
        if public is None:
            continue
        if directory_path(ast.get_docstring(node) or "") is None:
            continue
        entries[public] = function_entry(
            public,
            node,
            qualified_name=f"{CORE_API_QUALNAME_PREFIX}{node.name}",
        )
    return entries


def _apply_math_namespace_bindings(tree: ast.Module, entries: dict[str, APIEntry]) -> None:
    """Document ``_math_namespace._set`` aliases (e.g. ``math.floor``) once.

    The bound target is a core API entry that already carries the full
    ``Directory:`` docstring, so reuse its signature and docstring and change
    only the public spelling. The namespace spelling replaces the legacy
    top-level entry in place: both names refer to the same function at
    runtime, so they share one API reference section. The namespace binding is
    the source of truth, which also keeps the generator from treating ``math``
    itself as a callable.
    """
    bindings = _namespace_set_bindings(tree, "_math_namespace", "math")
    replacements: dict[str, tuple[str, APIEntry]] = {}
    for target, public in bindings.items():
        entry = entries.get(target)
        if entry is not None:
            replacements[target] = (public, replace(entry, name=public))
    if not replacements:
        return
    rebuilt: dict[str, APIEntry] = {}
    for name, entry in entries.items():
        if name in replacements:
            public, public_entry = replacements[name]
            rebuilt[public] = public_entry
        else:
            rebuilt[name] = entry
    entries.clear()
    entries.update(rebuilt)


def _collect_class_methods(
    path: Path,
    class_names: set[str],
    *,
    module: str,
    label: str | None = None,
) -> dict[str, APIEntry]:
    """Document methods of ``class_names`` that are ``@dsl_user_op`` and have ``Directory:``.

    Every matching class is scanned. Entry keys use ``label.method`` when
    ``label`` is set (e.g. document ``_Tensor`` as ``Tensor``); otherwise
    ``ClassName.method``.
    """
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in class_names]
    if not classes:
        return {}

    entries: dict[str, APIEntry] = {}
    for cls in classes:
        entry_label = label if label is not None else cls.name
        for node in cls.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if not has_dsl_user_op(node.decorator_list):
                continue
            doc = ast.get_docstring(node) or ""
            if directory_path(doc) is None:
                continue
            key = f"{entry_label}.{node.name}"
            entries[key] = function_entry(
                key,
                node,
                qualified_name=f"{module}.{cls.name}.{node.name}",
                source_path=path.resolve(),
                drop_self=True,
            )
    return entries


def _import_core_api() -> ModuleType:
    """Import the op module, which is where the ``__modify_doc__`` hooks live."""
    if str(PACKAGE_ROOT) not in sys.path:
        sys.path.insert(0, str(PACKAGE_ROOT))
    try:
        import catlass.core_api as core_api
    except ImportError as exc:
        raise RuntimeError(
            "generating the reference needs `catlass.core_api` importable (the "
            f"MLIR python bindings on PYTHONPATH): {exc}"
        ) from exc
    return core_api


HANDWRITTEN_DIRECTORY_DOCS = {
    "Data Movement": "data_movement",
    "Distributed Communication": "distribution",
}


def _is_handwritten_directory(entry: APIEntry) -> bool:
    return directory_path(entry.docstring) in HANDWRITTEN_DIRECTORY_DOCS


def _apply_doc_hooks(entries: dict[str, APIEntry]) -> None:
    """Let ops that declare one extend their own docstring for the reference.

    ``copy`` / ``mmad`` / ``mmad_mx`` carry a ``__modify_doc__`` hook that
    appends the routes or dtypes they accept. Importing does not run it -- the
    runtime docstring stays as written -- so the reference asks for it here. A
    hook edits ``fn.__doc__`` in place, so the original is put back afterwards:
    a second pass must not stack the same table twice.
    """
    module = _import_core_api()
    for entry in entries.values():
        if not entry.qualified_name.startswith(CORE_API_QUALNAME_PREFIX):
            continue
        if _is_handwritten_directory(entry):
            continue
        attr = entry.qualified_name[len(CORE_API_QUALNAME_PREFIX) :]
        op = getattr(module, attr, None)
        hook = getattr(op, "__modify_doc__", None)
        if hook is None:
            continue
        original = op.__doc__
        hook(op)
        entry.docstring = op.__doc__ or ""
        op.__doc__ = original


def parse_core_api(path: Path) -> dict[str, APIEntry]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    exported = parse_all_names(tree)
    entries: dict[str, APIEntry] = {}
    entries.update(_collect_core_functions(tree, exported))
    entries.update(_collect_unary_aliases(tree, exported, _unary_op_template(tree)))
    entries.update(_collect_scalar_aware_binary_aliases(tree, exported))
    entries.update(_collect_typing_helpers())
    # Per-class labels (Numeric.to / Float.sqrt / ...); no shared alias.
    entries.update(
        _collect_class_methods(
            TYPING_API_PATH,
            {"Numeric", "Integer", "Float"},
            module="catlass.base_dsl.typing",
        )
    )
    entries.update(_collect_arch_documented_functions(tree))
    _apply_math_namespace_bindings(tree, entries)
    entries.update(
        _collect_class_methods(
            TENSOR_API_PATH,
            {"Tensor", "_Tensor"},
            label="Tensor",
            module="catlass.tla.tensor",
        )
    )
    entries.update(_collect_class_methods(path, {"VectorSSA"}, label="VectorSSA", module="catlass.core_api"))
    experimental_tree = ast.parse(EXPERIMENTAL_API_PATH.read_text(encoding="utf-8"))
    for node in experimental_tree.body:
        if isinstance(node, ast.FunctionDef) and has_dsl_user_op(node.decorator_list):
            name = f"experimental.{node.name}"
            entries[name] = function_entry(
                name,
                node,
                qualified_name=f"catlass.tla.experimental.{node.name}",
                source_path=EXPERIMENTAL_API_PATH,
            )
    _apply_doc_hooks(entries)
    remapped: dict[str, APIEntry] = {}
    for name, entry in entries.items():
        display = KERNEL_DISPLAY_NAMES.get(name, name)
        if not display.startswith("tla."):
            display = f"tla.{display}"
        entry.name = display
        remapped[display] = entry
    return remapped


def _rendered_entries(entries: dict[str, APIEntry]) -> dict[str, APIEntry]:
    """Drop hand-maintained directory symbols and validate their links."""
    rendered: dict[str, APIEntry] = {}
    missing: list[tuple[str, str, str]] = []
    for name, entry in entries.items():
        directory = directory_path(entry.docstring)
        doc_subdir = HANDWRITTEN_DIRECTORY_DOCS.get(directory)
        if doc_subdir is None:
            rendered[name] = entry
            continue
        text = entry.docstring or ""
        for language in ("zh", "en"):
            marker = f"docs/{language}/api/language/{doc_subdir}/"
            if marker not in text:
                missing.append((entry.qualified_name, directory, language))
    if missing:
        raise MissingAPIDocError(
            "Hand-maintained directory docstrings must point at both language trees:\n"
            + "\n".join(f"- {name} ({directory}, missing {language} link)" for name, directory, language in missing)
        )
    return rendered


def generate(*, docs_dir: Path | None = None) -> str:
    if not CORE_API_PATH.is_file():
        raise FileNotFoundError(f"core_api not found: {CORE_API_PATH}")

    docs_dir = docs_dir or OUTPUT_PATH.parent.parent
    markdown = render_reference(
        _rendered_entries(parse_core_api(CORE_API_PATH)),
        docs_dir=docs_dir,
        title="CATLASS Python Language Reference",
        intro=[
            "Start with the [API Quick Reference](quick_reference.md) to choose an API by task "
            "and execution context. This document is the **CATLASS Python language reference** "
            "(typically imported as `import catlass.tla as tla`). "
            "It covers values and types, layout and tensor, data movement, compute, "
            "distributed communication, synchronization, resources, and debug printing. "
            "Compilation, launch, and "
            "Host tensor binding are in the [Program Lifecycle Reference](runtime/index.md); "
            "environment variables are in "
            "[Environment Variables](../kernel_development/core_concepts/env_vars.md).",
            "Interface descriptions and examples come from each op's source docstring "
            "(`Directory:` plus `Description:` / `Parameters:` / `Constraints:` / `Example:`). "
            "Data Movement and Distributed Communication are exceptions: those pages are "
            "hand-maintained, and the docstring only points at them.",
            "Unless an entry explicitly allows Host use, these APIs must be called inside "
            "a `@tla.kernel`-decorated kernel function body. For example, "
            "`tla.arch.get_capacity_in_bytes` is also available on the Host.",
            "The vector unit has two execution modes, and they are separate "
            "chapters below. **SIMD Vector Compute** is the default: whole "
            "vector registers over data staged in UB, for regular dense work. "
            "**SIMT Vector Compute** is one thread per element addressing "
            "memory by index, for work too irregular or scattered for tiling "
            "to pay off. A number of scalar APIs behave differently depending "
            "on which mode encloses them -- element access and the scalar "
            "arithmetic / compare / select / conversion ops all emit a "
            "per-thread op inside a SIMT region, and each entry says so under "
            "`Constraints:`.",
        ],
        header_sources=(
            "Do not edit manually. Update docstrings/Examples in catlass/core_api.py",
            "(or the defining module for imported types) instead.",
        ),
        leftovers_title="Other Core APIs",
        leftovers_blurb=("APIs still exported by the current source but not yet filed under the directory tree above."),
        directory_order=DIRECTORY_ORDER,
        directory_intros=DIRECTORY_INTROS,
        default_source_path=CORE_API_PATH,
        generated_by=GENERATED_BY,
    )
    return published_wording(markdown)


def generate_pages(*, docs_dir: Path | None = None) -> dict[Path, str]:
    """Return the split English kernel reference keyed by relative path."""
    docs_dir = docs_dir or OUTPUT_PATH.parent.parent
    markdown = generate(docs_dir=docs_dir)
    pages = split_reference_document(
        markdown,
        index_path="language/index.md",
        page_files=KERNEL_PAGE_FILES,
        page_titles=KERNEL_PAGE_TITLES,
        reference_label="Language Reference",
        quick_label="API Quick Reference",
    )
    # Hand-maintained chapters stay in the generated outline so later section
    # numbers do not shift, but their bodies are not written. Their reference
    # trees under language/data_movement/ and language/distribution/ are the
    # source of truth.
    pages.pop(Path("language/data_movement.md"), None)
    index_key = Path("language/index.md")
    pages[index_key] = pages[index_key].replace("(data_movement.md)", "(data_movement/index.md)")
    index_lines = pages[index_key].rstrip().splitlines()
    simt_entry = "- [SIMT Vector Compute](simt.md)"
    if simt_entry not in index_lines:
        raise ValueError("generated language index is missing the SIMT Vector Compute entry")
    insert_at = index_lines.index(simt_entry) + 1
    index_lines[insert_at:insert_at] = DISTRIBUTION_REFERENCE_LINES
    pages[index_key] = "\n".join(index_lines).rstrip() + "\n"
    return pages


def main() -> int:
    return run_cli_pages(
        description=__doc__,
        default_output=OUTPUT_PATH,
        generate_pages_fn=generate_pages,
    )


if __name__ == "__main__":
    raise SystemExit(main())
