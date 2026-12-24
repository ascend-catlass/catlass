# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CATLASS Python class entry points for ``@tla.jit`` / ``@tla.kernel``."""

from __future__ import annotations

import inspect
from types import FrameType
from typing import Any, Callable

from ..base_dsl import BaseDSL


class CatlassBaseDSL(BaseDSL):
    """TLA decorator surface; delegates wrapping to ``BaseDSL.jit_runner``."""

    @staticmethod
    def _capture_call_site() -> FrameType:
        """Frame where ``@tla.jit`` / ``@tla.kernel`` was written."""
        here = inspect.currentframe()
        # here -> this helper; here.f_back -> jit/kernel; here.f_back.f_back -> call site
        site = None if here is None else here.f_back
        site = None if site is None else site.f_back
        if site is None:
            raise RuntimeError("unable to capture decorator call site")
        return site

    @classmethod
    def kernel(
        cls,
        fn: Callable[..., Any] | None = None,
        *,
        auto_sync: str | None = None,
        core_ratio: Any | None = None,
    ) -> Any:
        """Directory: Decorators
        Description:
            Mark a Python function as a TLA kernel entry. The function body is not
            executed on the Host. Returns a `TlaJitFunction`. Direct invocation of a
            kernel is disabled; compile it explicitly with `tla.compile`, then call the
            returned `JitCompiledFunction` to launch.

            Every device kernel entry automatically initializes SoC / control
            state (no separate user API). See
            [Kernel-Entry SoC State Initialization](../kernel_development/core_concepts/soc_state_init.md)
            for which states are rewritten and how that affects related
            capabilities.

            Parameters:
            - *`fn`* (`Callable[..., Any] | None`): The function being decorated.
              Use `@tla.kernel` or `@tla.kernel(auto_sync=...)`; call `tla.kernel(fn)`
              only when decorator syntax is unavailable.
            - *`auto_sync`* (`str | None`): Optional. `"v0"` enables experimental
              automatic in-core synchronization for supported `tla.copy`, `tla.mmad`,
              and `tla.vec.func` accesses. Default `None` (synchronization stays
              explicit).
            - *`core_ratio`*: Optional AIC:AIV ratio for MIX kernels. Accepts only
              `tla.arch.C1V1` (1:1) or `tla.arch.C1V2` (1:2). MIX kernels default
              to 1:2 when omitted. Non-MIX kernels must not set this.

            Constraints:
            - The decorated function must not be defined with Python `async def`.
            - Keyword options are whitelisted: `auto_sync` and `core_ratio`.
            - `auto_sync` must be `"v0"` or `None`.
            - `core_ratio` must be `tla.arch.C1V1` or `tla.arch.C1V2` when set.
            - With `core_ratio=tla.arch.C1V1` the programmer owns the Ascend 950
              CV 1:1 contract (compiler does not rewrite pipes or data paths):
              stage cube results L0C→GM→UB (tightly coupled L0C→UB is illegal);
              `cross_core_wait_flag` must use `tla.pipes.SCALAR` (`PIPE_S`);
              mode-4 flags must use `aiv_id=0` only. Writing `VECTOR`/`FIX` on
              the wait is not corrected silently and may fail to handshake.
            - With `auto_sync="v0"`:
                - Only pipeline synchronization within one AIC or AIV is generated.
                  Cross-core synchronization and thread synchronization inside
                  `tla.vec.func` remain explicit.
                - Local `tla.flag` / `tla.set_flag` / `tla.wait_flag` and `tla.mutex` /
                  `tla.mutex_guard` cannot be mixed with automatic synchronization.
                  `tla.call_extern` is also unsupported.
                - Protected on-chip tensors must originate from `tla.allocate`; tensors
                  built by `tla.make_ptr` from raw on-chip addresses are unsupported.
                - UB `tla.scalar_load` / `tla.scalar_store` directly under `tla.vector`
                  are unsupported by AutoSync. Place them inside `tla.vec.func` when
                  AutoSync is enabled. This placement is not required when AutoSync is
                  disabled.
                - Runtime selection among buffers created by `tla.allocate` is supported,
                  but switching a carried pointer to another allocation across loop
                  iterations and inconsistent multi-buffer allocation order are not.
                - `tla.mmad` `unit_flag` must be provably always zero or always enabled
                  with value 2/3. L0C copy `unit_flag` supports only 0 or 3.
                - `tla.print_tensor` and `tla.debug_print` do not receive automatic
                  synchronization.
            - Compile with `tla.compile(kernel, *sample_args)` before launching; calling
              the decorated kernel directly raises `TypeError`.

            **Kernel parameter types**

            | Kind | Types | Passed at launch |
            | --- | --- | --- |
            | Tensor | `tla.Tensor` | Yes |
            | Python scalars | `bool` / `int` / `float` | Yes |
            | `tla` scalars | `Bool`, `Int8/16/32/64`, `UInt8/16/32/64`, `Float16/32`, `BFloat16` | Yes |
            | Compile-time constant | `tla.Constexpr[...]` | No |
            | Compile-time function | `tla.Constexpr[Callable[...]]` or `tla.Constexpr` | No; see [Constexpr Callable arguments](#constexpr-callable-arguments) |
            | Struct | `@dataclass` instance; field types are listed under Supported field types in the `dataclasses.dataclass` section | Unpacked by field; Constexpr fields are not passed at launch |

            **GM tensor arguments**

            Table: GM tensor arguments

            | Layout | GM kernel argument | Condition |
            | --- | --- | --- |
            | Rank-1 `RowMajor` | Yes | Bind with `from_dlpack` or Host `make_tensor`. |
            | Rank-1 `ColumnMajor` | Yes | Bind with Host `make_tensor`. `from_dlpack` cannot derive a rank-1 `ColumnMajor` layout. |
            | Rank-1 `VectorLayout` | Yes | Bind with `from_dlpack` or Host `make_tensor`. |
            | Rank-2 `RowMajor` | Yes | Bind with `from_dlpack` or Host `make_tensor`. |
            | Rank-2 `ColumnMajor` | Yes | Bind with `from_dlpack` or Host `make_tensor`. |
            | Rank-3 linear layout | No | Host can construct a rank-3 linear tensor. Compile fails because a kernel tensor argument must have matching rank-1 or rank-2 shape, stride, coord, and origin metadata. |
            | `zN` / `nZ` | Yes | Physical `shape` is `((m0, m1), (n0, n1))` and logical `origin_shape` is `(M, N)`. A static `zN` / `nZ` tensor cannot be a GM kernel argument. Mark the layout dynamic before compile with `mark_layout_dynamic()` or `mark_compact_shape_dynamic()`. After the layout is marked dynamic, a `zN` / `nZ` tensor bound from a flat prepacked buffer, a four-dimensional DLPack view, or Host `make_tensor` can be passed as a GM argument. |
            | `RowMajorMxScaleA` / `ColMajorMxScaleA` / `RowMajorMxScaleB` / `ColMajorMxScaleB` | Yes | Call `mark_layout_dynamic()` before compile. A static GM MxScale tensor cannot be a GM kernel argument. After `mark_layout_dynamic()`, a GM MxScale tensor bound with `from_dlpack` or Host `make_tensor` can be passed as a GM argument. |

            Example:
            ```python
            # tx/ty: length-64 GM Float16 tensors from from_dlpack (RowMajor).
            # There is no GM→GM copy route; stage through UB.
            @tla.kernel
            def copy_kernel(src: tla.Tensor, dst: tla.Tensor) -> None:
                ub_ready = tla.flag("ub_ready", tla.pipes.MTE2, tla.pipes.MTE3)
                src_gm = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
                dst_gm = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
                ub = tla.make_tensor_like(
                    tla.allocate(64, tla.Float16, tla.AddressSpace.ub, 256),
                    src_gm,
                    tla.arch.RowMajor,
                )
                with tla.vector():
                    tla.copy(ub, src_gm)
                    tla.set_flag(ub_ready)
                    tla.wait_flag(ub_ready)
                    tla.copy(dst_gm, ub)

            @tla.kernel(auto_sync="v0")
            def copy_kernel_auto(src: tla.Tensor, dst: tla.Tensor) -> None:
                src_gm = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
                dst_gm = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
                ub = tla.make_tensor_like(
                    tla.allocate(64, tla.Float16, tla.AddressSpace.ub, 256),
                    src_gm,
                    tla.arch.RowMajor,
                )
                with tla.vector():
                    tla.copy(ub, src_gm)
                    tla.copy(dst_gm, ub)

            @tla.kernel(core_ratio=tla.arch.C1V1)
            def fused_mix(a: tla.Tensor, b: tla.Tensor, c: tla.Tensor) -> None:
                with tla.cube():
                    # Cube-side work for this MIX kernel omitted.
                    pass
                with tla.vector():
                    # Vector-side work for this MIX kernel omitted.
                    pass

            compiled = tla.compile(copy_kernel, tx, ty, options="--npu-arch 3510")
            compiled(tx, ty, block_num=1)
            ```

        """
        if auto_sync not in (None, "v0"):
            raise ValueError(f"tla.kernel auto_sync must be 'v0' or None, got {auto_sync!r}")
        if core_ratio is not None:
            from ..dsl import parse_core_ratio

            try:
                parse_core_ratio(core_ratio)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        site = cls._capture_call_site()
        if fn is None:
            return BaseDSL.jit_runner(cls, "_kernel_helper", site, auto_sync=auto_sync, core_ratio=core_ratio)
        return BaseDSL.jit_runner(cls, "_kernel_helper", site, fn, auto_sync=auto_sync, core_ratio=core_ratio)

    @classmethod
    def jit(cls, fn: Callable[..., Any] | None = None) -> Any:
        """Directory: Decorators
        Description:
            Mark a Python function as a device-side DSL helper.

            - When called during `@tla.kernel` lowering, the body is inlined into that
              kernel's device IR.
            - May be passed as a [Constexpr Callable](#constexpr-callable-arguments) kernel
              argument, or called by name from a kernel.
            - A top-level Host call runs as ordinary Python.

            Parameters:
            - *`fn`* (`Callable[..., Any] | None`): The function being decorated.
              Use `@tla.jit`; call `tla.jit(fn)` only when decorator syntax is
              unavailable.

            Constraints:
            - May be a plain `def`; must not use `async def`.
            - Accepts no keyword options.
            - No standalone `dump_mlir` / `compile`.
            - Helpers must not call each other recursively.
            - Helpers may contain control flow that the framework rewrites: dynamic
              `if` / `while`, `tla.range`, and similar; this is handled when the helper
              is inlined during `@tla.kernel` lowering.

            Example:
            ```python
            @tla.jit
            def apply_abs(value):
                return tla.abs(value)

            @tla.kernel
            def k(src: tla.Tensor, dst: tla.Tensor) -> None:
                # Prior kernel setup omitted (produce runtime scalar/vector `x`).
                y = apply_abs(x)  # named call; inlined at compile time
                # Use of `y` / write-back to `dst` omitted.

            compiled = tla.compile(k, tx, ty, options="--npu-arch 3510")
            compiled(tx, ty, block_num=1)
            ```

        """
        site = cls._capture_call_site()
        if fn is None:
            return BaseDSL.jit_runner(cls, "_jit_helper", site)
        return BaseDSL.jit_runner(cls, "_jit_helper", site, fn)


class TlaDSL(CatlassBaseDSL):
    """Concrete TLA Python class used by ``catlass.tla``."""


__all__ = ["CatlassBaseDSL", "TlaDSL"]
