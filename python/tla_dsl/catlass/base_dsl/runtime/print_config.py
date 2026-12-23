# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Immutable print launch state shared by the executor and runtime."""

from dataclasses import dataclass

from ...compiler_metadata import PrintTensorMetadata


@dataclass(frozen=True)
class _PrintLaunchConfig:
    uses_scalar_print: bool = False
    mixed_core: bool = False
    print_metadata: tuple[PrintTensorMetadata, ...] | None = None
    print_helper_core: str | None = None
    print_tensor_position: str | None = None
    simt_print_formats: bytes | None = None
    print_argument_layout: tuple[str, ...] = ()
    aiv_subblock_count: int = 1
    tensor_tags: tuple[tuple[bool, int, int], ...] = ()

    @property
    def uses_tensor_print(self) -> bool:
        # Shared scalar/SIMT launches have no static Tensor records; the
        # compiler-provided helper core is the authoritative Tensor-print flag.
        return self.print_helper_core is not None
