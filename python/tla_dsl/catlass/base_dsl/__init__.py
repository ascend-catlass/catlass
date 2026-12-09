# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Base DSL package exports."""

from .arch import (
    DEFAULT_NPU_ARCH as DEFAULT_NPU_ARCH,
    KERNEL_TARGETS as KERNEL_TARGETS,
    LOCALMEM_CAPACITY_BYTES as LOCALMEM_CAPACITY_BYTES,
    Arch as Arch,
    TlaKernelTarget as TlaKernelTarget,
    arch_scope_for_target as arch_scope_for_target,
    get_current_arch as get_current_arch,
    get_kernel_target as get_kernel_target,
    get_localmem_capacity_bytes as get_localmem_capacity_bytes,
    parse_arch_scope as parse_arch_scope,
    resolve_npu_arch as resolve_npu_arch,
)
from .core import BaseDSL, DSLLocation
from .typing import (
    BFloat16 as BFloat16,
    Bool as Bool,
    Constexpr as Constexpr,
    DslType as DslType,
    Float as Float,
    Float16 as Float16,
    Float32 as Float32,
    FloatMeta as FloatMeta,
    Int8 as Int8,
    Int16 as Int16,
    Int32 as Int32,
    Int64 as Int64,
    Integer as Integer,
    IntegerMeta as IntegerMeta,
    JitArgument as JitArgument,
    Numeric as Numeric,
    NumericMeta as NumericMeta,
    Pointer as Pointer,
    TypedPointer as TypedPointer,
    UInt8 as UInt8,
    UInt16 as UInt16,
    UInt32 as UInt32,
    UInt64 as UInt64,
    as_numeric as as_numeric,
    cast as cast,
)

__all__ = ["BaseDSL", "DSLLocation"]
