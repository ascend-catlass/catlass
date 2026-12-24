/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../common.h"

#include "kernel_operator.h"

/**
 * Scalar GM atomics on the Ascend 950 (arch 3510) scalar unit.
 *
 * CAS issues ``ATOM.CAS``. Integer max/min use ``ATOM.MAX`` or ``ATOM.MIN``.
 * Float max/min use a loop with ``LD_DEV``, a comparison and ``ATOM.CAS.u32``.
 * The helpers are ``[aicore]`` because PIPE_S exists on both AIC and AIV, and
 * this file is compiled into both meta-op bitcodes.
 *
 * Ordering against MTE or FIX is the caller's ``pipe_barrier`` / flag. These
 * helpers themselves must not be treated as pure: each call is one atomic
 * update.
 */

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

extern "C" {

#define REGISTER_TLA_ATOMIC_CAS(CppType, Suffix)                                                     \
    [aicore] __attribute__((always_inline)) CppType _mlir_ciface_tla_atomic_cas_##Suffix(            \
        uint64_t addr, CppType compare, CppType value)                                               \
    {                                                                                                \
        return AscendC::AtomicCas<CppType>(reinterpret_cast<__gm__ CppType*>(addr), compare, value); \
    }

REGISTER_TLA_ATOMIC_CAS(uint32_t, u32)
REGISTER_TLA_ATOMIC_CAS(uint64_t, u64)

#undef REGISTER_TLA_ATOMIC_CAS

#define REGISTER_TLA_ATOMIC_MAX(CppType, Suffix)                                                                       \
    [aicore] __attribute__((always_inline)) CppType _mlir_ciface_tla_atomic_max_##Suffix(uint64_t addr, CppType value) \
    {                                                                                                                  \
        return AscendC::AtomicMax<CppType>(reinterpret_cast<__gm__ CppType*>(addr), value);                            \
    }

#define REGISTER_TLA_ATOMIC_MIN(CppType, Suffix)                                                                       \
    [aicore] __attribute__((always_inline)) CppType _mlir_ciface_tla_atomic_min_##Suffix(uint64_t addr, CppType value) \
    {                                                                                                                  \
        return AscendC::AtomicMin<CppType>(reinterpret_cast<__gm__ CppType*>(addr), value);                            \
    }

REGISTER_TLA_ATOMIC_MAX(int32_t, s32)
REGISTER_TLA_ATOMIC_MAX(uint32_t, u32)
REGISTER_TLA_ATOMIC_MAX(int64_t, s64)
REGISTER_TLA_ATOMIC_MAX(uint64_t, u64)
REGISTER_TLA_ATOMIC_MAX(float, f32)

REGISTER_TLA_ATOMIC_MIN(int32_t, s32)
REGISTER_TLA_ATOMIC_MIN(uint32_t, u32)
REGISTER_TLA_ATOMIC_MIN(int64_t, s64)
REGISTER_TLA_ATOMIC_MIN(uint64_t, u64)
REGISTER_TLA_ATOMIC_MIN(float, f32)

#undef REGISTER_TLA_ATOMIC_MAX
#undef REGISTER_TLA_ATOMIC_MIN

} // extern "C"

#endif
