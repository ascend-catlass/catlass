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

// Bypass loads lower to hivm::LoadScalarOp. The pinned HIVM dialect only
// exposes a 64-bit bypass store. Use Ascend C to emit an ST_DEV of the
// requested width. Signed and unsigned TLA scalars share the same bit pattern
// at the helper boundary.
#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

template <typename T>
[aicore] __attribute__((always_inline)) inline void StoreBypassDcache(uint64_t address, T value)
{
    // ccec marks the intrinsic inaccessiblememonly. Without these compiler
    // barriers it can reuse an earlier GM value for a load after the inlined
    // store. Hardware ordering still requires the caller's pipe waits or DSB.
    asm volatile("" ::: "memory");
    AscendC::WriteGmBypassDCache(reinterpret_cast<__gm__ T*>(address), value);
    asm volatile("" ::: "memory");
}

extern "C" {

[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_store_bypass_dcache_i8(uint64_t address, int8_t value)
{
    StoreBypassDcache(address, value);
}

[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_store_bypass_dcache_i16(uint64_t address, int16_t value)
{
    StoreBypassDcache(address, value);
}

[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_store_bypass_dcache_i32(uint64_t address, int32_t value)
{
    StoreBypassDcache(address, value);
}

[aicore] __attribute__((always_inline)) void _mlir_ciface_tla_store_bypass_dcache_i64(uint64_t address, int64_t value)
{
    StoreBypassDcache(address, value);
}

} // extern "C"

#endif
