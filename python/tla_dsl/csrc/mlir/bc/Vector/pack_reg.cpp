/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include <type_traits>

#include "vector_reg_utils.h"

// Pack truncates each source element to its low half-width and writes the
// result into the selected destination half; Unpack sign/zero-extends a
// half-width source half into a full-width destination. The native
// vpack/vunpack instructions take a compile-time ::HiloPart selector.
//
// 64-bit elements: Ascend 950 has no native vpack/vunpack for that width.
// AscendC::Reg::Pack composes 64->32 with zero fill and DeInterleave.
// AscendC::Reg::UnPack composes 32->64 with sign/zero fill and Interleave.
// RegTensor<T> (RegTraitNumOne) holds a single raw vector register.

namespace {

template <typename T, typename U, bool High>
__aiv__ __attribute__((always_inline)) VectorReg<T> packRegImpl(VectorReg<U> src)
{
    if constexpr (sizeof(U) == 8) {
        constexpr auto part = static_cast<AscendC::Reg::HighLowPart>(High);
        AscendC::Reg::RegTensor<T> dstReg;
        AscendC::Reg::RegTensor<U> srcReg;
        srcReg.reg[0] = src;
        AscendC::Reg::Pack<T, U, part>(dstReg, srcReg);
        return dstReg.reg[0];
    } else {
        VectorReg<T> dst;
        vpack(dst, src, std::integral_constant<::HiloPart, static_cast<::HiloPart>(High)>());
        return dst;
    }
}

template <typename T, typename U, bool High>
__aiv__ __attribute__((always_inline)) VectorReg<T> unpackRegImpl(VectorReg<U> src)
{
    if constexpr (sizeof(T) == 8) {
        constexpr auto part = static_cast<AscendC::Reg::HighLowPart>(High);
        AscendC::Reg::RegTensor<T> dstReg;
        AscendC::Reg::RegTensor<U> srcReg;
        srcReg.reg[0] = src;
        AscendC::Reg::UnPack<T, U, part>(dstReg, srcReg);
        return dstReg.reg[0];
    } else {
        VectorReg<T> dst;
        vunpack(dst, src, std::integral_constant<::HiloPart, static_cast<::HiloPart>(High)>());
        return dst;
    }
}

template <typename T, typename U, typename RegisterPair>
__simd_callee__ inline void unpackRegX2(RegisterPair& result, VectorReg<U> src)
{
    using namespace AscendC::Reg;
    RegTensor<U> source;
    RegTensor<T, RegTraitNumTwo> wide;
    source.reg[0] = src;
    UnPack<T, U>(wide, source);
    result.val[0] = reinterpret_cast<const VectorReg<U>&>(wide.reg[0]);
    result.val[1] = reinterpret_cast<const VectorReg<U>&>(wide.reg[1]);
}

} // namespace

#define REGISTER_PACK_REG(dst, src, part, high)                                                                 \
    __aiv__ __attribute__((always_inline)) VectorReg<dst> pack_reg_##dst##_##src##_##part(VectorReg<src> value) \
    {                                                                                                           \
        return packRegImpl<dst, src, high>(value);                                                              \
    }

#define REGISTER_UNPACK_REG(dst, src, part, high)                                                                 \
    __aiv__ __attribute__((always_inline)) VectorReg<dst> unpack_reg_##dst##_##src##_##part(VectorReg<src> value) \
    {                                                                                                             \
        return unpackRegImpl<dst, src, high>(value);                                                              \
    }

#define REGISTER_PACK_REG_PARTS(dst, src)   \
    REGISTER_PACK_REG(dst, src, low, false) \
    REGISTER_PACK_REG(dst, src, high, true)

#define REGISTER_UNPACK_REG_PARTS(dst, src)   \
    REGISTER_UNPACK_REG(dst, src, low, false) \
    REGISTER_UNPACK_REG(dst, src, high, true)

extern "C" {
REGISTER_PACK_REG_PARTS(uint8_t, int16_t)
REGISTER_PACK_REG_PARTS(uint8_t, uint16_t)
REGISTER_PACK_REG_PARTS(uint16_t, int32_t)
REGISTER_PACK_REG_PARTS(uint16_t, uint32_t)
REGISTER_PACK_REG_PARTS(uint32_t, int64_t)
REGISTER_PACK_REG_PARTS(uint32_t, uint64_t)

// The AVE cast is unpredicated for this unsaturated truncation.
__aiv__ __attribute__((always_inline)) vector_s32 _mlir_ciface_cast_int64_t_to_int32_t(vector_2xvl_s64* src, ave_preg)
{
    using namespace AscendC::Reg;
    RegTensor<int64_t, RegTraitNumTwo> source;
    source.reg[0] = reinterpret_cast<const VectorReg<int64_t>&>(src->val[0]);
    source.reg[1] = reinterpret_cast<const VectorReg<int64_t>&>(src->val[1]);
    RegTensor<uint32_t> packed;
    Pack<uint32_t, int64_t, HighLowPart::LOWEST>(packed, source);
    return reinterpret_cast<const vector_s32&>(packed.reg[0]);
}

REGISTER_UNPACK_REG_PARTS(int16_t, int8_t)
REGISTER_UNPACK_REG_PARTS(uint16_t, uint8_t)
REGISTER_UNPACK_REG_PARTS(int32_t, int16_t)
REGISTER_UNPACK_REG_PARTS(uint32_t, uint16_t)
REGISTER_UNPACK_REG_PARTS(int64_t, int32_t)
REGISTER_UNPACK_REG_PARTS(uint64_t, uint32_t)

// The double-VL extension widens a full source register. The AVE call
// convention carries a predicate even when all source lanes participate.
__aiv__ __attribute__((always_inline)) void _mlir_ciface_cast_int32_t_to_int64_t(
    vector_2xvl_s64* result, vector_s32 src, ave_preg)
{
    unpackRegX2<int64_t, int32_t>(*result, src);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_cast_uint32_t_to_int64_t(
    vector_2xvl_u64* result, vector_u32 src, ave_preg)
{
    unpackRegX2<uint64_t, uint32_t>(*result, src);
}
}

#undef REGISTER_UNPACK_REG_PARTS
#undef REGISTER_PACK_REG_PARTS
#undef REGISTER_UNPACK_REG
#undef REGISTER_PACK_REG

#endif
