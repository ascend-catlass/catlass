// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include <type_traits>

#include "vector_reg_utils.h"

namespace {

template <typename T, bool BaseTwo, bool Subnormal>
__simd_callee__ inline VectorReg<T> vectorLog(VectorReg<T> src, ave_preg preg)
{
    using namespace AscendC;
    Reg::RegTensor<T> in, out;
    in.reg[0] = src;
    auto mask = convertAVEPregToVecBool(preg);
    if constexpr (BaseTwo) {
        if constexpr (std::is_same_v<T, half> && !Subnormal) {
            Reg::Log2(out, in, mask);
        } else {
            static constexpr Reg::Log2SpecificMode mode{
                Reg::MaskMergeMode::ZEROING,
                Subnormal ? Log2Algo::PRECISION_1ULP_FTZ_FALSE : Log2Algo::PRECISION_1ULP_FTZ_TRUE};
            Reg::Log2<T, &mode>(out, in, mask);
        }
    } else {
        if constexpr (std::is_same_v<T, half> && !Subnormal) {
            Reg::Log10(out, in, mask);
        } else {
            static constexpr Reg::Log10SpecificMode mode{
                Reg::MaskMergeMode::ZEROING,
                Subnormal ? Log10Algo::PRECISION_1ULP_FTZ_FALSE : Log10Algo::PRECISION_1ULP_FTZ_TRUE};
            Reg::Log10<T, &mode>(out, in, mask);
        }
    }
    return out.reg[0];
}

} // namespace

#define DEFINE_VECTOR_LOG(NAME, SUFFIX, TYPE, BASE_TWO)                                          \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<TYPE> NAME##_ftz_##SUFFIX(       \
        VectorReg<TYPE> src, ave_preg preg)                                                      \
    {                                                                                            \
        return vectorLog<TYPE, BASE_TWO, false>(src, preg);                                      \
    }                                                                                            \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<TYPE> NAME##_subnormal_##SUFFIX( \
        VectorReg<TYPE> src, ave_preg preg)                                                      \
    {                                                                                            \
        return vectorLog<TYPE, BASE_TWO, true>(src, preg);                                       \
    }

DEFINE_VECTOR_LOG(log2, f16, half, true)
DEFINE_VECTOR_LOG(log2, f32, float, true)
DEFINE_VECTOR_LOG(log10, f16, half, false)
DEFINE_VECTOR_LOG(log10, f32, float, false)

#undef DEFINE_VECTOR_LOG

#endif
