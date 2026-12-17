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
#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "vector_reg_utils.h"

#include <cstdint>
#include <type_traits>

// Slim AIV bc stubs for b64 2×VL (vector_2xvl_s64). ConvertHIVMAVEToStandard
// lowers VFLoad/VFAdd/VFStore on i64 2×VL to these _mlir_ciface_* symbols;
// CANN toolkit VecOpI64.cpp is not linked into the DSL aggregate.

namespace {

using namespace AscendC::Reg;

template <typename T>
using RegTensorX2 = RegTensor<T, RegTraitNumTwo>;

template <typename T>
__simd_callee__ inline void toRegTensorX2(RegTensorX2<T>& reg, const vector_2xvl_s64& bits)
{
    using Register = typename RegTensorX2<T>::RegType;
    reg.reg[0] = reinterpret_cast<const Register&>(bits.val[0]);
    reg.reg[1] = reinterpret_cast<const Register&>(bits.val[1]);
}

template <typename T>
__simd_callee__ inline void fromRegTensorX2(vector_2xvl_s64& bits, const RegTensorX2<T>& reg)
{
    using PackedRegister = std::remove_reference_t<decltype(bits.val[0])>;
    bits.val[0] = reinterpret_cast<const PackedRegister&>(reg.reg[0]);
    bits.val[1] = reinterpret_cast<const PackedRegister&>(reg.reg[1]);
}

template <typename T, AscendC::CMPMODE mode>
__simd_callee__ inline ave_preg compareRegX2(const vector_2xvl_s64& lhs, const vector_2xvl_s64& rhs, ave_preg preg)
{
    RegTensorX2<T> left, right;
    toRegTensorX2(left, lhs);
    toRegTensorX2(right, rhs);
    MaskReg mask = convertAVEPregToVecBool(preg);
    MaskReg matches;
    Compare<T, mode>(matches, left, right, mask);
    ave_preg result;
    *reinterpret_cast<MaskReg*>(&result) = matches;
    return result;
}

} // namespace

// The AVE ABI carries both b64 signednesses in vector_2xvl_s64.

extern "C" {

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vload_NORM_int64_t_rank1(
    vector_2xvl_s64* sret, memref_t<__ubuf__ int64_t, 1>* base, int64_t offset)
{
    __ubuf__ int64_t* basePtr = base->aligned + base->offset;
    __ubuf__ int64_t* offsetPtr = basePtr + offset;
    vlds(*sret, offsetPtr, 0);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vadd_int64_t(
    vector_2xvl_s64* sret, vector_2xvl_s64* src0, vector_2xvl_s64* src1, ave_preg preg)
{
    vector_bool p = convertAVEPregToVecBool(preg);
    vadd(*sret, *src0, *src1, p, MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_masked_store_NORM_B64_int64_t_rank1(
    memref_t<__ubuf__ int64_t, 1>* base, int64_t offset, ave_preg preg, vector_2xvl_s64* src)
{
    __ubuf__ int64_t* basePtr = base->aligned + base->offset;
    __ubuf__ int64_t* offsetPtr = basePtr + offset;
    vector_bool p = convertAVEPregToVecBool(preg);
    vsts(*src, offsetPtr, 0, p);
}

__aiv__ __attribute__((always_inline)) __ubuf__ int64_t* _mlir_ciface_store_align_update_x2(
    __ubuf__ int64_t* dest, vector_2xvl_s64* input, int32_t stride, ave_preg preg)
{
    using namespace AscendC::Reg;
    RegTensorX2<int64_t> values;
    toRegTensorX2(values, *input);
    MaskReg mask = convertAVEPregToVecBool(preg);
    StoreAlign<int64_t, PostLiteral::POST_MODE_UPDATE>(dest, values, stride, mask);
    return dest;
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_load_unalign_normal_x2(
    vector_2xvl_s64* result, __ubuf__ int64_t* src)
{
    vload(*result, src, ADDRESS_UNALIGNED);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vdintlv_int64_t(
    vector_2xvl_s64* first, vector_2xvl_s64* second, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs)
{
    vdintlv(*first, *second, *lhs, *rhs);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vintlv_int64_t(
    vector_2xvl_s64* first, vector_2xvl_s64* second, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs)
{
    vintlv(*first, *second, *lhs, *rhs);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_store_unalign_normal_x2(
    __ubuf__ int64_t* dest, vector_2xvl_s64* src, uint32_t count)
{
    vstore(dest, *src, count < 64 ? count : 64, ADDRESS_UNALIGNED);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_store_x2_pack_b64(
    __ubuf__ uint32_t* dest, vector_2xvl_s64* input, ave_preg preg)
{
    using namespace AscendC::Reg;
    RegTensorX2<int64_t> values;
    toRegTensorX2(values, *input);
    MaskReg mask = convertAVEPregToVecBool(preg);
    StoreAlign<int64_t, StoreDist::DIST_PACK_B64>(reinterpret_cast<__ubuf__ int64_t*>(dest), values, mask);
}

#define DEFINE_COMPARE_REG_X2(name, mode, dtype)                                        \
    __aiv__ __attribute__((always_inline)) ave_preg _mlir_ciface_vcmp_##name##_##dtype( \
        vector_2xvl_s64* lhs, vector_2xvl_s64* rhs, ave_preg preg)                      \
    {                                                                                   \
        return compareRegX2<dtype, AscendC::CMPMODE::mode>(*lhs, *rhs, preg);           \
    }

// Equality compares use the same bitwise semantics for both b64 types.
DEFINE_COMPARE_REG_X2(eq, EQ, int64_t)
DEFINE_COMPARE_REG_X2(ne, NE, int64_t)
DEFINE_COMPARE_REG_X2(lt, LT, int64_t)
DEFINE_COMPARE_REG_X2(le, LE, int64_t)
DEFINE_COMPARE_REG_X2(gt, GT, int64_t)
DEFINE_COMPARE_REG_X2(ge, GE, int64_t)
DEFINE_COMPARE_REG_X2(ult, LT, uint64_t)
DEFINE_COMPARE_REG_X2(ule, LE, uint64_t)
DEFINE_COMPARE_REG_X2(ugt, GT, uint64_t)
DEFINE_COMPARE_REG_X2(uge, GE, uint64_t)

#undef DEFINE_COMPARE_REG_X2

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vci_int64_t(
    vector_2xvl_s64* result, int64_t base, int32_t order)
{
    RegTensorX2<int64_t> lanes;
    if (order == 1)
        Arange<DefaultType, IndexOrder::DECREASE_ORDER>(lanes, base);
    else
        Arange(lanes, base);
    fromRegTensorX2(*result, lanes);
}

} // extern "C"

#endif
