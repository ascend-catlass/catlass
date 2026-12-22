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

// B128Calc keeps the high 64 bits of an unsigned 64 x 64 product in its second operand.
__simd_callee__ inline void refineReciprocal(
    RegTensorX2<uint64_t>& reciprocal, RegTensorX2<int64_t>& divisorMagnitude, RegTensorX2<uint64_t>& zero,
    RegTensor<uint32_t>& zeroWord, MaskReg& mask)
{
    RegTensorX2<uint64_t> error;
    VmulUsingU32(error, divisorMagnitude, reciprocal, mask);
    VsubUsingU32(error, zero, error, mask);
    B128Calc(reciprocal, error, zeroWord, mask);
    VaddUsingU32(reciprocal, reciprocal, error, mask);
}

__simd_callee__ inline void divSignedRegX2(
    RegTensorX2<int64_t>& result, RegTensorX2<int64_t>& lhs, RegTensorX2<int64_t>& rhs, MaskReg active)
{
    RegTensorX2<int64_t> lhsMagnitude, rhsMagnitude;
    AbsUsingS32(lhsMagnitude, lhs, active);
    AbsUsingS32(rhsMagnitude, rhs, active);

    RegTensorX2<uint64_t> zero, one, divideByZero;
    VbrUsingU32(zero, 0, 0);
    VbrUsingU32(one, 1, 0);
    constexpr uint32_t allBits = UINT32_MAX;
    VbrUsingU32(divideByZero, allBits, allBits);

    MaskReg zeroDivisor, nonZeroDivisor, unitDivisor, generalDivisor;
    VcmpEqUsingU32(zeroDivisor, rhs, zero, active);
    pnot(nonZeroDivisor, zeroDivisor, active);
    VcmpEqUsingU32(unitDivisor, rhsMagnitude, one, nonZeroDivisor);
    pnot(generalDivisor, unitDivisor, nonZeroDivisor);

    // CANN 9.2.0 DivS64Impl reads the magnitude bits of INT64_MIN as a negative int64_t.
    // Clear the sign in f32 before estimating the reciprocal. The integer calculation
    // below uses the original magnitude bits as unsigned values.
    RegTensor<float> rhsFloat, reciprocalFloat;
    RegTensor<uint32_t> biasedReciprocal;
    RegTensorX2<uint64_t> reciprocal;
    VcvtS642F32(rhsFloat, rhsMagnitude);
    vabs(rhsFloat, rhsFloat, generalDivisor, MODE_ZEROING);
    F32PreProcess(biasedReciprocal, reciprocalFloat, rhsFloat, generalDivisor);
    VcvtF322S64(reciprocal, biasedReciprocal);

    RegTensor<uint32_t> zeroWord;
    vbr(zeroWord, 0);
    refineReciprocal(reciprocal, rhsMagnitude, zero, zeroWord, generalDivisor);
    refineReciprocal(reciprocal, rhsMagnitude, zero, zeroWord, generalDivisor);

    // Form the quotient estimate and apply the two integer remainder corrections.
    auto quotient = reciprocal;
    B128Calc(lhsMagnitude, quotient, zeroWord, generalDivisor);
    RegTensorX2<uint64_t> remainder, reducedRemainder, incremented;
    VmulUsingU32(remainder, quotient, rhsMagnitude, generalDivisor);
    VsubUsingU32(remainder, lhsMagnitude, remainder, generalDivisor);
    MaskReg canSubtract;
    VcmpGeUsingU32(canSubtract, remainder, rhsMagnitude, generalDivisor);
    VsubUsingU32(reducedRemainder, remainder, rhsMagnitude, canSubtract);
    AddB64Impl(incremented, quotient, one, canSubtract);
    VselUsingU32(remainder, reducedRemainder, remainder, canSubtract);
    VselUsingU32(quotient, incremented, quotient, canSubtract);
    VcmpGeUsingU32(canSubtract, remainder, rhsMagnitude, generalDivisor);
    AddB64Impl(incremented, quotient, one, canSubtract);
    VselUsingU32(quotient, incremented, quotient, canSubtract);

    VselUsingU32(quotient, lhsMagnitude, quotient, unitDivisor);
    MaskReg sameSign;
    DivSignCal(sameSign, lhs, rhs, zeroWord, nonZeroDivisor);
    MaskReg allLanes = pset_b32(PAT_ALL);
    RegTensorX2<uint64_t> negative;
    VsubUsingU32(negative, zero, quotient, allLanes);
    VselUsingU32(quotient, quotient, negative, sameSign);
    VselUsingU32(result, divideByZero, quotient, zeroDivisor);
}

template <typename T>
__simd_callee__ inline void divRegX2(
    vector_2xvl_s64& result, const vector_2xvl_s64& lhs, const vector_2xvl_s64& rhs, ave_preg preg)
{
    RegTensorX2<T> left, right;
    toRegTensorX2(left, lhs);
    toRegTensorX2(right, rhs);
    MaskReg mask = convertAVEPregToVecBool(preg);
    RegTensorX2<T> out;
    if constexpr (std::is_same_v<T, int64_t>) {
        divSignedRegX2(out, left, right, mask);
    } else {
        Div(out, left, right, mask);
    }
    fromRegTensorX2(result, out);
}

template <typename T, ReduceType op>
__simd_callee__ inline void reduceRegX2(vector_2xvl_s64& result, const vector_2xvl_s64& src, ave_preg preg)
{
    RegTensorX2<T> input;
    toRegTensorX2(input, src);
    MaskReg mask = convertAVEPregToVecBool(preg);
    RegTensorX2<T> out;
    Reduce<op>(out, input, mask);
    fromRegTensorX2(result, out);
}

using AscendC::RoundMode;

template <RoundMode roundMode>
__simd_callee__ inline vector_f32 castRegX2ToFloat(const vector_2xvl_s64& bits, ave_preg preg)
{
    RegTensorX2<int64_t> input;
    toRegTensorX2(input, bits);
    MaskReg mask = convertAVEPregToVecBool(preg);
    constexpr static CastTrait trait{RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, roundMode};
    RegTensor<float> result;
    Cast<DefaultType, DefaultType, trait>(result, input, mask);
    return result;
}

template <typename T, AscendC::CMPMODE mode>
__simd_callee__ inline ave_preg compareScalarRegX2(const vector_2xvl_s64& lhs, T scalar, ave_preg preg)
{
    RegTensorX2<T> input;
    toRegTensorX2(input, lhs);
    MaskReg mask = convertAVEPregToVecBool(preg);
    MaskReg matches;
    Compares<T, mode>(matches, input, scalar, mask);
    ave_preg result;
    *reinterpret_cast<MaskReg*>(&result) = matches;
    return result;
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

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vadds_int64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, int64_t rhs, ave_preg preg)
{
    RegTensorX2<int64_t> input;
    toRegTensorX2(input, *lhs);
    MaskReg mask = convertAVEPregToVecBool(preg);
    RegTensorX2<int64_t> out;
    Adds(out, input, rhs, mask);
    fromRegTensorX2(*res, out);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vsub_int64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs, ave_preg preg)
{
    vsub(*res, *lhs, *rhs, convertAVEPregToVecBool(preg), MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vmul_int64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs, ave_preg preg)
{
    vmul(*res, *lhs, *rhs, convertAVEPregToVecBool(preg), MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vmuls_int64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, int64_t rhs, ave_preg preg)
{
    RegTensorX2<int64_t> input;
    toRegTensorX2(input, *lhs);
    MaskReg mask = convertAVEPregToVecBool(preg);
    RegTensorX2<int64_t> out;
    Muls(out, input, rhs, mask);
    fromRegTensorX2(*res, out);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vdiv_int64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs, ave_preg preg)
{
    divRegX2<int64_t>(*res, *lhs, *rhs, preg);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vdiv_uint64_t(
    vector_2xvl_s64* res, vector_2xvl_s64* lhs, vector_2xvl_s64* rhs, ave_preg preg)
{
    divRegX2<uint64_t>(*res, *lhs, *rhs, preg);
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

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vdups_int64_t(
    vector_2xvl_s64* result, int64_t src, ave_preg preg)
{
    vdup(*result, src, convertAVEPregToVecBool(preg), MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vdup_int64_t(
    vector_2xvl_s64* result, vector_2xvl_s64* src, ave_preg preg, int32_t)
{
    vdup(*result, *src, convertAVEPregToVecBool(preg), POS_LOWEST, MODE_ZEROING);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vsel_int64_t(
    vector_2xvl_s64* result, ave_preg preg, vector_2xvl_s64* first, vector_2xvl_s64* second)
{
    vsel(*result, *first, *second, convertAVEPregToVecBool(preg));
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vcadd_int64_t(
    vector_2xvl_s64* result, vector_2xvl_s64* src, ave_preg preg)
{
    reduceRegX2<int64_t, ReduceType::SUM>(*result, *src, preg);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vcmax_int64_t(
    vector_2xvl_s64* result, vector_2xvl_s64* src, ave_preg preg)
{
    reduceRegX2<int64_t, ReduceType::MAX>(*result, *src, preg);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_vcmax_uint64_t(
    vector_2xvl_s64* result, vector_2xvl_s64* src, ave_preg preg)
{
    reduceRegX2<uint64_t, ReduceType::MAX>(*result, *src, preg);
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_gather_x2_u32(
    vector_2xvl_s64* result, __ubuf__ int64_t* base, vector_u32 indices, ave_preg predicate)
{
    vgather2(*result, base, indices, convertAVEPregToVecBool(predicate));
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_scatter_x2_u32(
    __ubuf__ int64_t* base, vector_2xvl_s64* src, vector_u32 indices, ave_preg predicate)
{
    vscatter(*src, base, indices, convertAVEPregToVecBool(predicate));
}

__aiv__ __attribute__((always_inline)) void _mlir_ciface_cast_i32_to_i64_reg_x2(
    vector_2xvl_s64* result, vector_s32 input, ave_preg preg)
{
    RegTensor<int32_t> source;
    source.reg[0] = input;
    MaskReg mask = convertAVEPregToVecBool(preg);
    constexpr static CastTrait trait{RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    RegTensorX2<int64_t> wide;
    Cast<DefaultType, DefaultType, trait>(wide, source, mask);
    fromRegTensorX2(*result, wide);
}

__aiv__ __attribute__((always_inline)) vector_f32
_mlir_ciface_cast_int64_t_to_float(vector_2xvl_s64* input, ave_preg preg, int32_t rounding)
{
    switch (rounding) {
        case 1:
            return castRegX2ToFloat<RoundMode::CAST_ROUND>(*input, preg);
        case 2:
            return castRegX2ToFloat<RoundMode::CAST_FLOOR>(*input, preg);
        case 3:
            return castRegX2ToFloat<RoundMode::CAST_CEIL>(*input, preg);
        case 4:
            return castRegX2ToFloat<RoundMode::CAST_TRUNC>(*input, preg);
        default:
            return castRegX2ToFloat<RoundMode::CAST_RINT>(*input, preg);
    }
}

#define DEFINE_COMPARE_SCALAR_REG_X2(name, mode, dtype)                                  \
    __aiv__ __attribute__((always_inline)) ave_preg _mlir_ciface_vcmps_##name##_##dtype( \
        vector_2xvl_s64* lhs, dtype rhs, ave_preg preg)                                  \
    {                                                                                    \
        return compareScalarRegX2<dtype, AscendC::CMPMODE::mode>(*lhs, rhs, preg);       \
    }

DEFINE_COMPARE_SCALAR_REG_X2(eq, EQ, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(ne, NE, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(lt, LT, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(le, LE, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(gt, GT, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(ge, GE, int64_t)
DEFINE_COMPARE_SCALAR_REG_X2(ult, LT, uint64_t)
DEFINE_COMPARE_SCALAR_REG_X2(ule, LE, uint64_t)
DEFINE_COMPARE_SCALAR_REG_X2(ugt, GT, uint64_t)
DEFINE_COMPARE_SCALAR_REG_X2(uge, GE, uint64_t)

#undef DEFINE_COMPARE_SCALAR_REG_X2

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
