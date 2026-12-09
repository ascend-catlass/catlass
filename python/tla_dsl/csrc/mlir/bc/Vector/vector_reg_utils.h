/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// Minimal vector/predicate register shims for tla_dsl bitcode ops.
// Mirrors the small subset of AscendNPU-IR RegBase/VecUtils.h used by squeeze.

#ifndef __aiv__
#define __aiv__ [aicore]
#endif

#define AVE_PREDICATE_LENGTH 256

#define DEFINE_AVE_PREG_TYPE(BASE_TYPE, NAME, SIZE) typedef BASE_TYPE NAME __attribute__((ext_vector_type(SIZE)))

DEFINE_AVE_PREG_TYPE(bool, ave_preg, AVE_PREDICATE_LENGTH);

template <typename T>
struct VectorTy;

template <>
struct VectorTy<float> {
    using type = vector_f32;
};
template <>
struct VectorTy<half> {
    using type = vector_f16;
};
template <>
struct VectorTy<bfloat16_t> {
    using type = vector_bf16;
};
template <>
struct VectorTy<int32_t> {
    using type = vector_s32;
};
template <>
struct VectorTy<uint32_t> {
    using type = vector_u32;
};
template <>
struct VectorTy<int16_t> {
    using type = vector_s16;
};
template <>
struct VectorTy<uint16_t> {
    using type = vector_u16;
};
// 8-bit registers. Needed by the strided block load/store stubs: fp8 has no
// scalar semantics on AIV, so those move their payload as int8_t.
template <>
struct VectorTy<int8_t> {
    using type = vector_s8;
};
template <>
struct VectorTy<uint8_t> {
    using type = vector_u8;
};

// 64-bit registers. Needed by the composed 32->64 unpack stubs: Ascend 950
// has no native vunpack for this width, so the destination half is built by
// interleaving 32-bit lanes with a zero/sign-filled register.
template <>
struct VectorTy<int64_t> {
    using type = vector_s64;
};
template <>
struct VectorTy<uint64_t> {
    using type = vector_u64;
};

template <typename T>
using VectorReg = typename VectorTy<T>::type;

#define convertAVEPregToVecBool(p) (*reinterpret_cast<vector_bool*>(&(p)))
