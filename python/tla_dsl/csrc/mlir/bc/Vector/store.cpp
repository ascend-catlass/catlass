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

extern "C" {

// store with block stride
// strideConfig[31:16] = (uint16_t)block_stride
// strideConfig[15:0]  = (uint16_t)repeat_stride
#define REGISTER_VSSTB(Dtype, dtype)                                                                     \
    __aiv__ __attribute__((always_inline)) void _mlir_ciface_store_with_stride_##dtype(                  \
        VectorReg<Dtype> srcReg, memref_t<__ubuf__ Dtype, 1>* dstUb, int32_t blockStride, ave_preg preg) \
    {                                                                                                    \
        __ubuf__ Dtype* dstAddr = dstUb->aligned + dstUb->offset;                                        \
        int32_t strideConfig = blockStride << 16; /* repeat_stride=0 */                                  \
        vector_bool mask = convertAVEPregToVecBool(preg);                                                \
        vsstb(srcReg, dstAddr, strideConfig, mask);                                                      \
    }

// 8-bit block store. vsstb moves DataBlocks: it reads the register and the
// destination address, and never interprets the element type beyond its width
// and the block stride. fp8 is a byte, but the AIV backend refuses fp8 scalar
// semantics, so a VectorReg<fp8_*> parameter will not compile. Keep the fp8
// symbol name and memref type the route resolves to -- a memref parameter is a
// pointer, which is allowed -- and take the register as int8_t; the caller
// bitcasts the vector, which costs nothing.
#define REGISTER_VSSTB_AS_BYTES(Dtype, dtype)                                                             \
    __aiv__ __attribute__((always_inline)) void _mlir_ciface_store_with_stride_##dtype(                   \
        VectorReg<int8_t> srcReg, memref_t<__ubuf__ Dtype, 1>* dstUb, int32_t blockStride, ave_preg preg) \
    {                                                                                                     \
        auto* dstBytes = reinterpret_cast<memref_t<__ubuf__ int8_t, 1>*>(dstUb);                          \
        __ubuf__ int8_t* dstAddr = dstBytes->aligned + dstBytes->offset;                                  \
        int32_t strideConfig = blockStride << 16; /* repeat_stride=0 */                                   \
        vector_bool mask = convertAVEPregToVecBool(preg);                                                 \
        vsstb(srcReg, dstAddr, strideConfig, mask);                                                       \
    }

REGISTER_VSSTB(float, float)
REGISTER_VSSTB(half, half)
REGISTER_VSSTB(bfloat16_t, bf16)
// vsstb moves DataBlocks and never interprets the element type beyond its
// width, so the integer widths ride the same macro. The load side has carried
// int32/uint32/int16/uint16 all along; the store side stopped at int8, which is
// the only reason a block-strided store rejected i16/i32.
REGISTER_VSSTB(int32_t, int32)
REGISTER_VSSTB(uint32_t, uint32)
REGISTER_VSSTB(int16_t, int16)
REGISTER_VSSTB(uint16_t, uint16)
REGISTER_VSSTB(int8_t, int8)
REGISTER_VSSTB(uint8_t, uint8)
REGISTER_VSSTB_AS_BYTES(fp8_e4m3fn_t, fp8_e4m3fn)
REGISTER_VSSTB_AS_BYTES(fp8_e5m2_t, fp8_e5m2)

// DATA_BLOCK_COPY POST_MODE_UPDATE. vsstb.post is not an HIVMC op. AscendC
// updates the pointer argument; return that hardware pointer. No software
// offset advance.
#define REGISTER_VSSTB_POST_UPDATE_RETPTR(Dtype, dtype)                                                               \
    __aiv__ __attribute__((always_inline)) __ubuf__ Dtype* _mlir_ciface_store_with_stride_post_update_retptr_##dtype( \
        VectorReg<Dtype> srcReg, __ubuf__ Dtype* dstAddr, int32_t blockStride, int32_t repeatStride, ave_preg preg)   \
    {                                                                                                                 \
        __ubuf__ Dtype* p = dstAddr;                                                                                  \
        int32_t strideConfig = (blockStride << 16) | (repeatStride & 0xFFFF);                                         \
        vector_bool mask = convertAVEPregToVecBool(preg);                                                             \
        vsstb(srcReg, p, strideConfig, mask, POST_UPDATE);                                                            \
        return p;                                                                                                     \
    }

#define REGISTER_VSSTB_POST_UPDATE_RETPTR_AS_BYTES(Dtype, dtype)                                                      \
    __aiv__ __attribute__((always_inline)) __ubuf__ Dtype* _mlir_ciface_store_with_stride_post_update_retptr_##dtype( \
        VectorReg<int8_t> srcReg, __ubuf__ Dtype* dstAddr, int32_t blockStride, int32_t repeatStride, ave_preg preg)  \
    {                                                                                                                 \
        auto* p = reinterpret_cast<__ubuf__ int8_t*>(dstAddr);                                                        \
        int32_t strideConfig = (blockStride << 16) | (repeatStride & 0xFFFF);                                         \
        vector_bool mask = convertAVEPregToVecBool(preg);                                                             \
        vsstb(srcReg, p, strideConfig, mask, POST_UPDATE);                                                            \
        return reinterpret_cast<__ubuf__ Dtype*>(p);                                                                  \
    }

REGISTER_VSSTB_POST_UPDATE_RETPTR(float, float)
REGISTER_VSSTB_POST_UPDATE_RETPTR(half, half)
REGISTER_VSSTB_POST_UPDATE_RETPTR(bfloat16_t, bf16)
REGISTER_VSSTB_POST_UPDATE_RETPTR(int32_t, int32)
REGISTER_VSSTB_POST_UPDATE_RETPTR(uint32_t, uint32)
REGISTER_VSSTB_POST_UPDATE_RETPTR(int16_t, int16)
REGISTER_VSSTB_POST_UPDATE_RETPTR(uint16_t, uint16)
REGISTER_VSSTB_POST_UPDATE_RETPTR(int8_t, int8)
REGISTER_VSSTB_POST_UPDATE_RETPTR(uint8_t, uint8)
REGISTER_VSSTB_POST_UPDATE_RETPTR_AS_BYTES(fp8_e4m3fn_t, fp8_e4m3fn)
REGISTER_VSSTB_POST_UPDATE_RETPTR_AS_BYTES(fp8_e5m2_t, fp8_e5m2)
}

#endif
