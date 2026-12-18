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

// The memref offset counts elements. GatherB consumes byte offsets relative to that view.
#define REGISTER_GATHER_BLOCK(Data)                                                                             \
    extern "C" __aiv__                                                                                          \
        __attribute__((always_inline)) AscendC::Reg::RegTensor<Data>::RegType _mlir_ciface_gather_block_##Data( \
            memref_t<__ubuf__ Data, 1>* src, AscendC::Reg::RegTensor<uint32_t>::RegType offsets, ave_preg preg) \
    {                                                                                                           \
        AscendC::Reg::RegTensor<Data> dst;                                                                      \
        AscendC::Reg::RegTensor<uint32_t> index;                                                                \
        index.reg[0] = offsets;                                                                                 \
        auto mask = convertAVEPregToVecBool(preg);                                                              \
        AscendC::Reg::GatherB(dst, src->aligned + src->offset, index, mask);                                    \
        return dst.reg[0];                                                                                      \
    }

REGISTER_GATHER_BLOCK(int8_t)
REGISTER_GATHER_BLOCK(uint8_t)
REGISTER_GATHER_BLOCK(int16_t)
REGISTER_GATHER_BLOCK(uint16_t)
REGISTER_GATHER_BLOCK(int32_t)
REGISTER_GATHER_BLOCK(uint32_t)
REGISTER_GATHER_BLOCK(int64_t)
REGISTER_GATHER_BLOCK(uint64_t)
REGISTER_GATHER_BLOCK(half)
REGISTER_GATHER_BLOCK(bfloat16_t)
REGISTER_GATHER_BLOCK(float)

#undef REGISTER_GATHER_BLOCK

#endif
