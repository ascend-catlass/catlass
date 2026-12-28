/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMV_TILE_VEC_COPY_GM_TO_UB_HPP
#define CATLASS_GEMV_TILE_VEC_COPY_GM_TO_UB_HPP

#include "catlass/catlass.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"

namespace Catlass::Gemv::Tile {

template <class ArchTag_, class VType_>
struct VecCopyGmToUB {
    using Element = typename VType_::Element;
    static constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(Element);

    // Methods

    CATLASS_DEVICE
    VecCopyGmToUB() {};

    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<Element> dstTensor, AscendC::GlobalTensor<Element> srcTensor, uint32_t len)
    {
        if (len == 0U) {
            return;
        }
        if ((len % ELE_NUM_PER_C0) == 0U) {
            uint64_t blockLen = static_cast<uint64_t>(len) / ELE_NUM_PER_C0;
            if (blockLen < STRIDE_LIMIT) {
                AscendC::DataCopyParams params;
                params.blockCount = 1U;
                params.blockLen = static_cast<uint16_t>(blockLen);
                params.srcStride = 0U;
                params.dstStride = 0U;
                AscendC::DataCopy(dstTensor, srcTensor, params);
                return;
            }
        }
        if (static_cast<uint64_t>(len) > 0xFFFFFFFFULL / sizeof(Element)) {
            return;
        }
        uint32_t copyBytes = static_cast<uint32_t>(static_cast<uint64_t>(len) * sizeof(Element));
        AscendC::DataCopyExtParams params;
        params.blockCount = 1U;
        params.blockLen = copyBytes;
        params.srcStride = 0U;
        params.dstStride = 0U;
        params.rsv = 0U;
        AscendC::DataCopyPadExtParams<Element> padParams(false, 0U, 0U, Element{});
        AscendC::DataCopyPad(dstTensor, srcTensor, params, padParams);
    }
};
} // namespace Catlass::Gemv::Tile

#endif // CATLASS_GEMV_TILE_VEC_COPY_GM_TO_UB_HPP
