/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_COMMON_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_MAMBA2_SSD_COMMON_HPP

#include "catlass/catlass.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

// srcDValue 超限时逐行 ND2NZ，完整跨度只参与 64 位 GM 地址计算。
template <class Copy, class TensorDst, class TensorSrc>
CATLASS_DEVICE void CopyMamba2SsdOperand(TensorDst const& dstTensor, TensorSrc const& srcTensor)
{
    using Element = typename TensorSrc::Element;
    constexpr bool ROW_MAJOR = tla::detail::isRowMajor<typename TensorSrc::Layout>::value;
    constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(Element);
    constexpr uint32_t STRIDED_AXIS = ROW_MAJOR ? 0 : 1;
    constexpr uint32_t CONTIGUOUS_AXIS = 1 - STRIDED_AXIS;
    const uint64_t srcStride = tla::get<STRIDED_AXIS>(srcTensor.stride());
    if (srcStride <= 65535) {
        Copy{}(dstTensor, srcTensor);
        return;
    }

    const uint32_t rows = tla::get<STRIDED_AXIS>(srcTensor.originShape());
    const uint32_t cols = tla::get<CONTIGUOUS_AXIS>(srcTensor.originShape());
    const uint32_t dstRowStride = tla::get<STRIDED_AXIS, 0>(dstTensor.stride());
    const uint32_t dstC0Stride = tla::get<CONTIGUOUS_AXIS, 1>(dstTensor.stride());
    const uint64_t srcOffset = srcTensor.layout()(srcTensor.coord());
    const uint32_t dstOffset = dstTensor.layout()(dstTensor.coord());
    AscendC::Nd2NzParams intriParams;
    intriParams.ndNum = 1;
    intriParams.nValue = 1;
    intriParams.dValue = cols;
    intriParams.srcDValue = cols;
    intriParams.srcNdMatrixStride = 0;
    intriParams.dstNzC0Stride = dstC0Stride / ELE_NUM_PER_C0;
    intriParams.dstNzNStride = dstRowStride / ELE_NUM_PER_C0;
    intriParams.dstNzMatrixStride = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        AscendC::DataCopy(
            dstTensor.data()[dstOffset + i * dstRowStride], srcTensor.data()[srcOffset + uint64_t(i) * srcStride],
            intriParams);
    }
}

} // namespace Catlass::Gemm::Block
#endif
