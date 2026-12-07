/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_DQ_FINALIZE_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_DQ_FINALIZE_HPP

#if !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#include "catlass/catlass.hpp"

#if defined(__CCE__)
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

namespace Catlass::Epilogue::Block {

template <class DispatchPolicy_, class Element_>
class BlockEpilogueHstuBackwardDqFinalize {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using Element = Element_;
    using ElementAccumulator = float;

    static constexpr uint32_t STAGES = 2;
    static constexpr uint32_t CHUNK_ELEMS = 8192;
    static constexpr uint32_t ELEM_PER_C0 = Catlass::BYTE_PER_C0 / sizeof(Element);

    static_assert(sizeof(Element) == 2);

    template <class Resource>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        explicit BlockEpilogueHstuBackwardDqFinalize(Resource& resource)
    {
#if defined(__CCE__)
        for (uint32_t i = 0; i < STAGES; ++i) {
            ubIn_[i] = resource.ubBuf.template GetBufferByByte<ElementAccumulator>(
                i * CHUNK_ELEMS * sizeof(ElementAccumulator));
            ubOut_[i] = resource.ubBuf.template GetBufferByByte<Element>(
                STAGES * CHUNK_ELEMS * sizeof(ElementAccumulator) + i * CHUNK_ELEMS * sizeof(Element));
        }
#else
        (void)resource;
#endif
    }

#if defined(__CCE__)
    template <class TensorQGrad, class TensorDqAccum>
    CATLASS_DEVICE void operator()(
        TensorQGrad& tensorQGrad, TensorDqAccum& tensorDqAccum, uint32_t heads, uint32_t dqAccumHeadStride)
    {
        uint32_t totalSeqLenQ = static_cast<uint32_t>(tla::get<0>(tensorDqAccum.shape()));
        uint32_t dim = static_cast<uint32_t>(tla::get<1>(tensorDqAccum.shape()));
        uint32_t eachProcSeqs = CHUNK_ELEMS / dim;
        uint32_t loopCnt = (totalSeqLenQ + eachProcSeqs - 1) / eachProcSeqs;

        AscendC::DataCopyParams copyParams;
        copyParams.blockLen = dim / ELEM_PER_C0;
        copyParams.srcStride = 0;
        copyParams.dstStride = (heads - 1) * dim / ELEM_PER_C0;

        uint32_t pingPong = 0;
        for (uint32_t h = 0; h < heads; ++h) {
            int64_t srcBase =
                tensorDqAccum.layout()(tensorDqAccum.coord()) + static_cast<int64_t>(h) * dqAccumHeadStride * dim;
            int64_t dstBase = tensorQGrad.layout()(tensorQGrad.coord()) + static_cast<int64_t>(h) * dim;
            for (uint32_t loop = 0; loop < loopCnt; ++loop) {
                uint32_t seqBegin = loop * eachProcSeqs;
                uint32_t procSeqs = totalSeqLenQ - seqBegin < eachProcSeqs ? totalSeqLenQ - seqBegin : eachProcSeqs;
                uint32_t elems = procSeqs * dim;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingPong);
                AscendC::DataCopy(
                    ubIn_[pingPong], tensorDqAccum.data()[srcBase + static_cast<int64_t>(seqBegin) * dim], elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingPong);

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pingPong);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingPong);
                AscendC::Cast(ubOut_[pingPong], ubIn_[pingPong], AscendC::RoundMode::CAST_RINT, elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingPong);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pingPong);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingPong);
                copyParams.blockCount = procSeqs;
                AscendC::DataCopy(
                    tensorQGrad.data()[dstBase + static_cast<int64_t>(seqBegin) * heads * dim], ubOut_[pingPong],
                    copyParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pingPong);

                pingPong ^= 1;
            }
        }
    }
#endif

private:
#if defined(__CCE__)
    AscendC::LocalTensor<ElementAccumulator> ubIn_[STAGES];
    AscendC::LocalTensor<Element> ubOut_[STAGES];
#else
    ElementAccumulator* ubIn_[STAGES];
    Element* ubOut_[STAGES];
#endif
};

} // namespace Catlass::Epilogue::Block

#endif // !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_DQ_FINALIZE_HPP
