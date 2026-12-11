/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <stdexcept>

#include "catlass/gemm/kernel/ascend950_mla_params.hpp"
#include "catlass_kernel_prebuilt.h"
#include "catlass/gemm/kernel/ascend950_mla.hpp"

namespace CatlassKernel {
namespace {

namespace Mla = Catlass::Gemm::Kernel::Mla;

template <class DType>
CATLASS_GLOBAL void Ascend950MlaEntry(
    GM_ADDR q, GM_ADDR qRope, GM_ADDR k, GM_ADDR kRope, GM_ADDR blockTable, GM_ADDR o, GM_ADDR s, GM_ADDR p,
    GM_ADDR oTmp, GM_ADDR oUpdate, GM_ADDR oCoreTmp, GM_ADDR l, GM_ADDR metadata)
{
    using namespace Catlass;
    using TileShape = GemmShape<128, Mla::kPageSize, Mla::kLatent + Mla::kRope>;
    using QType = Gemm::GemmType<DType, layout::RowMajor>;
    using KType = Gemm::GemmType<DType, layout::ColumnMajor>;
    using SType = Gemm::GemmType<float, layout::RowMajor>;
    using PType = Gemm::GemmType<DType, layout::RowMajor>;
    using VType = Gemm::GemmType<DType, layout::RowMajor>;
    using OType = Gemm::GemmType<DType, layout::RowMajor>;
    using OTmpType = Gemm::GemmType<float, layout::RowMajor>;
    using BlockQK = Gemm::Block::BlockMmad<Gemm::MmadAscend950MLAQK, TileShape, TileShape, QType, KType, SType>;
    using BlockPV = Gemm::Block::BlockMmad<Gemm::MmadAscend950MLAPV, TileShape, TileShape, PType, VType, OTmpType>;
    using Softmax = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLASoftmax, PType, SType, PType>;
    using RescaleO = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLARescaleO, OType, OTmpType, OTmpType>;
    using FlashDecoding =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAscend950MLAFDRescaleO<6144>, OType, OTmpType>;
    using Kernel = Gemm::Kernel::Ascend950Mla<BlockQK, BlockPV, Softmax, RescaleO, FlashDecoding>;
    typename Kernel::Params params{q, qRope, k, kRope, blockTable, o, s, p, oTmp, oUpdate, oCoreTmp, l, metadata};
    Kernel kernel;
    kernel(params);
}

template <class DType>
void Launch(const uint32_t blockNum, aclrtStream stream, const Ascend950MlaParams& params)
{
    Ascend950MlaEntry<DType><<<blockNum, nullptr, stream>>>(
        params.inputAddr[0], params.inputAddr[1], params.inputAddr[2], params.inputAddr[3], params.inputAddr[4],
        params.outputAddr[0], params.sAddr, params.pAddr, params.oTmpAddr, params.oUpdateAddr, params.oCoreTmpAddr,
        params.lAddr, params.metadataAddr);
}

} // namespace

void Ascend950Mla(const uint32_t blockNum, aclrtStream stream, const Ascend950MlaParams& params)
{
    if (blockNum == 0 || params.inputAddr.size() != 5 || params.outputAddr.size() != 1) {
        throw std::invalid_argument("Invalid Ascend950 MLA launch parameters");
    }
    for (auto* address : params.inputAddr) {
        if (address == nullptr) {
            throw std::invalid_argument("Ascend950 MLA input address is null");
        }
    }
    if (params.outputAddr[0] == nullptr || params.sAddr == nullptr || params.pAddr == nullptr ||
        params.oTmpAddr == nullptr || params.oUpdateAddr == nullptr || params.oCoreTmpAddr == nullptr ||
        params.lAddr == nullptr || params.metadataAddr == nullptr) {
        throw std::invalid_argument("Ascend950 MLA output, workspace or metadata address is null");
    }
    if (params.dataType == ACL_FLOAT16) {
        Launch<half>(blockNum, stream, params);
    } else if (params.dataType == ACL_BF16) {
        Launch<bfloat16_t>(blockNum, stream, params);
    } else {
        throw std::invalid_argument("Ascend950 MLA supports FP16/BF16");
    }
}

} // namespace CatlassKernel
