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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_MASK_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_MASK_HPP

#include <cstdint>

#include "catlass/detail/macros.hpp"

namespace Catlass::Epilogue::Block {

enum class HstuBackwardMaskCoverage : uint8_t
{
    AllInvalid,
    AllValid,
    Boundary,
};

struct BottomRightCausalMask {
    // Requires positive lengths/tile size and keyBegin < keyLength.
    // Nonempty, clipped tiles: valid Q tiles form a suffix ending at the last Q tile.
    // The first Q tile must contain or follow keyBegin - (keyLength - queryLength).
    CATLASS_HOST_DEVICE
    static constexpr uint32_t FirstValidQueryTile(
        uint32_t keyBegin, uint32_t queryLength, uint32_t keyLength, uint32_t queryTileSize)
    {
        int64_t firstQuery = static_cast<int64_t>(keyBegin) + queryLength - keyLength;
        return firstQuery > 0 ? static_cast<uint32_t>(firstQuery) / queryTileSize : 0;
    }

    CATLASS_HOST_DEVICE
    static constexpr HstuBackwardMaskCoverage Classify(
        int32_t queryBegin, int32_t keyBegin, int32_t queryExtent, int32_t keyExtent, int32_t queryLength,
        int32_t keyLength)
    {
        if (queryExtent <= 0 || keyExtent <= 0 || queryBegin < 0 || keyBegin < 0 || queryBegin >= queryLength ||
            keyBegin >= keyLength) {
            return HstuBackwardMaskCoverage::AllInvalid;
        }

        int32_t queryEnd = queryBegin + queryExtent - 1;
        int32_t keyEnd = keyBegin + keyExtent - 1;
        if (queryEnd >= queryLength || keyEnd >= keyLength) {
            return HstuBackwardMaskCoverage::Boundary;
        }

        int32_t alignmentDelta = keyLength - queryLength;
        if (keyBegin > queryEnd + alignmentDelta) {
            return HstuBackwardMaskCoverage::AllInvalid;
        }
        if (keyEnd <= queryBegin + alignmentDelta) {
            return HstuBackwardMaskCoverage::AllValid;
        }
        return HstuBackwardMaskCoverage::Boundary;
    }
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_HSTU_BACKWARD_MASK_HPP
