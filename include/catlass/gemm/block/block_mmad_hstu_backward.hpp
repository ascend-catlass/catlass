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

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_BACKWARD_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_BACKWARD_HPP

#if !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

// Host compilation exposes only POD types and tiling metadata.
// Device implementations are guarded by __CCE__.
#include <type_traits>

#include "catlass/catlass.hpp"

#if defined(__CCE__)
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

namespace Catlass::Gemm {

enum class HstuBackwardMmadRole : uint32_t
{
    QK,
    GV,
    DV,
    DK,
    DQ,
    Count,
};

} // namespace Catlass::Gemm

namespace Catlass::Gemm::Block {

enum class HstuBackwardTileProfile : uint32_t
{
    D128,
    D256,
};

template <HstuBackwardTileProfile Profile>
struct HstuBackwardTileShape {
    static_assert(
        DEPENDENT_FALSE<std::integral_constant<HstuBackwardTileProfile, Profile>>,
        "Unsupported HstuBackwardTileProfile");
};

template <>
struct HstuBackwardTileShape<HstuBackwardTileProfile::D128> {
    static constexpr uint32_t MQ = 128;
    static constexpr uint32_t NK = 128;
    static constexpr uint32_t MA = 64;
    static constexpr uint32_t BLOCK_K = 64;
    static constexpr uint32_t MMAD_M = 128;
    static constexpr uint32_t ROW_BLOCK_K = 64;
};

template <>
struct HstuBackwardTileShape<HstuBackwardTileProfile::D256> {
    static constexpr uint32_t MQ = 128;
    static constexpr uint32_t NK = 64;
    static constexpr uint32_t MA = 64;
    static constexpr uint32_t BLOCK_K = 256;
    static constexpr uint32_t MMAD_M = 64;
    static constexpr uint32_t ROW_BLOCK_K = 64;
};

template <HstuBackwardTileProfile Profile>
struct HstuBackwardL1StorageLayout {
    static_assert(
        DEPENDENT_FALSE<std::integral_constant<HstuBackwardTileProfile, Profile>>,
        "Unsupported HstuBackwardTileProfile");
};

template <>
struct HstuBackwardL1StorageLayout<HstuBackwardTileProfile::D128> {
    static constexpr uint32_t K_OFFSET = 0;
    static constexpr uint32_t V_OFFSET = 32 * 1024;
    static constexpr uint32_t Q_OFFSET = 64 * 1024;
    static constexpr uint32_t GRAD_OFFSET = 128 * 1024;
    static constexpr uint32_t ACTIVATION_OFFSET = 192 * 1024;
    static constexpr uint32_t DP_OFFSET = 256 * 1024;
    static constexpr uint32_t Q_GRAD_STAGE_STRIDE = 32 * 1024;
    static constexpr uint32_t SCORE_STAGE_STRIDE = 32 * 1024;
};

template <>
struct HstuBackwardL1StorageLayout<HstuBackwardTileProfile::D256> {
    static constexpr uint32_t K_OFFSET = 0;
    static constexpr uint32_t V_OFFSET = 32 * 1024;
    static constexpr uint32_t Q_OFFSET = 64 * 1024;
    static constexpr uint32_t GRAD_OFFSET = 128 * 1024;
    static constexpr uint32_t ACTIVATION_OFFSET = 320 * 1024;
    static constexpr uint32_t DP_OFFSET = 352 * 1024;
    static constexpr uint32_t Q_GRAD_STAGE_STRIDE = 128 * 1024;
    static constexpr uint32_t SCORE_STAGE_STRIDE = 16 * 1024;
};

template <uint32_t L1Bytes_, uint32_t L0ABytes_, uint32_t L0BBytes_, uint32_t GvL0CBytes_>
struct HstuBackwardSharedStorageLayoutBase {
    static constexpr uint32_t L1_BYTES = L1Bytes_;
    static constexpr uint32_t L0A_BYTES = L0ABytes_;
    static constexpr uint32_t L0B_BYTES = L0BBytes_;
    static constexpr uint32_t DV_ACC_BYTES = 64 * 1024;
    static constexpr uint32_t DK_ACC_BYTES = 64 * 1024;
    static constexpr uint32_t QK_DQ_L0C_BYTES = 64 * 1024;
    static constexpr uint32_t GV_L0C_BYTES = GvL0CBytes_;

    static constexpr uint32_t DV_ACC_OFFSET = 0;
    static constexpr uint32_t DK_ACC_OFFSET = DV_ACC_OFFSET + DV_ACC_BYTES;
    static constexpr uint32_t QK_DQ_L0C_OFFSET = DK_ACC_OFFSET + DK_ACC_BYTES;
    static constexpr uint32_t GV_L0C_OFFSET = QK_DQ_L0C_OFFSET + QK_DQ_L0C_BYTES;
    static constexpr uint32_t L0C_BYTES = GV_L0C_OFFSET + GV_L0C_BYTES;

    CATLASS_HOST_DEVICE
    static constexpr uint32_t L0COffset(HstuBackwardMmadRole role)
    {
        switch (role) {
            case HstuBackwardMmadRole::QK:
            case HstuBackwardMmadRole::DQ:
                return QK_DQ_L0C_OFFSET;
            case HstuBackwardMmadRole::GV:
                return GV_L0C_OFFSET;
            case HstuBackwardMmadRole::DV:
                return DV_ACC_OFFSET;
            case HstuBackwardMmadRole::DK:
                return DK_ACC_OFFSET;
            default:
                return L0C_BYTES;
        }
    }

#if defined(__CCE__)
    static_assert(L1_BYTES <= Arch::Ascend950::L1_SIZE);
    static_assert(L0A_BYTES <= Arch::Ascend950::L0A_SIZE);
    static_assert(L0B_BYTES <= Arch::Ascend950::L0B_SIZE);
    static_assert(L0C_BYTES <= Arch::Ascend950::L0C_SIZE);
#endif
};

template <HstuBackwardTileProfile Profile>
struct HstuBackwardSharedStorageLayout {
    static_assert(
        DEPENDENT_FALSE<std::integral_constant<HstuBackwardTileProfile, Profile>>,
        "Unsupported HstuBackwardTileProfile");
};

template <>
struct HstuBackwardSharedStorageLayout<HstuBackwardTileProfile::D128>
    : HstuBackwardSharedStorageLayoutBase<320 * 1024, 32 * 1024, 32 * 1024, 64 * 1024> {};

template <>
struct HstuBackwardSharedStorageLayout<HstuBackwardTileProfile::D256>
    : HstuBackwardSharedStorageLayoutBase<384 * 1024, 64 * 1024, 64 * 1024, 32 * 1024> {};

#if defined(__CCE__)
template <HstuBackwardMmadRole Role_, class Element_, HstuBackwardTileProfile Profile_>
class HstuBackwardMmadRoleBlockAscend950 {
public:
    using ArchTag = Arch::Ascend950;
    using ElementA = Element_;
    using ElementB = Element_;
    using ElementC = float;
    using ElementAccumulator = float;
    using StorageLayout = HstuBackwardSharedStorageLayout<Profile_>;
    using TileShape = HstuBackwardTileShape<Profile_>;
    using L1StorageLayout = HstuBackwardL1StorageLayout<Profile_>;
    static constexpr HstuBackwardTileProfile PROFILE = Profile_;

    static_assert(TileShape::MMAD_M * TileShape::BLOCK_K * sizeof(ElementA) <= StorageLayout::L0A_BYTES / 2);
    static_assert(TileShape::NK * TileShape::BLOCK_K * sizeof(ElementB) <= StorageLayout::L0B_BYTES / 2);
    static_assert(TileShape::BLOCK_K * TileShape::NK * sizeof(ElementAccumulator) <= StorageLayout::DV_ACC_BYTES);
    static_assert(
        TileShape::MMAD_M * TileShape::BLOCK_K * sizeof(ElementAccumulator) <= StorageLayout::QK_DQ_L0C_BYTES);

    static constexpr HstuBackwardMmadRole ROLE = Role_;
    static constexpr uint32_t L0C_OFFSET = StorageLayout::L0COffset(ROLE);

    static constexpr uint32_t L1_A_OFFSET = []() {
        if constexpr (ROLE == HstuBackwardMmadRole::QK) {
            return L1StorageLayout::Q_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::GV) {
            return L1StorageLayout::GRAD_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::DV) {
            return L1StorageLayout::GRAD_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::DK) {
            return L1StorageLayout::Q_OFFSET;
        } else {
            return L1StorageLayout::DP_OFFSET;
        }
    }();

    static constexpr uint32_t L1_B_OFFSET = []() {
        if constexpr (ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::DQ) {
            return L1StorageLayout::K_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::GV) {
            return L1StorageLayout::V_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::DV) {
            return L1StorageLayout::ACTIVATION_OFFSET;
        } else if constexpr (ROLE == HstuBackwardMmadRole::DK) {
            return L1StorageLayout::DP_OFFSET;
        } else {
            return L1StorageLayout::K_OFFSET;
        }
    }();

    static constexpr uint32_t L1_A_STAGE_STRIDE = []() {
        if constexpr (ROLE == HstuBackwardMmadRole::DQ) {
            return L1StorageLayout::SCORE_STAGE_STRIDE;
        } else {
            return L1StorageLayout::Q_GRAD_STAGE_STRIDE;
        }
    }();
    static constexpr uint32_t L1_B_STAGE_STRIDE = []() {
        if constexpr (ROLE == HstuBackwardMmadRole::DV || ROLE == HstuBackwardMmadRole::DK) {
            return L1StorageLayout::SCORE_STAGE_STRIDE;
        } else {
            return 0U;
        }
    }();

    static constexpr uint32_t L1_A_EVENT = ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::DK ? 0 : 1;
    static constexpr uint32_t L1_B_EVENT = ROLE == HstuBackwardMmadRole::QK ? 2 : 3;
    static constexpr bool DEFERS_L1_A_RELEASE_TO_DV = ROLE == HstuBackwardMmadRole::GV;
    static constexpr bool RELEASES_GV_L1_A_AFTER_RESIDENT_LOAD = ROLE == HstuBackwardMmadRole::DV;
    static constexpr bool DEFERS_L1_A_RELEASE_TO_DK = ROLE == HstuBackwardMmadRole::QK;
    static constexpr bool RELEASES_QK_L1_A_AFTER_RESIDENT_LOAD = ROLE == HstuBackwardMmadRole::DK;

    CATLASS_HOST_DEVICE
    static constexpr bool ShouldReleaseSharedL1A(uint32_t kIndex, uint32_t kLoop)
    {
        return (RELEASES_GV_L1_A_AFTER_RESIDENT_LOAD || RELEASES_QK_L1_A_AFTER_RESIDENT_LOAD) && kIndex + 1 == kLoop;
    }

    CATLASS_HOST_DEVICE
    static constexpr uint32_t MmadMLoop(uint32_t mEffective)
    {
        return (mEffective + TileShape::MMAD_M - 1) / TileShape::MMAD_M;
    }

    CATLASS_HOST_DEVICE
    static constexpr uint32_t MmadMSize(uint32_t mEffective, uint32_t mIndex)
    {
        uint32_t begin = mIndex * TileShape::MMAD_M;
        uint32_t remaining = mEffective - begin;
        return remaining < TileShape::MMAD_M ? remaining : TileShape::MMAD_M;
    }

    static constexpr uint32_t L0C_EVENT = []() {
        if constexpr (ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::DQ) {
            return 0;
        } else if constexpr (ROLE == HstuBackwardMmadRole::GV) {
            return 1;
        } else if constexpr (ROLE == HstuBackwardMmadRole::DV) {
            return 2;
        } else {
            return 3;
        }
    }();

    template <class Resource>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        explicit HstuBackwardMmadRoleBlockAscend950(Resource& resource)
    {
#if defined(__CCE__)
        if ASCEND_IS_AIC {
            for (uint32_t stage = 0; stage < 2; ++stage) {
                l1A_[stage] =
                    resource.l1Buf.template GetBufferByByte<ElementA>(L1_A_OFFSET + stage * L1_A_STAGE_STRIDE);
                l1B_[stage] =
                    resource.l1Buf.template GetBufferByByte<ElementB>(L1_B_OFFSET + stage * L1_B_STAGE_STRIDE);
            }
            l0A_[0] = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
            l0A_[1] = resource.l0ABuf.template GetBufferByByte<ElementA>(StorageLayout::L0A_BYTES / 2);
            l0B_[0] = resource.l0BBuf.template GetBufferByByte<ElementB>(0);
            l0B_[1] = resource.l0BBuf.template GetBufferByByte<ElementB>(StorageLayout::L0B_BYTES / 2);
            l0C_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_OFFSET);
        }
#else
        (void)resource;
#endif
    }

#if defined(__CCE__)
    template <class TensorB>
    CATLASS_DEVICE void LoadBToL1(TensorB& tensorB, uint32_t reductionDim)
    {
        static_assert(
            ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::GV,
            "Only QK and GV own front-path invariant operands");

        using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
            ArchTag, ElementA, layout::RowMajor, ElementB, layout::ColumnMajor, ElementC, layout::RowMajor, void,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<TensorB>;

        CopyGmToL1B copyGmToL1B;
        auto l1BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(reductionDim, TileShape::NK);
        auto tensorL1B = tla::MakeTensor(l1B_[0], l1BLayout, Arch::PositionL1{});

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_B_EVENT);
        copyGmToL1B(tensorL1B, tensorB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1_B_EVENT);
    }

    CATLASS_DEVICE void WaitBReady()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1_B_EVENT);
    }

    CATLASS_DEVICE void ReleaseB()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_B_EVENT);
    }

    template <class TensorA>
    CATLASS_DEVICE void LoadAToL1(TensorA& tensorA, uint32_t reductionDim, bool reuseL1 = false, uint32_t l1Stage = 0)
    {
        static_assert(
            ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::GV,
            "Only QK and GV own front-path variant operands");

        using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
            ArchTag, ElementA, layout::RowMajor, ElementB, layout::ColumnMajor, ElementC, layout::RowMajor, void,
            Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;

        CopyGmToL1A copyGmToL1A;
        auto l1ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(TileShape::MQ, reductionDim);
        auto tensorL1A = tla::MakeTensor(l1A_[l1Stage], l1ALayout, Arch::PositionL1{});
        uint32_t l1AEvent = L1_A_EVENT + l1Stage * 4;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvent);
        if (!reuseL1) {
            copyGmToL1A(tensorL1A, tensorA);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvent);
    }

    template <class TensorC>
    CATLASS_DEVICE void ComputeFromL1(
        TensorC& tensorC, uint32_t mEffective, uint32_t nEffective, uint32_t reductionDim, uint32_t l1Stage = 0)
    {
        static_assert(
            ROLE == HstuBackwardMmadRole::QK || ROLE == HstuBackwardMmadRole::GV,
            "Only QK and GV use the front-path resident compute");

        using TileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
            ArchTag, ElementA, layout::RowMajor, ElementB, layout::ColumnMajor, ElementC, layout::RowMajor, void,
            PROFILE == HstuBackwardTileProfile::D256 ? Gemm::Tile::CopyL0CToUBMode::NO_SPLIT :
                                                       Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
        using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
        using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        using TileMmad = Gemm::Tile::TileMmadTla<ArchTag, ElementA, typename TileCopy::LayoutTagL1A>;

        CopyL1ToL0A copyL1ToL0A;
        CopyL1ToL0B copyL1ToL0B;
        CopyL0CToDst copyL0CToDst;
        TileMmad tileMmad;

        auto l1ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(TileShape::MQ, reductionDim);
        auto l1BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(reductionDim, TileShape::NK);
        auto tensorL1A = tla::MakeTensor(l1A_[l1Stage], l1ALayout, Arch::PositionL1{});
        auto tensorL1B = tla::MakeTensor(l1B_[0], l1BLayout, Arch::PositionL1{});
        uint32_t l1AEvent = L1_A_EVENT + l1Stage * 4;

        uint32_t kLoop = CeilDiv(reductionDim, TileShape::BLOCK_K);
        if constexpr (PROFILE == HstuBackwardTileProfile::D256) {
            auto l0BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(reductionDim, nEffective);
            auto tensorL0B = tla::MakeTensor(l0B_[0], l0BLayout, Arch::PositionL0B{});
            auto tensorTileL1B = GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(reductionDim, nEffective));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
            copyL1ToL0B(tensorL0B, tensorTileL1B);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        }

        // Full D256 front tiles use both L0A halves; dQ and partial tiles keep M64.
        bool fullFront = PROFILE == HstuBackwardTileProfile::D256 && mEffective == TileShape::MQ;
        static_assert(TileShape::MQ * TileShape::BLOCK_K * sizeof(ElementA) <= StorageLayout::L0A_BYTES);
        static_assert(TileShape::MQ * TileShape::NK * sizeof(ElementAccumulator) <= StorageLayout::GV_L0C_BYTES);
        uint32_t mLoop = fullFront ? 1 : MmadMLoop(mEffective);
        for (uint32_t mIndex = 0; mIndex < mLoop; ++mIndex) {
            uint32_t mBegin = mIndex * TileShape::MMAD_M;
            uint32_t mMmad = fullFront ? TileShape::MQ : MmadMSize(mEffective, mIndex);
            auto l0CLayout = tla::MakeLayoutL0C(mMmad, nEffective);
            auto tensorL0C = tla::MakeTensor(l0C_, l0CLayout, Arch::PositionL0C{});
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);

            for (uint32_t kIndex = 0; kIndex < kLoop; ++kIndex) {
                uint32_t kBegin = kIndex * TileShape::BLOCK_K;
                uint32_t kEffective =
                    reductionDim - kBegin < TileShape::BLOCK_K ? reductionDim - kBegin : TileShape::BLOCK_K;
                uint32_t stage = kIndex & 1;

                auto l0ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(mMmad, kEffective);
                auto l0BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(kEffective, nEffective);
                auto tensorL0A = tla::MakeTensor(l0A_[stage], l0ALayout, Arch::PositionL0A{});
                auto tensorL0B = tla::MakeTensor(l0B_[stage], l0BLayout, Arch::PositionL0B{});
                auto tensorTileL1A =
                    GetTile(tensorL1A, tla::MakeCoord(mBegin, kBegin), tla::MakeShape(mMmad, kEffective));
                auto tensorTileL1B =
                    GetTile(tensorL1B, tla::MakeCoord(kBegin, 0), tla::MakeShape(kEffective, nEffective));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage);
                if (fullFront) {
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
                }
                if (mIndex == 0 && kIndex == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEvent);
                }
                copyL1ToL0A(tensorL0A, tensorTileL1A);
                if (mIndex + 1 == mLoop && kIndex + 1 == kLoop && !DEFERS_L1_A_RELEASE_TO_DV &&
                    !DEFERS_L1_A_RELEASE_TO_DK) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvent);
                }

                if constexpr (PROFILE != HstuBackwardTileProfile::D256) {
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
                    copyL1ToL0B(tensorL0B, tensorTileL1B);
                }

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                tileMmad(tensorL0C, tensorL0A, tensorL0B, mMmad, nEffective, kEffective, kIndex == 0);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage);
                if (fullFront) {
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
                }
                if constexpr (PROFILE != HstuBackwardTileProfile::D256) {
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
            if constexpr (PROFILE == HstuBackwardTileProfile::D256) {
                auto tensorCTile = GetTile(tensorC, tla::MakeCoord(0, 0), tla::MakeShape(mMmad, nEffective));
                if (fullFront) {
                    using FullTileCopy = Gemm::Tile::PackedTileCopyTlaToUB<
                        ArchTag, ElementA, layout::RowMajor, ElementB, layout::ColumnMajor, ElementC, layout::RowMajor,
                        void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
                    typename FullTileCopy::template CopyL0CToDst<TensorC> copyFullL0CToDst;
                    copyFullL0CToDst(tensorCTile, tensorL0C);
                } else {
                    copyL0CToDst(tensorCTile, tensorL0C, static_cast<bool>(mIndex), 0);
                }
            } else {
                auto tensorCTile = GetTile(tensorC, tla::MakeCoord(mBegin, 0), tla::MakeShape(mMmad, nEffective));
                copyL0CToDst(tensorCTile, tensorL0C);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);
        }
        if constexpr (PROFILE == HstuBackwardTileProfile::D256) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
        }
    }

    template <bool InitializeAccumulator, bool StoreAccumulator, class TensorGrad>
    CATLASS_DEVICE void ComputeResidentGradient(
        TensorGrad& tensorGrad, uint32_t mEffective, uint32_t nEffective, uint32_t headDim, uint32_t heads,
        uint32_t l1Stage)
    {
        static_assert(ROLE == HstuBackwardMmadRole::DV || ROLE == HstuBackwardMmadRole::DK);
        using TileCopy = Gemm::Tile::PackedTileCopyTla<
            ArchTag, ElementA, layout::ColumnMajor, ElementB, layout::RowMajor, ElementC, layout::ColumnMajor>;
        using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
        using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
        using TileMmad = Gemm::Tile::TileMmadTla<ArchTag, ElementA, typename TileCopy::LayoutTagL1A>;

        CopyL1ToL0A copyL1ToL0A;
        CopyL1ToL0B copyL1ToL0B;
        TileMmad tileMmad;

        auto l1ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(headDim, TileShape::MQ);
        auto l1BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(TileShape::MQ, TileShape::NK);
        auto tensorL1A = tla::MakeTensor(l1A_[l1Stage], l1ALayout, Arch::PositionL1{});
        auto tensorL1B = tla::MakeTensor(l1B_[l1Stage], l1BLayout, Arch::PositionL1{});
        uint32_t l1AEvent = L1_A_EVENT + l1Stage * 4;
        auto l0CLayout = tla::MakeLayoutL0C(headDim, nEffective);
        auto tensorL0C = tla::MakeTensor(l0C_, l0CLayout, Arch::PositionL0C{});

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);
        uint32_t kLoop = CeilDiv(mEffective, TileShape::ROW_BLOCK_K);
        for (uint32_t kIndex = 0; kIndex < kLoop; ++kIndex) {
            uint32_t kBegin = kIndex * TileShape::ROW_BLOCK_K;
            uint32_t kEffective =
                mEffective - kBegin < TileShape::ROW_BLOCK_K ? mEffective - kBegin : TileShape::ROW_BLOCK_K;
            uint32_t stage = kIndex & 1;
            auto l0ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(headDim, kEffective);
            auto l0BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(kEffective, nEffective);
            auto tensorL0A = tla::MakeTensor(l0A_[stage], l0ALayout, Arch::PositionL0A{});
            auto tensorL0B = tla::MakeTensor(l0B_[stage], l0BLayout, Arch::PositionL0B{});
            auto tensorTileL1A = GetTile(tensorL1A, tla::MakeCoord(0, kBegin), tla::MakeShape(headDim, kEffective));
            auto tensorTileL1B = GetTile(tensorL1B, tla::MakeCoord(kBegin, 0), tla::MakeShape(kEffective, nEffective));

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage);
            copyL1ToL0A(tensorL0A, tensorTileL1A);
            if (ShouldReleaseSharedL1A(kIndex, kLoop)) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEvent);
            }
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
            copyL1ToL0B(tensorL0B, tensorTileL1B);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            tileMmad(
                tensorL0C, tensorL0A, tensorL0B, headDim, nEffective, kEffective, InitializeAccumulator && kIndex == 0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
        }

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
        if constexpr (StoreAccumulator) {
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::COLUMN_MAJOR> params;
            params.nSize = nEffective;
            params.mSize = headDim;
            params.srcStride = RoundUp<C0_NUM_PER_FRACTAL>(headDim);
            params.dstStride = heads * headDim;
            params.params.dnNum = 1;
            params.params.srcNzMatrixStride = 0;
            params.params.dstDnMatrixStride = 0;
            params.params.srcNzC0Stride = 1;
            params.quantPre = Gemm::Tile::CopyL0CToDstQuantMode<
                ArchTag, ElementAccumulator, ElementA, Gemm::Tile::ScaleGranularity::NO_QUANT>::VALUE;
            AscendC::Fixpipe<ElementA, ElementAccumulator, AscendC::CFG_COLUMN_MAJOR>(
                tensorGrad, tensorL0C.data(), params);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);
    }

    template <class TensorDqAccum>
    CATLASS_DEVICE void ComputeDQ(
        TensorDqAccum& tensorDqAccum, uint32_t mEffective, uint32_t nEffective, uint32_t headDimQk, uint32_t l1Stage)
    {
        static_assert(ROLE == HstuBackwardMmadRole::DQ);
        using TileCopy = Gemm::Tile::PackedTileCopyTla<
            ArchTag, ElementA, layout::RowMajor, ElementB, layout::RowMajor, ElementC, layout::RowMajor>;
        using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
        using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorDqAccum>;
        using TileMmad = Gemm::Tile::TileMmadTla<ArchTag, ElementA, typename TileCopy::LayoutTagL1A>;

        CopyL1ToL0A copyL1ToL0A;
        CopyL1ToL0B copyL1ToL0B;
        CopyL0CToDst copyL0CToDst;
        TileMmad tileMmad;

        auto l1ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL1A>(TileShape::MQ, TileShape::NK);
        auto l1BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL1B>(TileShape::NK, headDimQk);
        auto tensorL1A = tla::MakeTensor(l1A_[l1Stage], l1ALayout, Arch::PositionL1{});
        auto tensorL1B = tla::MakeTensor(l1B_[0], l1BLayout, Arch::PositionL1{});
        uint32_t kLoop = CeilDiv(nEffective, TileShape::BLOCK_K);
        if constexpr (PROFILE == HstuBackwardTileProfile::D256) {
            auto l0BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(nEffective, headDimQk);
            auto tensorL0B = tla::MakeTensor(l0B_[0], l0BLayout, Arch::PositionL0B{});
            auto tensorTileL1B = GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(nEffective, headDimQk));
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
            copyL1ToL0B(tensorL0B, tensorTileL1B);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        }

        uint32_t mLoop = CeilDiv(mEffective, TileShape::MMAD_M);
        for (uint32_t mIndex = 0; mIndex < mLoop; ++mIndex) {
            uint32_t mBegin = mIndex * TileShape::MMAD_M;
            uint32_t mMmad = mEffective - mBegin < TileShape::MMAD_M ? mEffective - mBegin : TileShape::MMAD_M;
            auto tensorDqAccumTile =
                GetTile(tensorDqAccum, tla::MakeCoord(mBegin, 0), tla::MakeShape(mMmad, headDimQk));
            auto l0CLayout = tla::MakeLayoutL0C(mMmad, headDimQk);
            auto tensorL0C = tla::MakeTensor(l0C_, l0CLayout, Arch::PositionL0C{});
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);

            for (uint32_t kIndex = 0; kIndex < kLoop; ++kIndex) {
                uint32_t kBegin = kIndex * TileShape::BLOCK_K;
                uint32_t kEffective =
                    nEffective - kBegin < TileShape::BLOCK_K ? nEffective - kBegin : TileShape::BLOCK_K;
                uint32_t stage = kIndex & 1;

                auto l0ALayout = tla::MakeLayout<ElementA, typename TileCopy::LayoutTagL0A>(mMmad, kEffective);
                auto l0BLayout = tla::MakeLayout<ElementB, typename TileCopy::LayoutTagL0B>(kEffective, headDimQk);
                auto tensorL0A = tla::MakeTensor(l0A_[stage], l0ALayout, Arch::PositionL0A{});
                auto tensorL0B = tla::MakeTensor(l0B_[stage], l0BLayout, Arch::PositionL0B{});
                auto tensorTileL1A =
                    GetTile(tensorL1A, tla::MakeCoord(mBegin, kBegin), tla::MakeShape(mMmad, kEffective));
                auto tensorTileL1B =
                    GetTile(tensorL1B, tla::MakeCoord(kBegin, 0), tla::MakeShape(kEffective, headDimQk));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage);
                copyL1ToL0A(tensorL0A, tensorTileL1A);
                if constexpr (PROFILE != HstuBackwardTileProfile::D256) {
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
                    copyL1ToL0B(tensorL0B, tensorTileL1B);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                tileMmad(tensorL0C, tensorL0A, tensorL0B, mMmad, headDimQk, kEffective, kIndex == 0);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage);
                if constexpr (PROFILE != HstuBackwardTileProfile::D256) {
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0C_EVENT);
            AscendC::SetAtomicAdd<ElementAccumulator>();
            copyL0CToDst(tensorDqAccumTile, tensorL0C);
            AscendC::SetAtomicNone();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0C_EVENT);
        }
        if constexpr (PROFILE == HstuBackwardTileProfile::D256) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
        }
    }

#endif

private:
#if defined(__CCE__)
    AscendC::LocalTensor<ElementA> l1A_[2];
    AscendC::LocalTensor<ElementB> l1B_[2];
    AscendC::LocalTensor<ElementA> l0A_[2];
    AscendC::LocalTensor<ElementB> l0B_[2];
    AscendC::LocalTensor<ElementAccumulator> l0C_;
#endif
};

template <
    class QkMmad_, class GvMmad_ = QkMmad_, class DvMmad_ = QkMmad_, class DkMmad_ = QkMmad_, class DqMmad_ = QkMmad_>
class BlockMmadHstuBackward {
public:
    using QkMmad = QkMmad_;
    using GvMmad = GvMmad_;
    using DvMmad = DvMmad_;
    using DkMmad = DkMmad_;
    using DqMmad = DqMmad_;
    using ArchTag = typename QkMmad::ArchTag;
    using ElementA = typename QkMmad::ElementA;
    using ElementB = typename QkMmad::ElementB;
    using ElementC = typename QkMmad::ElementC;
    using ElementAccumulator = typename QkMmad::ElementAccumulator;
    static constexpr HstuBackwardTileProfile PROFILE = QkMmad::PROFILE;
#if defined(__CCE__)
    using TileShape = typename QkMmad::TileShape;
#endif

    static_assert(std::is_same_v<ArchTag, typename GvMmad::ArchTag>);
    static_assert(std::is_same_v<ArchTag, typename DvMmad::ArchTag>);
    static_assert(std::is_same_v<ArchTag, typename DkMmad::ArchTag>);
    static_assert(std::is_same_v<ArchTag, typename DqMmad::ArchTag>);

    static constexpr uint32_t MMAD_ROLE_COUNT = static_cast<uint32_t>(HstuBackwardMmadRole::Count);

    template <class Resource>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        explicit BlockMmadHstuBackward(Resource& resource)
        : qkMmad_(resource), gvMmad_(resource), dvMmad_(resource), dkMmad_(resource), dqMmad_(resource)
    {
#if defined(__CCE__)
        if ASCEND_IS_AIC {
            for (uint32_t event = 0; event < 6; ++event) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(event);
            }
            for (uint32_t event = 0; event < 4; ++event) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(event);
            }
            for (uint32_t stage = 0; stage < 2; ++stage) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
            }
        }
#endif
    }

#if defined(__CCE__)
    CATLASS_DEVICE
#endif
    ~BlockMmadHstuBackward()
    {
#if defined(__CCE__)
        if ASCEND_IS_AIC {
            for (uint32_t event = 0; event < 6; ++event) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(event);
            }
            for (uint32_t event = 0; event < 4; ++event) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(event);
            }
            for (uint32_t stage = 0; stage < 2; ++stage) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(stage + 2);
            }
        }
#endif
    }

    template <class TensorK, class TensorV>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        void
        LoadKVToL1(TensorK& k, TensorV& v, uint32_t headDimQk, uint32_t headDimV)
    {
        qkMmad_.LoadBToL1(k, headDimQk);
        gvMmad_.LoadBToL1(v, headDimV);
        qkMmad_.WaitBReady();
        gvMmad_.WaitBReady();
    }

    template <class TensorQ, class TensorGrad>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        void
        LoadQGradToL1(
            TensorQ& q, TensorGrad& grad, uint32_t headDimQk, uint32_t headDimV, bool reuseL1 = false,
            uint32_t l1Stage = 0)
    {
        qkMmad_.LoadAToL1(q, headDimQk, reuseL1, l1Stage);
        gvMmad_.LoadAToL1(grad, headDimV, reuseL1, l1Stage);
    }

    template <class TensorScore>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        void
        ComputeQKFromL1(
            TensorScore& score, uint32_t mEffective, uint32_t nEffective, uint32_t headDimQk, uint32_t l1Stage = 0)
    {
        qkMmad_.ComputeFromL1(score, mEffective, nEffective, headDimQk, l1Stage);
    }

    template <class TensorGV>
#if defined(__CCE__)
    CATLASS_DEVICE
#endif
        void
        ComputeGVFromL1(TensorGV& gv, uint32_t mEffective, uint32_t nEffective, uint32_t headDimV, uint32_t l1Stage = 0)
    {
        gvMmad_.ComputeFromL1(gv, mEffective, nEffective, headDimV, l1Stage);
    }

#if defined(__CCE__)
    CATLASS_DEVICE
#endif
    void ReleaseKV()
    {
        qkMmad_.ReleaseB();
        gvMmad_.ReleaseB();
    }

#if defined(__CCE__)
    template <bool InitializeAccumulator, bool StoreAccumulator, class TensorVGrad, class TensorKGrad>
    CATLASS_DEVICE void ComputeResidentGradients(
        TensorVGrad& vGrad, TensorKGrad& kGrad, uint32_t mEffective, uint32_t nEffective, uint32_t headDimV,
        uint32_t headDimQk, uint32_t heads, uint32_t l1Stage)
    {
        dvMmad_.template ComputeResidentGradient<InitializeAccumulator, StoreAccumulator>(
            vGrad, mEffective, nEffective, headDimV, heads, l1Stage);
        dkMmad_.template ComputeResidentGradient<InitializeAccumulator, StoreAccumulator>(
            kGrad, mEffective, nEffective, headDimQk, heads, l1Stage);
    }

    template <class TensorDqAccum>
    CATLASS_DEVICE void ComputeDQ(
        TensorDqAccum& dqAccum, uint32_t mEffective, uint32_t nEffective, uint32_t headDimQk, uint32_t l1Stage)
    {
        dqMmad_.ComputeDQ(dqAccum, mEffective, nEffective, headDimQk, l1Stage);
    }

#endif

private:
    QkMmad qkMmad_;
    GvMmad gvMmad_;
    DvMmad dvMmad_;
    DkMmad dkMmad_;
    DqMmad dqMmad_;
};

template <class Element_, HstuBackwardTileProfile Profile_>
using BlockMmadHstuBackwardAscend950 = BlockMmadHstuBackward<
    HstuBackwardMmadRoleBlockAscend950<HstuBackwardMmadRole::QK, Element_, Profile_>,
    HstuBackwardMmadRoleBlockAscend950<HstuBackwardMmadRole::GV, Element_, Profile_>,
    HstuBackwardMmadRoleBlockAscend950<HstuBackwardMmadRole::DV, Element_, Profile_>,
    HstuBackwardMmadRoleBlockAscend950<HstuBackwardMmadRole::DK, Element_, Profile_>,
    HstuBackwardMmadRoleBlockAscend950<HstuBackwardMmadRole::DQ, Element_, Profile_>>;
#endif // defined(__CCE__)

} // namespace Catlass::Gemm::Block

#endif // !defined(CATLASS_ARCH) || (CATLASS_ARCH == 3510)

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_BACKWARD_HPP
