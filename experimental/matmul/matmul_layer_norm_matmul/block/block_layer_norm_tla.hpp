/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_BLOCK_LAYER_NORM_TLA_HPP
#define CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_BLOCK_LAYER_NORM_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/detail/alignment.hpp"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using namespace AscendC::MicroAPI;
#endif

namespace Catlass::Epilogue::Block {

/// LayerNorm over whole rows of a GM tile: out = (in - mu) * rstd * gamma[n] + beta[n].
///
/// The row is the unit of parallelism: every AIV of the mix kernel takes rows in round-robin
/// order, so no cross-core communication happens inside this component. mu / rstd are reduced in
/// vector registers and broadcast back from lane 0, which keeps the statistics internal and
/// avoids the extra GM round-trip a partial-sum based implementation would need.
///
/// One row is the unit of UB caching and of the MTE2 / V / MTE3 chain, and two rows are in flight
/// at any time: MTE2 loads row i+1 while V normalizes row i and MTE3 stores row i-1. A row is
/// ~12KB of traffic, which is not what the row loop costs; the three transfers around it cost far
/// more in latency than in bytes, so it is the pipeline, not the bandwidth, that the depth buys.
///
/// \tparam ArchTag_      Arch::Ascend950
/// \tparam ElementIn_    row element type in GM, fp16 today (first Matmul output after its fp16
///                      drain); it is widened to fp32 inside, so the statistics stay fp32
/// \tparam ElementParam_ gamma / beta element type, float
/// \tparam ElementOut_   normalized row element type, half (feeds the second Matmul)
/// Row-ring depth of the LayerNorm, carried as a dispatch-policy constant: the host picks the
/// instantiation per C0 arm (fp16 four rows, fp32 two) where the UB budget is known.
template <uint32_t DEPTH_>
struct LayerNormRowPolicy {
    static constexpr uint32_t DEPTH = DEPTH_;
    /// Slots the flag / base arrays are sized for; DEPTH picks how many are in use.
    static constexpr uint32_t RING = 4u;
};

template <class ArchTag_, class ElementIn_, class ElementParam_, class ElementOut_, class DispatchPolicy_>
struct BlockLayerNormTla {
    using ArchTag = ArchTag_;
    using ElementIn = ElementIn_;
    using ElementParam = ElementParam_;
    using ElementOut = ElementOut_;
    using ElementCompute = float;

    static_assert(
        std::is_same_v<ArchTag, Arch::Ascend950> &&
            (std::is_same_v<ElementIn, float> || std::is_same_v<ElementIn, half>) &&
            std::is_same_v<ElementParam, float> && std::is_same_v<ElementOut, half>,
        "The element type template parameters of BlockLayerNormTla are wrong");

    static constexpr uint32_t BYTE_PER_VECTOR = 512;
    /// Columns one fp32 vector spans. The row loop below loads and stores whole vectors, so a row
    /// length that is not a multiple of this is outside the supported shape domain; CanImplement
    /// clamps against it, and the static_assert under arch35 keeps the two in step.
    static constexpr uint32_t VECTOR_COLS = 64;
    /// Row buffers in flight per AIV: MTE2 runs DEPTH-1 loads ahead of V. The value comes from
    /// the dispatch policy (host side), keeping the fp32-C0 arm at two rows so n0 = 8192 stays
    /// inside its UB budget.
    static constexpr uint32_t DEPTH = DispatchPolicy_::DEPTH;
    static constexpr uint32_t RING = DispatchPolicy_::RING;

    /// UB the LayerNorm may use; the remainder covers the transfer descriptors and the vector
    /// stack, which also live in UB.
    static constexpr uint32_t UB_RESERVED_DENOM = 8u;

    CATLASS_HOST_DEVICE
    static constexpr uint32_t UbBudget()
    {
        return ArchTag::UB_SIZE - ArchTag::UB_SIZE / UB_RESERVED_DENOM;
    }

    CATLASS_HOST_DEVICE
    static constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment)
    {
        return RoundUp(value, alignment);
    }

    /// UB footprint of one cached row: the row rounded up to a whole vector, plus a vector of
    /// slack because aligned loads always fetch a full vector even when the tail of the row is
    /// masked off. The rounding is also what makes the row a legal DataCopyPad unit: it starts on
    /// its own 512B boundary, the granularity the strides are counted in.
    CATLASS_HOST_DEVICE
    static constexpr uint32_t RowRegion(uint32_t rowBytes)
    {
        return AlignUp(rowBytes, BYTE_PER_VECTOR) + BYTE_PER_VECTOR;
    }

    CATLASS_HOST_DEVICE
    static constexpr uint32_t Region(uint32_t nCols, uint32_t elemBytes)
    {
        return RowRegion(nCols * elemBytes);
    }

    /// UB footprint of one AIV: two row caches and two output caches, so that MTE2 can load the
    /// next row while V normalizes the current one and MTE3 stores the previous one, plus the
    /// gamma / beta caches, which every row of the AIV reuses.
    CATLASS_HOST_DEVICE
    static constexpr uint32_t UbSize(uint32_t nCols)
    {
        return DEPTH * (Region(nCols, sizeof(ElementIn)) + Region(nCols, sizeof(ElementOut))) +
               2 * Region(nCols, sizeof(ElementParam));
    }

    struct Params {
        GM_ADDR ptrIn{nullptr};
        GM_ADDR ptrOut{nullptr};
        GM_ADDR ptrGamma{nullptr};
        GM_ADDR ptrBeta{nullptr};
        uint32_t rows{0};
        uint32_t cols{0};
        ElementCompute eps{1e-6f};

        CATLASS_HOST_DEVICE
        Params()
        {}

        CATLASS_HOST_DEVICE
        Params(
            GM_ADDR ptrIn_, GM_ADDR ptrOut_, GM_ADDR ptrGamma_, GM_ADDR ptrBeta_, uint32_t rows_, uint32_t cols_,
            ElementCompute eps_)
            : ptrIn(ptrIn_),
              ptrOut(ptrOut_),
              ptrGamma(ptrGamma_),
              ptrBeta(ptrBeta_),
              rows(rows_),
              cols(cols_),
              eps(eps_)
        {}
    };

    CATLASS_DEVICE
    BlockLayerNormTla()
    {}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    static constexpr int16_t VL = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementCompute));
    static_assert(VL == VECTOR_COLS, "VECTOR_COLS must match the fp32 vector length of the target");

    static constexpr CastTrait ctFp322Half = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    /// Widening load; saturation and rounding do not apply to a b16 -> b32 cast (same trait the
    /// shipped arch35 layer_norm_v3 kernel uses).
    static constexpr CastTrait ctB162Fp32 = {
        RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    __simd_vf__ static void layerNormRow(
        __ubuf__ ElementCompute* rowUb, __ubuf__ ElementParam* gammaUb, __ubuf__ ElementParam* betaUb,
        __ubuf__ ElementOut* outUb, uint32_t nLoops, uint32_t tailCols, float invCols, ElementCompute eps)
    {
        RegTensor<float> srcVreg;
        RegTensor<float> gammaVreg;
        RegTensor<float> betaVreg;
        RegTensor<float> tmpVreg;
        RegTensor<float> sumVreg;
        RegTensor<float> sqVreg;
        RegTensor<float> muVreg;
        RegTensor<float> varVreg;
        RegTensor<float> rstdVreg;
        RegTensor<float> dstVreg;
        RegTensor<ElementOut> outVreg;
        /// The row as it sits in UB: one fp32 vector worth of it, before the widening load.
        RegTensor<ElementIn> inVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        uint32_t tailLen = tailCols;
        MaskReg pregTail = UpdateMask<float>(tailLen);

        // ---- pass a: row mean ----
        Duplicate(sumVreg, static_cast<float>(0.0f), pregFull);
        for (uint32_t j = 0; j < nLoops; j++) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + j * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + j * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregFull);
            }
            Add(sumVreg, sumVreg, srcVreg, pregFull);
        }
        if (tailCols != 0) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + nLoops * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + nLoops * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregTail);
            }
            Add(sumVreg, sumVreg, srcVreg, pregTail);
        }
        // Reduce keeps the scalar in lane 0, Duplicate fans it out again for the element-wise part.
        Reduce<AscendC::MicroAPI::ReduceType::SUM>(sumVreg, sumVreg, pregFull);
        Duplicate(sumVreg, sumVreg, pregFull);
        Muls(muVreg, sumVreg, invCols, pregFull);

        // ---- pass b: variance around the mean ----
        // E[x^2] - mu^2 cancels in fp32 when mu is large and the row variance is small, and a
        // negative result feeds Sqrt a negative argument (NaN, or garbage after eps). The row is
        // already in UB, so the squares are accumulated from (x - mu) in a second pass instead.
        Duplicate(sqVreg, static_cast<float>(0.0f), pregFull);
        for (uint32_t j = 0; j < nLoops; j++) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + j * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + j * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregFull);
            }
            Sub(tmpVreg, srcVreg, muVreg, pregFull);
            Mul(tmpVreg, tmpVreg, tmpVreg, pregFull);
            Add(sqVreg, sqVreg, tmpVreg, pregFull);
        }
        if (tailCols != 0) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + nLoops * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + nLoops * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregTail);
            }
            Sub(tmpVreg, srcVreg, muVreg, pregTail);
            Mul(tmpVreg, tmpVreg, tmpVreg, pregTail);
            Add(sqVreg, sqVreg, tmpVreg, pregTail);
        }
        Reduce<AscendC::MicroAPI::ReduceType::SUM>(sqVreg, sqVreg, pregFull);
        Duplicate(sqVreg, sqVreg, pregFull);
        Muls(varVreg, sqVreg, invCols, pregFull);
        Adds(varVreg, varVreg, eps, pregFull);
        Sqrt(varVreg, varVreg, pregFull);
        Duplicate(tmpVreg, static_cast<float>(1.0f), pregFull);
        Div(rstdVreg, tmpVreg, varVreg, pregFull);

        // ---- pass c: normalize and cast to the second Matmul input type ----
        for (uint32_t j = 0; j < nLoops; j++) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + j * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + j * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregFull);
            }
            LoadAlign<float, LoadDist::DIST_NORM>(gammaVreg, gammaUb + j * VL);
            LoadAlign<float, LoadDist::DIST_NORM>(betaVreg, betaUb + j * VL);
            Sub(dstVreg, srcVreg, muVreg, pregFull);
            Mul(dstVreg, dstVreg, rstdVreg, pregFull);
            Mul(dstVreg, dstVreg, gammaVreg, pregFull);
            Add(dstVreg, dstVreg, betaVreg, pregFull);
            Cast<ElementOut, float, ctFp322Half>(outVreg, dstVreg, pregFull);
            StoreAlign<ElementOut, StoreDist::DIST_PACK_B32>(outUb + j * VL, outVreg, pregFull);
        }
        if (tailCols != 0) {
            if constexpr (std::is_same_v<ElementIn, ElementCompute>) {
                LoadAlign<ElementCompute, LoadDist::DIST_NORM>(srcVreg, rowUb + nLoops * VL);
            } else {
                DataCopy<ElementIn, LoadDist::DIST_UNPACK_B16>(
                    inVreg, (__ubuf__ ElementIn*)rowUb + nLoops * VL);
                Cast<ElementCompute, ElementIn, ctB162Fp32>(srcVreg, inVreg, pregTail);
            }
            LoadAlign<float, LoadDist::DIST_NORM>(gammaVreg, gammaUb + nLoops * VL);
            LoadAlign<float, LoadDist::DIST_NORM>(betaVreg, betaUb + nLoops * VL);
            Sub(dstVreg, srcVreg, muVreg, pregTail);
            Mul(dstVreg, dstVreg, rstdVreg, pregTail);
            Mul(dstVreg, dstVreg, gammaVreg, pregTail);
            Add(dstVreg, dstVreg, betaVreg, pregTail);
            Cast<ElementOut, float, ctFp322Half>(outVreg, dstVreg, pregTail);
            StoreAlign<ElementOut, StoreDist::DIST_PACK_B32>(outUb + nLoops * VL, outVreg, pregTail);
        }
    }
#endif

    /// Stage gamma / beta into the row-cache UB slots this block uses, from outside the LayerNorm
    /// window. The consumer relies on MTE2 in-order completion: every row load issued afterwards
    /// lands behind these two copies, so the existing MTE2 -> V flag already covers them.
    CATLASS_DEVICE
    static void PrefetchParams(Params const& params, Arch::Resource<ArchTag>& resource)
    {
        uint32_t const cols = params.cols;
        uint32_t const inRegion = RowRegion(cols * sizeof(ElementIn));
        uint32_t const paramRegion = RowRegion(cols * sizeof(ElementParam));
        uint32_t const gammaOff = DEPTH * inRegion;
        uint32_t const betaOff = gammaOff + paramRegion;
        AscendC::LocalTensor<ElementParam> gammaUb =
            resource.ubBuf.template GetBufferByByte<ElementParam>(gammaOff);
        AscendC::LocalTensor<ElementParam> betaUb =
            resource.ubBuf.template GetBufferByByte<ElementParam>(betaOff);
        AscendC::GlobalTensor<ElementParam> gmGamma;
        gmGamma.SetGlobalBuffer((__gm__ ElementParam*)params.ptrGamma);
        AscendC::GlobalTensor<ElementParam> gmBeta;
        gmBeta.SetGlobalBuffer((__gm__ ElementParam*)params.ptrBeta);
        AscendC::DataCopyExtParams paramCopyParams(1, cols * sizeof(ElementParam), 0, 0, 0);
        AscendC::DataCopyPadExtParams<ElementParam> paramPadParams(false, 0, 0, 0);
        AscendC::DataCopyPad(gammaUb, gmGamma, paramCopyParams, paramPadParams);
        AscendC::DataCopyPad(betaUb, gmBeta, paramCopyParams, paramPadParams);
    }

    /// LayerNorm on every row owned by the calling AIV.
    CATLASS_DEVICE
    void operator()(Params const& params, Arch::Resource<ArchTag>& resource) const
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        uint32_t const rows = params.rows;
        uint32_t const cols = params.cols;
        uint32_t const nLoops = cols / VL;
        uint32_t const tailCols = cols - nLoops * VL;
        uint32_t const inRowBytes = cols * sizeof(ElementIn);
        uint32_t const outRowBytes = cols * sizeof(ElementOut);
        float const invCols = 1.0f / static_cast<float>(cols);

        uint32_t const paramRegion = RowRegion(cols * sizeof(ElementParam));
        uint32_t const aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        uint32_t const aivIdx = AscendC::GetBlockIdx();

        uint32_t const inRegion = RowRegion(inRowBytes);
        uint32_t const outRegion = RowRegion(outRowBytes);

        // in[0] in[1] gamma beta out[0] out[1]; the total is UbSize(cols), which CanImplement
        // checks against the budget.
        uint32_t const gammaOff = DEPTH * inRegion;
        uint32_t const betaOff = gammaOff + paramRegion;
        uint32_t const outBase0 = betaOff + paramRegion;

        AscendC::LocalTensor<ElementParam> gammaUb = resource.ubBuf.template GetBufferByByte<ElementParam>(gammaOff);
        AscendC::LocalTensor<ElementParam> betaUb = resource.ubBuf.template GetBufferByByte<ElementParam>(betaOff);
        __ubuf__ ElementParam* gammaAddr = (__ubuf__ ElementParam*)gammaUb.GetPhyAddr();
        __ubuf__ ElementParam* betaAddr = (__ubuf__ ElementParam*)betaUb.GetPhyAddr();

        // gamma / beta are reused by every row of this AIV, so they are staged once here.
        // H1: gamma / beta are already in these exact UB slots -- staged by PrefetchParams() before
        // the first barrier, with MTE2 in-order completion covering them (no fetch here).

        AscendC::GlobalTensor<ElementIn> gmIn;
        gmIn.SetGlobalBuffer((__gm__ ElementIn*)params.ptrIn);
        AscendC::GlobalTensor<ElementOut> gmOut;
        gmOut.SetGlobalBuffer((__gm__ ElementOut*)params.ptrOut);
        AscendC::DataCopyExtParams inCopyParams(1, inRowBytes, 0, 0, 0);
        AscendC::DataCopyPadExtParams<ElementIn> inPadParams(false, 0, 0, 0);
        AscendC::DataCopyExtParams outCopyParams(1, outRowBytes, 0, 0, 0);

        uint32_t const owned = (aivIdx < rows) ? ((rows - aivIdx + aivNum - 1) / aivNum) : 0;

        // S1: ring of DEPTH row buffers -- MTE2 stays DEPTH-1 loads ahead of V, so the per-row GM
        // latency is paid once per DEPTH rows instead of once per row. Same flag topology as the
        // 2-buffer scheme, widened to DEPTH slots.
        constexpr event_t EV_IN_0 = static_cast<event_t>(0);
        constexpr event_t EV_IN_1 = static_cast<event_t>(1);
        constexpr event_t EV_IN_2 = static_cast<event_t>(2);
        constexpr event_t EV_IN_3 = static_cast<event_t>(3);
        constexpr event_t EV_OUT_0 = static_cast<event_t>(4);
        constexpr event_t EV_OUT_1 = static_cast<event_t>(5);
        constexpr event_t EV_OUT_2 = static_cast<event_t>(6);
        constexpr event_t EV_OUT_3 = static_cast<event_t>(7);
        event_t const evInSlot[RING] = {EV_IN_0, EV_IN_1, EV_IN_2, EV_IN_3};
        event_t const evOutSlot[RING] = {EV_OUT_0, EV_OUT_1, EV_OUT_2, EV_OUT_3};
        for (uint32_t s = 0; s < DEPTH; ++s) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evInSlot[s]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOutSlot[s]);
        }
        event_t const evIn[RING] = {EV_IN_0, EV_IN_1, EV_IN_2, EV_IN_3};
        event_t const evOut[RING] = {EV_OUT_0, EV_OUT_1, EV_OUT_2, EV_OUT_3};
        uint32_t const inBase[RING] = {0, inRegion, 2 * inRegion, 3 * inRegion};
        uint32_t const outBase[RING] = {
            outBase0, outBase0 + outRegion, outBase0 + 2 * outRegion, outBase0 + 3 * outRegion};

        uint32_t const nPrime = (owned < DEPTH - 1u) ? owned : (DEPTH - 1u);
        for (uint32_t k = 0; k < nPrime; ++k) {
            uint64_t const row = static_cast<uint64_t>(aivIdx) + static_cast<uint64_t>(k) * aivNum;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evIn[k]);
            AscendC::DataCopyPad(
                resource.ubBuf.template GetBufferByByte<ElementIn>(inBase[k]), gmIn[row * cols], inCopyParams,
                inPadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evIn[k]);
        }

        for (uint32_t i = 0; i < owned; ++i) {
            uint32_t const cur = i % DEPTH;
            if (i + DEPTH - 1u < owned) {
                uint32_t const far = (i + DEPTH - 1u) % DEPTH;
                uint64_t const nextRow =
                    static_cast<uint64_t>(aivIdx) + static_cast<uint64_t>(i + DEPTH - 1u) * aivNum;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evIn[far]);
                AscendC::DataCopyPad(
                    resource.ubBuf.template GetBufferByByte<ElementIn>(inBase[far]), gmIn[nextRow * cols],
                    inCopyParams, inPadParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evIn[far]);
            }

            uint64_t const row = static_cast<uint64_t>(aivIdx) + static_cast<uint64_t>(i) * aivNum;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evIn[cur]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOut[cur]);

            __ubuf__ ElementCompute* rowAddr =
                (__ubuf__ ElementCompute*)resource.ubBuf.template GetBufferByByte<ElementCompute>(inBase[cur])
                    .GetPhyAddr();
            AscendC::LocalTensor<ElementOut> outUb =
                resource.ubBuf.template GetBufferByByte<ElementOut>(outBase[cur]);
            __ubuf__ ElementOut* outAddr = (__ubuf__ ElementOut*)outUb.GetPhyAddr();
            layerNormRow(rowAddr, gammaAddr, betaAddr, outAddr, nLoops, tailCols, invCols, params.eps);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evIn[cur]);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evOut[cur]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evOut[cur]);
            AscendC::DataCopyPad(gmOut[row * cols], outUb, outCopyParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evOut[cur]);
        }
        for (uint32_t s = 0; s < DEPTH; ++s) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evOutSlot[s]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
#else
        CATLASS_UNUSED(params);
        CATLASS_UNUSED(resource);
#endif
    }
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EXPERIMENTAL_MATMUL_MATMUL_LAYER_NORM_MATMUL_BLOCK_LAYER_NORM_TLA_HPP
