/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it
 * and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the
 * "License").
 * Please refer to the License for details. You may not use this file except in compliance with the
 * License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 *
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_DISPATCH_POLICY_HPP
#define CATLASS_EPILOGUE_DISPATCH_POLICY_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"

namespace Catlass::Epilogue {

// Quantization modes used by the full dequant epilogue.
enum class QuantMode : uint32_t
{
    NONE = 0x0U,
    PERTENSOR_MODE = 0x1U,
    PERCHANNEL_MODE = 0x1U << 1,
    PERTOKEN_MODE = 0x1U << 2,
};

// For AtlasA2, FA Infer RescaleO without div rowsum
struct EpilogueAtlasA2RescaleOWithoutDivSum {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FA Infer OnlineSoftmaxCopySumMax
struct EpilogueAtlasA2OnlineSoftmaxCopySumMax {
    using ArchTag = Arch::AtlasA2;
};

// For Ascend950, FA Infer OnlineSoftmaxCopySumMax
struct EpilogueAscend950OnlineSoftmaxCopySumMax {
    using ArchTag = Arch::Ascend950;
};

// For AtlasA2, FA Unshared Softmax
struct EpilogueAtlasA2FAUnsharedSoftmax {
    using ArchTag = Arch::AtlasA2;
};

// For Ascend950, FA Unshared Softmax
struct EpilogueAscend950FAUnsharedSoftmax {
    using ArchTag = Arch::Ascend950;
};

// For AtlasA2, FA Infer CombineScale
struct EpilogueAtlasA2CombineScale {
    using ArchTag = Arch::AtlasA2;
};

// For Ascend950, FA Infer CombineScale
struct EpilogueAscend950CombineScale {
    using ArchTag = Arch::Ascend950;
};
// For AtlasA2, an element wise epilogue of the form D = C + X, where X is an additional source
struct EpilogueAtlasA2ElemWiseOneSource {
    using ArchTag = Arch::AtlasA2;
    // Number of operands. Including C, X, and D 3 operands
    static constexpr uint32_t OPERANDS_NUM = 3;
};

struct EpilogueAtlasA2ElemWiseNoSource {
    using ArchTag = Arch::AtlasA2;
    // Number of operands. Including C, D 2 operands
    static constexpr uint32_t OPERANDS_NUM = 2;
};

// For AtlasA2, FA Softmax
struct EpilogueAtlasA2FASoftmax {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FA RescaleO
struct EpilogueAtlasA2FARescaleO {
    using ArchTag = Arch::AtlasA2;
};

// For Ascend950, MLA common path
struct EpilogueAscend950MLASoftmax {
    using ArchTag = Arch::Ascend950;
};

struct EpilogueAscend950MLARescaleO {
    using ArchTag = Arch::Ascend950;
};

template <uint32_t COMPUTE_ELE_NUM_>
struct EpilogueAscend950MLAFDRescaleO {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t KV_SPLIT_MAX = 64;
    static constexpr uint32_t HEADS_PROCESS_MAX = 16;
    static constexpr uint32_t COMPUTE_ELE_NUM = COMPUTE_ELE_NUM_;
};

// For AtlasA2, MLA Softmax
struct EpilogueAtlasA2MLASoftmax {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FA Infer online Softmax no mask
struct EpilogueAtlasA2OnlineSoftmax {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FA Infer RescaleO no split row
struct EpilogueAtlasA2RescaleO {
    using ArchTag = Arch::AtlasA2;
};

// For Ascend950, FA Infer online Softmax
template <bool ATTENTION_MASK_FLAG_ = false, bool ENABLE_P_SCALE_ = false>
struct EpilogueAscend950FASoftmax {
    using ArchTag = Arch::Ascend950;
    static constexpr bool ATTENTION_MASK_FLAG = ATTENTION_MASK_FLAG_;
    static constexpr bool ENABLE_P_SCALE = ENABLE_P_SCALE_;
};

// For Ascend950, FA Infer RescaleO
struct EpilogueAscend950FARescaleO {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, XA Shared Infer online Softmax
struct EpilogueAscend950XASharedSoftmax {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, XA unshared KV infer softmax
struct EpilogueAscend950XAUnsharedSoftmax {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, XA Shared Infer RescaleO
struct EpilogueAscend950XASharedRescaleO {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, XA Combine scale
struct EpilogueAscend950XACombineScale {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, HSTU Backward Score
struct EpilogueAscend950HstuBackwardScore {
    using ArchTag = Arch::Ascend950;
    // Ping-pong buffer count for the score UB arena. Keep in sync with
    // static_assert(SCORE_ARENA_COUNT == 2) in hstu_backward.hpp.
    static constexpr uint32_t SCORE_ARENA_COUNT = 2;
};

// For Ascend950, HSTU Backward DQ Finalize
struct EpilogueAscend950HstuBackwardDqFinalize {
    using ArchTag = Arch::Ascend950;
};

// For AtlasA2, MLA RescaleO
struct EpilogueAtlasA2MLARescaleO {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, MLA FD RescaleO
template <uint32_t COMPUTE_ELE_NUM_>
struct EpilogueAtlasA2MLAFDRescaleO {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t KV_SPLIT_MAX = 64;
    static constexpr uint32_t HEADS_PROCESS_MAX = 16;
    static constexpr uint32_t COMPUTE_ELE_NUM = COMPUTE_ELE_NUM_;
};

// For AtlasA2, MLA TP1 Softmax
struct EpilogueAtlasA2MLATP1Softmax {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, MLA TP1 RescaleO
struct EpilogueAtlasA2MLATP1RescaleO {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, AMLA TP1 Softmax
struct EpilogueAtlasA2AMLATP1Softmax {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, AMLA TP1 RescaleO
struct EpilogueAtlasA2AMLATP1RescaleO {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, per token dequant
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequant {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For AtlasA2, per token dequant tla version
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantTla {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For Ascend950, per token dequant
template <uint32_t UB_STAGES_>
struct EpilogueAscend950PerTokenDequantTla {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For Ascend950, FP8 per-token/per-channel dequant (epilogue-based, AIC/AIV pipeline)
template <uint32_t UB_STAGES_>
struct EpilogueAscend950Fp8PerTokenPerChannelDequant {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For Ascend950, perGroup + perBlock dequant
struct BlockEpiloguePertile {
    using ArchTag = Arch::Ascend950;
};

// For AtlasA2, W4A4 epilogue process
struct EpilogueAtlasA2W4A4PerTokenPerChannelDequant {
    using ArchTag = Arch::AtlasA2;
};
////////////////////////////
/// new add
// For AtlasA2, GEMM
struct EpilogueAtlasA2Gemm {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, GEMV
struct EpilogueAtlasA2Gemv {
    using ArchTag = Arch::AtlasA2;
};
///////////////////////////
// For Ascend950, fixpipe-opti
template <uint32_t UB_STAGES_, bool SPLIT_M_>
struct EpilogueAscend950Fixpipe {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr bool SPLIT_M = SPLIT_M_;
};
// For Ascend950, full dequant
template <QuantMode X1_QUANT_MODE_, QuantMode X2_QUANT_MODE_>
struct BlockEpilogueDequant {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3511
    using ArchTag = Arch::Ascend950NX_RZ;
#elif defined(CATLASS_ARCH) && CATLASS_ARCH == 3512
    using ArchTag = Arch::Ascend950NX_ZR;
#else
    using ArchTag = Arch::Ascend950;
#endif
    static constexpr QuantMode x1QuantMode = X1_QUANT_MODE_;
    static constexpr QuantMode x2QuantMode = X2_QUANT_MODE_;
};

// For Ascend950, dual-level quantization + MX format
template <uint32_t UB_STAGES_>
struct EpilogueAscend950DualLevelQuantMx {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3511
    using ArchTag = Arch::Ascend950NX_RZ;
#elif defined(CATLASS_ARCH) && CATLASS_ARCH == 3512
    using ArchTag = Arch::Ascend950NX_ZR;
#else
    using ArchTag = Arch::Ascend950;
#endif
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t OPERANDS_NUM = 8;
};

// For Ascend950, per block quant tla
template <uint32_t UB_STAGES_>
struct EpilogueAscend950PerBlockQuantTla {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3511
    using ArchTag = Arch::Ascend950NX_RZ;
#elif defined(CATLASS_ARCH) && CATLASS_ARCH == 3512
    using ArchTag = Arch::Ascend950NX_ZR;
#else
    using ArchTag = Arch::Ascend950;
#endif
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For Epilogue with Visitor(EVG)
// 模板参数 USE_UB_WORKSPACE_ 控制是否使用 UB 作为 MMAD 的 workspace
// - false: 使用 GM workspace
// - true:  使用 UB workspace
template <bool USE_UB_WORKSPACE_ = false>
struct EpilogueVisitor {
    static constexpr bool USE_UB_WORKSPACE = USE_UB_WORKSPACE_;
};

// For Ascend950, SwiGLU activation + MX quant output
struct BlockEpilogueSwigluMxQuant {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3511
    using ArchTag = Arch::Ascend950NX_RZ;
#elif defined(CATLASS_ARCH) && CATLASS_ARCH == 3512
    using ArchTag = Arch::Ascend950NX_ZR;
#else
    using ArchTag = Arch::Ascend950;
#endif
};

// For Ascend950, finalize routing epilogue (AIV post-processing)
// template <uint32_t UB_STAGES_>
template <uint32_t UB_STAGES_>
struct EpilogueAscend950FinalizeRouting {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For Ascend950, rain_fusion_attention online Softmax
struct EpilogueAtlasA5OnlineSoftmax {
    using ArchTag = Arch::Ascend950;
};

enum class LseMode
{
    NONE = 0,
    LSE_OUT = 1
};

// For Ascend950, rain_fusion_attention RescaleO
template <LseMode LSE_MODE_ = LseMode::NONE>
struct EpilogueAtlasA5RescaleO {
    using ArchTag = Arch::Ascend950;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

// For Ascend950, flash_attention_chunk_prefill softmax
struct EpilogueFAOnlineSoftmax {
    using ArchTag = Arch::Ascend950;
};

// For Ascend950, flash_attention_chunk_prefill rescaleO
struct EpilogueFARescaleO {
    using ArchTag = Arch::Ascend950;
};

template <uint32_t UB_STAGES_>
struct EpilogueAscend950PerTokenPerChannelQuant {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

template <class ArchTag_>
struct EpilogueElemWiseNoSourceFromUBArch {
    using ArchTag = ArchTag_;
    // Number of operands. Including Src, Dst 2 operands
    static constexpr uint32_t OPERANDS_NUM = 2;
    static constexpr uint32_t UB_STAGES = std::is_same_v<ArchTag, Arch::Ascend950> ? 2 : 1;
};
using EpilogueElemWiseNoSourceFromUB = EpilogueElemWiseNoSourceFromUBArch<Arch::Ascend950>;

template <LseMode LSE_MODE_>
struct EpilogueAtlasA2XFAIOnlineSoftmax {
    using ArchTag = Arch::AtlasA2;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

template <LseMode LSE_MODE_>
struct EpilogueAtlasA2OnlineSoftmax_FD {
    using ArchTag = Arch::AtlasA2;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

// For Ascend950, FA Infer online Softmax FD
template <LseMode LSE_MODE_>
struct EpilogueAscend950OnlineSoftmax_FD {
    using ArchTag = Arch::Ascend950;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

template <LseMode LSE_MODE_>
struct EpilogueAtlasA2XFAIRescaleO {
    using ArchTag = Arch::AtlasA2;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

template <LseMode LSE_MODE_>
struct EpilogueAtlasA2RescaleO_FD {
    using ArchTag = Arch::AtlasA2;
    static constexpr LseMode LSE_MODE = LSE_MODE_;
};

// For AtlasA2 Conv2d epilogue with NC1HWC0 layout
struct EpilogueAtlasA2Conv2dElemWise {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t OPERANDS_NUM = 2;
};

// For Ascend950 Conv2d epilogue with NC1HWC0 layout
struct EpilogueAscend950Conv2dElemWise {
    using ArchTag = Arch::Ascend950;
    static constexpr uint32_t OPERANDS_NUM = 2;
};

struct EpilogueSilu {
#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3511
    using ArchTag = Arch::Ascend950NX_RZ;
#elif defined(CATLASS_ARCH) && CATLASS_ARCH == 3512
    using ArchTag = Arch::Ascend950NX_ZR;
#else
    using ArchTag = Arch::Ascend950;
#endif
    static constexpr uint32_t UB_STAGES = 2;
#if defined(CATLASS_ARCH) && (CATLASS_ARCH == 3511 || CATLASS_ARCH == 3512)
    static constexpr uint32_t AIV_CORE_NUM = 1;
#else
    static constexpr uint32_t AIV_CORE_NUM = 2;
#endif
};

// For AtlasA2, FAG Pre
struct EpilogueAtlasA2FAGPre {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FAG Sfmg
template <uint32_t INPUT_LAYOUT_>
struct EpilogueAtlasA2FAGSfmg {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FAG Op
template <uint32_t INPUT_LAYOUT_>
struct EpilogueAtlasA2CustomSabVec {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FAG Post
struct EpilogueAtlasA2FAGPost {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, FAG DeterministicAdd
template <uint32_t INPUT_LAYOUT_>
struct EpilogueAtlasA2FAGDtmAdd {
    using ArchTag = Arch::AtlasA2;
};

struct EpilogueAscend950Mamba2SsdIntra {
    using ArchTag = Arch::Ascend950;
};

struct EpilogueAscend950Mamba2SsdStateOutput {
    using ArchTag = Arch::Ascend950;
};

// STORE_INTERMEDIATE_STATE 控制逐 chunk GM 写回，末块 Fstate 始终输出。
template <bool STORE_INTERMEDIATE_STATE_ = false>
struct EpilogueAscend950Mamba2SsdStateUpdate {
    using ArchTag = Arch::Ascend950;
    static constexpr bool STORE_INTERMEDIATE_STATE = STORE_INTERMEDIATE_STATE_;
};

// D_HAS_HDIM 选择按通道或按 head 的残差系数；HAS_Z 启用 SiLU 门控。
template <bool HAS_D_ = false, bool D_HAS_HDIM_ = false, bool HAS_Z_ = false>
struct EpilogueAscend950Mamba2SsdOutput {
    using ArchTag = Arch::Ascend950;
    static constexpr bool HAS_D = HAS_D_;
    static constexpr bool D_HAS_HDIM = D_HAS_HDIM_;
    static constexpr bool HAS_Z = HAS_Z_;
};

} // namespace Catlass::Epilogue

#endif // CATLASS_EPILOGUE_DISPATCH_POLICY_HPP
