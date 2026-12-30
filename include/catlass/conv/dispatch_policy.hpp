/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_DISPATCH_POLICY_HPP
#define CATLASS_CONV_DISPATCH_POLICY_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"

namespace Catlass::Conv {

/// Order in which an output tile traverses its L1/L0 M and N sub-tiles.
/// Keeping the order in the dispatch policy makes residency a compile-time
/// contract instead of example-side metadata.
enum class ConvIterateOrder : uint8_t
{
    NFirst,
    MFirst,
    Auto,
};

/// Conv3D output-space dataflow selected by host tiling.  This is kept in the
/// dispatch policy because it changes the scheduler and GM-to-L1 descriptor
/// contract, rather than being a branch inside the hot K loop.
enum class Conv3dDataflowMode : uint8_t
{
    Hw,
    M,
};

/// Compile-time residency contract.  Auto keeps the capacity decision in the
/// block parameters and is useful for general tile families; the explicit
/// values let a resident dataflow remove an otherwise ambiguous loop-order
/// decision without introducing shape-specific policies.
enum class Conv3dResidencyPolicy : uint8_t
{
    Auto,
    StreamAB,
    ResidentA,
    ResidentB,
    ResidentAB,
};

/// Resolved residency of the operands used by one runtime tile.
enum class Conv3dL1Residency : uint8_t
{
    StreamAB,
    ResidentA,
    ResidentB,
    ResidentAB,
};

// Block Conv Policies

template <class ArchTag_, bool ASYNC_ = false>
struct ConvBase {
    using ArchTag = ArchTag_;
    static constexpr uint32_t ASYNC = ASYNC_;
};

using ConvAtlasA2 = ConvBase<Arch::AtlasA2, false>;
using ConvAtlasA2Async = ConvBase<Arch::AtlasA2, true>;

template <
    uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, uint32_t L0A_STAGES_, uint32_t L0B_STAGES_, uint32_t L0C_STAGES_,
    bool ENABLE_UNIT_FLAG_>
struct ConvAtlasA2Pingpong : public ConvAtlasA2 {
    static constexpr uint32_t L1A_STAGES = L1A_STAGES_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0A_STAGES = L0A_STAGES_;
    static constexpr uint32_t L0B_STAGES = L0B_STAGES_;
    static constexpr uint32_t L0C_STAGES = L0C_STAGES_;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
};

template <
    class ArchTag_, uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, uint32_t L0A_STAGES_, uint32_t L0B_STAGES_,
    uint32_t L0C_STAGES_, bool ENABLE_UNIT_FLAG_, bool ENABLE_HIGH_PRECISION_ = false>
struct ConvPingpong : public ConvBase<ArchTag_, false> {
    static constexpr uint32_t L1A_STAGES = L1A_STAGES_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0A_STAGES = L0A_STAGES_;
    static constexpr uint32_t L0B_STAGES = L0B_STAGES_;
    static constexpr uint32_t L0C_STAGES = L0C_STAGES_;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool enableHighPrecision = ENABLE_HIGH_PRECISION_;
};

/// Conv3D-specific policy facade.  Stage counts and event topology remain
/// compile-time properties, while tile extents, groups and tails are runtime
/// scheduler parameters.  Deriving from ConvPingpong keeps the common block
/// contract shared with the existing convolution implementation.
template <
    class ArchTag_, Conv3dDataflowMode DATAFLOW_MODE_, Conv3dResidencyPolicy RESIDENCY_POLICY_, uint32_t L1A_STAGES_,
    uint32_t L1B_STAGES_, uint32_t L0A_STAGES_, uint32_t L0B_STAGES_, uint32_t L0C_STAGES_, bool ENABLE_UNIT_FLAG_,
    ConvIterateOrder ITERATE_ORDER_ = ConvIterateOrder::Auto, bool ENABLE_HIGH_PRECISION_ = false>
struct Conv3dDispatchPolicy : public ConvPingpong<
                                  ArchTag_, L1A_STAGES_, L1B_STAGES_, L0A_STAGES_, L0B_STAGES_, L0C_STAGES_,
                                  ENABLE_UNIT_FLAG_, ENABLE_HIGH_PRECISION_> {
    static constexpr ConvIterateOrder ITERATE_ORDER = ITERATE_ORDER_;
    static constexpr Conv3dDataflowMode DATAFLOW_MODE = DATAFLOW_MODE_;
    static constexpr Conv3dResidencyPolicy RESIDENCY_POLICY = RESIDENCY_POLICY_;
};

/// Compile-time dataflow selected by a 2d weight-gradient block.
enum class Conv2dWgradComputeMode : uint8_t
{
    Identity1x1,
    WholeWindow,
};

/// Dispatch policy for the 2d weight-gradient mainloop.  The compute mode and
/// every local-buffer stage count live in one policy so an instance cannot
/// advertise a pipeline configuration that its Block does not execute.
template <
    class ArchTag_, Conv2dWgradComputeMode ComputeMode_, uint32_t L1A_STAGES_, uint32_t L1B_STAGES_,
    uint32_t L0A_STAGES_, uint32_t L0B_STAGES_, uint32_t L0C_STAGES_, bool ENABLE_UNIT_FLAG_,
    bool ENABLE_HIGH_PRECISION_ = false>
struct Conv2dWgradPingpong : public ConvPingpong<
                                 ArchTag_, L1A_STAGES_, L1B_STAGES_, L0A_STAGES_, L0B_STAGES_, L0C_STAGES_,
                                 ENABLE_UNIT_FLAG_, ENABLE_HIGH_PRECISION_> {
    static constexpr Conv2dWgradComputeMode COMPUTE_MODE = ComputeMode_;
};

} // namespace Catlass::Conv

// Component policy values are part of the type. Different assemblies may
// coexist without changing the meaning of an already included Block template.
namespace Catlass::Conv::DgradExecutionPolicy {
enum class BlockFamily
{
    General,
    Packed,
    Direct,
    Wide,
    ChannelTail
};

struct Baseline {
    static constexpr BlockFamily Family = BlockFamily::General;
};
struct ChannelTail {
    static constexpr BlockFamily Family = BlockFamily::ChannelTail;
};
} // namespace Catlass::Conv::DgradExecutionPolicy

#endif // CATLASS_CONV_DISPATCH_POLICY_HPP
