/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXAMPLES_COMMON_DGRAD_GEOMETRY_HPP
#define EXAMPLES_COMMON_DGRAD_GEOMETRY_HPP

#include "catlass/conv_coord.hpp"
#include "dgrad_example.hpp"
#ifdef CATLASS_DGRAD_LIBRARY_ONLY
#include "catlass_kernel_prebuilt.h"
#endif

// Shared Host geometry and workspace layout for the rank-parameterized Operation.
namespace DgradExample {
using Problem = Catlass::Conv::DgradProblem;
enum class Mode
{
    Gather,
    Packed,
    Pointwise
};

inline bool FitsVectorGather(const Problem& p)
{
    if (p.groups != 1 || (p.cin + 15) / 16 * 16 > 65535)
        return false;
    for (auto const& a : p.axis)
        if (a.padding != a.paddingAfter)
            return false;
    for (int i = 1; i < 3; ++i) {
        auto const& a = p.axis[i];
        if (a.input > 65535 || a.stride > 63 || a.dilation > 255 || a.padding > 255 || a.kernel > 511)
            return false;
    }
    return p.axis[1].kernel * p.axis[2].kernel * 16 <= 65535;
}

inline bool FitsPointwise(const Problem& p)
{
    if (p.groups != 1 || p.cin % 16 || p.cout % 16)
        return false;
    uint64_t spatial = 1;
    for (auto const& a : p.axis) {
        if (a.kernel != 1 || a.stride != 1 || a.padding || a.paddingAfter)
            return false;
        spatial *= a.input;
    }
    return spatial <= INT32_MAX;
}

struct PackedPlan {
    Catlass::Conv3dParams shape{};
    uint64_t expanded[3]{};
    size_t filterOffset{}, biasOffset{}, bytes{};
    bool expand{};
};

// The same NCDHW view serves 2D with an identity depth axis. No tile search is performed.
inline bool MakePackedPlan(const Problem& p, PackedPlan& plan)
{
    if (p.groups != 1 || p.cin > 65520 || p.cout > 65520)
        return false;
    uint64_t padding[3];
    for (int i = 0; i < 3; ++i) {
        auto const& a = p.axis[i];
        const uint64_t extent = (a.kernel - 1) * a.dilation;
        if (a.padding != a.paddingAfter || a.padding > extent || extent - a.padding > 255)
            return false;
        padding[i] = extent - a.padding;
        const uint64_t remainder = (a.input + a.padding + a.paddingAfter - extent - 1) % a.stride;
        plan.expanded[i] = (a.output - 1) * a.stride + 1 + remainder;
        if (plan.expanded[i] > UINT32_MAX)
            return false;
        plan.expand |= plan.expanded[i] != a.output;
        if (i > 0 && (plan.expanded[i] > 65535 || a.kernel > 511 || a.dilation > 255))
            return false;
    }
    const auto& d = p.axis[0];
    const auto& h = p.axis[1];
    const auto& w = p.axis[2];
    plan.shape = Catlass::Conv3dParams{
        uint32_t(p.batch),
        uint32_t(plan.expanded[0]),
        uint32_t((p.cout + 15) / 16),
        uint32_t(plan.expanded[1]),
        uint32_t(plan.expanded[2]),
        16,
        uint32_t(d.kernel),
        uint32_t(h.kernel),
        uint32_t(w.kernel),
        uint32_t((p.cin + 15) / 16),
        uint32_t(d.input),
        uint32_t(h.input),
        uint32_t(w.input),
        uint32_t((p.cin + 15) / 16),
        uint32_t(p.cin),
        uint32_t(padding[0]),
        uint32_t(padding[1]),
        uint32_t(padding[2]),
        1,
        1,
        1,
        uint32_t(d.dilation),
        uint32_t(h.dilation),
        uint32_t(w.dilation)};
    // Check physical products before computing offsets or narrowing them to instruction fields.
    auto bytes = [](std::initializer_list<uint64_t> dims) -> size_t {
        uint64_t elements = 1;
        for (auto v : dims) {
            if (!v || elements > UINT32_MAX / v)
                return 0;
            elements *= v;
        }
        return (elements * 2 + 511) / 512 * 512;
    };
    plan.filterOffset = bytes({p.batch, (p.cout + 15) / 16 * 16, plan.expanded[0], plan.expanded[1], plan.expanded[2]});
    const auto filterBytes = bytes({(p.cin + 15) / 16 * 16, (p.cout + 15) / 16 * 16, d.kernel, h.kernel, w.kernel});
    if (!plan.filterOffset || !filterBytes || !bytes({p.batch, (p.cin + 15) / 16 * 16, d.input, h.input, w.input}))
        return false;
    plan.biasOffset = plan.filterOffset + filterBytes;
    plan.bytes = plan.biasOffset + ((p.cin + 15) / 16 * 16 * 4 + 511) / 512 * 512;
    return true;
}

#ifdef CATLASS_DGRAD_LIBRARY_ONLY
template <int Dimension>
Problem FromTorch(const CatlassKernel::ConvDgradParams& p)
{
    Problem result;
    result.batch = p.inputShape.at(0);
    result.cin = p.inputShape.at(1);
    result.cout = p.weightShape.at(0);
    result.groups = p.groups;
    if (p.dataType != ACL_FLOAT16 && p.dataType != ACL_BF16)
        throw std::invalid_argument("Unsupported dtype");
    for (int i = 0; i < Dimension; ++i)
        result.axis[3 - Dimension + i] = {uint64_t(p.inputShape.at(2 + i)),  uint64_t(p.gradOutputShape.at(2 + i)),
                                          uint64_t(p.weightShape.at(2 + i)), uint64_t(p.stride.at(i)),
                                          uint64_t(p.dilation.at(i)),        uint64_t(p.padding.at(2 * i)),
                                          uint64_t(p.padding.at(2 * i + 1))};
    return result;
}
#endif
} // namespace DgradExample
#endif
