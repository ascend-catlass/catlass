/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dgrad_operation.hpp"

namespace Conv3dDgradExample {
// Select a mode and tile sizes here, then recompile this example.
// BEGIN DGRAD STATIC TILING
struct StaticTiling {
#ifdef CATLASS_DGRAD_MODE
    static constexpr DgradExample::Mode MODE = static_cast<DgradExample::Mode>(CATLASS_DGRAD_MODE);
#else
    static constexpr DgradExample::Mode MODE = DgradExample::Mode::Packed;
#endif
#ifdef CATLASS_DGRAD_STRICT_MODE
    static constexpr bool StrictMode = true;
#else
    static constexpr bool StrictMode = false;
#endif
    static_assert(
        MODE == DgradExample::Mode::Gather || MODE == DgradExample::Mode::Packed ||
        MODE == DgradExample::Mode::Pointwise);
    using GatherTile = Catlass::GemmShape<64, 32, 32>; // M rows, N output channels, K reduction.
    using FmapL1 = Catlass::Conv2dFmapL1Shape<8, 32, 4>;
    using FilterL1 = Catlass::Conv2dFilterL1Shape<128, 4>;
    using ConvL0 = Catlass::Conv2dL0Shape<256, 128, 64>;
    using GemmL1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using GemmL0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
};
// END DGRAD STATIC TILING
} // namespace Conv3dDgradExample
using Example = DgradExample::Operation<3, Conv3dDgradExample::StaticTiling>;

#ifdef CATLASS_DGRAD_LIBRARY_ONLY
extern "C" size_t catlass_conv3d_dgrad_workspace(const CatlassKernel::ConvDgradParams& p)
{
    return Example::Query(Example::FromTorch(p)).workspace;
}
extern "C" void catlass_conv3d_dgrad_static_launch(
    const CatlassKernel::ConvDgradParams& p, void* workspace, size_t bytes, aclrtStream stream)
{
    DgradExample::Check(
        Example::Run(
            Example::FromTorch(p), p.dataType == ACL_BF16, p.inputAddr[0], p.inputAddr[1], p.outputAddr[0], workspace,
            bytes, stream),
        "dgrad launch");
}
#else
int main(int argc, const char** argv)
{
    try {
        const auto geometry = Example::Parse(argc, argv);
        const auto problem = DgradExample::MakeProblem(geometry);
        std::cout << "Dgrad path: " << Example::Path(problem) << std::endl;
        return DgradExample::Run(
            geometry, [&]() { return Example::Query(problem); },
            [&](void* dy, void* w, void* dx, void* workspace, size_t bytes, aclrtStream stream) {
                return Example::Run(problem, geometry.bf16, dy, w, dx, workspace, bytes, stream);
            });
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
#endif
