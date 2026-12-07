/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass_kernel_prebuilt.h"
#include "../common/conv_dgrad_workspace.h"
extern "C" size_t catlass_conv3d_dgrad_workspace(const CatlassKernel::ConvDgradParams&);
extern "C" void catlass_conv3d_dgrad_static_launch(const CatlassKernel::ConvDgradParams&, void*, size_t, aclrtStream);
namespace CatlassKernel {
void Ascend950Conv3dDgrad(uint32_t /* blockNum: selected by the static launcher */, aclrtStream stream, const ConvDgradParams& p)
{
    const auto bytes = catlass_conv3d_dgrad_workspace(p);
    auto* workspace = AllocateDgradWorkspace(bytes);
    try {
        catlass_conv3d_dgrad_static_launch(p, workspace, bytes, stream);
    } catch (...) {
        ReleaseDgradWorkspace(workspace, bytes);
        throw;
    }
    ReleaseDgradWorkspace(workspace, bytes);
}
} // namespace CatlassKernel
