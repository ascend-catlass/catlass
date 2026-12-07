/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTEST_CONV_DGRAD_WORKSPACE_H
#define OPTEST_CONV_DGRAD_WORKSPACE_H
#include <stdexcept>
#include <string>
#include <acl/acl.h>
#include "workspace_alloc.h"
namespace CatlassKernel {
inline void CheckDgradStatus(int status, const char* operation)
{
    if (status != 0)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
}
inline uint8_t* AllocateDgradWorkspace(size_t bytes)
{
    if (bytes == 0)
        return nullptr;
    if (!g_catlassWorkspaceAlloc)
        throw std::runtime_error("Torch workspace allocator is unavailable");
    auto* workspace = g_catlassWorkspaceAlloc(bytes);
    if (!workspace)
        throw std::runtime_error("Torch workspace allocation failed");
    return workspace;
}
inline void ReleaseDgradWorkspace(uint8_t* workspace, size_t bytes)
{
    if (workspace && g_catlassWorkspaceFree) {
        // The Torch bridge allocates on the current NPU stream, which is also
        // passed to the launcher. Its caching allocator preserves same-stream
        // ordering when this tensor is returned to the pool after enqueue.
        g_catlassWorkspaceFree(workspace, bytes);
    }
}
} // namespace CatlassKernel
#endif
