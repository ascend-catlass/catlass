/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include <ccelib/internal/debug_tunnel/payload_impl.h>
#include <ccelib/internal/debug_tunnel/tunnel_impl.h>

extern "C" {
[aicore] __attribute__((always_inline)) void _mlir_ciface_init_debug(std::uint64_t state)
{
    __DebugTunnel_Initialize(reinterpret_cast<__gm__ cce::internal::DebugTunnelData*>(state));
}

[aicore] __attribute__((always_inline)) void _mlir_ciface_finish_debug(std::uint64_t state)
{
    __DebugTunnel_Finish(reinterpret_cast<__gm__ cce::internal::DebugTunnelData*>(state));
}
}
