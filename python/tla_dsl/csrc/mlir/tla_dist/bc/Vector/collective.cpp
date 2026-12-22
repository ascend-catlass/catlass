// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "shmem.h"

// The mixed helper template selects MIX header implementations without running
// ccec's mixed-kernel transformation on these plain C ABI exports.
// Fail rather than silently compile SHMEM's software core barrier.
#if defined(TLA_DIST_REQUIRE_MIX_SYNC) && !defined(__CCE_AICORE_ENABLE_MIX__)
#error "MIX SHMEM bitcode requires __CCE_AICORE_ENABLE_MIX__ for hardware synchronization"
#endif

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) void tla_dist_auto_sync(int32_t team)
{
    aclshmem_sync(team);
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_sync_all()
{
    aclshmem_sync_all();
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_barrier(int32_t team)
{
    aclshmem_barrier(team);
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_barrier_all()
{
    aclshmem_barrier_all();
}

[aicore] __attribute__((always_inline)) void tla_dist_mte_sync(int32_t team)
{
    aclshmemx_sync_vec(team);
}

[aicore] __attribute__((always_inline)) void tla_dist_mte_sync_all()
{
    aclshmemx_sync_vec_all();
}

#if TLA_DIST_ENABLE_RDMA
[aicore] __attribute__((always_inline)) static aclshmemx_team_t* lookupRdmaTeam(int32_t team)
{
    if (team == ACLSHMEM_TEAM_INVALID)
        return nullptr;
    if (team >= 0 && team < ACLSHMEM_MAX_TEAMS) {
        auto* entry = aclshmemi_get_state()->team_pools[team];
        if (entry != nullptr)
            return entry;
    }
    ACLSHMEM_DEBUG_FUNC(aclshmemi_kernel_abort, "Invalid or unallocated RDMA team handle: %d\n", team);
    trap();
    return nullptr;
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_sync(int32_t team)
{
    if (auto* entry = lookupRdmaTeam(team))
        aclshmemx_roce_team_sync(entry);
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_sync_all()
{
    aclshmemx_roce_sync_all();
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_barrier(int32_t team)
{
    if (auto* entry = lookupRdmaTeam(team))
        aclshmemx_roce_barrier(entry);
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_barrier_all()
{
    aclshmemx_roce_barrier_all();
}

#endif
#endif
}
