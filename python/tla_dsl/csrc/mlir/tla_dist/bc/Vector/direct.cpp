// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "dma_common.h"

#define USE_SIMT
#include "shmem.h"

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) int32_t tla_dist_my_pe()
{
    return aclshmem_my_pe();
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_n_pes()
{
    return aclshmem_n_pes();
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_team_my_pe(int32_t team)
{
    return aclshmem_team_my_pe(team);
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_team_n_pes(int32_t team)
{
    return aclshmem_team_n_pes(team);
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_my_pe()
{
    return simt::aclshmem_my_pe();
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_n_pes()
{
    return simt::aclshmem_n_pes();
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_team_my_pe(int32_t team)
{
    return simt::aclshmem_team_my_pe(team);
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_team_n_pes(int32_t team)
{
    return simt::aclshmem_team_n_pes(team);
}

#if TLA_DIST_ENABLE_RDMA
[aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_rdma_quiet(
    int32_t pe, int32_t qp_idx, memref_t<__ubuf__ uint8_t, 1>* ub, int32_t event)
{
    aclshmemx_roce_qp_quiet(pe, qp_idx, reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), event);
}

#endif

[aicore] __attribute__((always_inline)) void shmem_udma_quiet(int32_t pe, int32_t qp_idx)
{
    aclshmemx_udma_qp_quiet(pe, qp_idx);
}

[aicore] __attribute__((always_inline)) void tla_dist_signal_op(uint64_t addr, int32_t value, int32_t op, int32_t pe)
{
    aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t*>(addr), value, op, pe);
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_signal_wait(uint64_t addr, int32_t cmp, int32_t value)
{
    return aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t*>(addr), cmp, value);
}

#define TLA_DIST_WAIT(NAME, TYPE)                                                                                \
    [aicore] __attribute__((always_inline)) void tla_dist_wait_##NAME(uint64_t addr, TYPE value)                 \
    {                                                                                                            \
        aclshmem_##NAME##_wait(reinterpret_cast<__gm__ TYPE*>(addr), value);                                     \
    }                                                                                                            \
    [aicore] __attribute__((always_inline)) void tla_dist_wait_op_##NAME(uint64_t addr, int32_t cmp, TYPE value) \
    {                                                                                                            \
        aclshmem_##NAME##_wait_until(reinterpret_cast<__gm__ TYPE*>(addr), cmp, value);                          \
    }

ACLSHMEM_P2P_SYNC_TYPE_FUNC(TLA_DIST_WAIT)
#undef TLA_DIST_WAIT

#endif
}
