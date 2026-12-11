/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See the License
 * root for the full text of the License.
 */

#include <acl/acl.h>
#include "catlass_kernel_prebuilt.h"

#define MAMBA_SSD_L CatlassKernel::Mamba2SsdParams::CHUNK_SIZE
#define MAMBA_SSD_D CatlassKernel::Mamba2SsdParams::HEAD_DIM
#define MAMBA_SSD_N CatlassKernel::Mamba2SsdParams::STATE_DIM
#include "mamba_ssd_launch.hpp"

namespace CatlassKernel {

void Ascend950MambaSsd(uint32_t blockNum, aclrtStream stream, const Mamba2SsdParams& params)
{
    Catlass::Gemm::Kernel::Mamba2SsdParams kernelParams;
    kernelParams.x = params.inputAddr[0];
    kernelParams.b = params.inputAddr[1];
    kernelParams.c = params.inputAddr[2];
    kernelParams.delta = params.inputAddr[3];
    kernelParams.cumsumDelta = params.inputAddr[4];
    kernelParams.d = params.inputAddr[5];
    kernelParams.z = params.inputAddr[6];
    kernelParams.initialState = params.inputAddr[7];
    kernelParams.y = params.outputAddr[0];
    kernelParams.fState = params.outputAddr[1];
    kernelParams.intermediateStates = params.storeIntermediate ? params.outputAddr[2] : nullptr;
    kernelParams.batch = params.batch;
    kernelParams.expandedHeads = params.expandedHeads;
    kernelParams.groupCount = params.groupCount;
    kernelParams.chunkCount = params.chunkCount;
    if (params.dataType == ACL_FLOAT16) {
        DispatchMamba2Ssd<half>(
            kernelParams, params.hasD, params.dHasHdim, params.hasZ, params.hasInitial, params.storeIntermediate,
            blockNum, stream);
    } else {
        DispatchMamba2Ssd<bfloat16_t>(
            kernelParams, params.hasD, params.dHasHdim, params.hasZ, params.hasInitial, params.storeIntermediate,
            blockNum, stream);
    }
}

} // namespace CatlassKernel
