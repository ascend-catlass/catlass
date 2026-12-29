// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include <cstddef>
#include <cstdint>

enum MsprofCommandHandleType
{
    PROF_COMMANDHANDLE_TYPE_INIT = 0,
    PROF_COMMANDHANDLE_TYPE_START,
    PROF_COMMANDHANDLE_TYPE_STOP,
    PROF_COMMANDHANDLE_TYPE_FINALIZE,
    PROF_COMMANDHANDLE_TYPE_MODEL_SUBSCRIBE,
    PROF_COMMANDHANDLE_TYPE_MODEL_UNSUBSCRIBE,
    PROF_COMMANDHANDLE_TYPE_MAX,
};

enum MsprofGeTaskType
{
    MSPROF_GE_TASK_TYPE_AI_CORE = 0,
    MSPROF_GE_TASK_TYPE_AI_CPU,
    MSPROF_GE_TASK_TYPE_AIV,
    MSPROF_GE_TASK_TYPE_MIX_AIC,
    MSPROF_GE_TASK_TYPE_MIX_AIV,
    MSPROF_GE_TASK_TYPE_FFTS_PLUS,
    MSPROF_GE_TASK_TYPE_DSA,
    MSPROF_GE_TASK_TYPE_DVPP,
    MSPROF_GE_TASK_TYPE_HCCL,
    MSPROF_GE_TASK_TYPE_FUSION,
    MSPROF_GE_TASK_TYPE_INVALID,
};

enum MsprofGeTensorType
{
    MSPROF_GE_TENSOR_TYPE_INPUT = 0,
    MSPROF_GE_TENSOR_TYPE_OUTPUT,
};

enum ProfCtrlType
{
    PROF_CTRL_INVALID = 0,
    PROF_CTRL_SWITCH,
    PROF_CTRL_REPORTER,
    PROF_CTRL_STEPINFO,
    PROF_CTRL_BUTT,
};

constexpr uint32_t MSPROF_REPORT_DATA_MAGIC_NUM = 0x5A5A;
constexpr uint32_t MSPROF_REPORT_NODE_LEVEL = 10000;
constexpr uint32_t MSPROF_REPORT_NODE_BASIC_INFO_TYPE = 0;
constexpr uint32_t MSPROF_REPORT_NODE_TENSOR_INFO_TYPE = 1;
constexpr uint32_t MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE = 4;
constexpr uint32_t MSPROF_REPORT_NODE_LAUNCH_TYPE = 5;
constexpr uint32_t MSPROF_COMPACT_INFO_DATA_LENGTH = 40;

constexpr uint32_t MSPROF_GE_TENSOR_DATA_SHAPE_LEN = 8;
constexpr uint32_t MSPROF_GE_TENSOR_DATA_NUM = 5;
constexpr uint32_t MSPROF_CTX_ID_MAX_NUM = 55;
constexpr uint32_t MSPROF_ADDTIONAL_INFO_DATA_LENGTH = 232;
constexpr uint32_t PATH_LEN_MAX = 1023;
constexpr uint32_t PARAM_LEN_MAX = 4095;

using ProfCommandHandle = int32_t (*)(uint32_t, void*, uint32_t);

struct MsprofCommandHandleParams {
    uint32_t pathLen;
    uint32_t storageLimit;
    uint32_t profDataLen;
    char path[PATH_LEN_MAX + 1];
    char profData[PARAM_LEN_MAX + 1];
};

struct MsprofCommandHandle {
    uint64_t profSwitch;
    uint64_t profSwitchHi;
    uint32_t devNums;
    uint32_t devIdList[64];
    uint32_t modelId;
    uint32_t type;
    uint32_t cacheFlag;
    MsprofCommandHandleParams params;
};

struct MsprofApi {
    uint16_t magicNumber;
    uint16_t level;
    uint32_t type;
    uint32_t threadId;
    uint32_t reserve;
    uint64_t beginTime;
    uint64_t endTime;
    uint64_t itemId;
};

#pragma pack(push, 1)
struct MsprofNodeBasicInfo {
    uint64_t opName;
    uint32_t taskType;
    uint64_t opType;
    uint32_t blockDim;
    uint32_t opFlag;
};

struct MsrofTensorData {
    uint32_t tensorType;
    uint32_t format;
    uint32_t dataType;
    uint32_t shape[MSPROF_GE_TENSOR_DATA_SHAPE_LEN];
};

struct MsprofTensorInfo {
    uint64_t opName;
    uint32_t tensorNum;
    MsrofTensorData tensorData[MSPROF_GE_TENSOR_DATA_NUM];
};

struct MsprofContextIdInfo {
    uint64_t opName;
    uint32_t ctxIdNum;
    uint32_t ctxIds[MSPROF_CTX_ID_MAX_NUM];
};
#pragma pack(pop)

struct MsprofCompactInfo {
    uint16_t magicNumber;
    uint16_t level;
    uint32_t type;
    uint32_t threadId;
    uint32_t dataLen;
    uint64_t timeStamp;
    union {
        uint8_t info[MSPROF_COMPACT_INFO_DATA_LENGTH];
        MsprofNodeBasicInfo nodeBasicInfo;
    } data;
};

struct MsprofAdditionalInfo {
    uint16_t magicNumber;
    uint16_t level;
    uint32_t type;
    uint32_t threadId;
    uint32_t dataLen;
    uint64_t timeStamp;
    uint8_t data[MSPROF_ADDTIONAL_INFO_DATA_LENGTH];
};

struct ProfApi {
    using RegisterCallback = int32_t (*)(uint32_t, ProfCommandHandle);
    using SysCycleTime = uint64_t (*)();
    using GetHashId = uint64_t (*)(const char*, size_t);
    using ReportApi = int32_t (*)(uint32_t, const MsprofApi*);
    using ReportCompactInfo = int32_t (*)(uint32_t, const void*, uint32_t);
    using ReportAdditionalInfo = int32_t (*)(uint32_t, const void*, uint32_t);

    RegisterCallback registerCallback;
    RegisterCallback unregisterCallback;
    SysCycleTime sysCycleTime;
    GetHashId getHashId;
    ReportApi reportApi;
    ReportCompactInfo reportCompactInfo;
    ReportAdditionalInfo reportAdditionalInfo;
};
