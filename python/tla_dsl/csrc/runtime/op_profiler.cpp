// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "acl_stub.h"
#include "msprof_stub.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include <sys/syscall.h>
#include <unistd.h>

namespace py = pybind11;

namespace catlass::runtime {
namespace {

std::atomic<unsigned> profileL0{0};
std::atomic<unsigned> profileL1{0};

constexpr uint32_t kProfilerModuleId = 0;

using TensorMetadata = std::tuple<int, int32_t, std::vector<int64_t>, std::string>;

uint32_t tensorFormat(const std::string& layout)
{
    if (layout == "zZMxScale" || layout == "nNMxScale")
        return ACL_FORMAT_FRACTAL_NZ_C0_2;
    if (layout == "zN" || layout == "zNUnAlign" || layout == "L0Clayout")
        return ACL_FORMAT_FRACTAL_NZ;
    if (layout == "nZ")
        return ACL_FORMAT_FRACTAL_Z;
    return ACL_FORMAT_ND;
}

bool profileL0Active()
{
    return profileL0.load(std::memory_order_relaxed) != 0;
}

bool profileL1Active()
{
    return profileL1.load(std::memory_order_relaxed) != 0;
}

int profileLevel()
{
    if (profileL1Active())
        return 1;
    if (profileL0Active())
        return 0;
    return -1;
}

inline bool profilingActive()
{
    return profileL0Active() || profileL1Active();
}

int32_t profileControl(uint32_t type, void* data, uint32_t len)
{
    if (!data || !len)
        return 1;
    if (type != static_cast<unsigned>(PROF_CTRL_SWITCH))
        return 0;
    auto* command = static_cast<MsprofCommandHandle*>(data);
    if (!command || command->type >= PROF_COMMANDHANDLE_TYPE_MAX)
        return 1;
    if (command->type == PROF_COMMANDHANDLE_TYPE_START) {
        const bool l0 = (command->profSwitch & 0x800ULL) != 0;
        const bool l1 = (command->profSwitch & 2ULL) != 0;
        profileL0.store(l0 ? 1U : 0U, std::memory_order_relaxed);
        profileL1.store(l1 ? 1U : 0U, std::memory_order_relaxed);
    } else if (command->type == PROF_COMMANDHANDLE_TYPE_STOP || command->type == PROF_COMMANDHANDLE_TYPE_FINALIZE) {
        profileL0.store(0, std::memory_order_relaxed);
        profileL1.store(0, std::memory_order_relaxed);
    }
    return 0;
}

inline uint32_t profileTaskType(uint32_t type)
{
    switch (type) {
        case 1:
            return MSPROF_GE_TASK_TYPE_AIV;
        case 2:
            return MSPROF_GE_TASK_TYPE_AI_CORE;
        case 3:
            return MSPROF_GE_TASK_TYPE_MIX_AIC;
        default:
            return MSPROF_GE_TASK_TYPE_AI_CORE;
    }
}

class RuntimeLoader {
public:
    static const ProfApi* get()
    {
        // Keep libprofapi loaded while other components finish process teardown.
        static const RuntimeLoader loader;
        return loader.loaded_ ? &loader.api_ : nullptr;
    }

    RuntimeLoader(const RuntimeLoader&) = delete;
    RuntimeLoader& operator=(const RuntimeLoader&) = delete;

private:
    RuntimeLoader()
    {
        constexpr int flags = RTLD_LAZY | RTLD_LOCAL;
        const char* home = std::getenv("ASCEND_HOME_PATH");
        const std::string libPath = home && *home ? std::string(home) + "/lib64/" : "";
        const std::string soPath = libPath + "libprofapi.so";
        handle_ = dlopen(soPath.c_str(), flags);
        if (!handle_)
            return;

        api_.registerCallback = symbol<decltype(api_.registerCallback)>("MsprofRegisterCallback");
        api_.unregisterCallback = symbol<decltype(api_.unregisterCallback)>("MsprofUnRegisterCallback");
        api_.sysCycleTime = symbol<decltype(api_.sysCycleTime)>("MsprofSysCycleTime");
        api_.getHashId = symbol<decltype(api_.getHashId)>("MsprofGetHashId");
        api_.reportApi = symbol<decltype(api_.reportApi)>("MsprofReportApi");
        api_.reportCompactInfo = symbol<decltype(api_.reportCompactInfo)>("MsprofReportCompactInfo");
        api_.reportAdditionalInfo = symbol<decltype(api_.reportAdditionalInfo)>("MsprofReportAdditionalInfo");
        loaded_ = api_.registerCallback && api_.sysCycleTime && api_.getHashId && api_.reportApi &&
                  api_.reportCompactInfo && api_.reportAdditionalInfo;
        if (!loaded_) {
            dlclose(handle_);
            handle_ = nullptr;
        }
    }

    template <typename T>
    inline T symbol(const char* name) const
    {
        return reinterpret_cast<T>(dlsym(handle_, name));
    }

    void* handle_ = nullptr;
    ProfApi api_{};
    bool loaded_ = false;
};

class CallbackRegistration {
public:
    CallbackRegistration() = default;

    ~CallbackRegistration()
    {
        if (registered_ && api_ && api_->unregisterCallback)
            (void)api_->unregisterCallback(kProfilerModuleId, profileControl);
    }

    CallbackRegistration(const CallbackRegistration&) = delete;
    CallbackRegistration& operator=(const CallbackRegistration&) = delete;

    bool registerProfilerCallback()
    {
        std::call_once(once_, [this] {
            api_ = RuntimeLoader::get();
            if (api_)
                registered_ = api_->registerCallback(kProfilerModuleId, profileControl) == 0;
        });
        return registered_;
    }

private:
    std::once_flag once_;
    const ProfApi* api_ = nullptr;
    bool registered_ = false;
};

bool initializeOpProfiler()
{
    (void)RuntimeLoader::get();
    static CallbackRegistration registration;
    return registration.registerProfilerCallback();
}

uint64_t profilerTime()
{
    const auto* api = RuntimeLoader::get();
    return api && profilingActive() ? api->sysCycleTime() : 0;
}

void reportProfile(
    uint32_t taskType, uint32_t blockDim, const std::string& kernelName, uint64_t begin, uint64_t end,
    const std::vector<TensorMetadata>& tensorMetadata)
{
    const auto* api = RuntimeLoader::get();
    if (!api || !profilingActive())
        return;
    const uint64_t hash = api->getHashId(kernelName.c_str(), kernelName.size());
    const uint32_t thread = static_cast<uint32_t>(syscall(SYS_gettid));

    MsprofApi launch{};
    launch.level = MSPROF_REPORT_NODE_LEVEL;
    launch.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
    launch.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
    launch.threadId = thread;
    launch.beginTime = begin;
    launch.endTime = end;
    launch.itemId = hash;
    (void)api->reportApi(0, &launch);

    if (!profileL1Active())
        return;

    MsprofCompactInfo node{};
    node.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
    node.level = MSPROF_REPORT_NODE_LEVEL;
    node.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
    node.threadId = thread;
    node.dataLen = sizeof(MsprofNodeBasicInfo);
    node.timeStamp = end;
    node.data.nodeBasicInfo.opName = hash;
    node.data.nodeBasicInfo.opType = hash;
    node.data.nodeBasicInfo.taskType = profileTaskType(taskType);
    node.data.nodeBasicInfo.blockDim = blockDim;
    node.data.nodeBasicInfo.opFlag = 0;
    (void)api->reportCompactInfo(0, &node, sizeof(node));

    if (taskType == 3) {
        MsprofAdditionalInfo info{};
        info.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
        info.level = MSPROF_REPORT_NODE_LEVEL;
        info.type = MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE;
        info.threadId = thread;
        info.dataLen = sizeof(MsprofContextIdInfo);
        info.timeStamp = end;
        MsprofContextIdInfo context{};
        context.opName = hash;
        context.ctxIdNum = 1;
        context.ctxIds[0] = 0;
        std::memcpy(info.data, &context, std::min(sizeof(context), size_t(MSPROF_ADDTIONAL_INFO_DATA_LENGTH)));
        (void)api->reportAdditionalInfo(0, &info, sizeof(info));
    }

    struct ProfileTensorEntry {
        uint32_t tensorType;
        uint32_t dtype;
        uint32_t format;
        const std::vector<int64_t>& shape;
    };
    std::vector<ProfileTensorEntry> entries;
    entries.reserve(tensorMetadata.size() * 2);
    for (const auto& [direction, dtype, shape, layout] : tensorMetadata) {
        if (dtype == ACL_DT_UNDEFINED || shape.empty())
            continue;
        const auto format = tensorFormat(layout);
        if (direction == 0 || direction == 2)
            entries.push_back({MSPROF_GE_TENSOR_TYPE_INPUT, static_cast<uint32_t>(dtype), format, shape});
        if (direction == 1 || direction == 2)
            entries.push_back({MSPROF_GE_TENSOR_TYPE_OUTPUT, static_cast<uint32_t>(dtype), format, shape});
    }

    size_t index = 0;
    while (index < entries.size()) {
        MsprofAdditionalInfo info{};
        info.magicNumber = MSPROF_REPORT_DATA_MAGIC_NUM;
        info.level = MSPROF_REPORT_NODE_LEVEL;
        info.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;
        info.threadId = thread;
        info.dataLen = sizeof(MsprofTensorInfo);
        info.timeStamp = end;
        auto* data = reinterpret_cast<MsprofTensorInfo*>(info.data);
        data->opName = hash;
        data->tensorNum = 0;
        while (index < entries.size() && data->tensorNum < MSPROF_GE_TENSOR_DATA_NUM) {
            const auto& entry = entries[index++];
            auto& tensorData = data->tensorData[data->tensorNum++];
            tensorData.tensorType = entry.tensorType;
            tensorData.format = entry.format;
            tensorData.dataType = entry.dtype;
            for (size_t dim = 0; dim < entry.shape.size() && dim < MSPROF_GE_TENSOR_DATA_SHAPE_LEN; ++dim)
                tensorData.shape[dim] = static_cast<uint32_t>(entry.shape[dim]);
        }
        if (data->tensorNum > 0)
            (void)api->reportAdditionalInfo(0, &info, sizeof(info));
    }
}

} // namespace

PYBIND11_MODULE(_tla_op_profiling, m)
{
    m.def("initialize_op_profiler", &initializeOpProfiler);
    m.def("profile_level", &profileLevel);
    m.def("profiler_time", &profilerTime);
    m.def(
        "report_profile", &reportProfile, py::arg("task_type"), py::arg("block_dim"), py::arg("kernel_name"),
        py::arg("begin"), py::arg("end"), py::arg("tensors"));
}

} // namespace catlass::runtime
