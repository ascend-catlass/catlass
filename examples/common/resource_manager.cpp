/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "resource_manager.h"

#include <algorithm>
#include <cstdio>

namespace {
constexpr uint32_t STREAM_SYNC_ATTEMPTS = 2;

void LogAclError(const char* file, int line, aclError status)
{
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "%s:%d aclError:%d\n", file, line, status);
    }
}
} // namespace

CatlassExampleResourceManager* CatlassExampleResourceManager::current_ = nullptr;

CatlassExampleResourceManager::CatlassExampleResourceManager(int32_t deviceId) : deviceId_(deviceId)
{
    // A failed constructor has no destructor; roll back explicitly.
    try {
        aclError status = aclInit(nullptr);
        doneAclInit_ = (status == ACL_SUCCESS);
        LogAclError(__FILE__, __LINE__, status);

        status = aclrtSetDevice(deviceId_);
        doneAclrtSetDevice_ = (status == ACL_SUCCESS);
        LogAclError(__FILE__, __LINE__, status);

        if (doneAclrtSetDevice_) {
            status = aclrtCreateStream(&stream_);
            doneAclrtCreateStream_ = (status == ACL_SUCCESS);
            LogAclError(__FILE__, __LINE__, status);
        }
    } catch (...) {
        ReleaseAll();
        throw;
    }

    previous_ = current_;
    current_ = this;
}

CatlassExampleResourceManager::~CatlassExampleResourceManager()
{
    current_ = previous_;
    ReleaseAll();
}

bool CatlassExampleResourceManager::SynchronizeStreamForRelease()
{
    if (!doneAclrtCreateStream_ || stream_ == nullptr) {
        return true;
    }
    aclError lastStatus = ACL_SUCCESS;
    for (uint32_t attempt = 0; attempt < STREAM_SYNC_ATTEMPTS; ++attempt) {
        lastStatus = aclrtSynchronizeStream(stream_);
        if (lastStatus == ACL_SUCCESS) {
            return true;
        }
    }
    // CANN only guarantees that all queued work has completed on ACL_SUCCESS;
    // timeout, abort and other error statuses leave completion unconfirmed.
    LogAclError(__FILE__, __LINE__, lastStatus);
    return false;
}

void CatlassExampleResourceManager::ReleaseAll()
{
    // Queued work may still reference the tracked buffers.
    bool streamSynchronized = SynchronizeStreamForRelease();
    if (streamSynchronized) {
        // Global frees avoid mutating the lists during iteration.
        for (void* ptr : devicePtrList_) {
            LogAclError(__FILE__, __LINE__, ::aclrtFree(ptr));
        }
        devicePtrList_.clear();
        for (void* ptr : hostPtrList_) {
            LogAclError(__FILE__, __LINE__, ::aclrtFreeHost(ptr));
        }
        hostPtrList_.clear();
        if (doneAclrtCreateStream_ && stream_ != nullptr) {
            LogAclError(__FILE__, __LINE__, aclrtDestroyStream(stream_));
            stream_ = nullptr;
            doneAclrtCreateStream_ = false;
        }
    }
    // If completion is unconfirmed, buffers and the stream stay allocated to
    // avoid racing in-flight work. Standalone process exit or the batch
    // driver's deferred reset/finalization reclaims them; in driver builds
    // these two calls are redirected to that deferred teardown.
    if (doneAclrtSetDevice_) {
        LogAclError(__FILE__, __LINE__, aclrtResetDevice(deviceId_));
        doneAclrtSetDevice_ = false;
    }
    if (doneAclInit_) {
        LogAclError(__FILE__, __LINE__, aclFinalize());
        doneAclInit_ = false;
    }
}

aclError CatlassExampleResourceManager::aclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy policy)
{
    // Reserve the tracking slot before allocating so a std::bad_alloc cannot
    // leave an allocated buffer untracked.
    devicePtrList_.push_back(nullptr);
    aclError status = ::aclrtMalloc(devPtr, size, policy);
    if (status == ACL_SUCCESS && devPtr != nullptr && *devPtr != nullptr) {
        devicePtrList_.back() = *devPtr;
    } else {
        devicePtrList_.pop_back();
    }
    return status;
}

aclError CatlassExampleResourceManager::aclrtMallocHost(void** hostPtr, size_t size)
{
    hostPtrList_.push_back(nullptr);
    aclError status = ::aclrtMallocHost(hostPtr, size);
    if (status == ACL_SUCCESS && hostPtr != nullptr && *hostPtr != nullptr) {
        hostPtrList_.back() = *hostPtr;
    } else {
        hostPtrList_.pop_back();
    }
    return status;
}

aclError CatlassExampleResourceManager::aclrtFree(void* devPtr)
{
    if (devPtr == nullptr) {
        return ACL_SUCCESS;
    }
    aclError status = ::aclrtFree(devPtr);
    if (status == ACL_SUCCESS) {
        auto it = std::find(devicePtrList_.begin(), devicePtrList_.end(), devPtr);
        if (it != devicePtrList_.end()) {
            devicePtrList_.erase(it);
        }
    }
    return status;
}

aclError CatlassExampleResourceManager::aclrtFreeHost(void* hostPtr)
{
    if (hostPtr == nullptr) {
        return ACL_SUCCESS;
    }
    aclError status = ::aclrtFreeHost(hostPtr);
    if (status == ACL_SUCCESS) {
        auto it = std::find(hostPtrList_.begin(), hostPtrList_.end(), hostPtr);
        if (it != hostPtrList_.end()) {
            hostPtrList_.erase(it);
        }
    }
    return status;
}
