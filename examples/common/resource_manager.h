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

#ifndef EXAMPLES_COMMON_RESOURCE_MANAGER_H
#define EXAMPLES_COMMON_RESOURCE_MANAGER_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <acl/acl.h>

/**
 * @brief Manages an example's ACL lifecycle, stream and tracked allocations.
 *
 * Only allocations made through this manager are tracked. Scope exit attempts
 * stream synchronization, buffer release, stream destruction, device reset and
 * ACL finalization. Cleanup errors are logged without stopping teardown.
 *
 * Only ACL_SUCCESS from aclrtSynchronizeStream guarantees that all tasks in the
 * stream have finished. If synchronization still fails after retry, teardown
 * does not release tracked buffers or destroy the stream, because doing so
 * could race with in-flight work; standalone process exit or the batch
 * driver's deferred reset/finalization reclaims the context instead. Device
 * reset and ACL finalization are still attempted and are deferred by
 * example_driver_shim.h in driver builds.
 *
 * Use one manager at a time on its construction thread and keep its device
 * context current. Registration is process-wide and is not thread-safe;
 * restoring a previous registration does not restore its ACL context.
 * In driver builds, example_driver_shim.h defers reset and finalization.
 */
class CatlassExampleResourceManager {
public:
    /// Return the last registered manager, or nullptr if none is registered.
    static CatlassExampleResourceManager* Instance()
    {
        return current_;
    }

    /**
     * @brief Acquire ACL, the requested device and a stream.
     * @param deviceId ACL device ID to select.
     *
     * ACL errors are logged and may leave a partially initialized object.
     * Exceptions trigger a cleanup attempt before propagation.
     */
    explicit CatlassExampleResourceManager(int32_t deviceId);

    /// Restore the previous registration and attempt cleanup of held resources.
    ~CatlassExampleResourceManager();

    CatlassExampleResourceManager(const CatlassExampleResourceManager&) = delete;
    CatlassExampleResourceManager& operator=(const CatlassExampleResourceManager&) = delete;
    CatlassExampleResourceManager(CatlassExampleResourceManager&&) = delete;
    CatlassExampleResourceManager& operator=(CatlassExampleResourceManager&&) = delete;

    /// Borrow the stored stream handle without transferring ownership.
    aclrtStream stream() const
    {
        return stream_;
    }

    /**
     * @brief Allocate device memory and register it for cleanup.
     * @return The underlying ACL status.
     * @throws std::bad_alloc If reserving the tracking slot fails; no ACL
     * allocation is attempted in that case.
     *
     * Memory returned by this function is owned by this manager and must be
     * released through this manager's aclrtFree() or left to its destructor.
     * Do not pass it to ::aclrtFree(): the manager would still track the
     * address and attempt to release it again.
     */
    aclError aclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy policy);

    /**
     * @brief Allocate pinned host memory and register it for cleanup.
     * @return The underlying ACL status.
     * @throws std::bad_alloc If reserving the tracking slot fails; no ACL
     * allocation is attempted in that case.
     *
     * Memory returned by this function is owned by this manager and must be
     * released through this manager's aclrtFreeHost() or left to its
     * destructor. Do not pass it to ::aclrtFreeHost(): the manager would still
     * track the address and attempt to release it again.
     */
    aclError aclrtMallocHost(void** hostPtr, size_t size);

    /**
     * @brief Free device memory without synchronizing and untrack it on success.
     * @param devPtr ACL device allocation, tracked or untracked; nullptr is a no-op.
     * @return ACL_SUCCESS for nullptr, otherwise the underlying ACL status.
     * @pre All asynchronous uses of the buffer have completed.
     * Tracked allocations remain registered when ACL returns an error.
     */
    aclError aclrtFree(void* devPtr);

    /**
     * @brief Free pinned host memory without synchronizing and untrack it on success.
     * @param hostPtr ACL host allocation, tracked or untracked; nullptr is a no-op.
     * @return ACL_SUCCESS for nullptr, otherwise the underlying ACL status.
     * @pre All asynchronous uses of the buffer have completed.
     * Tracked allocations remain registered when ACL returns an error.
     */
    aclError aclrtFreeHost(void* hostPtr);

private:
    /**
     * @brief Attempt teardown for destruction or constructor rollback.
     * Returned ACL errors are logged. Buffers and the stream are released only
     * after synchronization is confirmed; see the class comment.
     * Exceptions are not caught here and interrupt the remaining cleanup.
     */
    void ReleaseAll();

    /// Synchronize stream_, retrying once; return whether completion was confirmed.
    bool SynchronizeStreamForRelease();

    static CatlassExampleResourceManager* current_;
    CatlassExampleResourceManager* previous_{nullptr};

    bool doneAclInit_{false};
    bool doneAclrtSetDevice_{false};
    bool doneAclrtCreateStream_{false};
    int32_t deviceId_{0};
    aclrtStream stream_{nullptr};
    std::vector<void*> devicePtrList_;
    std::vector<void*> hostPtrList_;
};

#endif // EXAMPLES_COMMON_RESOURCE_MANAGER_H
