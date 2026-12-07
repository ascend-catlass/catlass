/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_DEVICE_DEVICE_CONV_HPP
#define CATLASS_CONV_DEVICE_DEVICE_CONV_HPP

#include <acl/acl.h>
#include <type_traits>
#include <utility>
#include "catlass/catlass.hpp"
#include "catlass/status.hpp"
#include "catlass/detail/kernel_adapter.hpp"

namespace Catlass::Conv::Device {

/// Detects a kernel-provided workspace validator.  `Arguments` is kernel
/// specific, so the generic device layer can only enforce the buffer checks a
/// kernel exposes.
template <class Kernel, class = void>
struct HasWorkspaceValidator : std::false_type {};

template <class Kernel>
struct HasWorkspaceValidator<
    Kernel, std::void_t<decltype(Kernel::ValidateWorkspace(
                std::declval<typename Kernel::Arguments const&>(), std::declval<uint8_t*>()))>> : std::true_type {};

/// Detects a wgrad-style kernel-provided workspace initializer.  Only kernels
/// that expose LaunchMemSet(Params const&, aclrtStream) run it; every other Conv
/// kernel keeps the original DeviceConv launch path.
template <class Kernel, class = void>
struct HasWorkspaceMemSet : std::false_type {};

template <class Kernel>
struct HasWorkspaceMemSet<
    Kernel, std::void_t<decltype(Kernel::LaunchMemSet(
                std::declval<typename Kernel::Params const&>(), std::declval<aclrtStream>()))>> : std::true_type {};

template <class ConvKernel>
class DeviceConv {
public:
    /// Argument structure: User API
    using Arguments = typename ConvKernel::Arguments;
    /// Argument structure: Kernel API
    using Params = typename ConvKernel::Params;

private:
    /// kernel API parameters object
    Params params_{};

public:
    DeviceConv()
    {}
    ~DeviceConv()
    {}

    /// Access the Params structure
    Params const& params() const
    {
        return params_;
    }

    /// Determines whether the Conv can execute the given problem.
    static Status CanImplement(Arguments const& args)
    {
        if (ConvKernel::CanImplement(args)) {
            return Status::kSuccess;
        } else {
            return Status::kInvalid;
        }
    }

    /// Gets the workspace size
    static size_t GetWorkspaceSize(Arguments const& args)
    {
        size_t workspace_bytes = 0;
        workspace_bytes += ConvKernel::GetWorkspaceSize(args);
        return workspace_bytes;
    }

    /// Initializes Conv state from arguments
    Status Initialize(Arguments const& args, uint8_t* workspace = nullptr, aclrtStream stream = nullptr)
    {
        // The kernel's workspace is part of its contract: when GetWorkspaceSize
        // reports bytes, a caller that allocates nothing would have the kernel
        // write through address zero.  The check is on the host and before the
        // pointer is stored, so a rejected call leaves the state untouched.
        if (GetWorkspaceSize(args) != 0) {
            if (workspace == nullptr) {
                return Status::kInvalid;
            }
            if constexpr (HasWorkspaceValidator<ConvKernel>::value) {
                if (!ConvKernel::ValidateWorkspace(args, workspace)) {
                    return Status::kInvalid;
                }
            }
        }
        // Initialize the Params structure
        params_ = ConvKernel::ToUnderlyingArguments(args, workspace);
        return Status::kSuccess;
    }

    /// Primary run() entry point API that is static allowing users to create and manage their own params.
    /// Supplied params struct must be construct by calling matmul Kernel::to_underlying arguments
    inline Status Run(aclrtStream stream, uint32_t blockDim, uint64_t hardwareSyncAddr)
    {
        if constexpr (HasWorkspaceMemSet<ConvKernel>::value) {
            if (ConvKernel::LaunchMemSet(params_, stream) != ACL_SUCCESS) {
                return Status::kInvalid;
            }
        }
        if (hardwareSyncAddr == 0) {
            Catlass::KernelAdapter<ConvKernel><<<blockDim, dynUBufSize, stream>>>(params_);
        } else {
            Catlass::KernelAdapter<ConvKernel><<<blockDim, dynUBufSize, stream>>>(params_, hardwareSyncAddr);
        }
        return Status::kSuccess;
    }

    /// Runs the kernel using initialized state
    inline Status operator()(aclrtStream stream, uint32_t blockDim)
    {
        return Run(stream, blockDim, 0);
    }

    inline Status operator()(aclrtStream stream, uint32_t blockDim, uint64_t hardwareSyncAddr)
    {
        return Run(stream, blockDim, hardwareSyncAddr);
    }
};
///////////////////////////////////////////////////////////////////////////////////

} // namespace Catlass::Conv::Device
#endif
