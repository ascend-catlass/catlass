#ifndef OPTEST_GROUP_GEMM_H
#define OPTEST_GROUP_GEMM_H

#include <torch/torch.h>
#include <tiling/platform/platform_ascendc.h>

#include "catlass_kernel_jit.h"
#include "common/run_npu_func.h"
#include "torch_utils.h"
#include "type_utils.hpp"

namespace CatlassKernelWrapper {

using GroupGemmKernelFn = void (*)(const uint32_t, aclrtStream, const CatlassKernel::TParams&, const CatlassKernel::GroupGemmParams&);

template <GroupGemmKernelFn KernelFunc>
struct GroupGemmLike {
    using OutputType = at::Tensor;
    static OutputType Run(const at::Tensor& a, const at::Tensor& b, const at::Tensor& x,
        const at::Tensor& alpha, const at::Tensor& beta, const std::vector<int64_t>& shapes)
    {
        TORCH_CHECK(!shapes.empty() && shapes.size() % 3 == 0 && shapes.size() <= 32 * 3,
            "Expected 1..32 (m, n, k) triples");
        const int64_t groups = shapes.size() / 3;
        TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1 &&
            a.device().index() == c10_npu::getCurrentNPUStream().device_index(), "Expected current NPU");
        CatlassKernel::GroupGemmParams params;
        for (const auto* tensor : {&a, &b, &x, &alpha, &beta}) {
            TORCH_CHECK(tensor->device() == a.device() && tensor->is_contiguous() && tensor->dim() == 1,
                "Expected flat contiguous tensors on the same NPU");
            params.inputAddr.push_back(static_cast<uint8_t*>(tensor->data_ptr()));
        }
        TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf && x.scalar_type() == at::kHalf,
            "A, B and X must be float16");
        TORCH_CHECK(alpha.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
            alpha.numel() == groups && beta.numel() == groups, "Expected one float32 alpha and beta per group");
        int64_t left = a.numel(), right = b.numel(), residual = x.numel();
        for (int64_t i = 0; i < groups; ++i) {
            const auto m = shapes[3 * i], n = shapes[3 * i + 1], k = shapes[3 * i + 2];
            TORCH_CHECK(m > 0 && n > 0 && k > 0 && m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX &&
                m % 128 == 0 && n % 256 == 0 && k % 256 == 0, "Invalid aligned shape for group ", i);
            TORCH_CHECK(m * k <= left && k * n <= right && m * n <= residual, "Short buffer for group ", i);
            left -= m * k;
            right -= k * n;
            residual -= m * n;
        }
        TORCH_CHECK(left == 0 && right == 0 && residual == 0, "Packed buffer size mismatch");
        params.batch = groups;
        params.shapes = shapes;
        CatlassKernel::TParams tParams;
        for (const auto* key : {"A", "B", "C"}) {
            tParams.element[key] = TorchDtypeToAclDtype(at::kHalf);
        }
        auto output = GetOutputTensor({x.numel()}, at::kHalf);
        params.outputAddr = {static_cast<uint8_t*>(output.data_ptr())};
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        auto cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        RUN_NPU_FUNC(KernelFunc, cores, stream, tParams, params);
        return output;
    }
};

} // namespace CatlassKernelWrapper
#endif
