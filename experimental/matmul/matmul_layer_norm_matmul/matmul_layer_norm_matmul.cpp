/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

#include "kernel/matmul_layer_norm_matmul_tla.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "golden.hpp"
#include "helper.hpp"

using namespace Catlass;
using namespace tla;

using ElementInput = half;   // A0, B0, B1
/// C0 has no file-scope type: Run<> takes it as the compile-time flag HALF_C0 and the top level
/// picks the instantiation from m0. eps and every LayerNorm statistic stay fp32 on both arms.
using ElementParam = float;  // gamma, beta; eps and the LayerNorm statistics stay fp32 too
using ElementOutput = half;  // C0_norm for the second Matmul, and C1

/// Timing repeats and the LayerNorm epsilon are fixed by the sample; they are not tuning knobs.
constexpr uint32_t kRepeat = 20;
constexpr ElementParam kEps = 1e-6f;

/// Shape (m0, n0, k0) and the device id come from the shared GemmOptions; `m1` is the width of the
/// second Matmul and `check` selects the host golden. The sample runs one fixed tiling and a fixed
/// repeat count, so the tile/step/split options of the tuning sweep are not part of this interface.
struct Options : public GemmOptions {
    uint32_t m1{128};
    uint32_t check{1};

    int Parse(int argc, const char** argv)
    {
        if (argc < 5 || argc > 7) {
            std::cerr << "matmul_layer_norm_matmul m0 k0 n0 m1 [device_id] [check]" << std::endl;
            std::cerr << "  check: 0 skips the host golden, i.e. latency only" << std::endl;
            return -1;
        }
        problemShape.m() = static_cast<uint32_t>(std::atoi(argv[1]));
        problemShape.k() = static_cast<uint32_t>(std::atoi(argv[2]));
        problemShape.n() = static_cast<uint32_t>(std::atoi(argv[3]));
        m1 = static_cast<uint32_t>(std::atoi(argv[4]));
        if (argc > 5) {
            deviceId = std::atoi(argv[5]);
        }
        if (argc > 6) {
            check = static_cast<uint32_t>(std::atoi(argv[6]));
        }
        if (problemShape.m() == 0u || problemShape.n() == 0u || problemShape.k() == 0u || m1 == 0u) {
            std::cerr << "empty shape: m0=" << problemShape.m() << " k0=" << problemShape.k()
                      << " n0=" << problemShape.n() << " m1=" << m1 << std::endl;
            return -1;
        }
        return 0;
    }
};

/// LayerNorm over the rows of dataC0 (in place). roundToHalf mirrors the kernel, which casts the
/// normalized row to the second Matmul input type before writing it back.
template <class T>
static void ApplyLayerNorm(
    std::vector<T>& dataC0, uint32_t rows, uint32_t cols, const std::vector<ElementParam>& gamma,
    const std::vector<ElementParam>& beta, T eps, bool roundToHalf)
{
    for (uint32_t row = 0; row < rows; ++row) {
        T* c = dataC0.data() + static_cast<size_t>(row) * cols;
        T sum = 0;
        T sumSq = 0;
        for (uint32_t col = 0; col < cols; ++col) {
            sum += c[col];
            sumSq += c[col] * c[col];
        }
        T mu = sum / static_cast<T>(cols);
        T stdInv = static_cast<T>(1.0) / std::sqrt(sumSq / static_cast<T>(cols) - mu * mu + eps);
        for (uint32_t col = 0; col < cols; ++col) {
            T v = (c[col] - mu) * stdInv * static_cast<T>(gamma[col]) + static_cast<T>(beta[col]);
            if (roundToHalf) {
                v = static_cast<T>(static_cast<ElementOutput>(v));
            }
            c[col] = v;
        }
    }
}

/// C1 = LayerNorm(A0 * B0) * B1, in T precision. The fp32 path mirrors the kernel numerics
/// (C0 in the roundC0Half precision, fp32 statistics, fp16 C0norm); the wider path keeps full
/// precision instead.
template <class T>
static std::vector<T> Golden(
    const GemmCoord& shape0, const GemmCoord& shape1, const std::vector<ElementInput>& dataA0,
    const layout::RowMajor& tagA0, const std::vector<ElementInput>& dataB0, const layout::ColumnMajor& tagB0,
    const std::vector<ElementInput>& dataB1, const layout::ColumnMajor& tagB1, const std::vector<ElementParam>& gamma,
    const std::vector<ElementParam>& beta, T eps, bool roundC0Half)
{
    uint32_t m0 = shape0.m();
    uint32_t n0 = shape0.n();
    constexpr bool MIRROR_DEVICE = std::is_same_v<T, float>;

    auto tagC0 = layout::RowMajor::MakeLayout<T>(m0, n0);
    std::vector<T> dataC0(static_cast<size_t>(m0) * n0);
    golden::ComputeMatmul(shape0, dataA0, tagA0, dataB0, tagB0, dataC0, tagC0);

    // C0 lands in GM as fp16 only on the arm routed to fp16 (torch's mm returns fp16 as well), so
    // the mirrored path rounds the first Matmul result there before the LayerNorm reads it back;
    // the fp32 arm and the wider reference keep full precision instead.
    if (MIRROR_DEVICE && roundC0Half) {
        for (T& v : dataC0) {
            v = static_cast<T>(static_cast<ElementOutput>(v));
        }
    }
    ApplyLayerNorm(dataC0, m0, n0, gamma, beta, eps, MIRROR_DEVICE);

    auto tagC1 = layout::RowMajor::MakeLayout<T>(shape1.m(), shape1.n());
    std::vector<T> dataC1(static_cast<size_t>(shape1.m()) * shape1.n());
    golden::ComputeMatmul(shape1, dataC0, tagC0, dataB1, tagB1, dataC1, tagC1);
    return dataC1;
}

/// Tile configuration of one Matmul phase. The sample runs one fixed configuration for both
/// phases; the README lists the per-shape-range values that the delivered version used.
template <uint32_t TM_, uint32_t TN_, uint32_t TK_, uint32_t L0K_, uint32_t L1S_ = 2>
struct TileCfg {
    static constexpr uint32_t tm = TM_;
    static constexpr uint32_t tn = TN_;
    static constexpr uint32_t tk = TK_;
    static constexpr uint32_t l0k = L0K_;
    static constexpr uint32_t l1s = L1S_;
};

/// 256x256x128 with L0K 64 and two L1 stages: the tile the delivered version picks for the wide
/// bands, and the single configuration this sample builds.
using PhaseTile = TileCfg<256, 256, 128, 64, 2>;

template <bool HALF_C0>
static bool Run(const Options& options)
{
    uint32_t const m0 = options.problemShape.m();
    uint32_t const n0 = options.problemShape.n();
    uint32_t const k0 = options.problemShape.k();
    uint32_t const m1 = options.m1;
    if (m0 == 0u || k0 == 0u || n0 == 0u || m1 == 0u) {
        std::cerr << "empty shape: m0=" << m0 << " k0=" << k0 << " n0=" << n0 << " m1=" << m1 << std::endl;
        return false;
    }

    aclrtStream stream{nullptr};

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));
    GemmCoord problemShape0(m0, n0, k0);
    GemmCoord problemShape1(m0, m1, n0);

    using LayoutTagA0 = layout::RowMajor;
    using LayoutTagB0 = layout::ColumnMajor;
    using LayoutTagC0 = layout::RowMajor;
    using LayoutTagB1 = layout::ColumnMajor;
    using LayoutTagC1 = layout::RowMajor;

    LayoutTagA0 tagA0 = LayoutTagA0::MakeLayout<ElementInput>(m0, k0);
    LayoutTagB0 tagB0 = LayoutTagB0::MakeLayout<ElementInput>(k0, n0);
    LayoutTagB1 tagB1 = LayoutTagB1::MakeLayout<ElementInput>(n0, m1);
    LayoutTagC1 tagC1 = LayoutTagC1::MakeLayout<ElementOutput>(m0, m1);

    size_t lenA0 = tagA0.Capacity();
    size_t lenB0 = tagB0.Capacity();
    size_t lenB1 = tagB1.Capacity();
    size_t lenC1 = tagC1.Capacity();
    size_t sizeA0 = lenA0 * sizeof(ElementInput);
    size_t sizeB0 = lenB0 * sizeof(ElementInput);
    size_t sizeB1 = lenB1 * sizeof(ElementInput);
    size_t sizeC1 = lenC1 * sizeof(ElementOutput);

    std::vector<ElementInput> hostA0(lenA0);
    std::vector<ElementInput> hostB0(lenB0);
    std::vector<ElementInput> hostB1(lenB1);
    std::vector<ElementParam> hostGamma(n0);
    std::vector<ElementParam> hostBeta(n0);
    golden::FillRandomData<ElementInput>(hostA0, -1.0f, 1.0f);
    golden::FillRandomData<ElementInput>(hostB0, -1.0f, 1.0f);
    golden::FillRandomData<ElementInput>(hostB1, -1.0f, 1.0f);
    golden::FillRandomData<ElementParam>(hostGamma, -1.0f, 1.0f);
    golden::FillRandomData<ElementParam>(hostBeta, -1.0f, 1.0f);

    uint8_t* deviceA0{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA0), sizeA0, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA0, sizeA0, hostA0.data(), sizeA0, ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* deviceB0{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB0), sizeB0, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB0, sizeB0, hostB0.data(), sizeB0, ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* deviceB1{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB1), sizeB1, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB1, sizeB1, hostB1.data(), sizeB1, ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* deviceGamma{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceGamma), n0 * sizeof(ElementParam), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(
        deviceGamma, n0 * sizeof(ElementParam), hostGamma.data(), n0 * sizeof(ElementParam), ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* deviceBeta{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceBeta), n0 * sizeof(ElementParam), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(
        deviceBeta, n0 * sizeof(ElementParam), hostBeta.data(), n0 * sizeof(ElementParam), ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t* deviceC1{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC1), sizeC1, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t* deviceWorkspace{nullptr};

    /// Single exit path: every failure below releases what this run allocated before returning.
    auto shutdownDevice = [&]() {
        ACL_CHECK(aclrtFree(deviceA0));
        ACL_CHECK(aclrtFree(deviceB0));
        ACL_CHECK(aclrtFree(deviceB1));
        ACL_CHECK(aclrtFree(deviceGamma));
        ACL_CHECK(aclrtFree(deviceBeta));
        ACL_CHECK(aclrtFree(deviceC1));
        if (deviceWorkspace != nullptr) {
            ACL_CHECK(aclrtFree(deviceWorkspace));
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(options.deviceId));
        ACL_CHECK(aclFinalize());
    };

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    auto aicCoreNum = platform->GetCoreNumAic();
    std::cout << "Platform: aicCoreNum=" << aicCoreNum << " aivCoreNum=" << platform->GetCoreNumAiv()
              << " UB_SIZE=" << Arch::Ascend950::UB_SIZE << " L1_SIZE=" << Arch::Ascend950::L1_SIZE
              << " L0C_SIZE=" << Arch::Ascend950::L0C_SIZE << std::endl;

    using ArchTag = Arch::Ascend950;
    /// With UnitFlag on, the L0C drain of a tile cannot overlap the next tile's accumulation, so
    /// the fp32 drain of the first Matmul sits on the critical path. Turning it off measured +-5%
    /// with no net gain, so UnitFlag stays on and both phases run one L0C stage.
    constexpr bool enableUnitFlag = true;
    constexpr bool useHF32 = false;
    constexpr bool enableL1Resident = false;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    constexpr uint32_t l0CStages = enableUnitFlag ? 1u : 2u;
    using DispatchPolicy = Gemm::MmadPingpong<
        ArchTag, enableUnitFlag, useHF32, l0CStages, enableL1Resident, PhaseTile::l1s, PhaseTile::l1s, l0AStages,
        l0BStages>;

    using L1TileShape = Shape<Int<PhaseTile::tm>, Int<PhaseTile::tn>, Int<PhaseTile::tk>>;
    using L0TileShape = Shape<Int<PhaseTile::tm>, Int<PhaseTile::tn>, Int<PhaseTile::l0k>>;

    auto layoutA0 = tla::MakeLayout<ElementInput, LayoutTagA0>(m0, k0);
    auto layoutB0 = tla::MakeLayout<ElementInput, LayoutTagB0>(k0, n0);
    auto layoutB1 = tla::MakeLayout<ElementInput, LayoutTagB1>(n0, m1);
    auto layoutC1 = tla::MakeLayout<ElementOutput, LayoutTagC1>(m0, m1);

    /// C0 element type of this instantiation. Everything the kernel accumulates in GM stays fp32;
    /// only the C0 tile changes width, and the LayerNorm block widens fp16 rows on load.
    using ElementC0 = std::conditional_t<HALF_C0, half, float>;

    using TileCopy1 = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementInput, LayoutTagA0, ElementInput, LayoutTagB0, ElementC0, LayoutTagC0, void>;
    using BlockMmad1 = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementInput, ElementInput, ElementC0, void, TileCopy1>;

    using TileCopy2 = Gemm::Tile::PackedTileCopyTla<
        ArchTag, ElementOutput, LayoutTagC0, ElementInput, LayoutTagB1, ElementOutput, LayoutTagC1, void>;
    using BlockMmad2 = Gemm::Block::BlockMmadTla<
        DispatchPolicy, L1TileShape, L0TileShape, ElementOutput, ElementInput, ElementOutput, void, TileCopy2>;

    /// The LayerNorm row-ring depth is a dispatch-policy constant and is chosen here, on the host:
    /// the fp16-C0 arm keeps four rows in flight, the fp32-C0 (thin-M) arm two, which is what its
    /// UB budget allows at n0 = 8192.
    using LnPolicy = std::conditional_t<
        HALF_C0, Epilogue::Block::LayerNormRowPolicy<4u>, Epilogue::Block::LayerNormRowPolicy<2u>>;
    using BlockLayerNorm =
        Epilogue::Block::BlockLayerNormTla<ArchTag, ElementC0, ElementParam, ElementOutput, LnPolicy>;

    uint32_t const taskNum1 = CeilDiv(m0, PhaseTile::tm) * CeilDiv(n0, PhaseTile::tn);
    uint32_t const taskNum2 = CeilDiv(m0, PhaseTile::tm) * CeilDiv(m1, PhaseTile::tn);
    uint32_t const aicCoreUsed = min(aicCoreNum, max(taskNum1, taskNum2));

    using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
    using FusedKernel =
        Gemm::Kernel::MatmulLayerNormMatmulTla<BlockMmad1, BlockLayerNorm, BlockMmad2, BlockScheduler, BlockScheduler>;
    using FusedAdapter = Gemm::Device::DeviceGemm<FusedKernel>;

    typename FusedKernel::Arguments arguments{
        problemShape0, problemShape1, aicCoreUsed, deviceA0, layoutA0, deviceB0, layoutB0,
        deviceB1,      layoutB1,      deviceGamma, deviceBeta,
        deviceC1,      layoutC1,      nullptr,     kEps};
    /// One fixed mapping: neither the uniform split-K nor the tail split is enabled here; the
    /// kernel keeps both capabilities and the README explains when the delivered version used them.
    arguments.splitkFactor2 = 1u;
    arguments.tailKCoreNum = 0u;
    arguments.tailSplitFactor1 = 1u;
    arguments.tailBlocks1 = 0u;
    arguments.tailSlotCount1 = 0u;
    arguments.tailFold1 = 0u;

    FusedAdapter fusedOp;
    if (!FusedKernel::CanImplement(arguments)) {
        std::cerr << "CanImplement rejected m0=" << m0 << " k0=" << k0 << " n0=" << n0 << " m1=" << m1 << std::endl;
        shutdownDevice();
        return false;
    }
    size_t sizeWorkspace = fusedOp.GetWorkspaceSize(arguments);
    if (sizeWorkspace > 0) {
        ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceWorkspace), sizeWorkspace, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    arguments.ptrWorkspace = deviceWorkspace;
    fusedOp.Initialize(arguments, deviceWorkspace);

    fusedOp(stream, aicCoreUsed);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    bool ok = true;

    aclrtEvent startEvent, endEvent;
    ACL_CHECK(aclrtCreateEvent(&startEvent));
    ACL_CHECK(aclrtCreateEvent(&endEvent));
    std::vector<float> samples(kRepeat);
    for (uint32_t i = 0; i < kRepeat; ++i) {
        ACL_CHECK(aclrtRecordEvent(startEvent, stream));
        fusedOp(stream, aicCoreUsed);
        ACL_CHECK(aclrtRecordEvent(endEvent, stream));
        ACL_CHECK(aclrtSynchronizeEvent(endEvent));
        ACL_CHECK(aclrtEventElapsedTime(&samples[i], startEvent, endEvent));
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "RESULT shape=(" << m0 << ", " << k0 << ", " << n0 << ", " << m1
              << ") tile=" << PhaseTile::tm << "x" << PhaseTile::tn << "x" << PhaseTile::tk << "/L0" << PhaseTile::l0k
              << " c0=" << (HALF_C0 ? "f16" : "f32")
              << " aicCoreUsed=" << aicCoreUsed << " ws=" << sizeWorkspace
              << " workspace=" << sizeWorkspace << " median_us="
              << samples[samples.size() / 2] * 1000.0f << " min_us=" << samples.front() * 1000.0f << std::endl;
    ACL_CHECK(aclrtDestroyEvent(startEvent));
    ACL_CHECK(aclrtDestroyEvent(endEvent));

    if (options.check != 0) {
        std::vector<ElementOutput> hostC1(lenC1);
        ACL_CHECK(aclrtMemcpy(hostC1.data(), sizeC1, deviceC1, sizeC1, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<float> hostCpu = Golden<float>(
            problemShape0, problemShape1, hostA0, tagA0, hostB0, tagB0, hostB1, tagB1, hostGamma, hostBeta, kEps,
            HALF_C0);
        std::vector<double> hostGolden = Golden<double>(
            problemShape0, problemShape1, hostA0, tagA0, hostB0, tagB0, hostB1, tagB1, hostGamma, hostBeta, kEps,
            HALF_C0);

        // One comparator: the double-golden error metrics already cover both references.
        auto errorMetrics = golden::ComputeErrorMetrics(hostC1, hostCpu, hostGolden);
        if (errorMetrics.passed) {
            std::cout << "Compare success." << std::endl;
        } else {
            ok = false;
            std::cerr << "Compare failed. MARE ratio: " << errorMetrics.mareRatio << " (threshold: 5)" << std::endl;
            std::cerr << "MERE ratio: " << errorMetrics.mereRatio << " (threshold: 1.5)" << std::endl;
            std::cerr << "RMSE ratio: " << errorMetrics.rmseRatio << " (threshold: 1.5)" << std::endl;
        }
    }

    shutdownDevice();
    return ok;
}

static uint32_t QueryCoreNum(uint32_t deviceId)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS || platform == nullptr) {
        return 0;
    }
    uint32_t const coreNum = platform->GetCoreNumAic();
    aclrtResetDevice(deviceId);
    aclFinalize();
    return coreNum;
}

int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    if (QueryCoreNum(options.deviceId) == 0) {
        std::cerr << "cannot query the AIC core count" << std::endl;
        return -1;
    }
    /// C0 element type, decided per shape: the thin-M band stays fp32 (the LayerNorm's fp16 unpack
    /// is pure overhead there), m0 >= 512 uses fp16 (C0 traffic halves).
    bool const halfC0 = (options.problemShape.m() >= 512u) ||
                        (options.problemShape.m() == 128u && options.problemShape.n() >= 3072u);
    bool const ok = halfC0 ? Run<true>(options) : Run<false>(options);
    return ok ? 0 : 1;
}
