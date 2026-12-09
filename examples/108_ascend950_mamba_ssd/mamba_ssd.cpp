/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host 示例：准备输入和前缀和，启动 SSD，并校验输出。
// 设备布局由 TLA 描述，关闭未使用的 AscendC ShapeInfo 元数据。
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cerrno>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "catlass/catlass.hpp"
#include "helper.hpp"
#include "mamba_ssd_launch.hpp"

using namespace Catlass;

struct Options {
    static constexpr uint32_t CHUNK_SIZE = MAMBA_SSD_L;
    static constexpr uint32_t HEAD_DIM = MAMBA_SSD_D;
    static constexpr uint32_t STATE_DIM = MAMBA_SSD_N;
    static constexpr auto HELPER =
        "Usage: 108_ascend950_mamba_ssd batch expanded_heads group_count chunk_count [options]\n"
        "  --dtype bf16|fp16             Low-precision tensors, default: bf16\n"
        "  --device ID                   Device ID, default: 0\n"
        "  --seed SEED                   Random seed, default: 0\n"
        "  --repeat COUNT                Repeat on the same stream and compare outputs, default: 1\n"
        "  --iterations COUNT            Event timing launches, default: 0 (disabled)\n"
        "  --warmup COUNT                Warmup launches before Event timing, default: 3\n"
        "  --verify 0|1                  Check outputs against CPU references, default: 1\n"
        "  --has-d 0|1                   Enable D residual, default: 0\n"
        "  --d-has-hdim 0|1              D has one value per channel, default: 0\n"
        "  --has-z 0|1                   Enable Z gating, default: 0\n"
        "  --has-initial-state 0|1       Generate nonzero initial state, default: 0\n"
        "  --store-intermediate-state 0|1  Allocate per-chunk StateOut, default: 0\n"
        "  --dump-dir PATH              Dump inputs/results after synchronization; directory must exist\n"
        "  --help                        Print this message\n"
        "L/D/N are compile-time parameters.\n"
        "chunk_count must be positive; only complete chunks are supported.\n";

    // 同组的 EH/G 个 head 共用 B/C；当前只支持完整 chunk。
    uint32_t batch{1};
    uint32_t expandedHeads{1};
    uint32_t groupCount{1};
    uint32_t chunkCount{1};
    int32_t deviceId{0};
    uint32_t seed{0};
    uint32_t repeat{1};
    uint32_t iterations{0};
    uint32_t warmup{3};
    std::string dataType{"bf16"};
    std::string dumpDir;
    bool hasD{false};
    bool dHasHdim{false};
    bool hasZ{false};
    bool hasInitialState{false};
    bool storeIntermediateState{false};
    bool help{false};
    bool verify{true};

    Options() = default;

    // 解析无符号十进制参数，拒绝溢出和尾随字符。
    static bool ParseUint32(const char* text, uint32_t& value)
    {
        if (text == nullptr || text[0] < '0' || text[0] > '9') {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        auto parsed = std::strtoull(text, &end, 10);
        if (errno == ERANGE || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        value = static_cast<uint32_t>(parsed);
        return true;
    }

    // 解析形状、数据类型和功能开关，并校验参数之间的约束。
    int Parse(int argc, const char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
            help = true;
            return 0;
        }
        constexpr int MIN_ARGS = 5;
        if (argc < MIN_ARGS) {
            std::cerr << HELPER;
            return -1;
        }
        if (!ParseUint32(argv[1], batch) || !ParseUint32(argv[2], expandedHeads) || !ParseUint32(argv[3], groupCount) ||
            !ParseUint32(argv[4], chunkCount)) {
            std::cerr << "[ERROR] Shape arguments must be uint32 integers.\n";
            return -1;
        }

        int argIndex = MIN_ARGS;
        while (argIndex < argc) {
            std::string flag = argv[argIndex++];
            if (flag == "--help" || flag == "-h") {
                help = true;
                return 0;
            }
            if (argIndex == argc) {
                std::cerr << "[ERROR] Missing value for " << flag << ".\n";
                return -1;
            }
            const char* text = argv[argIndex++];
            if (flag == "--dtype") {
                dataType = text;
                continue;
            }
            if (flag == "--dump-dir") {
                dumpDir = text;
                continue;
            }
            if (flag != "--device" && flag != "--seed" && flag != "--repeat" && flag != "--has-d" &&
                flag != "--d-has-hdim" && flag != "--has-z" && flag != "--has-initial-state" &&
                flag != "--store-intermediate-state" && flag != "--iterations" && flag != "--warmup" &&
                flag != "--verify") {
                std::cerr << "[ERROR] Unknown option: " << flag << ".\n";
                return -1;
            }
            uint32_t value = 0;
            if (!ParseUint32(text, value)) {
                std::cerr << "[ERROR] Invalid uint32 value for " << flag << ".\n";
                return -1;
            }
            if (flag == "--device") {
                if (value > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
                    std::cerr << "[ERROR] Device ID exceeds int32 range.\n";
                    return -1;
                }
                deviceId = static_cast<int32_t>(value);
            } else if (flag == "--seed") {
                seed = value;
            } else if (flag == "--repeat") {
                repeat = value;
            } else if (flag == "--iterations") {
                iterations = value;
            } else if (flag == "--warmup") {
                warmup = value;
            } else {
                if (value > 1) {
                    std::cerr << "[ERROR] " << flag << " must be 0 or 1.\n";
                    return -1;
                }
                if (flag == "--has-d") {
                    hasD = value != 0;
                } else if (flag == "--d-has-hdim") {
                    dHasHdim = value != 0;
                } else if (flag == "--has-z") {
                    hasZ = value != 0;
                } else if (flag == "--has-initial-state") {
                    hasInitialState = value != 0;
                } else if (flag == "--verify") {
                    verify = value != 0;
                } else {
                    storeIntermediateState = value != 0;
                }
            }
        }

        // EH/G 决定系数分组，D_HAS_HDIM 仅在启用 D 时有效。
        if (batch == 0 || expandedHeads == 0 || groupCount == 0 || chunkCount == 0 || repeat == 0 ||
            expandedHeads % groupCount != 0) {
            std::cerr
                << "[ERROR] Dimensions and repeat must be positive; expanded_heads must be divisible by group_count.\n";
            return -1;
        }
        if (dataType != "bf16" && dataType != "fp16") {
            std::cerr << "[ERROR] dtype must be bf16 or fp16.\n";
            return -1;
        }
        if (dHasHdim && !hasD) {
            std::cerr << "[ERROR] --d-has-hdim 1 requires --has-d 1.\n";
            return -1;
        }
        return 0;
    }
};

template <class Element>
static void FillInput(std::vector<Element>& data, float low, float high, uint32_t seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(low, high);
    for (auto& value : data) {
        value = static_cast<Element>(distribution(generator));
    }
}

template <class Element>
static void InitializeInputs(
    const Options& options, std::vector<Element>& hostX, std::vector<Element>& hostB, std::vector<Element>& hostC,
    std::vector<Element>& hostDelta, std::vector<float>& hostCumsumDelta, std::vector<Element>& hostD,
    std::vector<Element>& hostZ, std::vector<Element>& hostInitialState)
{
    constexpr uint32_t L = Options::CHUNK_SIZE;
    size_t batchHeads = size_t(options.batch) * options.expandedHeads;
    std::vector<float> hostA(options.expandedHeads);
    // 各张量使用独立随机流，功能开关不改变其他张量的输入。
    FillInput(hostX, -0.5f, 0.5f, options.seed);
    FillInput(hostB, -0.5f, 0.5f, options.seed + 1);
    FillInput(hostC, -0.5f, 0.5f, options.seed + 2);
    FillInput(hostDelta, 0.001f, 0.01f, options.seed + 3);
    FillInput(hostA, -1.0f, -0.1f, options.seed + 4);
    FillInput(hostD, 0.1f, 1.0f, options.seed + 5);
    FillInput(hostZ, -1.0f, 1.0f, options.seed + 6);
    FillInput(hostInitialState, -0.1f, 0.1f, options.seed + 7);

    // 用实际低精度 delta 生成每个 chunk 内的 A*delta 前缀和。
    for (size_t batchHead = 0; batchHead < batchHeads; ++batchHead) {
        float a = hostA[batchHead % options.expandedHeads];
        for (uint32_t chunkIdx = 0; chunkIdx < options.chunkCount; ++chunkIdx) {
            size_t offset = (batchHead * options.chunkCount + chunkIdx) * L;
            float prefix = 0.0f;
            for (uint32_t i = 0; i < L; ++i) {
                prefix += static_cast<float>(hostDelta[offset + i]) * a;
                hostCumsumDelta[offset + i] = prefix;
            }
        }
    }
}

// ACL_CHECK 只打印错误，抛异常以停止后续操作并进入清理路径。
static void CheckAcl(aclError status)
{
    ACL_CHECK(status);
    if (status != ACL_ERROR_NONE) {
        throw std::runtime_error("ACL runtime call failed; see aclError above.");
    }
}

// prefix 保存 FP32，其余张量保存所选低精度类型的原始字节。
template <class Element>
static void DumpTensor(const std::string& directory, const char* name, const std::vector<Element>& data)
{
    if (data.empty()) {
        std::filesystem::remove(directory + "/" + name + ".bin");
        return;
    }
    std::ofstream file(directory + "/" + name + ".bin", std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(Element));
    file.close();
    if (!file) {
        throw std::runtime_error(std::string("Cannot write tensor: ") + name);
    }
}

template <class Element>
static void DumpResults(
    const Options& options, const std::vector<Element>& hostX, const std::vector<Element>& hostB,
    const std::vector<Element>& hostC, const std::vector<Element>& hostDelta, const std::vector<float>& hostCumsumDelta,
    const std::vector<Element>& hostD, const std::vector<Element>& hostZ, const std::vector<Element>& hostInitialState,
    const std::vector<Element>& hostY, const std::vector<Element>& hostIntermediateState,
    const std::vector<Element>& hostFState)
{
    DumpTensor(options.dumpDir, "x", hostX);
    DumpTensor(options.dumpDir, "b", hostB);
    DumpTensor(options.dumpDir, "c", hostC);
    DumpTensor(options.dumpDir, "delta", hostDelta);
    DumpTensor(options.dumpDir, "prefix", hostCumsumDelta);
    DumpTensor(options.dumpDir, "d", hostD);
    DumpTensor(options.dumpDir, "z", hostZ);
    DumpTensor(options.dumpDir, "initial", hostInitialState);
    DumpTensor(options.dumpDir, "y", hostY);
    DumpTensor(options.dumpDir, "intermediate", hostIntermediateState);
    DumpTensor(options.dumpDir, "final", hostFState);
}

static int VerifyResults(const Options& options)
{
    std::vector<std::string> arguments = {
        "python3",
        MAMBA_SSD_REFERENCE_SCRIPT,
        "--check-dir",
        options.dumpDir,
        "--shape",
        std::to_string(options.batch),
        std::to_string(options.expandedHeads),
        std::to_string(options.groupCount),
        std::to_string(options.chunkCount),
        std::to_string(Options::CHUNK_SIZE),
        std::to_string(Options::HEAD_DIM),
        std::to_string(Options::STATE_DIM),
        "--dtype",
        options.dataType,
        "--d-mode",
        std::to_string(options.hasD ? 1 + options.dHasHdim : 0),
        "--has-z",
        std::to_string(options.hasZ),
        "--has-initial-state",
        std::to_string(options.hasInitialState),
        "--store-intermediate-state",
        std::to_string(options.storeIntermediateState)};
    std::vector<char*> argv;
    for (auto& argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
    pid_t pid;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        throw std::runtime_error("Failed to start Python precision check.");
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        throw std::runtime_error("Failed to wait for precision check.");
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

// 准备输入、管理 ACL 资源并启动主 kernel，随后校验并按需导出结果。
template <class ElementInput>
static int Run(Options options)
{
    using ElementOutput = ElementInput;
    using ElementInitialState = ElementInput;
    using ElementIntermediateState = ElementInput;
    using ElementFState = ElementInput;
    static_assert(sizeof(ElementInput) == 2);

    constexpr uint32_t L = Options::CHUNK_SIZE;
    constexpr uint32_t D = Options::HEAD_DIM;
    constexpr uint32_t N = Options::STATE_DIM;

    // X/Y/Z 为 [B,EH,D,NC,L]，B/C 为 [B,G,N,NC,L]；chunk 内 GM 行跨度为 NC*L。
    size_t batchHeads = size_t(options.batch) * options.expandedHeads;
    // 先检查最大张量字节数，避免后续尺寸乘法溢出。
    constexpr size_t MAX_CHUNK_BYTES = std::max(
        {size_t(D) * L * sizeof(ElementInput), size_t(N) * L * sizeof(ElementInput),
         size_t(D) * N * sizeof(ElementInput), size_t(L) * sizeof(float)});
    size_t maxBytesPerHead = size_t(options.chunkCount) * MAX_CHUNK_BYTES;
    if (batchHeads > std::numeric_limits<size_t>::max() / maxBytesPerHead) {
        throw std::overflow_error("Tensor size exceeds size_t range.");
    }
    size_t lenX = batchHeads * D * options.chunkCount * L;
    size_t lenBC = size_t(options.batch) * options.groupCount * N * options.chunkCount * L;
    size_t lenDelta = batchHeads * options.chunkCount * L;
    size_t lenState = batchHeads * D * N;
    size_t lenD = options.hasD ? size_t(options.expandedHeads) * (options.dHasHdim ? D : 1) : 0;
    size_t lenIntermediateState = options.storeIntermediateState ? batchHeads * options.chunkCount * D * N : 0;

    size_t sizeX = lenX * sizeof(ElementInput);
    size_t sizeBC = lenBC * sizeof(ElementInput);
    size_t sizeDelta = lenDelta * sizeof(ElementInput);
    size_t sizeCumsumDelta = lenDelta * sizeof(float);
    size_t sizeD = lenD * sizeof(ElementInput);
    size_t sizeY = lenX * sizeof(ElementOutput);
    size_t sizeInitialState = lenState * sizeof(ElementInitialState);
    size_t sizeIntermediateState = lenIntermediateState * sizeof(ElementIntermediateState);
    size_t sizeFState = lenState * sizeof(ElementFState);

    std::vector<ElementInput> hostX(lenX);
    std::vector<ElementInput> hostB(lenBC);
    std::vector<ElementInput> hostC(lenBC);
    std::vector<ElementInput> hostDelta(lenDelta);
    std::vector<float> hostCumsumDelta(lenDelta);
    std::vector<ElementInput> hostD(lenD);
    std::vector<ElementInput> hostZ(options.hasZ ? lenX : 0);
    std::vector<ElementInitialState> hostInitialState(options.hasInitialState ? lenState : 0);
    std::vector<ElementOutput> hostY(lenX);
    std::vector<ElementIntermediateState> hostIntermediateState(lenIntermediateState);
    std::vector<ElementFState> hostFState(lenState);

    InitializeInputs(options, hostX, hostB, hostC, hostDelta, hostCumsumDelta, hostD, hostZ, hostInitialState);

    aclrtStream stream{nullptr};
    aclrtEvent startEvent{nullptr};
    aclrtEvent endEvent{nullptr};
    float runtimeMs = 0.0f;
    uint32_t blockDim = 0;
    uint32_t launches = 0;
    bool aclInitialized = false;
    bool deviceSelected = false;
    uint8_t* deviceX{nullptr};
    uint8_t* deviceB{nullptr};
    uint8_t* deviceC{nullptr};
    uint8_t* deviceDelta{nullptr};
    uint8_t* deviceCumsumDelta{nullptr};
    uint8_t* deviceD{nullptr};
    uint8_t* deviceZ{nullptr};
    uint8_t* deviceInitialState{nullptr};
    uint8_t* deviceY{nullptr};
    uint8_t* deviceIntermediateState{nullptr};
    uint8_t* deviceFState{nullptr};

    // 异常路径先等待已提交任务，再释放已创建的资源。
    const auto cleanupAndFinalize = [&]() {
        bool ok = true;
        auto record = [&](aclError status, const char* operation) {
            if (status != ACL_ERROR_NONE) {
                std::cerr << "[ERROR] " << operation << " failed: " << status << '\n';
                ok = false;
            }
        };
        if (stream != nullptr) {
            record(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
        }
        if (startEvent != nullptr) {
            record(aclrtDestroyEvent(startEvent), "aclrtDestroyEvent");
        }
        if (endEvent != nullptr) {
            record(aclrtDestroyEvent(endEvent), "aclrtDestroyEvent");
        }
        for (auto device :
             {deviceX, deviceB, deviceC, deviceDelta, deviceCumsumDelta, deviceD, deviceZ, deviceInitialState, deviceY,
              deviceIntermediateState, deviceFState}) {
            if (device != nullptr) {
                record(aclrtFree(device), "aclrtFree");
            }
        }
        if (stream != nullptr) {
            record(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSelected) {
            record(aclrtResetDevice(options.deviceId), "aclrtResetDevice");
        }
        if (aclInitialized) {
            record(aclFinalize(), "aclFinalize");
        }
        return ok;
    };

    try {
        CheckAcl(aclInit(nullptr));
        aclInitialized = true;
        CheckAcl(aclrtSetDevice(options.deviceId));
        deviceSelected = true;
        CheckAcl(aclrtCreateStream(&stream));

        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceX), sizeX, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMemcpy(deviceX, sizeX, hostX.data(), sizeX, ACL_MEMCPY_HOST_TO_DEVICE));
        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeBC, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMemcpy(deviceB, sizeBC, hostB.data(), sizeBC, ACL_MEMCPY_HOST_TO_DEVICE));
        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeBC, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMemcpy(deviceC, sizeBC, hostC.data(), sizeBC, ACL_MEMCPY_HOST_TO_DEVICE));
        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceDelta), sizeDelta, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMemcpy(deviceDelta, sizeDelta, hostDelta.data(), sizeDelta, ACL_MEMCPY_HOST_TO_DEVICE));
        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceCumsumDelta), sizeCumsumDelta, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMemcpy(
            deviceCumsumDelta, sizeCumsumDelta, hostCumsumDelta.data(), sizeCumsumDelta, ACL_MEMCPY_HOST_TO_DEVICE));

        if (options.hasD) {
            CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceD), sizeD, ACL_MEM_MALLOC_HUGE_FIRST));
            CheckAcl(aclrtMemcpy(deviceD, sizeD, hostD.data(), sizeD, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        if (options.hasZ) {
            CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceZ), sizeX, ACL_MEM_MALLOC_HUGE_FIRST));
            CheckAcl(aclrtMemcpy(deviceZ, sizeX, hostZ.data(), sizeX, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        if (options.hasInitialState) {
            CheckAcl(aclrtMalloc(
                reinterpret_cast<void**>(&deviceInitialState), sizeInitialState, ACL_MEM_MALLOC_HUGE_FIRST));
            CheckAcl(aclrtMemcpy(
                deviceInitialState, sizeInitialState, hostInitialState.data(), sizeInitialState,
                ACL_MEMCPY_HOST_TO_DEVICE));
        }

        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceY), sizeY, ACL_MEM_MALLOC_HUGE_FIRST));
        CheckAcl(aclrtMalloc(reinterpret_cast<void**>(&deviceFState), sizeFState, ACL_MEM_MALLOC_HUGE_FIRST));
        if (options.storeIntermediateState) {
            CheckAcl(aclrtMalloc(
                reinterpret_cast<void**>(&deviceIntermediateState), sizeIntermediateState, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        Gemm::Kernel::Mamba2SsdParams params{
            deviceX,
            deviceB,
            deviceC,
            deviceDelta,
            deviceCumsumDelta,
            deviceD,
            deviceZ,
            deviceInitialState,
            deviceY,
            deviceIntermediateState,
            deviceFState,
            options.batch,
            options.expandedHeads,
            options.groupCount,
            options.chunkCount};
        auto coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        blockDim = static_cast<uint32_t>(std::min(batchHeads, size_t(coreNum)));
        if (blockDim == 0) {
            throw std::runtime_error("Platform returned zero AIC cores.");
        }
        using DeviceElement = std::conditional_t<std::is_same_v<ElementInput, fp16_t>, half, bfloat16_t>;
        // 首轮保存结果，后续轮次逐字节比较。
        auto readResult = [&](auto& host, uint8_t* device, size_t bytes, const char* name) {
            if (launches == 1) {
                CheckAcl(aclrtMemcpy(host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            } else {
                std::vector<uint8_t> actual(bytes);
                CheckAcl(aclrtMemcpy(actual.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
                if (std::memcmp(host.data(), actual.data(), bytes) != 0) {
                    throw std::runtime_error(std::string("Unstable output: ") + name);
                }
            }
        };
        // Event 只计连续 kernel 启动，不含分配、传输和精度检查。
        if (options.iterations > 0) {
            CheckAcl(aclrtCreateEvent(&startEvent));
            CheckAcl(aclrtCreateEvent(&endEvent));
            for (uint32_t i = 0; i < options.warmup; ++i) {
                DispatchMamba2Ssd<DeviceElement>(
                    params, options.hasD, options.dHasHdim, options.hasZ, options.hasInitialState,
                    options.storeIntermediateState, blockDim, stream);
            }
            CheckAcl(aclrtSynchronizeStream(stream));
            CheckAcl(aclrtRecordEvent(startEvent, stream));
            for (uint32_t i = 0; i < options.iterations; ++i) {
                DispatchMamba2Ssd<DeviceElement>(
                    params, options.hasD, options.dHasHdim, options.hasZ, options.hasInitialState,
                    options.storeIntermediateState, blockDim, stream);
            }
            CheckAcl(aclrtRecordEvent(endEvent, stream));
            CheckAcl(aclrtSynchronizeStream(stream));
            CheckAcl(aclrtEventElapsedTime(&runtimeMs, startEvent, endEvent));
            runtimeMs /= options.iterations;
        }
        for (uint32_t repeat = 0; repeat < options.repeat; ++repeat) {
            if (options.verify || !options.dumpDir.empty() || options.repeat > 1) {
                // 每轮以 NaN 填充输出，防止上一轮结果掩盖漏写。
                CheckAcl(aclrtMemset(deviceY, sizeY, 0xff, sizeY));
                CheckAcl(aclrtMemset(deviceFState, sizeFState, 0xff, sizeFState));
                if (options.storeIntermediateState) {
                    CheckAcl(aclrtMemset(deviceIntermediateState, sizeIntermediateState, 0xff, sizeIntermediateState));
                }
            }
            DispatchMamba2Ssd<DeviceElement>(
                params, options.hasD, options.dHasHdim, options.hasZ, options.hasInitialState,
                options.storeIntermediateState, blockDim, stream);
            CheckAcl(aclrtSynchronizeStream(stream));
            ++launches;
            readResult(hostY, deviceY, sizeY, "Y");
            readResult(hostFState, deviceFState, sizeFState, "Fstate");
            if (options.storeIntermediateState) {
                readResult(hostIntermediateState, deviceIntermediateState, sizeIntermediateState, "intermediateStates");
            }
        }
    } catch (...) {
        cleanupAndFinalize();
        throw;
    }

    if (!cleanupAndFinalize()) {
        return -1;
    }
    bool temporaryDump = options.verify && options.dumpDir.empty();
    if (temporaryDump) {
        auto pattern = (std::filesystem::temp_directory_path() / "mamba_ssd_XXXXXX").string();
        if (mkdtemp(pattern.data()) == nullptr) {
            throw std::runtime_error("Failed to create precision check directory.");
        }
        options.dumpDir = pattern;
    }
    if (!options.dumpDir.empty()) {
        DumpResults(
            options, hostX, hostB, hostC, hostDelta, hostCumsumDelta, hostD, hostZ, hostInitialState, hostY,
            hostIntermediateState, hostFState);
    }
    if (options.iterations > 0) {
        std::cout << std::setprecision(9) << "SSD Event runtime_ms=" << runtimeMs << ", warmup=" << options.warmup
                  << ", iterations=" << options.iterations << ".\n";
    }
    std::cout << "SSD completed: batch=" << options.batch << ", EH=" << options.expandedHeads
              << ", G=" << options.groupCount << ", chunks=" << options.chunkCount << ", dtype=" << options.dataType
              << ", L=" << L << ", D=" << D << ", N=" << N << ", device=" << options.deviceId
              << ", seed=" << options.seed << ", launches=" << launches << ".\n"
              << "HAS_D=" << options.hasD << ", D_HAS_HDIM=" << options.dHasHdim << ", HAS_Z=" << options.hasZ
              << ", HAS_INITIAL_STATE=" << options.hasInitialState
              << ", STORE_INTERMEDIATE_STATE=" << options.storeIntermediateState << ".\n";
    std::cout.flush();
    int result = options.verify ? VerifyResults(options) : 0;
    if (temporaryDump) {
        std::filesystem::remove_all(options.dumpDir);
    }
    return result;
}

// 按 dtype 选择 Host 实例，统一返回参数或运行错误。
int main(int argc, const char** argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    if (options.help) {
        std::cout << Options::HELPER;
        return 0;
    }
    try {
        if (options.dataType == "bf16") {
            return Run<bfloat16>(options);
        }
        return Run<fp16_t>(options);
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << std::endl;
        return -1;
    }
}
