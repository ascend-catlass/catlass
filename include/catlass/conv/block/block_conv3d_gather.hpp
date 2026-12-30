/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_CONV_BLOCK_BLOCK_CONV3D_GATHER_HPP
#define CATLASS_CONV_BLOCK_BLOCK_CONV3D_GATHER_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/conv_coord.hpp"
#include "catlass/layout/layout.hpp"

namespace Catlass::Conv::Block {

// Gather one column of output positions along H or D. Holding W fixed lets us skip
// whole filter columns in padding and keeps the global padding out of Load3D.
template <class BlockConv>
class BlockConv3dGather {
    using ArchTag = typename BlockConv::ArchTag;
    using Element = typename BlockConv::ElementFmap;
    using Bias = typename BlockConv::ElementBias;
    static constexpr uint32_t C0 = 16;
    static constexpr uint32_t M = 16;
    static constexpr uint32_t N = 128;
    static constexpr uint32_t K = 256;
    static_assert(N * K * sizeof(Element) <= ArchTag::L0B_SIZE);

    static constexpr uint32_t PARTS = 16;
    // One scratch slot per active cube core. Extra cores are idle only on the split-K path.
    static constexpr uint32_t SLOTS = 32;
    static constexpr uint32_t SLOT_SIZE = PARTS * M * N;
    static_assert(SLOT_SIZE * sizeof(float) <= ArchTag::L0C_SIZE);

    Arch::Resource<ArchTag>& resource;
    Conv3dParams s;
    uint32_t part = 0;
    AscendC::GlobalTensor<float> scratch;
    Arch::CrossCoreFlag ready{0}, consumed{1};
    AscendC::GlobalTensor<Element> x, weight, out;
    AscendC::GlobalTensor<Bias> bias;
    AscendC::LocalTensor<Bias> bias1;
    AscendC::LocalTensor<Element> a1, b1, a2, b2;
    AscendC::LocalTensor<float> c, bt;
    typename BlockConv::TileMmad mma;

    struct Tile {
        uint32_t batch, d, h, w, co, m, n;
    };

public:
    CATLASS_HOST_DEVICE
    static bool SplitK(Conv3dParams const& shape)
    {
        // Bound the serial FP32 accumulation length. Rotate K tiles among independent
        // accumulators to limit cancellation error before rounding once to the output type.
        return uint64_t(shape.kd()) * shape.cin1() * shape.kh() * shape.kw() * C0 > UINT16_MAX;
    }

    static size_t WorkspaceSize(Conv3dParams const& shape)
    {
        return SplitK(shape) ? SLOTS * SLOT_SIZE * sizeof(float) : 0;
    }

    CATLASS_HOST_DEVICE
    static bool IsNeeded(Conv3dParams const& shape)
    {
        // Load3Dv2 has 8-bit padding and a single extension bit per filter dimension.
        constexpr uint32_t maxFilter = 0x1ff;
        const uint64_t inputRows = uint64_t(shape.batch()) * shape.di() * shape.cin1();
        const uint64_t outputRows = uint64_t(shape.batch()) * shape.dout() * shape.cout1();
        const bool wideOffsets = inputRows * shape.hi() * shape.wi() * C0 > UINT32_MAX ||
                                 outputRows * shape.ho() * shape.wo() * C0 > UINT32_MAX;
        return wideOffsets || shape.sW() > UINT8_MAX || shape.sH() > UINT8_MAX || shape.dW() > UINT8_MAX ||
               shape.dH() > UINT8_MAX || shape.padleft() > UINT8_MAX || shape.padtop() > UINT8_MAX ||
               shape.padhead() > UINT8_MAX || shape.kh() > maxFilter || shape.kw() > maxFilter ||
               shape.padleft() >= shape.dilatedKernelW() || SplitK(shape) || !BlockConv::FitsInL1(shape);
    }

    template <class Params>
    CATLASS_DEVICE BlockConv3dGather(Arch::Resource<ArchTag>& resource, Params const& p)
        : resource(resource), s(p.problemShape)
    {
        x.SetGlobalBuffer((__gm__ Element*)p.ptrFmap);
        weight.SetGlobalBuffer((__gm__ Element*)p.ptrFilter);
        bias.SetGlobalBuffer((__gm__ Bias*)p.ptrBias);
        out.SetGlobalBuffer((__gm__ Element*)p.ptrOut);
        if (SplitK(s)) {
            scratch.SetGlobalBuffer((__gm__ float*)p.workspace);
        }
        if ASCEND_IS_AIV {
            return;
        }
        a1 = resource.l1Buf.template GetBufferByByte<Element>(0);
        b1 = resource.l1Buf.template GetBufferByByte<Element>(M * K * sizeof(Element));
        bias1 = resource.l1Buf.template GetBufferByByte<Bias>((M + N) * K * sizeof(Element));
        a2 = resource.l0ABuf.template GetBufferByByte<Element>(0);
        b2 = resource.l0BBuf.template GetBufferByByte<Element>(0);
        c = resource.l0CBuf.template GetBufferByByte<float>(0);
        bt = resource.btBuf.template GetBufferByByte<float>(0);
    }

    CATLASS_DEVICE
    void Run()
    {
        const bool alongD = s.dout() > s.ho();
        const uint32_t length = alongD ? s.dout() : s.ho();
        const uint32_t lines = alongD ? s.ho() : s.dout();
        const uint32_t rows = CeilDiv(length, M);
        const uint32_t cols = CeilDiv(s.alignCout(), N);
        const uint64_t count = uint64_t(s.batch()) * lines * rows * s.wo() * cols;
        uint32_t core = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            core /= AscendC::GetSubBlockNum();
        }
        const uint32_t step = SplitK(s) ? Min(SLOTS, uint32_t(AscendC::GetBlockNum())) : AscendC::GetBlockNum();
        if (core >= step) {
            return;
        }
        if (SplitK(s)) {
            scratch = scratch[core * SLOT_SIZE];
        }
        for (uint64_t idx = core; idx < count; idx += step) {
            uint64_t pos = idx / cols;
            uint32_t w = pos % s.wo();
            pos /= s.wo();
            uint32_t start = pos % rows * M;
            pos /= rows;
            uint32_t line = pos % lines;
            uint32_t co = idx % cols * N;
            Tile t{uint32_t(pos / lines),  alongD ? start : line,     alongD ? line : start, w, co,
                   Min(M, length - start), Min(N, s.alignCout() - co)};
            if ASCEND_IS_AIC {
                Compute(t, alongD);
            } else {
                Reduce(t, alongD);
            }
        }
    }

private:
    CATLASS_DEVICE
    void InitBias(Tile const& t)
    {
        typename BlockConv::CopyGmToL1Bias copyBias;
        typename BlockConv::CopyL1ToBT loadBias;
        auto padded = layout::VectorLayout(t.n);
        copyBias(bias1, bias[t.co], padded, layout::VectorLayout(Min(t.n, s.cout() - t.co)));
        // A fully padded tile must still produce bias, even if no tap is loaded.
        AscendC::InitConstValue(a2, AscendC::InitConstValueParams<Element>(1, 1, 0, 0));
        AscendC::InitConstValue(b2, AscendC::InitConstValueParams<Element>(1, t.n / C0, 0, 0));
        AscendC::PipeBarrier<PIPE_ALL>();
        loadBias(bt, bias1, padded, padded);
        AscendC::PipeBarrier<PIPE_ALL>();
        mma(c, a2, b2, bt, M, t.n, C0, true);
        if (SplitK(s)) {
            part = 0;
            for (uint32_t i = 1; i < PARTS; ++i) {
                mma(c[i * M * N], a2, b2, M, t.n, C0, true);
            }
        }
    }

    CATLASS_DEVICE
    void Compute(Tile const& t, bool alongD)
    {
        InitBias(t);
        const int64_t left = int64_t(t.w) * s.sW() - s.padleft();
        const uint32_t step = alongD ? s.sD() : s.sH();
        const uint32_t limit = alongD ? s.di() : s.hi();
        const uint64_t plane = uint64_t(s.hi()) * s.wi();
        const uint64_t pitch = (alongD ? plane * s.cin1() : s.wi()) * step;
        for (uint32_t kw = 0; kw < s.kw(); ++kw) {
            const int64_t w = left + int64_t(kw) * s.dW();
            if (w < 0 || w >= s.wi()) {
                continue;
            }
            for (uint32_t kd = 0; kd < s.kd(); ++kd) {
                int64_t d = int64_t(t.d) * s.sD() + int64_t(kd) * s.dD() - s.padhead();
                if (!alongD && (d < 0 || d >= s.di())) {
                    continue;
                }
                for (uint32_t kh = 0; kh < s.kh(); ++kh) {
                    int64_t h = int64_t(t.h) * s.sH() + int64_t(kh) * s.dH() - s.padtop();
                    if (alongD && (h < 0 || h >= s.hi())) {
                        continue;
                    }
                    // Intersect the strided sequence with the valid input interval.
                    int64_t first = alongD ? d : h;
                    int64_t begin = first < 0 ? (-first + step - 1) / step : 0;
                    if (begin >= t.m || first + begin * step >= limit) {
                        continue;
                    }
                    uint32_t valid = Min(uint64_t(t.m - begin), uint64_t((limit - 1 - first) / step + 1 - begin));
                    const uint64_t di = alongD ? d + begin * step : d;
                    const uint64_t hi = alongD ? h : h + begin * step;
                    const uint64_t xBase =
                        ((uint64_t(t.batch) * s.di() + di) * s.cin1() * plane + hi * s.wi() + w) * C0;
                    const uint64_t kBase = (uint64_t(kd) * s.cin1() * s.kh() + kh) * s.kw() + kw;
                    Gather(t, xBase, kBase, pitch, begin, valid);
                }
            }
        }
        Store(t, alongD);
    }

    CATLASS_DEVICE
    void Gather(Tile const& t, uint64_t xBase, uint64_t kBase, uint64_t pitch, uint32_t begin, uint32_t valid)
    {
        const uint64_t xStride = uint64_t(s.hi()) * s.wi() * C0;
        const uint64_t wStride = uint64_t(s.khkw()) * s.alignCout();
        for (uint32_t ci = 0; ci < s.cin1(); ci += K / C0) {
            const uint32_t blocks = Min(K / C0, s.cin1() - ci);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (valid < M) {
                AscendC::InitConstValue(a1, AscendC::InitConstValueParams<Element>(1, blocks * M, 0, 0));
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            for (uint32_t i = 0; i < blocks; ++i) {
                auto dst = a1[(i * M + begin) * C0];
                auto src = x[xBase + (ci + i) * xStride];
                if (pitch - 1 <= UINT16_MAX) {
                    AscendC::DataCopy(dst, src, AscendC::DataCopyParams(valid, 1, pitch - 1, 0));
                } else {
                    for (uint32_t r = 0; r < valid; ++r) {
                        AscendC::DataCopy(dst[r * C0], src[r * pitch * C0], C0);
                    }
                }
            }
            auto filter = weight[(kBase * s.alignCout() + ci * wStride + t.co) * C0];
            if (wStride - t.n <= UINT16_MAX) {
                AscendC::DataCopy(b1, filter, AscendC::DataCopyParams(blocks, t.n, wStride - t.n, 0));
            } else {
                for (uint32_t i = 0; i < blocks; ++i) {
                    AscendC::DataCopy(b1[i * t.n * C0], filter[i * wStride * C0], t.n * C0);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::LoadData2DParams load;
            load.srcStride = 1;
            load.repeatTimes = blocks;
            AscendC::LoadData(a2, a1, load);
            load.repeatTimes = blocks * t.n / C0;
            AscendC::LoadData(b2, b1, load);
            AscendC::PipeBarrier<PIPE_ALL>();
            mma(c[part * M * N], a2, b2, M, t.n, blocks * C0, false);
            if (SplitK(s)) {
                part = (part + 1) % PARTS;
            }
        }
    }

    CATLASS_DEVICE
    uint64_t OutputOffset(Tile const& t)
    {
        const uint64_t hw = uint64_t(s.ho()) * s.wo();
        return ((uint64_t(t.batch) * s.dout() + t.d) * s.alignCout() + t.co) * hw + (uint64_t(t.h) * s.wo() + t.w) * C0;
    }

    CATLASS_DEVICE
    void Store(Tile const& t, bool alongD)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::FixpipeParamsV220 fix;
        if (SplitK(s)) {
            fix.nSize = t.n;
            fix.mSize = M;
            fix.srcStride = M;
            fix.dstStride = t.n;
            for (uint32_t i = 0; i < PARTS; ++i) {
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(scratch[i * M * t.n], c[i * M * N], fix);
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(ready);
            Arch::CrossCoreWaitFlag<0x2, PIPE_FIX>(consumed);
            return;
        }
        const uint64_t hw = uint64_t(s.ho()) * s.wo();
        const uint64_t offset = OutputOffset(t);
        fix.nSize = C0;
        fix.mSize = t.m;
        fix.srcStride = M;
        const uint64_t stride = alongD ? hw * s.alignCout() : uint64_t(s.wo()) * C0;
        fix.dstStride = stride <= UINT32_MAX ? stride : C0;
        fix.quantPre = BlockConv::CopyL0CToGm::quantPre;
        for (uint32_t n = 0; n < t.n; n += C0) {
            if (stride <= UINT32_MAX) {
                AscendC::Fixpipe<Element, float, AscendC::CFG_ROW_MAJOR>(out[offset + n * hw], c[n * M], fix);
            } else {
                fix.mSize = 1;
                for (uint32_t r = 0; r < t.m; ++r) {
                    AscendC::Fixpipe<Element, float, AscendC::CFG_ROW_MAJOR>(
                        out[offset + n * hw + r * stride], c[n * M + r * C0], fix);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Each vector core reduces a disjoint band of rows. Only the first partial includes bias.
    CATLASS_DEVICE
    void Reduce(Tile const& t, bool alongD)
    {
        uint32_t rows = M / AscendC::GetSubBlockNum();
        uint32_t first = AscendC::GetSubBlockIdx() * rows;
        uint32_t count = rows * t.n;
        auto sum = resource.ubBuf.template GetBufferByByte<float>(0);
        auto tmp = resource.ubBuf.template GetBufferByByte<float>(M * N * sizeof(float));
        auto result = resource.ubBuf.template GetBufferByByte<Element>(2 * M * N * sizeof(float));
        Arch::CrossCoreWaitFlag<0x2, PIPE_MTE2>(ready);
        AscendC::DataCopy(sum, scratch[first * t.n], count);
        for (uint32_t i = 1; i < PARTS; ++i) {
            AscendC::DataCopy(tmp, scratch[(i * M + first) * t.n], count);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(sum, sum, tmp, count);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(consumed);
        AscendC::Cast(result, sum, AscendC::RoundMode::CAST_RINT, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint64_t hw = uint64_t(s.ho()) * s.wo();
        const uint64_t stride = alongD ? hw * s.alignCout() : uint64_t(s.wo()) * C0;
        const uint64_t offset = OutputOffset(t);
        for (uint32_t r = 0; r < rows && first + r < t.m; ++r) {
            for (uint32_t n = 0; n < t.n; n += C0) {
                AscendC::DataCopy(out[offset + (first + r) * stride + n * hw], result[r * t.n + n], C0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace Catlass::Conv::Block

#endif // CATLASS_CONV_BLOCK_BLOCK_CONV3D_GATHER_HPP
