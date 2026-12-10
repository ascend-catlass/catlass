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

#ifndef CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_POOL_HPP
#define CATLASS_EXAMPLES_105_ASCEND950_FAG_BACKWARD_KERNEL_POOL_HPP

#include <cstdint>
#include "kernel_operator.h"

namespace Catlass::Gemm::Kernel {

namespace fab {
namespace v2 {

enum class EvDom : uint8_t
{
    CC,
    M_MTE1,
    FIX_M,
    FILL,
    CREDIT,
    AIV_V_MTE3,
    AIV_MTE2_V,
    AIV_V_MTE2,
    AIV_MTE3_V,
};

struct EvDomSpec {
    uint8_t lo;
    uint8_t hi;
    uint16_t banned;
};

CATLASS_DEVICE constexpr EvDomSpec SpecOf(EvDom d)
{
    switch (d) {
        case EvDom::CC:
            return {0, 7, 0x0000};
        case EvDom::M_MTE1:
            return {0, 7, 0x0000};
        case EvDom::FIX_M:
            return {0, 7, 0x0000};
        case EvDom::FILL:
            return {0, 15, 0x0000};
        case EvDom::CREDIT:
            return {0, 9, 0x0000};
        case EvDom::AIV_V_MTE3:
            return {0, 7, 0x0000};
        case EvDom::AIV_MTE2_V:
            return {0, 7, 0x0020};
        case EvDom::AIV_V_MTE2:
            return {0, 7, 0x0000};
        case EvDom::AIV_MTE3_V:
            return {0, 7, 0x0000};
    }
    return {0, 0, 0xFFFF};
}

CATLASS_DEVICE constexpr bool IdOk(EvDom d, uint32_t id)
{
    const EvDomSpec s = SpecOf(d);
    return id >= s.lo && id <= s.hi && (((s.banned >> id) & 1u) == 0u);
}
enum class Buf : uint8_t
{
    L1_Q = 0,
    L1_K,
    L1_V,
    L1_dO,
    COUNT
};

constexpr uint8_t kBlockCredit = 5;
constexpr uint8_t kDepth = 3;
constexpr uint8_t kMinSlots = 3;
constexpr uint64_t kSyncMode = 4;

struct BufPlan {
    EvDom fill;
    uint8_t slots;
    uint8_t fillIds[4];
    uint8_t creditId;
    uint32_t slotBytes;
};

template <Buf B>
struct Trait {
    static constexpr BufPlan kPlan = {EvDom::FILL, 0, {0, 0, 0, 0}, 0xFF, 0};
};
template <>
struct Trait<Buf::L1_Q> {
    static constexpr BufPlan kPlan = {EvDom::FILL, 3, {2, 8, 10, 0}, kBlockCredit, 16u * 1024u};
};
template <>
struct Trait<Buf::L1_K> {
    static constexpr BufPlan kPlan = {EvDom::FILL, 3, {3, 9, 11, 0}, kBlockCredit, 16u * 1024u};
};
template <>
struct Trait<Buf::L1_V> {
    static constexpr BufPlan kPlan = {EvDom::FILL, 3, {6, 12, 13, 0}, kBlockCredit, 16u * 1024u};
};
template <>
struct Trait<Buf::L1_dO> {
    static constexpr BufPlan kPlan = {EvDom::FILL, 3, {4, 14, 15, 0}, kBlockCredit, 16u * 1024u};
};

CATLASS_DEVICE constexpr BufPlan PlanOf(Buf b)
{
    switch (b) {
        case Buf::L1_Q:
            return Trait<Buf::L1_Q>::kPlan;
        case Buf::L1_K:
            return Trait<Buf::L1_K>::kPlan;
        case Buf::L1_V:
            return Trait<Buf::L1_V>::kPlan;
        case Buf::L1_dO:
            return Trait<Buf::L1_dO>::kPlan;
        default:
            return {EvDom::FILL, 0, {0, 0, 0, 0}, 0xFF, 0};
    }
}

CATLASS_DEVICE constexpr bool FillLedgerOk()
{
    uint32_t used = 0;
    for (uint8_t b = 0; b < (uint8_t)Buf::COUNT; ++b) {
        const BufPlan p = PlanOf((Buf)b);
        if (p.slots < kMinSlots || p.slots > 4) {
            return false;
        }
        for (uint8_t s = 0; s < p.slots; ++s) {
            const uint32_t id = p.fillIds[s];
            if (!IdOk(p.fill, id)) {
                return false;
            }
            if (((used >> id) & 1u) != 0u) {
                return false;
            }
            used |= (1u << id);
        }
    }
    return true;
}

CATLASS_DEVICE constexpr bool CreditLedgerOk()
{
    for (uint8_t b = 0; b < (uint8_t)Buf::COUNT; ++b) {
        const BufPlan p = PlanOf((Buf)b);
        if (p.creditId == 0xFF) {
            continue;
        }
        if (!IdOk(EvDom::CREDIT, p.creditId)) {
            return false;
        }
    }
    return true;
}

static_assert(FillLedgerOk(), "fill id ledger is inconsistent");
static_assert(CreditLedgerOk(), "credit id out of range (0-9)");
static_assert(kBlockCredit <= 9, "block credit id must be <= 9");
static_assert(!IdOk(EvDom::FILL, 99), "IdOk must reject an out-of-range id");
#ifdef FAB_V2_HAVE_EV
static_assert(kSyncMode == Catlass::Gemm::Block::FAG950::SYNC_MODE, "SYNC_MODE must match FAG950");
static_assert(
    Trait<Buf::L1_Q>::kPlan.fillIds[0] == Catlass::Gemm::Block::FAG950::L1Q_QK_A, "Q slot 0 must use an active id");
static_assert(
    Trait<Buf::L1_K>::kPlan.fillIds[0] == Catlass::Gemm::Block::FAG950::L1Q_QK_B, "K slot 0 must use an active id");
static_assert(
    Trait<Buf::L1_V>::kPlan.fillIds[0] == Catlass::Gemm::Block::FAG950::L1Q_PV_B, "V slot 0 must use an active id");
static_assert(
    Trait<Buf::L1_dO>::kPlan.fillIds[0] == Catlass::Gemm::Block::FAG950::L1Q_DV_DO, "dO slot 0 must use an active id");
static_assert(
    kBlockCredit != Catlass::Gemm::Block::FAG950::L1Q_DO_SLOT0 &&
        kBlockCredit != Catlass::Gemm::Block::FAG950::L1Q_DO_SLOT1,
    "block credit must not reuse a dO slot id");
#endif
template <Buf B>
class Pool {
public:
    static constexpr BufPlan kP = Trait<B>::kPlan;

    CATLASS_DEVICE static constexpr uint32_t SlotOf(int64_t seq)
    {
        const int64_t m = static_cast<int64_t>(kP.slots);
        return static_cast<uint32_t>(((seq % m) + m) % m);
    }
    CATLASS_DEVICE static constexpr uint8_t FillId(int64_t seq)
    {
        return kP.fillIds[SlotOf(seq)];
    }
    CATLASS_DEVICE static constexpr uint32_t ByteOffset(int64_t seq)
    {
        return SlotOf(seq) * kP.slotBytes;
    }

    CATLASS_DEVICE static void MarkFilled(int64_t seq)
    {
        static_assert(IdOk(kP.fill, kP.fillIds[0]), "fill id out of range");
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(FillId(seq));
    }
    CATLASS_DEVICE static void WaitFilled(int64_t seq)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(FillId(seq));
    }
};

CATLASS_DEVICE void BlockRelease()
{
    static_assert(IdOk(EvDom::CREDIT, kBlockCredit), "block credit id out of range");
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kBlockCredit);
}
CATLASS_DEVICE void BlockWaitCredit()
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kBlockCredit);
}

enum class Stage : uint8_t
{
    S_READY,
    dp_READY,
    dS_READY,
    dp_FREE
};

template <Stage S>
struct FenceSpec {
    static constexpr uint8_t kId = 0xFF;
    static constexpr bool kAicToAiv = false;
    static constexpr bool kTwin = false;
};
template <>
struct FenceSpec<Stage::S_READY> {
    static constexpr uint8_t kId = 2;
    static constexpr bool kAicToAiv = true;
    static constexpr bool kTwin = true;
};
template <>
struct FenceSpec<Stage::dp_READY> {
    static constexpr uint8_t kId = 0;
    static constexpr bool kAicToAiv = true;
    static constexpr bool kTwin = true;
};
template <>
struct FenceSpec<Stage::dS_READY> {
    static constexpr uint8_t kId = 4;
    static constexpr bool kAicToAiv = false;
    static constexpr bool kTwin = true;
};
template <>
struct FenceSpec<Stage::dp_FREE> {
    static constexpr uint8_t kId = 7;
    static constexpr bool kAicToAiv = false;
    static constexpr bool kTwin = true;
};

template <Stage S>
CATLASS_DEVICE void Fence()
{
    using FS = FenceSpec<S>;
    static_assert(IdOk(EvDom::CC, FS::kId), "Fence CC id must be in 0-7");
    if (FS::kAicToAiv) {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(FS::kId);
            if (FS::kTwin) {
                AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(16 + FS::kId);
            }
        }
        if ASCEND_IS_AIV {
            AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_V>(FS::kId);
        }
    } else {
        if ASCEND_IS_AIV {
            AscendC::CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(FS::kId);
        }
        if ASCEND_IS_AIC {
            AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_MTE1>(FS::kId);
            if (FS::kTwin) {
                AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_MTE1>(16 + FS::kId);
            }
        }
    }
}

template <Buf B>
CATLASS_DEVICE void FabV2SelfTestSeq(int64_t seq)
{
    Pool<B>::MarkFilled(seq);
    Pool<B>::WaitFilled(seq);
    (void)Pool<B>::ByteOffset(seq + 7);
}

[[maybe_unused]] CATLASS_DEVICE void FabV2SelfTest()
{
    FabV2SelfTestSeq<Buf::L1_Q>(0);
    FabV2SelfTestSeq<Buf::L1_K>(0);
    FabV2SelfTestSeq<Buf::L1_V>(0);
    FabV2SelfTestSeq<Buf::L1_dO>(0);
    Fence<Stage::S_READY>();
    Fence<Stage::dp_READY>();
    Fence<Stage::dS_READY>();
    Fence<Stage::dp_FREE>();
}

} // namespace v2
} // namespace fab

} // namespace Catlass::Gemm::Kernel

#endif
