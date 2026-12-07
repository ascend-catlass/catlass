/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file block_mmad_fag_kv_ascend950.hpp
 * @brief BlockMmadFAGKV950: dK = dS^T @ Q (MM4) and dV = P^T @ dO (MM5).
 *
 * Event ids, L0 slots and L1 ownership come from fag_ascend950_events.hpp;
 * this header includes no other FAG block component.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_KV_ASCEND950_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_KV_ASCEND950_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"
#include "catlass/gemm/block/fag_ascend950_events.hpp"

namespace Catlass::Gemm::Block {

// ---- BlockMmadFAGKV950: dK = dS^T @ Q (MM4) and dV = P^T @ dO (MM5) ----
template <class DispatchPolicy_, class TileCopy_, class TileMmad_>
struct BlockMmadFAGKV950 {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    static constexpr uint32_t HEAD_SIZE = DispatchPolicy::HEAD_SIZE;
    using ElementA = typename TileCopy::ElementA; // dS (half/bf16)
    using ElementB = typename TileCopy::ElementB; // Q (half/bf16)
    using ElementC = float;                       // dK
    using ElementAccumulator = typename TileCopy::ElementAccumulator;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A; // zN (half RowMajor -> zN)
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B; // zN (half RowMajor -> zN)
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B; // nZ
    // MM4: C = dS^T @ Q = [s2, s1] @ [s1, headSize] -> [s2, headSize]
    static constexpr uint32_t L1_TILE_M = 128; // s2 (dK rows)
    static constexpr uint32_t L1_TILE_K = 128; // s1 (dS columns / Q rows)
    static constexpr uint32_t L1_TILE_N = HEAD_SIZE;
    static constexpr uint32_t L0_TILE_M = L1_TILE_M;
    static constexpr uint32_t L0_TILE_K = L1_TILE_K;
    static constexpr uint32_t L0_TILE_N = L1_TILE_N;
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_K * L1_TILE_N * sizeof(ElementB); // 128*128*2 = 32KB (Q L1)
    static constexpr uint32_t L0A_TILE_SIZE = L1_TILE_M * L1_TILE_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L1_TILE_K * L1_TILE_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L1_TILE_M * L1_TILE_N * sizeof(ElementC);
    static constexpr uint32_t M_ALIGN = 16;
    // Event ids are anchored to the FAG950 table; calls pass an explicit evBase:
    //   DK = KV_DK_EVBASE(4) -> FIX 4 / M_MTE1 {5,6} / L1Q 7 (clean domain)
    //   DV = KV_DV_EVBASE(1) -> FIX 1 / M_MTE1 {2,3}=CELL_L0B0/1 aliases / L1Q 4
    // When three objects coexist, Init must not consume sibling tokens out of order.
    // L0 global slot tokens (H<=128): {s}/{2+s}, primed/drained centrally by QK;
    //   evL0A_/evL0B_ are used only for H>128.
    static constexpr uint32_t L0_SLOTS = (HEAD_SIZE <= 128) ? 2 : 1;
    static constexpr bool NEW_UF = (HEAD_SIZE != 64);
    uint32_t evL1K_ =
        Catlass::Gemm::Block::FAG950::KV_DK_EVBASE + 3; // default DK domain (7); overwritten by Init(evBase)
    uint32_t evL0C_ = Catlass::Gemm::Block::FAG950::KV_DK_EVBASE;
    uint32_t evL0A_ = Catlass::Gemm::Block::FAG950::KV_DK_EVBASE + 1;
    uint32_t evL0B_ = Catlass::Gemm::Block::FAG950::KV_DK_EVBASE + 2;
    CATLASS_DEVICE
    BlockMmadFAGKV950()
    {}
    // externalL1B: the caller owns loading and freeing the L1 B slot (Q/dO) via the
    //   PrefetchL1B/WaitL1B depth-1 protocol. Init does not prime the MTE1_MTE2 token
    //   and the destructor does not reclaim it; the caller must prime it once with
    //   Set(MTE1_MTE2, evL1K) before the first exec.
    // kernelOwnedFree: a stronger externalL1B. The caller also owns the ⑥ evL1K Set,
    //   used when MM4 reads QK's A double slots directly.
    CATLASS_DEVICE
    void Init(
        Catlass::Arch::Resource<ArchTag>& resource, uint32_t& l1BufAddrStart, uint32_t l0COffset,
        uint32_t evBase = Catlass::Gemm::Block::FAG950::KV_DK_EVBASE, bool externalL1B = false,
        bool kernelOwnedFree = false, uint32_t l0aEv = UINT32_MAX,
        uint32_t l0bEv = UINT32_MAX) //  token relocation override for H>128
    {
        extL1B_ = externalL1B;
        kOfree_ = kernelOwnedFree;
        evL1K_ = evBase + 3;
        evL0C_ = evBase;
        evL0A_ = (l0aEv == UINT32_MAX) ? (evBase + 1) : l0aEv;
        evL0B_ = (l0bEv == UINT32_MAX) ? (evBase + 2) : l0bEv;
        // L1 Q tile (the dS L1 tile is passed in; this class owns the Q L1 tile).
        l1BTensor_ = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart);
        l1BufAddrStart += L1B_TILE_SIZE;
        //  L0A/L0B: two slots for H<=128, one slot for H>128.
        for (uint32_t s = 0; s < L0_SLOTS; ++s) {
            l0ATensor_[s] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_TILE_SIZE * s);
            l0BTensor_[s] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_TILE_SIZE * s);
        }
        l0CTensor_ = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(l0COffset);
        if (!extL1B_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evL1K_);
        }
        // L0C gate is per-chain (H<=128). Init does not self-arm: an early arm absorbs
        //   the ⑦ landing token, making the chain-head isInitC Wait ineffective and
        //   leaving inter-chain ordering to timing slack.
        //   Account: one kernel-level prime + one ⑦ per f tail;
        //   consumed by one isInitC Wait per f head. The final tail leaves one arm,
        //   which dies with the kernel.
        if constexpr (L0_SLOTS == 1) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(evL0C_);
        }
        if constexpr (L0_SLOTS == 1) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0A_);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evL0B_);
        }
        inited_ = true;
    }
    CATLASS_DEVICE
    ~BlockMmadFAGKV950()
    {
        // Per-chain gate (H<=128): the destructor does not wait on L0C; the ⑦ landing
        //   token is left for the next chain head.
        if (inited_) {
            if (!extL1B_) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evL1K_);
            }
            if constexpr (L0_SLOTS == 1) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(evL0C_);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0A_);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evL0B_);
            }
        }
    }
    // actualShape = (s2Real, headSize, s1Real) -> (blockM, blockN, blockK)
    // isInitC: first s1 block (initC=true); later s1 blocks accumulate in L0C.
    // isLastS1: last s1 block, writes dK from L0C to GM.
    // l1BReady: true means B is already in the L1 slot (caller PrefetchL1B+WaitL1B); skip ①.
    template <class TensorL1DS, class TensorGmQ, class TensorGmDK, class Shape>
    CATLASS_DEVICE void operator()(
        TensorL1DS& tensorL1DS, TensorGmQ& tensorGmQ, TensorGmDK& tensorGmDK, Shape& actualShape, bool isInitC,
        bool isLastS1, bool atomicAdd = false, bool l1BReady = false, uint32_t l0Slot = 0)
    {
        int32_t blockM = tla::get<0>(actualShape); // s2Real
        int32_t blockN = tla::get<1>(actualShape); // headSize
        int32_t blockK = tla::get<2>(actualShape); // s1Real
        const uint32_t l0S = (L0_SLOTS == 2) ? (l0Slot & 1) : 0;
        const uint32_t evSlotA = (L0_SLOTS == 2) ? l0S : evL0A_;
        const uint32_t evSlotB = (L0_SLOTS == 2) ? 2 + l0S : evL0B_;
        // ① Q GM->L1 (once per (s1 block, s2 block); skipped when l1BReady)
        auto layoutBInL1 = tla::MakeLayout<ElementB, LayoutTagL1B>(blockK, blockN);
        auto tensorL1B = tla::MakeTensor(l1BTensor_, layoutBInL1, Catlass::Arch::PositionL1{});
        if (!l1BReady) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evL1K_);
            {
                using CopyGmToL1BOp = typename TileCopy::template CopyGmToL1B<TensorGmQ>;
                CopyGmToL1BOp copyGmToL1B;
                auto tensorL1TileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
                auto tensorGmTileB = tla::GetTile(tensorGmQ, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
                copyGmToL1B(tensorL1TileB, tensorGmTileB);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evL1K_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evL1K_);
        }
        // ② Wait for L0C to be free (consumes the Init/previous-block FIX_M token)
        if constexpr (!NEW_UF) {
            if (isInitC) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(evL0C_);
            }
        }
        //  H<=128: L0C ordering is handled by the unitFlag chain; scalar gates removed
        auto layoutInL0C = tla::MakeLayoutL0C(blockM, blockN);
        auto tensorL0C = tla::MakeTensor(l0CTensor_, layoutInL0C, Catlass::Arch::PositionL0C{});
        // ③ dS L1->L0A transpose: read the zN [s1,s2] dS tile as nZ [s2,s1] = dS^T.
        //    Instantiate TileCopyTla<Arch, nZ source, zN destination> directly to use
        //    the nZ->zN transpose specialization (TileCopy::CopyL1ToL0A is fixed zN->zN).
        auto layoutAInL0 = tla::MakeLayout<ElementA, layout::zN>(blockM, blockK);
        auto tensorL0A = tla::MakeTensor(l0ATensor_[l0S], layoutAInL0, Catlass::Arch::PositionL0A{});
        auto tensorL1TileA = tla::GetTile(tensorL1DS, tla::MakeCoord(0, 0), tla::MakeShape(blockM, blockK));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evSlotA);
        {
            using CopyL1ToL0ATranspose = Gemm::Tile::TileCopyTla<ArchTag, decltype(tensorL1TileA), decltype(tensorL0A)>;
            CopyL1ToL0ATranspose copyL1ToL0AT;
            copyL1ToL0AT(tensorL0A, tensorL1TileA);
        }
        // ④ Q L1->L0B
        auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(blockK, blockN);
        auto tensorL0B = tla::MakeTensor(l0BTensor_[l0S], layoutBInL0, Catlass::Arch::PositionL0B{});
        auto tensorL1TileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(blockK, blockN));
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evSlotB);
        copyL1ToL0B(tensorL0B, tensorL1TileB);
        // ⑤ Mmad (initC accumulates across s1)
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(evL0C_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(evL0C_);
        uint32_t tileM = (blockM == 1 ? M_ALIGN : blockM);
        uint32_t tileN = blockN;
        uint32_t tileK = blockK;
        // Resident chain: EN_OUTER(2) mid-chain, EN_OUTER_LAST(3) at the tail
        const uint8_t mmUf = NEW_UF ? (isLastS1 ? 3 : 2) : 0;
        tileMmad(tensorL0C, tensorL0A, tensorL0B, tileM, tileN, tileK, isInitC, mmUf);
        // ⑥ Release L0A/L0B/L1K (L0 tokens are slot tokens)
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evSlotA);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evSlotB);
        if (!(extL1B_ && kOfree_)) { //  B-slot free token is owned by the kernel
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evL1K_);
        }
        // ⑦ Last s1: write dK from L0C to GM (single writer)
        if (isLastS1) {
            if constexpr (NEW_UF) {
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<ElementC>();
                }
                using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorGmDK>;
                CopyL0CToDst copyL0CToDst;
                copyL0CToDst(tensorGmDK, tensorL0C, mmUf, Catlass::Gemm::Tile::FixpipeInstr{});
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
            } else {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(evL0C_);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(evL0C_);
                using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorGmDK>;
                CopyL0CToDst copyL0CToDst;
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<ElementC>();
                }
                copyL0CToDst(tensorGmDK, tensorL0C);
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(evL0C_);
            }
        }
    }

private:
    bool extL1B_ = false; // caller owns the L1 B slot token
    bool kOfree_ = false; // caller also owns the ⑥ evL1K Set
    bool inited_ = false; // Init executed (dtor guard)
    AscendC::LocalTensor<ElementB> l1BTensor_;
    AscendC::LocalTensor<ElementA> l0ATensor_[2]; //  slot list
    AscendC::LocalTensor<ElementB> l0BTensor_[2];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor_;
    CopyL1ToL0B copyL1ToL0B;
    TileMmad tileMmad;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_FAG_KV_ASCEND950_HPP
