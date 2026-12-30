/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef OPTEST_CATLASS_KERNEL_PREBUILT_H
#define OPTEST_CATLASS_KERNEL_PREBUILT_H

#include <string>

#include <cstdint>
#include <vector>

#include <acl/acl.h>

#include "catlass_kernel_jit.h"

namespace CatlassKernel {

/**
 * @brief Runtime parameters shared by prebuilt numbered examples.
 */
struct PrebuiltParams {
    std::vector<uint8_t*> inputAddr;  ///< Input buffer addresses.
    std::vector<uint8_t*> outputAddr; ///< Output buffer addresses.
};

/**
 * @brief Runtime parameters for convolution examples.
 */
struct ConvDgradParams : PrebuiltParams {
    aclDataType dataType;
    std::vector<int64_t> inputShape, gradOutputShape, weightShape;
    std::vector<int64_t> stride, padding, dilation;
    int64_t groups;
};

// Dgrad blockNum is reserved; the static launcher selects the actual core count.
// stream must be the current Torch NPU stream used by the workspace allocator.
__attribute__((weak)) void Ascend950Conv3dDgrad(uint32_t blockNum, aclrtStream stream, const ConvDgradParams& params);
__attribute__((weak)) void Ascend950Conv2dDgrad(uint32_t blockNum, aclrtStream stream, const ConvDgradParams& params);

struct ConvParams : public PrebuiltParams {
    aclDataType inputDataType = aclDataType::ACL_FLOAT16;  ///< Input tensor element type.
    aclDataType biasDataType = aclDataType::ACL_FLOAT;     ///< Bias tensor element type.
    aclDataType outputDataType = aclDataType::ACL_FLOAT16; ///< Output tensor element type.
    std::vector<uint32_t> fmapRelated;                     ///< Feature-map dimensions.
    std::vector<uint32_t> filterRelated;                   ///< Filter dimensions.
    std::vector<uint32_t> strideList;                      ///< Convolution strides.
    std::vector<uint32_t> padList;                         ///< Padding values.
    std::vector<uint32_t> dilationList;                    ///< Dilation values.
};

struct ConvWgradTParams {
    aclDataType inputDataType = ACL_FLOAT16;
    aclDataType outputDataType = ACL_FLOAT16; ///< Output tensor element type.
    bool identity = false;
    bool enableHighPrec = false;
};

/** Runtime inputs for native NCHW/NCDHW weight gradients, groups=1. */
struct ConvWgradParams : public PrebuiltParams {
    ConvWgradTParams tparams;
    std::vector<uint32_t> inputShape;
    std::vector<uint32_t> gradOutputShape;
    std::vector<uint32_t> kernelSize;
    std::vector<uint32_t> stride;
    std::vector<uint32_t> padding;
    std::vector<uint32_t> dilation;
    uint32_t splitk = 1;
    uint8_t* accumulator = nullptr;
    size_t accumulatorBytes = 0;
};

__attribute__((weak)) void Ascend950Conv2dWgrad(uint32_t blockNum, aclrtStream stream, const ConvWgradParams& params);
__attribute__((weak)) void Ascend950Conv3dWgrad(uint32_t blockNum, aclrtStream stream, const ConvWgradParams& params);
__attribute__((weak)) bool CanImplementAscend950Conv2dWgrad(const ConvWgradParams& params);
__attribute__((weak)) bool CanImplementAscend950Conv3dWgrad(const ConvWgradParams& params);

/**
 * @brief Runtime parameters for flash-attention style examples.
 */
struct FlashAttentionParams : public PrebuiltParams {
    uint32_t qNtokens = 0;              ///< Total Q tokens for variable-length input.
    uint32_t batch = 0;                 ///< Batch size.
    uint32_t qSeqlen = 0;               ///< Q sequence length.
    uint32_t kvSeqlen = 0;              ///< KV sequence length.
    uint32_t numHeads = 0;              ///< Number of Q heads.
    uint32_t kvHeads = 0;               ///< Number of KV heads.
    uint32_t embeddingSize = 0;         ///< Per-head embedding dimension.
    uint32_t isVariedLen = 0;           ///< Whether variable-length input is used.
    uint32_t maskType = 0;              ///< Mask mode.
    uint32_t blockSize = 128;           ///< Tile block size.
    aclDataType dataType = ACL_FLOAT16; ///< Input/output element type.
};

/**
 * @brief Runtime parameters for example 78_x_attention.
 */
struct XAttentionParams : public PrebuiltParams {
    uint32_t numTokens = 0;             ///< Total query tokens (batch * beam size).
    uint32_t batch = 0;                 ///< Batch size.
    uint32_t beamSize = 0;              ///< Number of beams per batch.
    uint32_t sharedKvSeqLen = 0;        ///< Shared KV sequence length used for host tiling.
    uint32_t numHeads = 0;              ///< Number of query heads.
    uint32_t kvHeads = 0;               ///< Number of key/value heads.
    uint32_t embeddingSize = 0;         ///< Per-head embedding dimension.
    uint32_t maxDecodeStep = 0;         ///< Capacity of each unshared decode cache.
    bool sharedPaged = true;            ///< True for shared paged + unshared continuous cache.
    float scaleValue = 0.0f;            ///< Attention scale; zero selects 1/sqrt(embeddingSize).
    aclDataType dataType = ACL_FLOAT16; ///< Input/output element type.
    uint64_t workspaceSize = 0;        ///< Prepared scratch allocation size in bytes.
    std::vector<uint8_t> tilingHost;    ///< Packed tiling owned through its host-to-device copy.
    uint8_t* workspaceAddr = nullptr;  ///< Caller-owned device scratch.
    uint8_t* tilingAddr = nullptr;     ///< Caller-owned device tiling.
};

/**
 * @brief Runtime parameters for MLA examples.
 */
struct MlaParams : public FlashAttentionParams {
    uint32_t qRopeHeadDim = 0;               ///< Q rope head dimension.
    uint32_t kvRopeHeadDim = 0;              ///< KV rope head dimension.
    uint32_t numBlocks = 0;                  ///< Total paged KV cache blocks.
    std::vector<int32_t> qSeqHost;           ///< Host-side Q sequence lengths for tiling.
    std::vector<int32_t> kvSeqHost;          ///< Host-side KV sequence lengths for tiling.
    mutable std::vector<uint8_t> outputHost; ///< Host-side output staging buffer.
};

/**
 * @brief Runtime parameters for example 107_ascend950_mla.
 */
struct Ascend950MlaParams : public PrebuiltParams {
    aclDataType dataType = ACL_FLOAT16;
    uint8_t* sAddr = nullptr;
    uint8_t* pAddr = nullptr;
    uint8_t* oTmpAddr = nullptr;
    uint8_t* oUpdateAddr = nullptr;
    uint8_t* oCoreTmpAddr = nullptr;
    uint8_t* lAddr = nullptr;
    uint8_t* metadataAddr = nullptr;
};

/**
 * @brief Runtime parameters for flash-attention style examples.
 */
struct FlashAttentionChunkPrefillParams : public PrebuiltParams {
    uint32_t qNtokens = 0;        ///< Total Q tokens for variable-length input.
    uint32_t batch = 0;           ///< Batch size.
    uint32_t qSeqlen = 0;         ///< Q sequence length.
    uint32_t kvSeqlen = 0;        ///< KV sequence length.
    uint32_t numHeads = 0;        ///< Number of Q heads.
    uint32_t kvHeads = 0;         ///< Number of KV heads.
    uint32_t qkembeddingSize = 0; ///< Per-head embedding dimension.
    uint32_t vembeddingSize = 0;  ///< Per-head embedding dimension.
    uint32_t isVariedLen = 0;     ///< Whether variable-length input is used.
    uint32_t maskType = 0;        ///< Mask mode.
    uint32_t blockSize = 128;     ///< Tile block size.
    uint32_t numBlocks = 2048;    ///< Tile block num.
    std::string cacheLayout = "nd";
    aclDataType dataType = ACL_FLOAT16; ///< Input/output element type.
};

/**
 * @brief Runtime parameters for example 81_ascend950_rain_fusion_attention.
 */
struct RainFusionAttentionParams : public PrebuiltParams {
    uint32_t batch = 0;
    uint32_t numHeads = 0;
    uint32_t kvHeads = 0;
    uint32_t embeddingSize = 0;
    uint32_t blockShapeX = 128;
    uint32_t blockShapeY = 128;
    uint32_t maxKvBlockNum = 0;
    uint32_t totalQsBlockNum = 0;
    uint32_t maxQSeqlen = 0;
    uint32_t maxKvSeqlen = 0;
    uint32_t maskType = 0;
    float scaleValue = 0.0f;
    uint32_t qInputLayout = 0;
    uint32_t kvInputLayout = 0;
    uint32_t isVariedLen = 0;
    aclDataType dataType = ACL_FLOAT16;
    std::vector<int64_t> qSeqHost;
    std::vector<int64_t> kvSeqHost;
};

/**
 * @brief Reserved prebuilt interface for example 19_mla.
 */
__attribute__((weak)) void Mla(const uint32_t blockNum, aclrtStream stream, const MlaParams& params);

/**
 * @brief Prebuilt interface for example 107_ascend950_mla (fixed tile configuration).
 */
__attribute__((weak)) void Ascend950Mla(const uint32_t blockNum, aclrtStream stream, const Ascend950MlaParams& params);

/**
 * @brief Reserved prebuilt interface for example 23_flash_attention_infer.
 */
__attribute__((weak)) void FlashAttentionInfer(
    const uint32_t blockNum, aclrtStream stream, const FlashAttentionParams& params);

/**
 * @brief Reserved prebuilt interface for example 78_x_attention.
 */
__attribute__((weak)) void PrepareXAttention(const uint32_t blockNum, XAttentionParams& params);

__attribute__((weak)) void XAttention(
    const uint32_t blockNum, aclrtStream stream, const XAttentionParams& params);

/**
 * @brief Reserved prebuilt interface for example 24_conv_bias.
 */
__attribute__((weak)) void ConvBias(const uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Reserved prebuilt interface for example 33_basic_conv2d.
 */
__attribute__((weak)) void BasicConv2d(const uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Reserved prebuilt interface for example 33_basic_conv2d(conv2d_bias_silu).
 */
__attribute__((weak)) void Conv2dBiasSilu(const uint32_t blockNum, aclrtStream stream, const ConvParams& params);
__attribute__((weak)) void Conv2dBiasSiluFp16(const uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Reserved prebuilt interface for example 40_flash_attention_infer_tla.
 */
__attribute__((weak)) void FlashAttentionInferTLA(
    const uint32_t blockNum, aclrtStream stream, const FlashAttentionParams& params);

/**
 * @brief Reserved prebuilt interface for example 49_ascend950_flash_attention_infer.
 */
__attribute__((weak)) void Ascend950FlashAttentionInfer(
    const uint32_t blockNum, aclrtStream stream, const FlashAttentionParams& params);

/** @brief Prebuilt interface for example 106_ascend950_conv3d.
 * ConvParams dimensions: fmap/weight are NCDHW/OIDHW; attributes are D/H/W.
 */
__attribute__((weak)) void Ascend950Conv3d(uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Reserved prebuilt interface for example 56_ascend950_basic_conv2d_tla.
 */
__attribute__((weak)) void Ascend950BasicConv2dTLA(
    const uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Reserved prebuilt interface for example 56_ascend950_basic_conv2d_tla(conv2d_bias_silu).
 */
__attribute__((weak)) void Ascend950Conv2dBiasSilu(
    const uint32_t blockNum, aclrtStream stream, const ConvParams& params);

/**
 * @brief Runtime parameters for Ascend950 MXFP8 flash attention examples.
 */
struct Ascend950MxFp8FlashAttentionParams : public FlashAttentionParams {
    uint32_t usePscale = 0; ///< Whether to use P matrix quantization scale.
};

/**
 * @brief Prebuilt interface for example 72_ascend950_fp8_mx_flash_attention_infer.
 */
__attribute__((weak)) void Ascend950MxFp8FlashAttentionInfer(
    const uint32_t blockNum, aclrtStream stream, const Ascend950MxFp8FlashAttentionParams& params);

/**
 * @brief Prebuilt interface for example 29_a2_fp8_e4m3_matmul.
 */
extern "C" __attribute__((weak)) void A2Fp8E4M3Matmul(
    const uint32_t blockNum, aclrtStream stream, const TParams& tParams, const MatmulParams& params);

/**
 * @brief Reserved prebuilt interface for example 70_ascend950_flash_attention_chunk_prefill.
 */
__attribute__((weak)) void FlashAttentionChunkPrefill(
    const uint32_t blockNum, aclrtStream stream, const FlashAttentionChunkPrefillParams& params);

/**
 * @brief Reserved prebuilt interface for example 81_ascend950_rain_fusion_attention.
 */
__attribute__((weak)) void RainFusionAttention(
    const uint32_t blockNum, aclrtStream stream, const RainFusionAttentionParams& params);

/**
 * @brief Runtime parameters for example 83_ascend950_hstu_infer.
 *
 * HSTU inference attention: replaces softmax with scaled SiLU activation
 * (P = siluScale * S * sigmoid(S)). Supports NTD/TND layouts and paged KV
 * cache (NHD layout with block table indirection).
 *
 * inputAddr[0]: per-batch cumulative Q sequence lengths (int64, batch+1).
 * inputAddr[1]: per-batch cumulative KV sequence lengths (int64, batch+1).
 * inputAddr[2]: query tensor.
 * inputAddr[3]: key tensor.
 * inputAddr[4]: value tensor.
 * inputAddr[5]: paged KV block table (uint32 [batch, maxNumBlocks]).
 * outputAddr[0]: output tensor (same layout as query).
 */
struct HstuInferParams : public PrebuiltParams {
    uint32_t qNtokens = 0;             ///< Total Q tokens across batches (from cumulative lengths).
    uint32_t batch = 0;                ///< Batch size.
    uint32_t numHeads = 0;             ///< Number of Q heads.
    uint32_t kvHeads = 0;              ///< Number of KV heads (must equal numHeads).
    uint32_t embeddingSize = 0;        ///< Per-head embedding dimension (256 for best performance).
    uint32_t maxKvSeqlen = 0;          ///< Max KV sequence length across batches (paged mode only).
    uint32_t numPagedBlocks = 0;       ///< Total paged KV cache blocks (paged mode only).
    uint32_t pagedBlockSize = 0;       ///< Paged block size, 0 disables paged KV cache.
    uint32_t maskType = 0;             ///< 0: no mask; 1: causal multiplicative mask.
    float siluScale = 0.1f;            ///< SiLU activation scale.
    std::string layout = "TND";        ///< Q/O layout: "TND" or "NTD".
    aclDataType dataType = ACL_FLOAT16; ///< Input/output element type (fp16 only).
};

/**
 * @brief Reserved prebuilt interface for example 83_ascend950_hstu_infer.
 */
__attribute__((weak)) void Ascend950HstuInfer(
    const uint32_t blockNum, aclrtStream stream, const HstuInferParams& params);

/**
 * @brief Broadcast MatMul with Per-Block Quantization（Ascend 950 TLA）。
 * @param blockNum  启用的 AI Core 数量。
 * @param stream    ACL 计算流。
 * @param params    运行期参数（M/N/K/batch、地址）。
 */
__attribute__((weak)) void BroadcastMatmulPerblockQuant(
    const uint32_t blockNum, aclrtStream stream, const MatmulParams& params);

/**
 * @brief Runtime parameters for matrix inverse example 78_matrix_inverse.
 *
 * Computes the inverse of a square matrix A (N×N) in-place using LU decomposition
 * with partial pivoting. The input matrix A is overwritten with its inverse A^{-1}.
 * The pivot array is allocated internally as workspace.
 *
 * inputAddr[0]: pointer to input matrix A (N×N, row-major)
 */
struct MatrixInverseParams : public PrebuiltParams {
    uint32_t N = 0;                   ///< Matrix dimension (N for N×N matrix).
    aclDataType dataType = ACL_FLOAT; ///< Element type of matrix A.
};

/**
 * @brief Reserved prebuilt interface for example 78_matrix_inverse.
 */
__attribute__((weak)) void MatrixInverse(
    const uint32_t blockNum, aclrtStream stream, const MatrixInverseParams& params);

/**
 * @brief Runtime parameters for flash-attention gradient (FAG) examples.
 *
 * FlashAttentionScoreGrad computes dQ/dK/dV given the forward cached results
 * (out and softmax log-sum-exp) plus the output gradient dout.
 *
 * inputAddr layout (TND):
 *   [0] cu_seq_qlen  (int64, prefix-sum of per-batch Q lengths)
 *   [1] cu_seq_kvlen (int64, prefix-sum of per-batch KV lengths)
 *   [2] dout         (half/bf16, (totalQ, numHeads, qkHeadDim))
 *   [3] q            (half/bf16, (totalQ, numHeads, qkHeadDim))
 *   [4] k            (half/bf16, (totalKV, kvHeads, qkHeadDim))
 *   [5] v            (half/bf16, (totalKV, kvHeads, vHeadDim))
 *   [6] out          (forward output, same shape as q)
 *   [7] softmax_lse  (float32, (totalQ, numHeads))
 * outputAddr layout:
 *   [0] dq  (same shape as q)
 *   [1] dk  (same shape as k)
 *   [2] dv  (same shape as v)
 */
struct FlashAttentionGradParams : public PrebuiltParams {
    uint32_t batch = 0;        ///< Batch size (number of variable-length sequences).
    uint32_t numHeads = 0;     ///< Number of Q heads.
    uint32_t kvHeads = 0;      ///< Number of KV heads.
    uint32_t qkHeadDim = 0;    ///< Per-head Q/K embedding dimension.
    uint32_t vHeadDim = 0;     ///< Per-head V embedding dimension.
    bool isDeterministic = false; ///< Whether to use deterministic DQKV path.
    aclDataType dataType = ACL_FLOAT16; ///< Input/output element type (half/bf16).
};

/**
 * @brief Reserved prebuilt interface for example 87_fag_tla.
 */
__attribute__((weak)) void FlashAttentionGradTLA(
    const uint32_t blockNum, aclrtStream stream, const FlashAttentionGradParams& params);

/**
 * @brief Runtime parameters for example 104_ascend950_hstu_backward.
 *
 * inputAddr layout (TND):
 *   [0] grad          (fp16/bf16, [totalQTokens, numHeads, headDimV])
 *   [1] q             (fp16/bf16, [totalQTokens, numHeads, headDimQk])
 *   [2] k             (fp16/bf16, [totalKTokens, numHeads, headDimQk])
 *   [3] v             (fp16/bf16, [totalKTokens, numHeads, headDimV])
 *   [4] seqOffsetsQ   (int32, [batch + 1])
 *   [5] seqOffsetsK   (int32, [batch + 1])
 *   [6] rab           (optional fp16/bf16, [batch, numHeads, maxSeqLenQ, maxSeqLenK], nullptr when !hasRab)
 * outputAddr layout:
 *   [0] qGrad         (fp16/bf16, [totalQTokens, numHeads, headDimQk])
 *   [1] kGrad         (fp16/bf16, [totalKTokens, numHeads, headDimQk])
 *   [2] vGrad         (fp16/bf16, [totalKTokens, numHeads, headDimV])
 *   [3] dRab          (optional fp16/bf16, [batch, numHeads, maxSeqLenQ, maxSeqLenK], nullptr when !hasRab)
 */
struct HstuBackwardParams : public PrebuiltParams {
    uint32_t batch = 0;                   ///< Batch size.
    uint32_t numHeads = 0;                ///< Number of attention heads.
    uint32_t headDimQk = 0;               ///< Per-head Q/K dimension (must match compile-time HEAD_DIM_QK).
    uint32_t headDimV = 0;                ///< Per-head V/grad dimension (must match compile-time HEAD_DIM_V).
    uint32_t maxSeqLenQ = 0;              ///< Explicit max Q sequence length across batch.
    uint32_t maxSeqLenK = 0;              ///< Explicit max K sequence length across batch.
    uint32_t maskType = 0;                ///< 0: no-mask (-1, -1); 1: bottom-right causal (-1, 0).
    bool hasRab = false;                  ///< Whether optional RAB / dRab is enabled.
    float alpha = 0.5f;                   ///< Score scaling factor alpha.
    float siluScale = 0.25f;              ///< SiLU scaling factor silu_scale.
    aclDataType dataType = ACL_FLOAT16;   ///< Element type (ACL_FLOAT16 or ACL_BF16).
    std::vector<int32_t> seqOffsetsQHost; ///< Host-side cumulative Q sequence offsets (int32, batch + 1).
    std::vector<int32_t> seqOffsetsKHost; ///< Host-side cumulative K sequence offsets (int32, batch + 1).
};

/**
 * @brief Reserved prebuilt interface for example 104_ascend950_hstu_backward.
 */
__attribute__((weak)) void Ascend950HstuBackward(
    const uint32_t blockNum, aclrtStream stream, const HstuBackwardParams& params);

struct Mamba2SsdParams : public PrebuiltParams {
    static constexpr uint32_t CHUNK_SIZE = 128;
    static constexpr uint32_t HEAD_DIM = 64;
    static constexpr uint32_t STATE_DIM = 128;
    uint32_t batch;
    uint32_t expandedHeads;
    uint32_t groupCount;
    uint32_t chunkCount;
    aclDataType dataType;
    bool hasD;
    bool dHasHdim;
    bool hasZ;
    bool hasInitial;
    bool storeIntermediate;
};

/**
 * @brief Prebuilt interface for example 108_ascend950_mamba_ssd.
 */
__attribute__((weak)) void Ascend950MambaSsd(
    uint32_t blockNum, aclrtStream stream, const Mamba2SsdParams& params);

/**
 * @brief Runtime parameters for example 105_ascend950_fmha_backward.
 *
 * Ascend950 FMHA backward (FlashAttentionScoreGrad). Reuses the FAG tensor
 * contract of FlashAttentionGradParams (same TND inputAddr/outputAddr layout)
 * and adds the mask mode and softmax scale that example 105 exposes.
 *
 * inputAddr layout (TND, identical to FlashAttentionGradParams):
 *   [0] cu_seqlens_q  (int64, batch + 1, prefix sums)
 *   [1] cu_seqlens_kv (int64, batch + 1, prefix sums; self-attention: equal to [0])
 *   [2] dout          (half/bf16, (totalQ, numHeads, headDim))
 *   [3] q             (half/bf16, (totalQ, numHeads, headDim))
 *   [4] k             (half/bf16, (totalKv, kvHeads, headDim))
 *   [5] v             (half/bf16, (totalKv, kvHeads, headDim))
 *   [6] out           (forward output, same shape as q)
 *   [7] softmax_lse   (float32, (totalQ, numHeads))
 * outputAddr layout:
 *   [0] dq (same shape as q), [1] dk (same shape as k), [2] dv (same shape as v)
 *
 * Constraints of the integrated entry (example 105 host tiling): every per-batch
 * Q and KV sequence length must be positive. The entry pads each segment to a
 * multiple of FAB_BLOCK_SIZE = 128 on the host (same policy/values as the example
 * host: Q/K/V/O/dO tail rows zero, softmax_lse tail rows 1e30) and keeps the
 * caller's unpadded prefix sums as cuSeqlens*Orig for the merged Post output
 * mapping; qkHeadDim == vHeadDim (single headSize).
 */
struct FmhaBackwardParams : public FlashAttentionGradParams {
    uint32_t maskType = 0;   ///< 0: no mask; 8: left-up causal mask (FAB_BAND_LEFT_UP_CAUSAL).
    float scaleValue = 0.0f; ///< Softmax scale; 0 selects 1/sqrt(qkHeadDim).
};

/**
 * @brief Prebuilt kernel entry for example 105_ascend950_fmha_backward.
 */
__attribute__((weak)) void Ascend950FmhaBackward(
    const uint32_t blockNum, aclrtStream stream, const FmhaBackwardParams& params);

} // namespace CatlassKernel

#endif // OPTEST_CATLASS_KERNEL_PREBUILT_H
