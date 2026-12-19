# TileCastFp8ToFp16Dequant

> [Code Location](../../../../../../../include/catlass/gemm/tile/cast_fp8_to_fp16.hpp)

[TOC]

## Function

The `TileCastFp8ToFp16Dequant` template dequantizes the FP8-quantized data (stored as `int8_t`), converts it into FP16 (`half`), and writes the result directly to global memory. It is often used in the prologue of matrix A (weights) to complete data dequantization before computation.

**Pipeline**: Global memory (FP8) → Unified Buffer → Dequant (FP8 → FP16) → Unified Buffer → global memory (FP16). Dual buffering (BUFFER_NUM=2) and four event IDs are used to implement MTE2/V/MTE3 three-level pipeline concurrency.

The difference from `TileCastInt8ToFp16Dequant` lies in the dequantization (FP8 uses table lookup/bitwise operations) and the support for ColumnMajor layout.

> **Restriction**: Only the Atlas A2 architecture (`CATLASS_ARCH == 2201`) is supported.

## Template Prototype

```cpp
template <
    class ArchTag,                    // Architecture tag. Only Arch::AtlasA2 is supported.
    class SrcType_,                   // Source type, Gemm::GemmType<ElementSrc, LayoutSrc>
    class DstType_,                   // Destination type, Gemm::GemmType<ElementDst, LayoutDst>
    uint32_t COMPUTE_LENGTH           // Length of each vector engine computation
>
struct TileCastFp8ToFp16Dequant {
    using ElementSrc = typename SrcType_::Element;   // int8_t (FP8)
    using ElementDst = typename DstType_::Element;   // half (FP16)
    using LayoutTagSrc  = typename SrcType_::Layout;
    using LayoutTagDst  = typename DstType_::Layout;
};
```

- `COMPUTE_LENGTH`: the length of a single dequantization computation, which affects the size of the Unified Buffer
- `LayoutSrc`/`LayoutDst`: Only RowMajor and ColumnMajor are supported. The two values must be the same.

## Construction and Destruction

### Constructors

```cpp
TileCastFp8ToFp16Dequant(Arch::Resource<ArchTag> &resource, Params const &params_);
```

Allocate double buffering from the Unified Buffer of `Arch::Resource`.

- `inputBuffer[2]`*`COMPUTE_LENGTH`*1 byte (FP8 input)
- `outputBuffer[2]`*`COMPUTE_LENGTH`*2 bytes (FP16 output)
- `workspace[2]`*`COMPUTE_LENGTH`*2 bytes (Workspace computation)

### Params

```cpp
struct Params {
    half scalar;      // Dequantization scale
    half zeroPoint;   // Dequantization zero point

    Params() = default;
    Params(half scalar_, half zeroPoint_);
};
```

### Destructors

None (The Unified Buffer is managed by `Resource`.)

## APIs

### Main API (FP8 → FP16 Dequant)

```cpp
void operator()(
    AscendC::GlobalTensor<ElementDst> gmDst, LayoutDst const &layoutDst,   // Global memory destination (FP16)
    AscendC::GlobalTensor<ElementSrc> gmSrc, LayoutSrc const &layoutSrc,   // Global memory source (FP8)
    uint32_t &bufferIndex                                                   // Double buffering index (in/out)
);
```

### Epilogue Auxiliary API (FP32 → FP16 Cast)

```cpp
void EpCastFp32ToFp16(
    AscendC::GlobalTensor<half> gmDst, LayoutRowMajor layoutDst,
    AscendC::GlobalTensor<float> gmSrc, LayoutRowMajor layoutSrc
);
```

Cast accumulated results from float to half in the epilogue stage. Only RowMajor is supported.

### Synchronization events

The constructor does not prime the double-buffering events. On first use of each buffer slot, the component waits for both `V_MTE2` and `MTE3_V`. The first call can hang if the caller has not set these events.

- `operator()` uses `EVENT_ID0` and `EVENT_ID1`. Initialize `bufferIndex` to 0 before the first call and reuse its updated value across calls.
- `EpCastFp32ToFp16()` uses `EVENT_ID2` and `EVENT_ID3` and maintains its own buffer index.

For each interface you use, call `SetFlag` for both event types on both IDs before the first call. Issue the matching `WaitFlag` calls after the last call. The component sets the events again in each iteration, so consecutive calls need no additional initialization. If the enclosing Block already manages these events, leave both initialization and final waits to that Block.

## Examples

The standalone kernel below uses one AIV to process the entire matrix. Launch it with `blockDim` set to 1 and pass GM addresses for 256 × 4096 FP8 input elements and the same number of FP16 output elements.

```cpp
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/tile/cast_fp8_to_fp16.hpp"

CATLASS_GLOBAL void CastFp8(GM_ADDR src, GM_ADDR dst)
{
    using namespace Catlass;
    using Src = Gemm::GemmType<int8_t, layout::RowMajor>;
    using Dst = Gemm::GemmType<half, layout::RowMajor>;
    using Cast = Gemm::Tile::TileCastFp8ToFp16Dequant<Arch::AtlasA2, Src, Dst, 16 * 1024>;

    constexpr uint32_t M = 256;
    constexpr uint32_t K = 4096;
    AscendC::GlobalTensor<int8_t> gmSrc;
    AscendC::GlobalTensor<half> gmDst;
    gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src), M * K);
    gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst), M * K);
    auto layoutSrc = layout::RowMajor::MakeLayout<int8_t>(M, K);
    auto layoutDst = layout::RowMajor::MakeLayout<half>(M, K);

    Arch::Resource<Arch::AtlasA2> resource;
    Cast::Params params(0.5f, 0.0f);
    Cast castOp(resource, params);
    uint32_t bufferIndex = 0;
    for (uint32_t id = EVENT_ID0; id <= EVENT_ID1; ++id) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(id);
    }

    castOp(gmDst, layoutDst, gmSrc, layoutSrc, bufferIndex);

    for (uint32_t id = EVENT_ID0; id <= EVENT_ID1; ++id) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(id);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(id);
    }
}
```
