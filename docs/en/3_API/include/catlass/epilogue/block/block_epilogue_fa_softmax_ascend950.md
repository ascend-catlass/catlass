# Block Epilogue Flash Attention Softmax (Ascend 950)

> [Code location](../../../../../../../include/catlass/epilogue/block/block_epilogue_fa_softmax_ascend950.hpp)

## Description

- A [BlockEpilogue](./block_epilogue.md) partial specialization for Online Softmax in Flash Attention Infer on Ascend 950.
- Attention Mask and P-matrix static quantization can be enabled through template parameters.

## Template Form

```cpp
template <
    class L1TileShape_,
    class PType_,
    class SType_,
    class MaskType_,
    bool ATTENTION_MASK_FLAG_,
    bool ENABLE_P_SCALE_>
class BlockEpilogue<
    EpilogueAscend950FASoftmax<ATTENTION_MASK_FLAG_, ENABLE_P_SCALE_>,
    L1TileShape_,
    PType_,
    SType_,
    MaskType_>;
```

Where:

- `L1TileShape_`: L1 tile shape, with `S1_BASE_SIZE = get<0>(L1TileShape_)` and `S2_BASE_SIZE = get<1>(L1TileShape_)`.
- `HALF_S1_BASE_SIZE = S1_BASE_SIZE >> 1`.
- `FLOAT_REP_SIZE = 64` and `DOUBLE_FLOAT_REP_SIZE = 128`, the numbers of elements in one and two FP32 vectors, respectively.

## CanImplement Interfaces

### Sequence Length Validation

```cpp
CATLASS_HOST_DEVICE
static constexpr Status CanImplement(int64_t qSeqlen, int64_t kvSeqlen);
```

- Checks whether the sequence lengths corresponding to `qSeqlen` and `kvSeqlen` are within the implementable range of the current Softmax tile.
- Returns `Status::kSuccess` when supported and `Status::kInvalid` otherwise.

### Tile-Level Validation

```cpp
CATLASS_HOST_DEVICE
static constexpr Status CanImplement(uint32_t m, uint32_t n, bool isUpdate);
```

- `m`: number of rows of the current Query Tile assigned to a single AIV.
- `n`: number of columns of the current KV Tile.
- `isUpdate`: whether the current KV Tile updates the running Online Softmax state.
- Returns `Status::kSuccess` when supported and `Status::kInvalid` otherwise.

## Constraints

### Sequence Length Constraints

- `qSeqlen > 0` and `kvSeqlen > 0`; otherwise `Status::kInvalid` is returned.
- Use the largest effective tile: `rows = min(qSeqlen, S1_BASE_SIZE)` and `cols = min(kvSeqlen, S2_BASE_SIZE)`; validating the largest tile covers tail tiles.
- Split-M assigns the extra row of an odd-row Query Tile to the first AIV, so each AIV processes `ceil(rows / 2)` rows, that is, `(rows + 1) / 2`.
- Only subsequent KV Tiles update the running state, with `isUpdate = kvSeqlen > S2_BASE_SIZE`; no running-state update is performed within a single KV Tile.
- Sequence length validation is equivalent to calling `CanImplement((rows + 1) / 2, cols, kvSeqlen > S2_BASE_SIZE)`.

### Tile-Level Constraints

- `n != 0`.
- `n <= S2_BASE_SIZE`.
- `n <= DOUBLE_FLOAT_REP_SIZE`, that is, `n <= 128`; a reduction reads at most two FP32 vectors.
- `m <= HALF_S1_BASE_SIZE`, that is, `m <= S1_BASE_SIZE >> 1`.
- When `isUpdate == true`, `m <= FLOAT_REP_SIZE`, that is, `m <= 64`; each running-state update processes at most one FP32 vector per AIV.
- If any condition above is not satisfied, `Status::kInvalid` is returned.

### Equivalent Sequence Length Constraints

- Rows per AIV: `ceil(min(qSeqlen, S1_BASE_SIZE) / 2) <= S1_BASE_SIZE >> 1`.
- KV columns: `min(kvSeqlen, S2_BASE_SIZE) <= 128`.
- When `kvSeqlen > S2_BASE_SIZE`, `ceil(min(qSeqlen, S1_BASE_SIZE) / 2) <= 64` must also hold.
- With the default `S1_BASE_SIZE = 128` and `S2_BASE_SIZE = 128`, the upper bounds on rows per AIV and KV columns are automatically satisfied, and `qSeqlen <= 0` or `kvSeqlen <= 0` is the only case that returns `Status::kInvalid`.
