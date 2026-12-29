# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import enum
from typing import Any

from .base_dsl.typing import Bool

from .base_dsl.typing import Int64
from .types import TlaTensor
from dataclasses import dataclass


class ICachePrefetchStatus:
    """Named Int64 status codes for instruction-cache prefetch."""

    COMPLETE = Int64(0)
    INCOMPLETE = Int64(1)


class SaturationMode(enum.Enum):
    """Select the global saturation flag to read or write on Ascend 950."""

    FLOAT = 48
    FLOAT8 = 50
    INT = 53
    CAST = 59


class QuantMode(enum.IntEnum):
    NO_QUANT = 0
    PER_TENSOR = 1  # need quant_scale
    PER_CHANNEL = 2  # need quant_tensor

    def __str__(self):
        return self.name  # "NO_QUANT"/..


class L0C2UBMode(enum.IntEnum):
    NO_SPLIT_VEC_0 = 0
    NO_SPLIT_VEC_1 = 1
    SPLIT_M = 2
    SPLIT_N = 3

    def __str__(self):
        return self.name  # "NO_SPLIT_VEC_0"/..


class L12UBMode(enum.IntEnum):
    NO_SPLIT_VEC_0 = 0
    NO_SPLIT_VEC_1 = 1

    def __str__(self) -> str:
        return self.name


class ComputeOrder(enum.IntEnum):
    M_FIRST = 0
    N_FIRST = 1

    def __str__(self):
        return self.name  # "M_FIRST"/"N_FIRST"


class HF32Mode(enum.IntEnum):
    HF32_DISABLE = 0
    HF32_NEAREST_ZERO = 1
    HF32_NEAREST_EVEN = 2

    def __str__(self):
        return self.name  # "HF32_DISABLE"/"HF32_NEAREST_ZERO"/"HF32_NEAREST_EVEN"


class AtomicMode(enum.Enum):
    """Atomic operation mode"""

    NONE = "none"  # No atomic operation
    ADD = "add"  # Set atomic add
    MAX = "max"
    MIN = "min"

    def __str__(self) -> str:
        return self.value


class CachePolicy(enum.Enum):
    """L2 cache hint for GM-side ``tla.copy`` (``SetL2CacheHint``).

    Prefer ``tla.copy(..., cache_policy=CachePolicy.DISABLE)``. Integer codes match
    the trailing ``i64`` on GM-side BC copy stubs: DISABLE=0, NORMAL=1.
    """

    DISABLE = "disable"
    NORMAL = "normal"

    def __str__(self) -> str:
        return self.value

    @property
    def abi_value(self) -> int:
        """Integer passed through the BC copy ABI / CachePolicy encoding."""
        return {
            CachePolicy.DISABLE: 0,
            CachePolicy.NORMAL: 1,
        }[self]


class DcciTarget(enum.IntEnum):
    """Dcache domain for ``tla.arch.dcci_cachelines``.

    The values are the native ``dcci_dst_t`` selector codes, so no translation
    happens on the way down: ``CACHELINE_ALL``, ``CACHELINE_UB``,
    ``CACHELINE_OUT``, ``CACHELINE_ATOMIC``.

    ``GM_L2`` is the public spelling of native OUT. What OUT invalidates is the
    GM-addressed lines of this core's dcache; the name does not promise a flush
    of the shared L2 as well.

    ``UB`` is defined because it is the domain the hardware names.
    ``tla.arch.dcci_cachelines`` accepts it only in ``tla.vector()`` and
    requires UB dcache to be enabled through CTRL[49].
    """

    ALL = 0
    UB = 1
    GM_L2 = 2
    ST_ATOMIC = 3

    def __str__(self) -> str:
        return self.name  # "ALL"/"UB"/"GM_L2"/"ST_ATOMIC"

    @property
    def mlir_token(self) -> str:
        """Keyword of the matching ``tla.dcci_target`` attribute case."""
        return {
            DcciTarget.ALL: "all",
            DcciTarget.UB: "ub",
            DcciTarget.GM_L2: "gm_l2",
            DcciTarget.ST_ATOMIC: "st_atomic",
        }[self]


class RegPart(enum.Enum):
    """Register half selection."""

    LOW = "low"
    HIGH = "high"

    def __str__(self) -> str:
        return self.value


class GatherMode(enum.Enum):
    """Gather individual elements or 32-byte blocks from UB."""

    ELEMENT = "element"
    BLOCK = "block"

    def __str__(self) -> str:
        return self.value


class ReduceMode(enum.Enum):
    """Vector reduction scope selection.

    INTER_BLOCK (default) reduces the whole vector across all 32-byte data
    blocks to a one-lane fragment; INTRA_BLOCK reduces each 32-byte block
    independently and returns the packed per-block results; PAIR_WISE adds
    each adjacent pair of lanes and keeps the per-pair sums in the low half of
    the destination register.
    """

    INTRA_BLOCK = "intra_block"
    INTER_BLOCK = "inter_block"
    PAIR_WISE = "pair_wise"

    def __str__(self) -> str:
        return self.value


class LogAlgo(enum.Enum):
    """SIMD subnormal handling for ``tla.log``, ``tla.math.log2`` and ``tla.math.log10``.

    For ``tla.log``, ``FLUSH_TO_ZERO`` (default) reuses the AVE ``vln`` intrinsic: on Ascend 950
    it flushes positive f32 subnormal inputs (``0 < x < 2^-126``) to zero,
    while the f16 ``vln`` path already computes positive subnormal inputs.
    ``SUBNORMAL`` keeps positive subnormal inputs by running a software
    sequence around ``vln``, so the result no longer depends on the dtype's
    ``vln`` behavior.

    For base-2 and base-10 logs, both modes use vector library functions.
    See the corresponding API entries for dtype and SDK limitations.
    """

    FLUSH_TO_ZERO = "flush_to_zero"
    SUBNORMAL = "subnormal"

    def __str__(self) -> str:
        return self.value


@dataclass
class CopyParams:
    """Marker annotation for base copy params."""

    pass


class AddrMode:
    """Address selection for SIMD transfers between UB and registers."""

    NORMAL = "normal"
    AREG = "areg"


class PostMode:
    POST_MODE_NORMAL = "norm"
    POST_MODE_UPDATE = "update"
    POST_MODE_UPDATE_NBYTES = "update_nbytes"


class LoadDist:
    DIST_NORM = "norm"
    DIST_BRC_B32 = "brc_b32"
    DIST_DINTLV_B32 = "dintlv_b32"
    DIST_DINTLV_B8 = "dintlv_b8"
    DIST_DINTLV_B16 = "dintlv_b16"
    DIST_US_B8 = "us_b8"
    DIST_BRC_B16 = "brc_b16"
    DIST_US_B16 = "us_b16"
    DIST_UNPACK_B16 = "unpack_b16"
    DIST_UNPACK4_B8 = "unpack4_b8"
    DIST_E2B_B16 = "e2b_b16"
    DIST_E2B_B32 = "e2b_b32"
    DIST_BLK = "blk"
    DIST_BRC_B8 = "brc_b8"
    DIST_DS_B8 = "ds_b8"
    DIST_DS_B16 = "ds_b16"
    DIST_UNPACK_B32 = "unpack_b32"
    DIST_UNPACK_B8 = "unpack_b8"


class MaskLoadDist:
    """Mask load distribution modes for ``MaskLoadParams``.

    - ``DIST_NORM``: bit-packed mask load (default)
    - ``DIST_US``: bit upsample
    - ``DIST_DS``: bit downsample

    For ``DIST_US`` / ``DIST_DS``, the UB element type may be b8/b16/b32/b64
    (address typing only; mask bit layout is independent of element width).
    """

    DIST_NORM = "norm"
    DIST_US = "us"
    DIST_DS = "ds"


class StoreDist:
    DIST_NORM = "norm"
    DIST_NORM_B8 = "norm_b8"
    DIST_NORM_B16 = "norm_b16"
    DIST_NORM_B32 = "norm_b32"
    DIST_PACK_B32 = "pack_b32"
    DIST_PACK_B16 = "pack_b16"
    DIST_PACK4_B32 = "pack4_b32"
    DIST_PACK_B64 = "pack_b64"
    DIST_FIRST_ELEMENT_B8 = "first_element_b8"
    DIST_FIRST_ELEMENT_B16 = "first_element_b16"
    DIST_FIRST_ELEMENT_B32 = "first_element_b32"
    DIST_INTLV_B8 = "intlv_b8"
    DIST_INTLV_B16 = "intlv_b16"
    DIST_INTLV_B32 = "intlv_b32"


class MaskStoreDist:
    """Mask store distribution modes."""

    DIST_NORM = "norm"
    DIST_PACK = "mask_pack"


class StoreParams:
    """Marker annotation for tensor tile store params."""

    pass


@dataclass
class NormalStoreParams(StoreParams):
    """Default aligned vector store (``post_update_stride`` in elements).

    With ``post_mode=update``, the default ``post_update_stride=None`` advances
    by ``tile_extent`` (``origin_shape``). An explicit stride controls the
    address advance. An explicit ``0`` keeps the current address.

    For double-VL ``DIST_NORM`` UPDATE, the second group starts at the lesser
    of the effective stride and the number of elements in one VL. The second
    group can overwrite elements from the first group when their enabled lanes overlap.

    Integer double-VL SIMD is not recommended with CANN toolkit 9.2.0.
    """

    store_dist: str = StoreDist.DIST_NORM
    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = None
    addr_mode: str = AddrMode.NORMAL


@dataclass
class UnalignStoreParams(StoreParams):
    """Unaligned UB vector store (lowers with ``unaligned_ub_access``).

    Predicate masks are unsupported. In NORMAL mode, the store writes the
    destination's valid length from ``origin_shape``. The caller must ensure
    that this length is in ``[0, VL]`` elements and fits in the destination.

    With ``post_mode=update``, omitting ``post_update_stride`` uses the window's
    ``origin_shape``. An explicit ``0`` writes zero elements and leaves the
    pointer at its current address. The effective stride selects the write
    length and pointer advance and must be in ``[0, VL]`` elements for the dtype.
    The caller must ensure the destination can hold the write.
    Returns the next-window tile (from the HW post-update pointer).

    `DIST_INTLV_B8/B16/B32` in UPDATE mode accept two vectors and extend
    the effective stride range to ``[0, 2 * VL]``.

    Before each append, call ``squeeze(..., record_nbytes=True)`` so hardware
    calculates and records the byte count. Call ``store`` with
    ``POST_MODE_UPDATE_NBYTES`` before that count is overwritten. Omit
    ``post_update_stride`` or pass ``0``, and allocate space for all appended data.
    Compressed ``store`` calls return the supplied window and share the write
    offset and pending tail. The compiler writes the tail using the most
    recently used base address.
    """

    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = None
    store_dist: str = StoreDist.DIST_NORM
    addr_mode: str = AddrMode.NORMAL


@dataclass
class BlockStoreParams(StoreParams):
    """UB Block store with stride (8 DataBlocks per call).

    ``block_stride`` is in 32B DataBlock units. Unlike ``BlockLoadParams``,
    NORMAL mode has no software pre-offset: ``repeat_stride`` is only used
    with ``post_mode=update`` (32B DataBlock repeat stride; returns the next
    window tile).
    """

    block_stride: int = 0
    post_mode: str = PostMode.POST_MODE_NORMAL
    repeat_stride: Any = 0


@dataclass
class MaskStoreParams(StoreParams):
    """Store a mask register to aligned UB.

    ``DIST_NORM`` writes 32 bytes. In NORMAL mode its logical lane count
    matches ``256 / sizeof(T)`` for the destination element type.
    ``DIST_PACK`` writes the bits at even positions to 16 bytes.
    In UPDATE mode ``post_update_stride`` is a byte count and the store
    returns the next tile. A stride of zero keeps the current address.
    """

    store_dist: str = MaskStoreDist.DIST_NORM
    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = 0
    addr_mode: str = AddrMode.NORMAL


@dataclass
class UnalignMaskStoreParams(StoreParams):
    """Store a packed MaskSSA bitmap and return the next UB tile.

    b16 and b32 stores advance by 16 and 8 bytes, respectively. The starting
    UB address must be aligned to that same byte count. A chain of stores
    flushes its tail automatically.
    """


class LoadParams:
    """Marker annotation for tensor tile load params."""

    pass


@dataclass
class NormalLoadParams(LoadParams):
    """Default aligned vector load (``post_update_stride`` in elements).

    With ``post_mode=update``, the default ``post_update_stride=None`` advances
    by ``tile_extent`` (``origin_shape``). An explicit stride controls the
    address advance. An explicit ``0`` keeps the current address.

    ``length=tla.arch.VLx2`` returns a ``VectorSSA[dtype, 2]`` from a static,
    contiguous 512-byte UB tile of Int64, UInt64, ComplexFloat16 or ComplexFloat32 with
    ``DIST_NORM``. UPDATE mode returns the register pair and the next tile. The default length,
    ``None``, selects the single-VL ``VectorSSA``.
    Integer double-VL SIMD is not recommended with CANN toolkit 9.2.0.
    """

    load_dist: str = LoadDist.DIST_NORM
    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = None
    length: Any = None
    addr_mode: str = AddrMode.NORMAL


@dataclass
class UnalignLoadParams(LoadParams):
    """Unaligned UB vector load (lowers with ``unaligned_ub_access``).

    With ``post_mode=update``, the default ``post_update_stride=None`` advances
    by ``tile_extent`` (``origin_shape``). The effective stride is used as
    HIVM ``$cceVL`` and as the pointer advance. It must be in ``[0, VL]``
    elements for the dtype. An explicit ``0`` keeps the current address and
    yields zero valid lanes.
    Returns ``(vector, next_tile)`` (next tile from the HW post-update pointer).
    `DIST_DINTLV_B8/B16/B32` in UPDATE mode return a vector pair and extend
    the effective stride range to ``[0, 2 * VL]``.
    With ``length=tla.arch.VLx2``, a complex ``DIST_NORM`` load uses a full
    512-byte UB window and counts the UPDATE stride in complex elements.
    """

    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = None
    load_dist: str = LoadDist.DIST_NORM
    length: Any = None
    addr_mode: str = AddrMode.NORMAL


@dataclass
class BlockLoadParams(LoadParams):
    """UB Block load with stride (8 DataBlocks per call).

    One load gathers 8 DataBlocks whose heads are ``block_stride``
    DataBlocks (32B units) apart; ``block_stride == 0`` repeats the first
    DataBlock into all 8 slots. With ``post_mode=normal``, ``repeat_stride``
    is a compile-time address pre-offset in 32B DataBlocks; with
    ``post_mode=update`` it is the post-update repeat stride in the same unit,
    and the call returns ``(vector, next_tile)``. Both strides must fit in
    16 bits ([0, 65535]).
    """

    block_stride: int = 0
    post_mode: str = PostMode.POST_MODE_NORMAL
    repeat_stride: Any = 0


@dataclass
class MaskLoadParams(LoadParams):
    """Continuous-aligned MaskSSA load via ``tile.load``.

    - ``DIST_NORM``: UB element is a 1/2/4/8-byte scalar; predicate width
      ``!tla.mask<N>`` is ``N = 256 / sizeof(T)`` (same rule as
      ``create_mask``).
    - ``DIST_US`` / ``DIST_DS``: UB element type may be any b8/b16/b32/b64
      scalar. The element type only types the UB address; the mask bit
      layout does not depend on element width. ``N`` is a static
      tile-shape product in ``{32, 64, 128, 256}`` when available;
      otherwise ``N = 256``.

    Byte-offset alignment (UB byte address = base + offset×sizeof(T)):
    - ``DIST_NORM`` → ``VL/8`` bytes (VL=256 → 32B)
    - ``DIST_US`` → ``VL/16`` bytes (VL=256 → 16B)
    - ``DIST_DS`` → ``min(32, VL/4)`` bytes (VL=256 → 32B)

    ``load_dist``:
    - ``DIST_NORM``: bit-packed mask load (default)
    - ``DIST_US``: bit upsample (VL/16 → VL/8)
    - ``DIST_DS``: bit downsample (VL/4 → VL/8)

    In UPDATE mode ``post_update_stride`` is in bytes and the load returns
    ``(mask, next_tile)``. A stride of zero keeps the current address.
    """

    load_dist: str = MaskLoadDist.DIST_NORM
    post_mode: str = PostMode.POST_MODE_NORMAL
    post_update_stride: Any = 0
    addr_mode: str = AddrMode.NORMAL


@dataclass
class CopyL12UBParams(CopyParams):
    """Select the destination vector core for an L1-to-UB copy."""

    l12ub_mode: L12UBMode = L12UBMode.NO_SPLIT_VEC_0


@dataclass
class CopyGmToUbParams(CopyParams):
    """Load packed UB rows with `compact=True` on Ascend 950."""

    compact: bool = False

    def _validate(self):
        if not isinstance(self.compact, bool):
            raise TypeError("CopyGmToUbParams.compact must be a bool")


@dataclass
class CopyUbToGmParams(CopyParams):
    """Select packed UB rows with `compact=True` on Ascend 950."""

    atomic_mode: AtomicMode = AtomicMode.NONE
    compact: bool = False

    def _validate(self):
        cls_name = type(self).__name__
        if not isinstance(self.atomic_mode, AtomicMode):
            raise ValueError(f"{cls_name}.atomic_mode must be one of {tuple(AtomicMode)}")
        if not isinstance(self.compact, bool):
            raise TypeError(f"{cls_name}.compact must be a bool")
        if self.compact and self.atomic_mode != AtomicMode.NONE:
            raise ValueError("compact copy does not support atomic writeback")


def _copy_pad_static_nonzero_padding_value(value: Any) -> bool:
    """True when ``padding_value`` is a known static non-zero fill.

    Runtime MLIR / index SSA values are not inspected (no runtime value gate).
    """
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return value != 0
    # Lazy import: avoid pulling Numeric into params module import graph.
    from .base_dsl.typing import Numeric

    if isinstance(value, Numeric):
        host = value.value
        if isinstance(host, bool):
            return True
        if isinstance(host, (int, float)):
            return host != 0
    return False


@dataclass
class CopyPadParams(CopyParams):
    """AscendC DataCopyPadExtParams fields for ``tla.copy``.

    Presence of this bag means pad is enabled (BC sets ``isPad=true``).
    Exact-byte copy remains ``params=None``. There is no public ``is_pad``.

    Route / dtype (enforced by ``tla.copy``):
    - GM→UB: layouts ``RowMajor→RowMajor`` or ``VectorLayout→VectorLayout``.
    - GM→L1: ``VectorLayout→VectorLayout`` only (cube region).
    - GM→UB element dtypes: scalars ``f32``/``f16``/``bf16``/``i32``/``u32``/
      ``i16``/``u16``/``i8``/``u8``/``i1``/``i64``/``u64``/``f64``, plus
      ``hif8``/``f8e4m3fn``/``f8e5m2``/``f4e2m1x2``/``f4e1m2x2``/``i4x2``.
      Scalar ``f4e2m1``/``f4e1m2`` Pad is closed.
    - GM→L1 adds ``hif8`` only (fp8/fp4 Pad stay closed on GM→L1).
    - GM→UB RowMajor also accepts ``ComplexFloat16`` and ``ComplexFloat32``.
      Use an integer bit pattern for ``ComplexFloat16`` and zero fill for
      ``ComplexFloat32``.

    Parameters:
    - ``left_padding`` / ``right_padding``: independent left/right element
      counts on the innermost axis (both may be non-zero together; each
      defaults to ``0``). Static non-negative ``int`` (or integer ``Numeric`` /
      runtime integer/index SSA). **Must not** be ``bool``/``tla.Bool``/``i1``.
      When a side count is a static int, ``count * sizeof(T)`` must be ≤ 32B;
      when extents are also static, dst innermost ≥ src + left + right.
    - ``padding_value``: fill value written into padded elements. Type must
      **match** the source element dtype:
      - ``i1`` tiles: Python ``bool`` or ``tla.Bool`` (preferred). Bare ``int``
        ``0`` is accepted as the dataclass default zero-fill; non-zero bare
        ``int`` is rejected.
      - integer tiles: bare ``int`` or a ``Numeric`` whose ``dtype`` equals the
        tile (e.g. ``tla.Int32(1)`` on ``i32``); cross-width Numerics rejected.
      - float tiles (``f16``/``bf16``/``f32``/``f64``): bare ``float`` or a
        matching float ``Numeric`` (e.g. ``tla.Float32(1.0)`` on ``f32``);
        non-zero bare ``int`` and cross-dtype Numerics rejected. Bare ``int``
        ``0`` is accepted as zero-fill (dataclass default). Constants encode
        as IEEE bits for the tile width.
      - ``hif8`` / ``f8e*`` / ``f4e*x2`` / ``i4x2`` tiles: an **8-bit integer bit pattern** —
        bare ``int`` or a matching Numeric whose host is an ``int``. There is
        no host float encode path; bare ``float`` / float ``Numeric`` are
        rejected. Pattern is masked to 8 bits.
      Runtime non-``i1`` ``padding_value`` is an ``i64`` bit pattern (integer
      SSA); runtime ``i1`` SSA is not supported (use a static bool).

    For 8B element types (``i64`` / ``u64`` / ``f64``): only a **static** zero
    ``padding_value`` is guaranteed. The frontend rejects static non-zero
    values (plain ``int``/``float`` and foldable ``Numeric`` hosts). Runtime
    ``padding_value`` is **not** value-checked; the BC pad path always fills
    8B pads with zero and ignores non-zero bits, so callers must not rely on a
    non-zero runtime fill.
    """

    padding_value: Any = 0
    left_padding: Any = 0
    right_padding: Any = 0

    def _validate(self, *, elem_nbytes: int | None = None):
        cls_name = type(self).__name__
        for name, value in (
            ("left_padding", self.left_padding),
            ("right_padding", self.right_padding),
        ):
            if isinstance(value, bool):
                raise ValueError(f"{cls_name}.{name} must not be bool")
            if isinstance(value, int) and value < 0:
                raise ValueError(f"{cls_name}.{name} must be >= 0")
        if elem_nbytes is not None:
            if elem_nbytes <= 0:
                raise ValueError(f"{cls_name}: invalid elem_nbytes={elem_nbytes}")
            for name, value in (
                ("left_padding", self.left_padding),
                ("right_padding", self.right_padding),
            ):
                if isinstance(value, int) and not isinstance(value, bool):
                    if value * elem_nbytes > 32:
                        raise ValueError(
                            f"{cls_name}.{name}*{elem_nbytes}B exceeds AscendC "
                            f"per-side pad limit of 32B (got {value} elements)"
                        )
            if elem_nbytes == 8:
                if _copy_pad_static_nonzero_padding_value(self.padding_value):
                    raise ValueError(f"{cls_name}.padding_value must be 0 when element width is 8B")


@dataclass
class CopyL0C2DstParams(CopyParams):
    unit_flag: int = 0
    relu_enable: bool = False
    quant_mode: QuantMode = QuantMode.NO_QUANT
    quant_scale: float | None = None
    quant_offset: int | None = None
    quant_tensor: TlaTensor | None = None
    l0c2ub_mode: L0C2UBMode = L0C2UBMode.NO_SPLIT_VEC_0
    atomic_mode: AtomicMode = AtomicMode.NONE

    def _validate(self):
        from .core_api import _category
        from .execution_lowering import TlaLoweringError

        VALID_UNIT_FLAG = (0b00, 0b11)
        cls_name = type(self).__name__
        if not isinstance(self.unit_flag, int):
            raise TlaLoweringError(f"{cls_name}.unit_flag must be a compile-time int")
        if self.unit_flag not in VALID_UNIT_FLAG:
            raise ValueError(f"{cls_name}.unit_flag must be one of {VALID_UNIT_FLAG}")
        if not isinstance(self.relu_enable, bool):
            raise TlaLoweringError(f"{cls_name}.relu_enable must be a compile-time bool")
        if not isinstance(self.quant_mode, QuantMode):
            raise TlaLoweringError(f"{cls_name}.quant_mode must be a {QuantMode}, got {type(self.quant_mode).__name__}")
        if not isinstance(self.l0c2ub_mode, L0C2UBMode):
            raise TlaLoweringError(
                f"{cls_name}.l0c2ub_mode must be a {L0C2UBMode}, got {type(self.l0c2ub_mode).__name__}"
            )
        if self.quant_scale is not None and self.quant_mode != QuantMode.PER_TENSOR:
            raise TlaLoweringError(f"{cls_name}.quant_scale requires QuantMode.PER_TENSOR")
        if self.quant_tensor is not None and self.quant_mode != QuantMode.PER_CHANNEL:
            raise TlaLoweringError(f"{cls_name}.quant_tensor requires QuantMode.PER_CHANNEL")
        if self.quant_mode == QuantMode.PER_TENSOR:
            if self.quant_scale is None:
                raise TlaLoweringError(f"{cls_name}.quant_scale is required when quant_mode is PER_TENSOR")
            if self.quant_offset is not None:
                if isinstance(self.quant_offset, int):
                    if not -256 <= self.quant_offset <= 255:
                        raise ValueError(
                            f"{cls_name}.quant_offset must fit the 9-bit signed "
                            f"Offset field [-256, 255], got {self.quant_offset}"
                        )
        elif self.quant_offset is not None:
            raise TlaLoweringError(f"{cls_name}.quant_offset is only meaningful with QuantMode.PER_TENSOR")
        if self.quant_mode == QuantMode.PER_CHANNEL:
            if _category(self.quant_tensor) != "tensor":
                raise TlaLoweringError(
                    f"{cls_name}.quant_tensor must be a tensor, got {type(self.quant_tensor).__name__}"
                )
        if not isinstance(self.atomic_mode, AtomicMode):
            raise ValueError(f"{cls_name}.atomic_mode must be one of {tuple(AtomicMode)}")


# ---------------------------------------------------------------------------
# CastParams: the four knobs of a tla.cast (VectorSSA.to). The enum member
# *values* are the MLIR-asm keywords; the integer codes match the
# I32EnumAttrCase values in Tla.td and the order in the tla.cast trait array.
# ---------------------------------------------------------------------------


class RegSlot(enum.Enum):
    """Packed-register position the narrow cast result lands in.

    For a 2x-width cast (e.g. f32->f16, i32<->i16) this maps to the AVE even/odd
    ``part`` (only ZERO=part_even / ONE=part_odd are valid there). For a 4x-width
    cast (i32<->i8) it maps to the AVE pack pattern ``pp`` and all four values
    select the pack quarter: ZERO=pp0, ONE=pp1, TWO=pp2, THREE=pp3.
    """

    ZERO = "zero"  # part_even / pp0
    ONE = "one"  # part_odd  / pp1
    TWO = "two"  # pp2 (4x casts only)
    THREE = "three"  # pp3 (4x casts only)

    def __str__(self) -> str:
        return self.value


class SatMode(enum.Enum):
    """Overflow behaviour of the cast (AVE ``sat`` BoolAttr).

    ``SAT`` clamps an out-of-range value to the destination's largest finite
    magnitude. ``NOSAT`` lets it overflow the way IEEE does: to an infinity, or
    to NaN for a format that has none, such as ``Float8E4M3FN``.

    ``SAT`` also turns a NaN input into ``+0`` instead of propagating it. That
    is AVE's saturating-narrow behaviour rather than anything specific to fp8 --
    ``f32 -> f16`` does the same -- so use ``NOSAT`` where NaNs must survive.

    Exact conversions and conversions without a saturation operand require
    ``UNKNOWN``. BF16-to-FP4 narrowing always saturates and also requires
    ``UNKNOWN``. The API keeps ``UNKNOWN`` as a placeholder and does not map
    it to ``SAT`` or ``NOSAT``. Specify a supported mode explicitly on
    conversions with an API saturation option.
    """

    UNKNOWN = "unknown"
    SAT = "sat"
    NOSAT = "nosat"

    def __str__(self) -> str:
        return self.value


class RoundMode(enum.Enum):
    """Rounding for register conversions in ``VectorSSA.to``.

    The default ``CAST_NONE`` selects ``CAST_ROUNDEVEN`` on conversions that accept
    it and ``CAST_ROUND`` for Float16 or Float32 to HiFloat8. Conversions with
    fixed rounding behavior use ``CAST_NONE`` as a placeholder.

    ``CAST_RINT`` is a compatibility alias of ``CAST_ROUNDEVEN``.
    """

    CAST_ROUND = "cast_round"  # round to nearest, tie away from zero
    CAST_FLOOR = "cast_floor"  # round toward -inf
    CAST_CEIL = "cast_ceil"  # round toward +inf
    CAST_TRUNC = "cast_trunc"  # round toward zero
    CAST_NONE = "cast_none"  # default behavior of the conversion
    CAST_ROUNDEVEN = "cast_roundeven"  # round to nearest, tie to even (banker's)
    CAST_RINT = "cast_roundeven"  # compatibility alias of CAST_ROUNDEVEN
    CAST_ODD = "cast_odd"  # Von Neumann rounding (round to odd)
    CAST_HYBRID = "cast_hybrid"  # native HiFloat8 narrowing

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> "RoundMode | None":
        if value == "cast_rint":
            return cls.CAST_ROUNDEVEN
        return None


class ScalarRoundMode(enum.Enum):
    """Rounding for a scalar float32 conversion (``Numeric.to``).

    Distinct from :class:`RoundMode`, which configures the AVE vector cast:
    these are the scalar unit's own conversion instructions, and the two sets
    are not interchangeable -- the scalar unit takes none of the AVE cast's
    saturation or register-slot knobs. Vector ``CAST_ROUNDEVEN`` is the AVE
    peer of scalar ``NEAREST_EVEN``.
    """

    NEAREST_EVEN = "nearest_even"  # ties to even      (conv_f322s32r)
    NEAREST_AWAY = "nearest_away"  # ties away from 0  (conv_f322s32a)
    FLOOR = "floor"  # toward -inf       (conv_f322s32f)
    CEIL = "ceil"  # toward +inf       (conv_f322s32c)
    # There is no conv_f322s32z: the scalar unit has no toward-zero
    # conversion instruction, so this is arith.fptosi rather than a helper.
    TRUNC = "trunc"  # toward zero       (arith.fptosi)
    # f32 -> f16 only, and the only mode that conversion has. Round to odd picks
    # the neighbour with an odd mantissa whenever the value is not exactly
    # representable; it exists to avoid double rounding when the result is
    # narrowed again. It is NOT the default narrowing -- plain .to(Float16)
    # gives correct round-to-nearest-even and should stay the usual choice.
    ODD = "odd"  # to odd            (conv_f322f16o)

    def __str__(self) -> str:
        return self.value


_REG_SLOT_CODE = {RegSlot.ZERO: 0, RegSlot.ONE: 1, RegSlot.TWO: 2, RegSlot.THREE: 3}
_SAT_MODE_CODE = {SatMode.UNKNOWN: 0, SatMode.SAT: 1, SatMode.NOSAT: 2}
_ROUND_MODE_CODE = {
    RoundMode.CAST_ROUND: 0,
    RoundMode.CAST_FLOOR: 1,
    RoundMode.CAST_CEIL: 2,
    RoundMode.CAST_TRUNC: 3,
    RoundMode.CAST_NONE: 4,
    RoundMode.CAST_ROUNDEVEN: 5,
    RoundMode.CAST_ODD: 6,
    RoundMode.CAST_HYBRID: 7,
}


@dataclass(frozen=True)
class CastParams:
    """The three knobs of a ``tla.cast`` (``VectorSSA.to``).

    Args:
        reg_slot: destination packed-register position (:class:`RegSlot`).
            For same-type Float16, BFloat16 and Float32 casts, ``ZERO`` and
            ``ONE`` are equivalent. Only ``round_mode`` is passed to ``vtrc``.
        sat_mode: overflow behaviour (:class:`SatMode`). Defaults to
            ``UNKNOWN``. Conversions with configurable saturation require an
            explicit supported mode.
        round_mode: register conversion rounding (:class:`RoundMode`).
            Defaults to ``CAST_NONE``. See :class:`RoundMode` for its behavior.
    """

    reg_slot: RegSlot = RegSlot.ZERO
    sat_mode: SatMode = SatMode.UNKNOWN
    round_mode: RoundMode = RoundMode.CAST_NONE

    def codes(self) -> list[int]:
        """The three enum codes for the tla.cast DenseI32ArrayAttr, in order."""
        return [
            _REG_SLOT_CODE[self.reg_slot],
            _SAT_MODE_CODE[self.sat_mode],
            _ROUND_MODE_CODE[self.round_mode],
        ]


class HistogramsBinType(enum.Enum):
    """Which 128-lane half of the u8 domain ``tla.histograms`` writes.

    Semantics depend on ``HistogramsParams.type`` (see :class:`HistogramsParams`).
    """

    BIN0 = "bin0"
    BIN1 = "bin1"

    def __str__(self) -> str:
        return self.value


class HistogramsType(enum.Enum):
    """Histogram kind selected by ``HistogramsParams.type``.

    ``FREQUENCY`` — per-value counts; ``ACCUMULATE`` — prefix / CDF counts.
    """

    FREQUENCY = "frequency"
    ACCUMULATE = "accumulate"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class HistogramsParams:
    """Knobs for ``tla.histograms``: ``mode`` (half) and ``type`` (kind).

    Args:
        mode: which 128-lane half (:class:`HistogramsBinType`) — ``BIN0`` / ``BIN1``.
        type: FREQUENCY / ACCUMULATE (:class:`HistogramsType`).

    Math (masked ``src`` lanes only; result is added onto prior ``dst``):

    * **FREQUENCY** — per-value counts in a half-range:
      - ``BIN0``: ``dst[v] += #{src == v}`` for ``v ∈ [0, 127]``
      - ``BIN1``: ``dst[v - 128] += #{src == v}`` for ``v ∈ [128, 255]``
    * **ACCUMULATE** — CDF over the full u8 domain, then split:
      - ``BIN0``: ``dst[n] += #{src <= n}`` for ``n ∈ [0, 127]``
      - ``BIN1``: ``dst[n] += #{src <= 128 + n}`` for ``n ∈ [0, 127]``
        (includes low-half inputs; not a ``[128, 255]``-only bucket)
    """

    mode: HistogramsBinType
    type: HistogramsType


class MemType(enum.IntEnum):
    VEC_STORE = 0
    VEC_LOAD = 1
    SCALAR_STORE = 2
    SCALAR_LOAD = 3
    VEC_ALL = 4
    SCALAR_ALL = 5


class DsbTarget(enum.IntEnum):
    """Storage domain of :func:`tla.data_sync_barrier`.

    The integer values are frozen ABI: each one is the storage-domain
    immediate the barrier instruction takes.

    - ``GM_UB`` (0): wait for previously issued GM and UB access instructions.
      L1 and L0A/L0B/L0C buffers are NOT covered.
    - ``GM`` (1): wait for previously issued GM access instructions.
    - ``UB`` (2): wait for previously issued UB access instructions; not
      issued on AIC (rejected inside ``tla.cube()``).
    - ``SEQ`` (3): wait for previously issued sequencer accesses (including
      the parameter buffer).
    """

    GM_UB = 0
    GM = 1
    UB = 2
    SEQ = 3


class AtomicFormat(enum.IntEnum):
    DISABLED = 0
    F32 = 1
    F16 = 2
    S16 = 3
    S32 = 4
    S8 = 5
    BF16 = 6


class AtomicOperation(enum.IntEnum):
    ADD = 0
    MAX = 1
    MIN = 2


class ConversionMode(enum.IntEnum):
    SATURATE = 0
    TRUNCATE = 1


class OverrideStrategy(enum.IntEnum):
    USE_API = 0
    USE_GLOBAL = 1


@dataclass(frozen=True, eq=False)
class StagedOverrideStrategy:
    """Saturation strategy read from CTRL inside a kernel."""

    _use_global: Bool

    def __post_init__(self) -> None:
        if not isinstance(self._use_global, Bool):
            raise TypeError("StagedOverrideStrategy requires a tla.Bool")

    def __eq__(self, other: object) -> Bool:
        if isinstance(other, OverrideStrategy):
            return self._use_global == bool(other)
        if isinstance(other, StagedOverrideStrategy):
            return self._use_global == other._use_global
        return NotImplemented

    def __ne__(self, other: object) -> Bool:
        if isinstance(other, OverrideStrategy):
            return self._use_global != bool(other)
        if isinstance(other, StagedOverrideStrategy):
            return self._use_global != other._use_global
        return NotImplemented

    __hash__ = None


@dataclass(frozen=True)
class CTRLValue:
    """Issuer-local CTRL patch. Omitted fields retain their current values."""

    atomic_format: AtomicFormat | None = None
    atomic_operation: AtomicOperation | None = None
    fp8_as_hifloat8: bool | Bool | None = None
    float_saturation: bool | Bool | None = None
    ub_dcache: bool | Bool | None = None
    fp8_nan_saturation: bool | Bool | None = None
    integer_saturation: bool | Bool | None = None
    conversion_mode: ConversionMode | None = None
    saturation_strategy: OverrideStrategy | None = None
