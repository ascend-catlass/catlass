# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Frontend copy contract for FixPipe with a zN destination in GM."""

import pytest

from catlass import tla
from catlass.runtime import TlaCoreAPIError
from catlass.tla.runtime import make_fake_tensor

QUANT = tla.params.QuantMode


def _trace(dst, src, **params):
    params.setdefault("unit_flag", 3)

    @tla.kernel
    def copy_tile(dst: tla.Tensor, src: tla.Tensor):
        with tla.cube():
            tla.copy(dst, src, tla.params.CopyL0C2DstParams(**params))

    if params.get("quant_mode") is not QUANT.PER_CHANNEL:
        return copy_tile.dump_mlir(type_args=(dst, src))

    @tla.kernel
    def copy_tile_per_channel(dst: tla.Tensor, src: tla.Tensor):
        with tla.cube():
            n = src.origin_shape[1]
            quant_ptr = tla.allocate(n, tla.UInt64, tla.AddressSpace.l1, 512)
            quant_tensor = tla.make_tensor(
                quant_ptr,
                tla.make_layout(tla.make_shape(n), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
            )
            tla.copy(dst, src, tla.params.CopyL0C2DstParams(quant_tensor=quant_tensor, **params))

    return copy_tile_per_channel.dump_mlir(type_args=(dst, src))


def _l0c(rows, cols, dtype):
    rows_ru = (rows + 15) // 16 * 16
    shape = ((16, rows_ru // 16), (16, (cols + 15) // 16))
    stride = ((16, 256), (1, rows_ru * 16))
    return make_fake_tensor(
        dtype, shape, stride, addrspace=tla.AddressSpace.l0c, origin_shape=(rows, cols), layout_tag=tla.arch.L0Clayout
    )


def _gm_zn(rows, cols, dtype, *, coord=(0, 0), pitch=None):
    rows_ru = (rows + 15) // 16 * 16
    c0 = 256 // dtype.width
    shape = ((16, rows_ru // 16), (c0, (cols + c0 - 1) // c0))
    stride = ((c0, 16 * c0), (1, rows_ru * c0 if pitch is None else pitch))
    return make_fake_tensor(
        dtype,
        shape,
        stride,
        addrspace=tla.AddressSpace.gm,
        coord=coord,
        origin_shape=(rows, cols),
        layout_tag=tla.arch.zN,
    )


def _quant_params(quant):
    return {"quant_mode": quant, "quant_scale": 0.5} if quant is QUANT.PER_TENSOR else {"quant_mode": quant}


@pytest.mark.parametrize(
    "m,n,dst,unit_flag",
    [
        (64, 64, tla.Float32, 0),
        (48, 40, tla.Float32, 0),
        (64, 64, tla.Float16, 3),
        (64, 48, tla.BFloat16, 3),
    ],
)
@pytest.mark.parametrize("relu", [False, True])
def test_gm_zn_accepts_no_quant(m, n, dst, unit_flag, relu):
    src = _l0c(m, n, tla.Float32)
    dst_tile = _gm_zn(m, n, dst)
    ir = _trace(dst_tile, src, unit_flag=unit_flag, relu_enable=relu)
    assert "tla.copy" in ir
    assert "#tla.quant_mode<NO_QUANT>" in ir
    assert f"relu_enable = {str(relu).lower()}" in ir


@pytest.mark.parametrize("dst", [tla.Int8, tla.UInt8])
@pytest.mark.parametrize("src_dtype", [tla.Float32, tla.Int32])
@pytest.mark.parametrize("relu", [False, True])
def test_gm_zn_accepts_per_tensor(src_dtype, dst, relu):
    src = _l0c(64, 64, src_dtype)
    dst_tile = _gm_zn(64, 64, dst)
    ir = _trace(dst_tile, src, quant_mode=QUANT.PER_TENSOR, quant_scale=0.5, quant_offset=-3, relu_enable=relu)
    assert "tla.copy" in ir
    assert "#tla.quant_mode<PER_TENSOR>" in ir


@pytest.mark.parametrize("dst", [tla.Int8, tla.UInt8])
@pytest.mark.parametrize("src_dtype", [tla.Float32, tla.Int32])
def test_gm_zn_accepts_per_channel(src_dtype, dst):
    src = _l0c(64, 64, src_dtype)
    dst_tile = _gm_zn(64, 64, dst)
    ir = _trace(dst_tile, src, quant_mode=QUANT.PER_CHANNEL)
    assert "tla.copy" in ir
    assert "#tla.quant_mode<PER_CHANNEL>" in ir


def test_gm_zn_accepts_per_channel_at_the_width_limit():
    src = _l0c(64, 512, tla.Float32)
    dst_tile = _gm_zn(64, 512, tla.Int8)
    assert "tla.copy" in _trace(dst_tile, src, quant_mode=QUANT.PER_CHANNEL)


@pytest.mark.parametrize(
    "src_dtype,dst,quant",
    [
        (tla.Float32, tla.Int32, QUANT.NO_QUANT),
        (tla.Int32, tla.Int32, QUANT.NO_QUANT),
        (tla.Float32, tla.Float16, QUANT.PER_TENSOR),
        (tla.Float32, tla.Float32, QUANT.PER_TENSOR),
        (tla.Float32, tla.Float16, QUANT.PER_CHANNEL),
        (tla.Float32, tla.Float8E4M3FN, QUANT.PER_TENSOR),
        (tla.Float32, tla.Int16, QUANT.PER_TENSOR),
    ],
)
def test_gm_zn_rejects_unsupported_routes(src_dtype, dst, quant):
    src = _l0c(64, 64, src_dtype)
    dst_tile = _gm_zn(64, 64, dst)
    with pytest.raises(TlaCoreAPIError, match="unsupported fixpipe route"):
        _ = _trace(dst_tile, src, **_quant_params(quant))


@pytest.mark.parametrize(
    "m,n,dst,quant,diagnostic",
    [
        (64, 12, tla.Float32, QUANT.NO_QUANT, "N a multiple of 8 for the f32 destination"),
        (64, 24, tla.Float16, QUANT.NO_QUANT, "N a multiple of 16 for the f16 destination"),
        (64, 48, tla.Int8, QUANT.PER_TENSOR, "N a multiple of 32 for the i8 destination"),
        (64, 4096, tla.Float32, QUANT.NO_QUANT, "N <= 4095"),
        (65552, 64, tla.Float32, QUANT.NO_QUANT, "M <= 65535"),
    ],
)
def test_gm_zn_rejects_misaligned_extents(m, n, dst, quant, diagnostic):
    src = _l0c(m, n, tla.Float32)
    dst_tile = _gm_zn(m, n, dst)
    with pytest.raises(TlaCoreAPIError, match=diagnostic):
        _ = _trace(dst_tile, src, **_quant_params(quant))


def test_gm_zn_f32_output_requires_unit_flag_off():
    src = _l0c(64, 64, tla.Float32)
    dst_tile = _gm_zn(64, 64, tla.Float32)
    with pytest.raises(TlaCoreAPIError, match="requires unit_flag = 0"):
        _ = _trace(dst_tile, src)
    assert "tla.copy" in _trace(dst_tile, src, unit_flag=0)


def test_gm_zn_rejects_per_channel_beyond_the_width_limit():
    src = _l0c(64, 544, tla.Float32)
    dst_tile = _gm_zn(64, 544, tla.Int8)
    with pytest.raises(TlaCoreAPIError, match="per-channel quant requires N <= 512"):
        _ = _trace(dst_tile, src, quant_mode=QUANT.PER_CHANNEL)


def test_gm_zn_rejects_mismatched_shapes():
    src = _l0c(64, 64, tla.Float32)
    dst_tile = _gm_zn(128, 64, tla.Float32)
    with pytest.raises(TlaCoreAPIError, match="matching source and destination shapes"):
        _ = _trace(dst_tile, src, unit_flag=0)


@pytest.mark.parametrize("coord,pitch", [((1, 0), None), ((0, 0), 2048)])
def test_gm_zn_rejects_non_compact_tiles(coord, pitch):
    src = _l0c(64, 64, tla.Float32)
    dst_tile = _gm_zn(64, 64, tla.Float32, coord=coord, pitch=pitch)
    with pytest.raises(TlaCoreAPIError, match="compact, zero-coordinate"):
        _ = _trace(dst_tile, src, unit_flag=0)


def test_gm_zn_rejects_dynamic_destination():
    src = _l0c(64, 64, tla.Float32)
    dst_tile = _gm_zn(64, 64, tla.Float32).mark_layout_dynamic()
    with pytest.raises(TlaCoreAPIError, match="requires a static destination layout"):
        _ = _trace(dst_tile, src, unit_flag=0)
