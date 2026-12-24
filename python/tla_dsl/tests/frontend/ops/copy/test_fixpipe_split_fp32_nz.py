# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Frontend copy contract for FixPipe with a full NZ destination descriptor."""

import pytest

from catlass import tla
from catlass.runtime import TlaCoreAPIError
from catlass.tla.runtime import make_fake_tensor

MODE = tla.params.L0C2UBMode
NZ_MODES = (MODE.NO_SPLIT_VEC_0, MODE.NO_SPLIT_VEC_1, MODE.SPLIT_M, MODE.SPLIT_N)


def _trace(src, dst, mode, **params):
    @tla.kernel
    def copy_tile(dst: tla.Tensor, src: tla.Tensor):
        with tla.cube():
            tla.copy(
                dst,
                src,
                tla.params.CopyL0C2DstParams(
                    l0c2ub_mode=mode,
                    unit_flag=3,
                    **params,
                ),
            )

    return copy_tile.dump_mlir(type_args=(dst, src))


def _tile(rows, cols, dtype, space, layout, *, pitch=None, coord=(0, 0)):
    if layout is tla.arch.L0Clayout:
        shape = ((16, rows // 16), (16, cols // 16))
        stride = ((16, 256), (1, rows * 16 if pitch is None else pitch))
    elif layout is tla.arch.zN:
        shape = ((16, rows // 16), (8, cols // 8))
        stride = ((8, 128), (1, rows * 8))
    else:
        shape = (rows, cols)
        stride = (cols, 1) if layout is tla.arch.RowMajor else (1, rows)
    return make_fake_tensor(
        dtype,
        shape,
        stride,
        addrspace=space,
        coord=coord,
        origin_shape=(rows, cols),
        layout_tag=layout,
    )


@pytest.mark.parametrize("dtype", [tla.Float32, tla.Int32])
@pytest.mark.parametrize("m,n", [(64, 64), (32, 48)])
def test_split_m_nz_accepts_compact_full_layout(m, n, dtype):
    src = _tile(m, n, dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(m, n, dtype, tla.AddressSpace.ub, tla.arch.L0Clayout)
    ir = _trace(src, dst, MODE.SPLIT_M)
    assert "tla.copy" in ir
    assert "#tla.l0c2ub_mode<SPLIT_M>" in ir
    assert f"!tla.stride<(16,256),(1,{m * 16})>" in ir


@pytest.mark.parametrize("mode", [MODE.NO_SPLIT_VEC_0, MODE.NO_SPLIT_VEC_1])
@pytest.mark.parametrize("dtype", [tla.Float32, tla.Int32])
@pytest.mark.parametrize("m,n", [(64, 64), (32, 48), (48, 64)])
def test_nosplit_nz_accepts_compact_full_layout(m, n, dtype, mode):
    src = _tile(m, n, dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(m, n, dtype, tla.AddressSpace.ub, tla.arch.L0Clayout)
    ir = _trace(src, dst, mode)
    assert "tla.copy" in ir
    assert f"#tla.l0c2ub_mode<{mode.name}>" in ir
    assert f"!tla.stride<(16,256),(1,{m * 16})>" in ir


@pytest.mark.parametrize("dtype", [tla.Float32, tla.Int32])
def test_split_n_nz_accepts_compact_full_layout(dtype):
    src = _tile(64, 64, dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(64, 64, dtype, tla.AddressSpace.ub, tla.arch.L0Clayout)
    ir = _trace(src, dst, MODE.SPLIT_N)
    assert "tla.copy" in ir
    assert "#tla.l0c2ub_mode<SPLIT_N>" in ir
    assert "!tla.stride<(16,256),(1,1024)>" in ir


@pytest.mark.parametrize(
    "layout,mode,dtype",
    [
        (tla.arch.RowMajor, MODE.SPLIT_M, tla.Float32),
        (tla.arch.RowMajor, MODE.SPLIT_M, tla.Int32),
        (tla.arch.RowMajor, MODE.SPLIT_N, tla.Int32),
        (tla.arch.RowMajor, MODE.NO_SPLIT_VEC_0, tla.Float16),
        (tla.arch.ColumnMajor, MODE.NO_SPLIT_VEC_1, tla.BFloat16),
    ],
)
def test_existing_fixpipe_layouts(layout, mode, dtype):
    src_dtype = tla.Int32 if dtype is tla.Int32 else tla.Float32
    src = _tile(64, 64, src_dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(64, 64, dtype, tla.AddressSpace.ub, layout)
    assert "tla.copy" in _trace(src, dst, mode)


@pytest.mark.parametrize(
    "layout,mode,src_dtype,dst_dtype,relu",
    [
        (tla.arch.zN, MODE.SPLIT_M, tla.Float32, tla.Float32, False),
        (tla.arch.ColumnMajor, MODE.SPLIT_M, tla.Float32, tla.Float32, False),
        (tla.arch.L0Clayout, MODE.NO_SPLIT_VEC_0, tla.Float32, tla.Float16, False),
        (tla.arch.L0Clayout, MODE.NO_SPLIT_VEC_1, tla.Float32, tla.Float32, True),
        (tla.arch.L0Clayout, MODE.SPLIT_M, tla.Float32, tla.Float16, False),
        (tla.arch.L0Clayout, MODE.SPLIT_M, tla.Float32, tla.Int32, False),
        (tla.arch.L0Clayout, MODE.SPLIT_M, tla.Int32, tla.Float32, False),
        (tla.arch.L0Clayout, MODE.SPLIT_M, tla.Int32, tla.UInt32, False),
        (tla.arch.L0Clayout, MODE.SPLIT_M, tla.Int32, tla.Int32, True),
        (tla.arch.L0Clayout, MODE.SPLIT_N, tla.Float32, tla.Float16, False),
        (tla.arch.L0Clayout, MODE.SPLIT_N, tla.Float32, tla.Float32, True),
        (tla.arch.zN, MODE.NO_SPLIT_VEC_0, tla.Float32, tla.Float32, False),
    ],
)
def test_unsupported_fixpipe_routes(layout, mode, src_dtype, dst_dtype, relu):
    src = _tile(64, 64, src_dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(64, 64, dst_dtype, tla.AddressSpace.ub, layout)
    with pytest.raises(TlaCoreAPIError, match="unsupported fixpipe route"):
        _ = _trace(src, dst, mode, relu_enable=relu)


@pytest.mark.parametrize("mode", NZ_MODES)
@pytest.mark.parametrize("dtype", [tla.Float32, tla.Int32])
def test_nz_rejects_quantization(dtype, mode):
    src = _tile(64, 64, dtype, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(64, 64, dtype, tla.AddressSpace.ub, tla.arch.L0Clayout)
    with pytest.raises(TlaCoreAPIError, match="unsupported fixpipe route"):
        _ = _trace(
            src,
            dst,
            mode,
            quant_mode=tla.params.QuantMode.PER_TENSOR,
            quant_scale=1.0,
        )


@pytest.mark.parametrize(
    "mode,m,n,ub_rows,pitch,coord,diagnostic",
    [
        (MODE.SPLIT_M, 64, 64, 32, None, (0, 0), "matching full source and destination"),
        (MODE.SPLIT_M, 48, 64, 48, None, (0, 0), "static positive source extents"),
        (MODE.SPLIT_M, 64, 40, 64, None, (0, 0), "static positive source extents"),
        (MODE.SPLIT_M, 64, 64, 64, 512, (0, 0), "compact, zero-coordinate"),
        (MODE.SPLIT_M, 64, 64, 64, None, (16, 0), "compact, zero-coordinate"),
        (MODE.SPLIT_N, 64, 48, 64, None, (0, 0), "static positive source extents"),
        (MODE.NO_SPLIT_VEC_0, 64, 64, 64, 512, (0, 0), "compact, zero-coordinate"),
        (MODE.NO_SPLIT_VEC_1, 64, 40, 64, None, (0, 0), "static positive source extents"),
    ],
)
def test_nz_rejects_unsupported_geometry(
    mode, m, n, ub_rows, pitch, coord, diagnostic
):
    src = _tile(m, n, tla.Float32, tla.AddressSpace.l0c, tla.arch.L0Clayout)
    dst = _tile(
        ub_rows,
        n,
        tla.Float32,
        tla.AddressSpace.ub,
        tla.arch.L0Clayout,
        pitch=pitch,
        coord=coord,
    )
    with pytest.raises(TlaCoreAPIError, match=diagnostic):
        _ = _trace(src, dst, mode)
