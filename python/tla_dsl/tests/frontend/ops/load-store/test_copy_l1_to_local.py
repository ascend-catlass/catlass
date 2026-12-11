import re
import subprocess
from pathlib import Path

import pytest

import catlass.tla as tla


@tla.kernel(core_ratio=tla.arch.C1V2)
def copy_l1_to_local_kernel(
    src_dtype: tla.Constexpr,
    dst_dtype: tla.Constexpr,
    dst_space: tla.Constexpr,
    params: tla.Constexpr,
) -> None:
    layout = tla.make_layout(tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    source = tla.make_tensor(tla.allocate(128, src_dtype, tla.AddressSpace.l1, 32), layout)
    destination = tla.make_tensor(tla.allocate(128, dst_dtype, dst_space, 64), layout)
    with tla.cube():
        tla.copy(destination, source, params=params)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (tla.Float32, tla.Float32),
        (tla.Int32, tla.Int32),
        (tla.Float16, tla.Float32),
        (tla.BFloat16, tla.Float32),
    ],
)
def test_bias_copy_accepts_vector_layout(compiler_tlair, src_dtype, dst_dtype):
    mlir = compiler_tlair(copy_l1_to_local_kernel, type_args=(src_dtype, dst_dtype, tla.AddressSpace.biasbuf, None))
    assert "tla.copy" in mlir


def test_bias_copy_rejects_unsupported_conversion() -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="unsupported L1 to BiasTable conversion"):
        copy_l1_to_local_kernel.dump_mlir(type_args=(tla.Float16, tla.Int32, tla.AddressSpace.biasbuf, None))


@tla.kernel(core_ratio=tla.arch.C1V2)
def copy_l1_matrix_kernel(
    dtype: tla.Constexpr,
    src_tag: tla.Constexpr,
    dst_tag: tla.Constexpr,
    src_parent: tla.Constexpr,
    dst_parent: tla.Constexpr,
    shape: tla.Constexpr,
    src_coord: tla.Constexpr,
    dst_coord: tla.Constexpr,
    dst_space: tla.Constexpr,
    params: tla.Constexpr,
) -> None:
    src = tla.make_tensor(
        tla.allocate(8192, dtype, tla.AddressSpace.l1, 32),
        tla.make_layout_with_tag(src_parent, dtype, src_tag),
    )
    dst_elements = 1024 if dst_space == tla.AddressSpace.biasbuf else 8192
    dst = tla.make_tensor(
        tla.allocate(dst_elements, dtype, dst_space, 64),
        tla.make_layout_with_tag(dst_parent, dtype, dst_tag),
    )
    tile_shape = tla.make_shape(*shape)
    src = tla.get_tile(src, tla.make_coord(*src_coord), tile_shape)
    dst = tla.get_tile(dst, tla.make_coord(*dst_coord), tile_shape)
    with tla.cube():
        tla.copy(dst, src, params=params)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)


def _lower_copy(mlir, tmp_path):
    tla_root = Path(__file__).resolve().parents[4]
    tla_compile = tla_root / "csrc/mlir/build/tools/tla-compile/TlaCompile"
    input_path = tmp_path / "copy.mlir"
    input_path.write_text(mlir)
    return subprocess.run([str(tla_compile), str(input_path), "-o", "-"], text=True, capture_output=True)


def _copy_operands(mlir, callee):
    calls = re.findall(rf"call @{callee}\((.*?)\)", mlir)
    assert len(calls) == 1, mlir
    constants = dict(re.findall(r"(%[0-9A-Za-z_]+) = llvm\.mlir\.constant\((\d+) : i(?:64|8)\)", mlir))
    operands = [arg.strip() for arg in calls[0].split(",")[2:]]
    return [int(constants[arg]) if arg in constants else arg for arg in operands]


@pytest.mark.parametrize(
    "dst_tag,shape,pitch_field,dst_pitch",
    [
        (tla.arch.RowMajor, (3, 63), 4, 160),
        (tla.arch.RowMajor, (2, 96), 4, 160),
        (tla.arch.zN, (3, 64), 7, 1536),
        (tla.arch.zNUnAlign, (3, 64), 7, 1472),
    ],
)
def test_l12ub_lowers_fractal_layout(dst_tag, shape, pitch_field, dst_pitch, tmp_path):
    dtype = tla.Int8 if dst_tag == tla.arch.zNUnAlign else tla.UInt8
    params = tla.params.CopyL12UBParams(tla.params.L12UBMode.NO_SPLIT_VEC_1)
    type_args = (
        dtype,
        tla.arch.zN,
        dst_tag,
        (32, 128),
        (46, 160),
        shape,
        (1, 32),
        (2, 32),
        tla.AddressSpace.ub,
        params,
    )
    result = _lower_copy(copy_l1_matrix_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode == 0, result.stderr
    suffix = "int8_t" if dtype is tla.Int8 else "uint8_t"
    operands = _copy_operands(result.stdout, f"copy_l1_zN_to_ub_{dst_tag}_{suffix}")
    src, dst, mode = operands[:12], operands[12:24], operands[24:]
    assert src[7:] == [1024, 1, 32, *shape]
    assert dst[pitch_field] == dst_pitch
    assert dst[8:] == [2, 32, *shape]
    assert mode == [1]


@pytest.mark.parametrize(
    "tag,src_parent,dst_parent,shape,src_coord,dst_coord",
    [
        (tla.arch.zZMxScale, (64, 32), (64, 48), (23, 7), (16, 4), (16, 2)),
        (tla.arch.nNMxScale, (32, 64), (48, 64), (7, 23), (4, 16), (2, 16)),
    ],
)
def test_l12ub_lowers_scale_layout(tag, src_parent, dst_parent, shape, src_coord, dst_coord, tmp_path):
    type_args = (
        tla.Float8E8M0,
        tag,
        tag,
        src_parent,
        dst_parent,
        shape,
        src_coord,
        dst_coord,
        tla.AddressSpace.ub,
        None,
    )
    result = _lower_copy(copy_l1_matrix_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode == 0, result.stderr
    operands = _copy_operands(result.stdout, f"copy_l1_{tag}_to_ub_{tag}_float8_e8m0_t")
    src, dst, mode = operands[:12], operands[12:24], operands[24:]
    pitch_field = 5 if tag == tla.arch.zZMxScale else 7
    assert src[pitch_field] == 512
    assert dst[pitch_field] == 768
    assert src[8:] == [*src_coord, *shape]
    assert dst[8:] == [*dst_coord, *shape]
    assert mode == [0]


@pytest.mark.parametrize(
    "src_coord,dst_coord,message",
    [
        ((0, 1), (0, 0), "start on a block boundary"),
        ((31, 32), (0, 0), "requires matching matrix extents"),
        ((0, 0), (0, 8), "effective view address must be 32-byte aligned"),
    ],
)
def test_l12ub_rejects_invalid_view(src_coord, dst_coord, message, tmp_path):
    type_args = (
        tla.UInt8,
        tla.arch.zN,
        tla.arch.RowMajor,
        (32, 128),
        (32, 128),
        (3, 64),
        src_coord,
        dst_coord,
        tla.AddressSpace.ub,
        None,
    )
    result = _lower_copy(copy_l1_matrix_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode != 0
    assert message in result.stderr


@tla.kernel
def copy_bias_row_major_kernel(
    src_dtype: tla.Constexpr,
    width: tla.Constexpr,
    src_pitch: tla.Constexpr,
    dst_pitch: tla.Constexpr,
    src_start: tla.Constexpr,
) -> None:
    shape = tla.make_shape(2, width)
    source = tla.make_tensor(
        tla.allocate(128, src_dtype, tla.AddressSpace.l1, 32),
        tla.make_layout(shape, tla.make_stride(src_pitch, 1), layoutTag=tla.arch.RowMajor),
        coord=tla.make_coord(0, src_start),
    )
    destination = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(shape, tla.make_stride(dst_pitch, 1), layoutTag=tla.arch.RowMajor),
        coord=tla.make_coord(0, 16),
    )
    with tla.cube():
        tla.copy(destination, source)


def test_bias_row_major_lowers_gapped_fp16_copy(tmp_path):
    dst_pitch = 48
    type_args = (tla.Float16, 32, 48, dst_pitch, 16)
    result = _lower_copy(copy_bias_row_major_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode == 0, result.stderr
    operands = _copy_operands(result.stdout, "copy_l1_RowMajor_to_biasbuf_RowMajor_half_float")
    assert operands[4:6] == [48, 1]
    assert operands[16:18] == [dst_pitch, 1]
    assert operands[20:24] == [0, 16, 2, 32]


@pytest.mark.parametrize(
    "type_args,message",
    (
        ((tla.Float16, 16, 32, 40, 16), "row count, width and gaps"),
        ((tla.Float16, 32, 48, 40, 16), "64-byte destination gap multiple"),
        ((tla.BFloat16, 32, 48, 40, 16), "64-byte destination gap multiple"),
        ((tla.Float32, 16, 24, 24, 8), "64-byte destination gap multiple"),
        ((tla.Float16, 32, 48, 64, 1), "32-byte source and 64-byte destination alignment"),
    ),
)
def test_bias_row_major_rejects_invalid_geometry(type_args, message, tmp_path):
    result = _lower_copy(copy_bias_row_major_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode != 0
    assert message in result.stderr


@tla.kernel(core_ratio=tla.arch.C1V2)
def copy_dynamic_kernel(
    rows: tla.Int32,
    cols: tla.Int32,
    pitch: tla.Int32,
    src_tag: tla.Constexpr,
    dst_tag: tla.Constexpr,
    bias_copy: tla.Constexpr,
) -> None:
    dtype = tla.Float16
    if tla.const_expr(dst_tag in (tla.arch.zZMxScale, tla.arch.nNMxScale)):
        dtype = tla.Float8E8M0
    if tla.const_expr(src_tag == tla.arch.RowMajor):
        shape = tla.make_shape(rows, cols)
        src_layout = tla.make_layout(shape, tla.make_stride(pitch, 1), layoutTag=tla.arch.RowMajor)
        dst_layout = tla.make_layout(shape, tla.make_stride(pitch + 16, 1), layoutTag=tla.arch.RowMajor)
    elif tla.const_expr(src_tag == tla.arch.VectorLayout):
        src_layout = tla.make_layout(tla.make_shape(cols), tla.make_stride(1), layoutTag=src_tag)
        dst_layout = tla.make_layout(tla.make_shape(cols + 16), tla.make_stride(1), layoutTag=dst_tag)
    else:
        src_layout = tla.make_layout_with_tag((rows, cols), dtype, src_tag)
        if tla.const_expr(dst_tag == tla.arch.RowMajor):
            dst_layout = tla.make_layout(tla.make_shape(rows, cols), tla.make_stride(pitch, 1), layoutTag=dst_tag)
        else:
            dst_layout = tla.make_layout_with_tag((rows, cols), dtype, dst_tag)
    if tla.const_expr(bias_copy):
        dst_ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64)
    else:
        dst_ptr = tla.allocate(4096, dtype, tla.AddressSpace.ub, 32)
    src = tla.make_tensor(tla.allocate(4096, dtype, tla.AddressSpace.l1, 32), src_layout)
    dst = tla.make_tensor(dst_ptr, dst_layout)
    with tla.cube():
        tla.copy(dst, src)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)


@pytest.mark.parametrize(
    "src_tag,dst_tag,bias_copy,callee,pitch_index",
    (
        (tla.arch.zN, tla.arch.RowMajor, False, "copy_l1_zN_to_ub_RowMajor_half", 4),
        (tla.arch.zN, tla.arch.zN, False, "copy_l1_zN_to_ub_zN_half", 7),
        (tla.arch.zN, tla.arch.zNUnAlign, False, "copy_l1_zN_to_ub_zNUnAlign_half", 7),
        (tla.arch.zZMxScale, tla.arch.zZMxScale, False, "copy_l1_zZMxScale_to_ub_zZMxScale_float8_e8m0_t", 5),
        (tla.arch.nNMxScale, tla.arch.nNMxScale, False, "copy_l1_nNMxScale_to_ub_nNMxScale_float8_e8m0_t", 7),
        (tla.arch.RowMajor, tla.arch.RowMajor, True, "copy_l1_RowMajor_to_biasbuf_RowMajor_half_float", 4),
        (tla.arch.RowMajor, tla.arch.RowMajor, False, "copy_l1_RowMajor_to_ub_RowMajor_half", 4),
        (tla.arch.VectorLayout, tla.arch.VectorLayout, False, "copy_l1_VectorLayout_to_ub_VectorLayout_half", None),
    ),
)
def test_copy_lowers_runtime_shape_and_pitch(src_tag, dst_tag, bias_copy, callee, pitch_index, tmp_path):
    type_args = (tla.Int32(2), tla.Int32(32), tla.Int32(48), src_tag, dst_tag, bias_copy)
    result = _lower_copy(copy_dynamic_kernel.dump_mlir(type_args=type_args), tmp_path)
    assert result.returncode == 0, result.stderr
    operands = _copy_operands(result.stdout, callee)
    positions = (11, 23) if pitch_index is None else (10, 11, 12 + pitch_index, 22, 23)
    for position in positions:
        assert isinstance(operands[position], str)
    assert operands[24:] == ([] if bias_copy else [0])


@pytest.mark.parametrize("params", (tla.params.CopyL12UBParams(), tla.params.CopyL12UBParams(1)))
def test_l12ub_validates_param_route_and_type(params):
    with pytest.raises(tla.TlaCoreAPIError, match="requires L1 to UB"):
        copy_l1_to_local_kernel.dump_mlir(type_args=(tla.Float32, tla.Float32, tla.AddressSpace.biasbuf, params))
    if type(params.l12ub_mode) is int:
        type_args = (
            tla.Float32,
            tla.arch.zN,
            tla.arch.RowMajor,
            (16, 32),
            (16, 32),
            (16, 32),
            (0, 0),
            (0, 0),
            tla.AddressSpace.ub,
            params,
        )
        with pytest.raises(tla.TlaCoreAPIError, match="compile-time L12UBMode"):
            copy_l1_matrix_kernel.dump_mlir(type_args=type_args)


def test_l12ub_rejects_fixpipe_params():
    shape = (16, 64)
    params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1)
    type_args = (
        tla.Int8,
        tla.arch.zN,
        tla.arch.RowMajor,
        shape,
        shape,
        shape,
        (0, 0),
        (0, 0),
        tla.AddressSpace.ub,
        params,
    )
    with pytest.raises(tla.TlaCoreAPIError, match="L1 to UB expects None or CopyL12UBParams, got CopyL0C2DstParams"):
        copy_l1_matrix_kernel.dump_mlir(type_args=type_args)
