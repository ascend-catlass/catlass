"""Frontend coverage for the b64 register-pair specialization of VectorSSA."""

from __future__ import annotations

import re

import pytest

from catlass import _tla_type_bridge, tla
from catlass._mlir import ir as mlir_ir
from catlass.core_api import TlaCoreAPIError, _wrap_frontend_value
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.runtime import make_fake_tensor


@pytest.mark.parametrize(
    ("dtype", "element"), [(tla.Int64, "i64"), (tla.UInt64, "ui64")]
)
def test_vector_ssa_x2_descriptor(dtype, element) -> None:
    assert not hasattr(tla, "VectorSSAx2")
    one = tla.VectorSSA[dtype]
    assert tla.VectorSSA[dtype, 1] == one
    pair = tla.VectorSSA[dtype, 2]
    assert one.valid_lanes == 32
    with mlir_ir.Context() as ctx:
        _tla_type_bridge.load_tla_dialect(ctx)
        one_type = one.to_mlir_type(ctx)
        pair_type = pair.to_mlir_type(ctx)
        assert str(one_type) == f"!tla.vector<32x{element}>"
        assert str(pair_type) == f"!tla.vector_x2<{element}>"
        assert not _tla_type_bridge.type_is_vector_ssa(pair_type)
        assert not _tla_type_bridge.type_is_vector_ssa_x2(one_type)
        assert _tla_type_bridge.type_is_vector_ssa_x2(pair_type)
        module = mlir_ir.Module.parse(f"""
          module {{
            func.func @registers(%one: {one_type}, %pair: {pair_type}) {{
              return
            }}
          }}
        """)
        arguments = module.body.operations[0].regions[0].blocks[0].arguments
        for argument in arguments:
            value = _wrap_frontend_value(argument)
            assert isinstance(value, tla.VectorSSA)
            assert value.__get_mlir_types__() == [argument.type]


def test_vector_ssa_x2_rejects_unsupported_elements() -> None:
    with pytest.raises(TypeError, match="requires Int64 or UInt64"):
        _ = tla.VectorSSA[tla.Float32, 2]
    with mlir_ir.Context() as ctx:
        _tla_type_bridge.load_tla_dialect(ctx)
        for element in ("i32", "complex<f64>"):
            with pytest.raises(mlir_ir.MLIRError, match="vector_x2 requires i64"):
                mlir_ir.Type.parse(f"!tla.vector_x2<{element}>")


@pytest.mark.parametrize("component", ["f16", "f32"])
@pytest.mark.parametrize(
    ("name", "assembly"),
    [
        ("pack", "%out = tla.pack %complex, <low> : !complex_pair -> !tla.vector<64xui32>"),
        ("unpack", "%out = tla.unpack %integer, <low> : !tla.vector<64xi32> -> !complex_pair"),
        ("compare", '%out = tla.cmp "eq" %complex, %complex : !complex_pair, !complex_pair -> !tla.mask<64>'),
        (
            "interleave",
            "%out:2 = tla.interleave %complex, %complex : !complex_pair, !complex_pair -> !complex_pair, !complex_pair",
        ),
        (
            "deinterleave",
            "%out:2 = tla.deinterleave %complex, %complex : !complex_pair, !complex_pair -> !complex_pair, !complex_pair",
        ),
    ],
)
def test_integer_only_double_vl_ops_reject_complex_elements(component, name, assembly) -> None:
    with mlir_ir.Context() as ctx:
        _tla_type_bridge.load_tla_dialect(ctx)
        with pytest.raises(mlir_ir.MLIRError, match=f"double-VL {name} requires 64-bit integer elements"):
            mlir_ir.Module.parse(f"""
                !complex_pair = !tla.vector_x2<complex<{component}>>
                func.func @invalid(%complex: !complex_pair, %integer: !tla.vector<64xi32>) {{
                    "tla.vector"() ({{
                        "tla.vec.func"() ({{
                            {assembly}
                        }}) {{mode = "simd"}} : () -> ()
                    }}) : () -> ()
                    return
                }}
            """)


@pytest.mark.parametrize("count", [0, 3, True, 2.0])
def test_vector_ssa_rejects_invalid_register_count(count) -> None:
    with pytest.raises(TypeError, match="register count must be 1 or 2"):
        _ = tla.VectorSSA[tla.Int64, count]


def _ub(dtype, count=64, stride=1):
    return make_fake_tensor(
        dtype,
        (count,),
        (stride,),
        addrspace=tla.AddressSpace.ub,
        origin_shape=(count,),
        layout_tag=tla.arch.RowMajor,
    )


def _kernel(dtype, *, mask_length=tla.arch.VLx2, load_params=None, store_params=None):
    if load_params is None:
        load_params = tla.params.NormalLoadParams(length=tla.arch.VLx2)

    @tla.kernel
    def load_add_store(src: tla.Tensor, dst: tla.Tensor, n: tla.Int32) -> None:
        with tla.vector():  # noqa: SIM117 -- separate DSL regions
            with tla.vec.func(mode="simd"):
                value = src.load(load_params)
                full = tla.create_mask(
                    pattern=tla.mask.ALL, dtype=dtype, length=mask_length
                )
                tail, _ = tla.update_mask(n, dtype=dtype, length=mask_length)
                out = tla.add(value + value, value, mask=full)
                dst.store(out, params=store_params, mask=tail)

    return load_add_store


@pytest.mark.parametrize(
    ("dtype", "element"), [(tla.Int64, "i64"), (tla.UInt64, "ui64")]
)
def test_vector_ssa_x2_load_add_store(compiler_tlair, dtype, element) -> None:
    ir = compiler_tlair(
        _kernel(dtype), type_args=(_ub(dtype), _ub(dtype), tla.Int32(40))
    )
    assert f"!tla.vector_x2<{element}>" in ir
    assert '"tla.load_x2"' in ir
    assert ir.count('"tla.add_x2"') == 2
    assert '"tla.store_x2"' in ir
    assert '"tla.create_mask"' in ir
    assert '"tla.update_mask"' in ir
    assert "!tla.mask<64>" in ir


@pytest.mark.parametrize(
    ("dtype", "count", "stride", "error"),
    [
        (tla.Int32, 64, 1, "requires an Int64 or UInt64 UB tile"),
        (tla.Int64, 32, 1, "requires a static 64-element UB tile"),
        (tla.Int64, 64, 2, "requires a static 64-element UB tile"),
    ],
)
def test_vector_ssa_x2_load_rejects_invalid_tile(
    compiler_tlair, dtype, count, stride, error
) -> None:
    with pytest.raises(TlaCoreAPIError, match=error):
        compiler_tlair(
            _kernel(tla.Int64),
            type_args=(_ub(dtype, count, stride), _ub(tla.Int64), tla.Int32(40)),
        )


def test_vector_ssa_x2_rejects_single_vl_mask(compiler_tlair) -> None:
    tile = _ub(tla.Int64)
    with pytest.raises(TlaCoreAPIError, match="requires a 64-lane MaskSSA"):
        compiler_tlair(
            _kernel(tla.Int64, mask_length=None),
            type_args=(tile, tile, tla.Int32(40)),
        )


@pytest.mark.parametrize(
    ("dtype", "length", "stride_options", "expected"),
    [
        pytest.param(tla.Int32, None, {"post_update_stride": 0}, 0, id="single-vl-zero"),
        pytest.param(tla.Int64, tla.arch.VLx2, {}, 64, id="double-vl-omitted"),
        pytest.param(tla.UInt64, tla.arch.VLx2, {"post_update_stride": None}, 64, id="double-vl-none"),
        pytest.param(tla.Int64, tla.arch.VLx2, {"post_update_stride": 0}, 0, id="double-vl-zero"),
    ],
)
def test_vector_post_mode_update_stride(compiler_tlair, dtype, length, stride_options, expected) -> None:
    mode = tla.params.PostMode.POST_MODE_UPDATE
    load = tla.params.NormalLoadParams(length=length, post_mode=mode, **stride_options)
    store = tla.params.NormalStoreParams(post_mode=mode, **stride_options)
    unalign_load = tla.params.UnalignLoadParams(length=length, post_mode=mode, **stride_options)

    @tla.kernel
    def update(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():  # noqa: SIM117
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=length)
                _, next_tile = src.load(load)
                value, _ = next_tile.load(load)
                dst.store(value, store, mask=mask)
                src.load(unalign_load)

    ir = compiler_tlair(update, type_args=(_ub(dtype), _ub(dtype)))
    load_steps = re.findall(r'"tla.load_update"\([^,]+, (%\w+)', ir)
    store_steps = re.findall(r'"tla.store_update"\([^,]+, [^,]+, (%\w+)', ir)
    unaligned_steps = re.findall(r'"tla.load_unalign_update"\([^,]+, (%\w+)\)', ir)
    assert len(load_steps) == 2
    assert len(store_steps) == len(unaligned_steps) == 1
    for step in load_steps + store_steps + unaligned_steps:
        assert f'{step} = "arith.constant"() <{{value = {expected} : i32}}>' in ir


@pytest.mark.parametrize(
    ("operation", "options", "match"),
    [
        ("load", {"post_update_stride": 1}, "post_update_stride requires post_mode=update"),
        ("store", {"post_update_stride": 1}, "post_update_stride requires post_mode=update"),
        ("load", {"post_mode": "UPDATE"}, "unsupported post_mode='UPDATE'"),
        ("store", {"post_mode": "bad"}, "unsupported post_mode='bad'"),
    ],
)
def test_vector_ssa_x2_rejects_invalid_post_update_params(compiler_tlair, operation, options, match) -> None:
    if operation == "load":
        kwargs = {"load_params": tla.params.NormalLoadParams(length=tla.arch.VLx2, **options)}
    else:
        kwargs = {"store_params": tla.params.NormalStoreParams(**options)}
    tile = _ub(tla.Int64)
    with pytest.raises(TlaLoweringError, match=match):
        compiler_tlair(_kernel(tla.Int64, **kwargs), type_args=(tile, tile, tla.Int32(40)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"load_params": tla.params.NormalLoadParams(length=2)},
        {"mask_length": tla.mask.VL2},
    ],
)
def test_vector_ssa_x2_rejects_invalid_length(compiler_tlair, kwargs) -> None:
    tile = _ub(tla.Int64)
    with pytest.raises(TlaCoreAPIError, match="length must be None or tla.arch.VLx2"):
        compiler_tlair(
            _kernel(tla.Int64, **kwargs),
            type_args=(tile, tile, tla.Int32(40)),
        )
