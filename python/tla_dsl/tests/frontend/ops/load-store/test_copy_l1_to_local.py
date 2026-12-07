import pytest

import catlass.tla as tla


@tla.kernel(core_ratio=tla.arch.C1V2)
def copy_l1_to_local_kernel(
    src_dtype: tla.Constexpr,
    dst_dtype: tla.Constexpr,
    dst_space: tla.Constexpr,
    params: tla.Constexpr,
) -> None:
    layout = tla.make_layout(
        tla.make_shape(128), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
    )
    source = tla.make_tensor(
        tla.allocate(128, src_dtype, tla.AddressSpace.l1, 32), layout
    )
    destination = tla.make_tensor(tla.allocate(128, dst_dtype, dst_space, 64), layout)
    with tla.cube():
        tla.copy(destination, source, params=params)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype,dst_space,params,attr",
    [
        (tla.Float16, tla.Float16, tla.AddressSpace.ub, None, None),
        (
            tla.UInt8,
            tla.UInt8,
            tla.AddressSpace.ub,
            tla.params.CopyBlockParams(2, 1, 1, 2, aiv_id=1),
            "2, 1, 1, 2, 1",
        ),
        (tla.Float16, tla.Float32, tla.AddressSpace.biasbuf, None, None),
        (tla.BFloat16, tla.Float32, tla.AddressSpace.biasbuf, None, None),
        (
            tla.Int32,
            tla.Int32,
            tla.AddressSpace.biasbuf,
            tla.params.CopyBlockParams(2, 2, 2, 4),
            "2, 2, 2, 4, 0",
        ),
    ],
)
def test_l1_to_local_copy_emits_block_geometry(
    compiler_tlair, src_dtype, dst_dtype, dst_space, params, attr
) -> None:
    mlir = compiler_tlair(
        copy_l1_to_local_kernel, type_args=(src_dtype, dst_dtype, dst_space, params)
    )
    assert "tla.copy" in mlir
    if attr is None:
        assert "block_params" not in mlir
    else:
        assert f"array<i32: {attr}>" in mlir


def test_bias_copy_rejects_unsupported_conversion() -> None:
    with pytest.raises(
        tla.TlaCoreAPIError, match="unsupported L1 to BiasTable conversion"
    ):
        copy_l1_to_local_kernel.dump_mlir(
            type_args=(tla.Float16, tla.Int32, tla.AddressSpace.biasbuf, None)
        )


def test_bias_copy_rejects_odd_block_length() -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="even block_len"):
        copy_l1_to_local_kernel.dump_mlir(
            type_args=(
                tla.Float32,
                tla.Float32,
                tla.AddressSpace.biasbuf,
                tla.params.CopyBlockParams(2, 1),
            )
        )


@pytest.mark.parametrize(
    "params,match",
    [
        (tla.params.CopyBlockParams(4096, 1), "block_count must be an integer"),
        (tla.params.CopyBlockParams(1, 65536), "block_len must be an integer"),
        (tla.params.CopyBlockParams(1, 1, aiv_id=2), "aiv_id must be an integer"),
        (tla.params.CopyBlockParams(3, 1, src_gap=1), "exceeds the source view"),
        (tla.params.CopyBlockParams(3, 1, dst_gap=1), "exceeds the destination view"),
    ],
)
def test_l1_to_ub_rejects_invalid_block_parameters(params, match) -> None:
    with pytest.raises(tla.TlaCoreAPIError, match=match):
        copy_l1_to_local_kernel.dump_mlir(
            type_args=(tla.UInt8, tla.UInt8, tla.AddressSpace.ub, params)
        )
