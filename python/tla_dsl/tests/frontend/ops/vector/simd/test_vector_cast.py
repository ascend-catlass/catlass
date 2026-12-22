import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _cast_double_vl_source_with_length(src: tla.Tensor):
    with tla.vector():
        with tla.vec.func(mode="simd"):
            wide = src.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
            wide.to(tla.Float32, tla.params.CastParams(), length=tla.arch.VLx2)


def test_double_vl_cast_source_requires_length_none(compiler_tlair) -> None:
    src = make_fake_tensor(
        tla.Int64, (64,), (1,), addrspace=tla.AddressSpace.ub, layout_tag=tla.arch.RowMajor,
    )
    with pytest.raises(tla.TlaCoreAPIError, match="omit length or pass None when casting from a double-VL source"):
        compiler_tlair(_cast_double_vl_source_with_length, type_args=(src,))
