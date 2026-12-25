"""round (round to nearest, ties away from zero) across SIMT and SIMD forms.

Covers f16/f32/bf16 on the per-thread SIMT path and the whole-vector AVE path,
including midpoints, signed zero, non-finite values, both global float
saturation settings, and SIMD execution masks. Zero results are checked at the
bit level: they must be `+0.0`, matching the documented contract.
"""

from __future__ import annotations

import argparse
import json

from catlass import tla

# Midpoints, values just below/above midpoints, negative values that round to
# zero, an already-integral value, and the non-finite inputs.
VALUES = (
    0.0,
    -0.0,
    0.25,
    0.4,
    -0.4,
    0.4999999701976776,
    -0.4999999701976776,
    0.5,
    -0.5,
    1.4,
    -1.4,
    1.5,
    -1.5,
    2.5,
    -2.5,
    3.5,
    -3.5,
    100.4,
    -100.5,
    2048.0,
    8388609.0,
    float("nan"),
    float("inf"),
    float("-inf"),
)


def _padded(count: int) -> list[float]:
    return list((VALUES * ((count + len(VALUES) - 1) // len(VALUES)))[:count])


def _pin_saturation(saturate: bool) -> None:
    """Pin global float saturation so cases do not inherit an earlier setting."""
    tla.arch.set_ctrl(
        tla.params.CTRLValue(
            float_saturation=saturate,
            saturation_strategy=tla.params.OverrideStrategy.USE_GLOBAL,
        )
    )


def make_simt_kernel(dtype, threads, saturate, masked=False):
    @tla.kernel
    def round_simt(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            _pin_saturation(saturate)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = tla.round(src[tid])

    return round_simt


def make_simd_kernel(dtype, lanes, saturate, masked=False):
    @tla.kernel
    def round_simd(src: tla.Tensor, dst: tla.Tensor) -> None:
        shape = tla.make_shape(lanes)
        layout = tla.make_layout(shape, tla.make_stride(1))
        ub_in = tla.make_tensor(
            tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), layout
        )
        ub_out = tla.make_tensor(
            tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), layout
        )
        loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        computed = tla.flag("computed", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            _pin_saturation(saturate)
            tla.copy(ub_in, src)
            if tla.const_expr(masked):
                # A skipped store must not look like a zeroed result lane.
                tla.copy(ub_out, dst)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                mask = None
                if tla.const_expr(masked):
                    mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                ub_out.store(tla.math.round(ub_in.load(), mask=mask))
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(dst, ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return round_simd


def _expected(torch, src, dtype, torch_dtype, saturate, masked=False):
    # Compute in double precision: adding/subtracting 0.5 in the target dtype
    # can round before floor/ceil and misreport correct device results near
    # midpoints or large integers. Move to CPU before casting because the NPU
    # does not support float64.
    host = src.cpu().double()
    # Midpoints round away from zero; torch.round would round ties to even.
    expected = torch.where(
        host >= 0,
        torch.floor(host + 0.5),
        torch.ceil(host - 0.5),
    ).to(torch_dtype)
    if saturate and dtype is not tla.Float32:
        finfo = torch.finfo(torch_dtype)
        expected = torch.nan_to_num(
            expected.float(), nan=0.0, posinf=finfo.max, neginf=finfo.min
        ).to(torch_dtype)
    if masked:
        expected[8:] = 0
    # The rounding instruction returns +0 for results that round to zero.
    expected = torch.where(expected == 0, torch.zeros_like(expected), expected)
    return expected


def _assert_positive_zero(torch, dst, dtype, label):
    host = dst.cpu()
    zero = host.float() == 0
    if not bool(zero.any()):
        return
    if dtype is tla.Float32:
        bits = host.view(torch.int32)
        sign_mask = 0x80000000
    else:
        bits = host.view(torch.int16)
        sign_mask = 0x8000
    negative = (bits[zero].to(torch.int64) & sign_mask) != 0
    if bool(negative.any()):
        raise AssertionError(f"{label}: round returned a negative zero")


def check(
    torch, from_dlpack, dtype, torch_dtype, label, make_kernel, count, saturate, masked=False
):
    values = _padded(count)
    src = torch.tensor(values, dtype=torch.float32).to(torch_dtype).npu()
    dst = torch.full((count,), float("nan"), dtype=torch_dtype, device="npu")
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, dst)
    )
    kernel = make_kernel(dtype, count, saturate, masked)
    artifact = tla.compile(kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    expected = _expected(torch, src, dtype, torch_dtype, saturate, masked)
    torch.testing.assert_close(
        dst.float().cpu(),
        expected.float().cpu(),
        rtol=0,
        atol=0,
        equal_nan=True,
        msg=label,
    )
    _assert_positive_zero(torch, dst, dtype, label)
    print(
        json.dumps(
            {
                "case": label,
                "dtype": dtype.__name__,
                "elements": count,
                "saturate": saturate,
                "masked": masked,
                "passed": True,
                "binary": str(artifact.kernel_binary_path),
            }
        ),
        flush=True,
    )


def run(device: int) -> None:
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(device)
    for saturate in (False, True):
        for dtype, torch_dtype in (
            (tla.Float32, torch.float32),
            (tla.Float16, torch.float16),
            (tla.BFloat16, torch.bfloat16),
        ):
            lanes = 2048 // dtype.width
            suffix = " saturated" if saturate else ""
            check(
                torch,
                from_dlpack,
                dtype,
                torch_dtype,
                f"simt {dtype.__name__}{suffix}",
                make_simt_kernel,
                lanes,
                saturate,
            )
            check(
                torch,
                from_dlpack,
                dtype,
                torch_dtype,
                f"simd {dtype.__name__}{suffix}",
                make_simd_kernel,
                lanes,
                saturate,
            )
            check(
                torch,
                from_dlpack,
                dtype,
                torch_dtype,
                f"simd {dtype.__name__}{suffix} masked",
                make_simd_kernel,
                lanes,
                saturate,
                masked=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
