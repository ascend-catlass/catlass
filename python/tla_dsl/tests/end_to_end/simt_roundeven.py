"""roundeven (round to nearest, ties to even) across the SIMT and SIMD forms.

Covers f16/f32/bf16 on the per-thread SIMT path and the whole-vector AVE path,
including tie values, signed zero, non-finite values, and the global float
saturation setting that changes the f16/bf16 special-value results.
"""

from __future__ import annotations

import argparse
import json

from catlass import tla

# Ties (0.5 / 1.5 / 2.5 / -1.5), signed zero and negative values that round to
# zero, an already-integral large value, and the non-finite inputs.
VALUES = (
    0.0,
    -0.0,
    0.25,
    0.75,
    1.25,
    1.75,
    0.4999999701976776,
    -0.4999999701976776,
    0.5,
    -0.5,
    1.5,
    2.5,
    -1.5,
    3.5,
    -2.5,
    100.4,
    -100.5,
    2048.0,
    8388609.0,
    float("inf"),
    float("-inf"),
    float("nan"),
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
    def roundeven_simt(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            _pin_saturation(saturate)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = tla.roundeven(src[tid])

    return roundeven_simt


def make_simd_kernel(dtype, lanes, saturate, masked=False):
    @tla.kernel
    def roundeven_simd(src: tla.Tensor, dst: tla.Tensor) -> None:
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
                ub_out.store(tla.roundeven(ub_in.load(), mask=mask))
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(dst, ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return roundeven_simd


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
    # Build the reference on the host: normalizing signed zeros on the NPU
    # tensor prints an internal-format warning. Round in double precision so
    # the reference is a single exact rounding; the NPU does not support
    # float64, so move to CPU first.
    expected = torch.round(src.cpu().double()).to(torch_dtype)
    if saturate and dtype is not tla.Float32:
        finfo = torch.finfo(torch_dtype)
        expected = torch.nan_to_num(
            expected, nan=0.0, posinf=finfo.max, neginf=finfo.min
        )
    if masked:
        expected[8:] = 0
    # The rounding instruction returns +0 for results that round to zero.
    expected = torch.where(expected == 0, torch.zeros_like(expected), expected)
    actual = dst.float().cpu()
    torch.testing.assert_close(
        actual,
        expected.float(),
        rtol=0,
        atol=0,
        equal_nan=True,
        msg=label,
    )
    zeros = actual == 0
    if bool(zeros.any()) and bool(torch.signbit(actual[zeros]).any()):
        raise AssertionError(f"{label}: a zero result must be +0.0, not -0.0")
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
