"""floor (round toward negative infinity) across the SIMT and SIMD forms.

Covers f16/f32/bf16 on the per-thread SIMT path and the whole-vector AVE path,
including the value examples from the floorf contract and the special values.
The f16/bf16 cases pin the global floating-saturation bit explicitly so the
non-saturating and saturating contracts are both checked, independent of the
kernel-entry CTRL[48] value. Zero results are checked at the bit level:
`-0.0` must come out as `+0.0`, matching the documented floor contract.
"""

from __future__ import annotations

import argparse
import json

from catlass import tla

# The floorf examples, negative and positive fractions, already-integral
# values, signed zero (the device returns +0.0), a large value, and the
# non-finite inputs.
VALUES = (
    0.0,
    -0.0,
    0.25,
    0.75,
    1.25,
    1.75,
    0.5,
    -0.5,
    1.5,
    2.5,
    -1.5,
    3.9,
    -3.9,
    100.4,
    -100.5,
    2048.0,
    float("inf"),
    float("-inf"),
    float("nan"),
)


def _padded(count: int) -> list[float]:
    return list((VALUES * ((count + len(VALUES) - 1) // len(VALUES)))[:count])


def _pin_saturation(saturate: bool) -> None:
    tla.arch.set_ctrl(
        tla.params.CTRLValue(
            float_saturation=saturate,
            saturation_strategy=tla.params.OverrideStrategy.USE_GLOBAL,
        )
    )


def make_simt_kernel(dtype, threads, saturate):
    @tla.kernel
    def floor_simt(src: tla.Tensor, dst: tla.Tensor) -> None:
        with tla.vector():
            _pin_saturation(saturate)
            with tla.vec.func(mode="simt", thread_block_dim=threads):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = tla.floor(src[tid])

    return floor_simt


def make_simd_kernel(dtype, lanes, saturate):
    @tla.kernel
    def floor_simd(src: tla.Tensor, dst: tla.Tensor) -> None:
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
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                ub_out.store(tla.floor(ub_in.load()))
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(dst, ub_out)
            tla.pipe_barrier(tla.pipes.ALL)

    return floor_simd


def _expected(torch, src, dtype, torch_dtype, saturate):
    expected = torch.floor(src.float()).to(torch_dtype)
    if saturate and dtype is not tla.Float32:
        max_finite = torch.finfo(torch_dtype).max
        expected = torch.nan_to_num(
            expected.float(),
            nan=0.0,
            posinf=float(max_finite),
            neginf=-float(max_finite),
        ).to(torch_dtype)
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
        raise AssertionError(f"{label}: floor returned a negative zero")


def check(torch, from_dlpack, dtype, torch_dtype, label, make_kernel, count, saturate):
    values = _padded(count)
    src = torch.tensor(values, dtype=torch.float32).to(torch_dtype).npu()
    dst = torch.full((count,), float("nan"), dtype=torch_dtype, device="npu")
    bound = tuple(
        from_dlpack(tensor, layout_tag=tla.arch.RowMajor) for tensor in (src, dst)
    )
    kernel = make_kernel(dtype, count, saturate)
    artifact = tla.compile(kernel, *bound, options="--npu-arch 3510")
    artifact(*bound, block_num=1)
    torch.npu.synchronize()
    expected = _expected(torch, src, dtype, torch_dtype, saturate)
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
    for dtype, torch_dtype in (
        (tla.Float32, torch.float32),
        (tla.Float16, torch.float16),
        (tla.BFloat16, torch.bfloat16),
    ):
        lanes = 2048 // dtype.width
        check(
            torch,
            from_dlpack,
            dtype,
            torch_dtype,
            f"simt {dtype.__name__}",
            make_simt_kernel,
            lanes,
            False,
        )
        check(
            torch,
            from_dlpack,
            dtype,
            torch_dtype,
            f"simd {dtype.__name__}",
            make_simd_kernel,
            lanes,
            False,
        )
        if dtype is not tla.Float32:
            check(
                torch,
                from_dlpack,
                dtype,
                torch_dtype,
                f"simt {dtype.__name__} saturated",
                make_simt_kernel,
                lanes,
                True,
            )
            check(
                torch,
                from_dlpack,
                dtype,
                torch_dtype,
                f"simd {dtype.__name__} saturated",
                make_simd_kernel,
                lanes,
                True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
