"""Check `tla.math.ceil` in SIMD and SIMT regions on Ascend 950."""

import argparse

from catlass import tla
from catlass.tla.runtime import from_dlpack


def make_simd_kernel(dtype, lanes, masked=False):
    @tla.kernel
    def ceil_simd(src: tla.Tensor, dst: tla.Tensor):
        layout = tla.make_layout(tla.make_shape(lanes), tla.make_stride(1))
        ub_src = tla.make_tensor(tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), layout)
        ub_dst = tla.make_tensor(tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), layout)
        loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        computed = tla.flag("computed", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            tla.copy(ub_src, src)
            if tla.const_expr(masked):
                # A skipped store must not look like a zeroed result lane.
                tla.copy(ub_dst, dst)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                mask = None
                if tla.const_expr(masked):
                    mask = tla.create_mask(pattern=tla.mask.VL8, dtype=dtype)
                ub_dst.store(tla.math.ceil(ub_src.load(), mask=mask))
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(dst, ub_dst)
            tla.pipe_barrier(tla.pipes.ALL)

    return ceil_simd


def make_simt_kernel(lanes):
    @tla.kernel
    def ceil_simt(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=lanes):
                tid, _, _ = tla.arch.thread_idx()
                dst[tid] = tla.math.ceil(src[tid])

    return ceil_simt


def run(device):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    generator = torch.Generator().manual_seed(950)
    for dtype, torch_dtype in (
        (tla.Float16, torch.float16),
        (tla.BFloat16, torch.bfloat16),
        (tla.Float32, torch.float32),
    ):
        lanes = 2048 // dtype.width
        values = (torch.rand(lanes, generator=generator) * 64 - 32).to(torch_dtype)
        maximum = torch.finfo(torch_dtype).max
        edges = torch.tensor(
            [2.25, -2.25, 0.25, -0.25, 1, -1, 0.0, -0.0, maximum, -maximum, float("inf"), -float("inf"), float("nan")],
            dtype=torch_dtype,
        )
        values[: edges.numel()] = edges
        expected = torch.ceil(values.float()).to(torch_dtype)
        masked_expected = expected.clone()
        masked_expected[8:] = 0
        src = values.npu()
        for mode, kernel, golden in (
            ("simt", make_simt_kernel(lanes), expected),
            ("simd", make_simd_kernel(dtype, lanes), expected),
            ("simd-vl8", make_simd_kernel(dtype, lanes, masked=True), masked_expected),
        ):
            dst = torch.full_like(src, 123)
            args = [from_dlpack(t, layout_tag=tla.arch.RowMajor) for t in (src, dst)]
            artifact = tla.compile(kernel, *args, options="--npu-arch 3510")
            artifact(*args, block_num=1)
            torch.npu.synchronize()
            torch.testing.assert_close(dst.cpu(), golden, rtol=0, atol=0, equal_nan=True)
            print(f"PASS {mode} {dtype.dtype}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    run(parser.parse_args().device)


if __name__ == "__main__":
    main()
