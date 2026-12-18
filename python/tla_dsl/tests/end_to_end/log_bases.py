"""Check base-2 and base-10 logarithms on Ascend 950."""

import argparse

import numpy as np

import catlass.tla as tla


def make_kernel(operation, dtype, lanes, mode):
    if mode is None:

        @tla.kernel
        def simt(src: tla.Tensor, dst: tla.Tensor) -> None:
            with tla.vector():
                with tla.vec.func(mode="simt", thread_block_dim=lanes):
                    tid, _, _ = tla.arch.thread_idx()
                    dst[tid] = operation(src[tid])

        return simt

    @tla.kernel
    def simd(src: tla.Tensor, dst: tla.Tensor) -> None:
        src_ub = tla.make_tensor_like(tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), src, tla.arch.RowMajor)
        dst_ub = tla.make_tensor_like(tla.allocate(lanes, dtype, tla.AddressSpace.ub, 256), dst, tla.arch.RowMajor)
        loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
        computed = tla.flag("computed", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            tla.copy(src_ub, src)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.H, dtype=dtype)
                dst_ub.store(operation(src_ub.load(), mask=mask, mode=mode))
            tla.set_flag(computed)
            tla.wait_flag(computed)
            tla.copy(dst, dst_ub)
            tla.pipe_barrier(tla.pipes.ALL)

    return simd


def run_case(name, torch_dtype, dtype, mode):
    import torch

    info = torch.finfo(torch_dtype)
    lanes = 256 // (info.bits // 8)
    edge = [0.0, -0.0, 1.0, 0.5, 2.0, 8.0, 10.0, 100.0, -1.0, np.inf, -np.inf, np.nan, 1.0 + info.eps]
    if mode is not None or torch_dtype is torch.bfloat16:
        edge += [info.tiny, info.tiny * info.eps, info.tiny * (1 - info.eps)]
    values = torch.tensor(np.resize(edge, lanes), dtype=torch_dtype)
    log_fn = torch.log2 if name == "log2" else torch.log10
    expected = log_fn(values.double()).to(torch_dtype)
    if mode is not None and torch_dtype is torch.float32:
        if mode is tla.params.LogAlgo.FLUSH_TO_ZERO:
            flushed = (values > 0) & (values < info.tiny)
        else:
            # The SDK compensation omits the largest positive f32 subnormal.
            flushed = values == info.tiny * (1 - info.eps)
        expected[flushed] = -np.inf
    if mode is not None:
        expected[lanes // 2 :] = 0

    x = values.to("npu")
    y = torch.full_like(x, 123.0)
    src = tla.from_dlpack(x, layout_tag=tla.arch.RowMajor)
    dst = tla.from_dlpack(y, layout_tag=tla.arch.RowMajor)
    kernel = make_kernel(getattr(tla.math, name), dtype, lanes, mode)
    compiled = tla.compile(kernel, src, dst, options="--npu-arch 3510")
    compiled(src, dst, block_num=1)
    torch.npu.synchronize()
    case = f"{name} {torch_dtype} {'SIMT' if mode is None else mode.name}"
    torch.testing.assert_close(
        y.cpu(), expected, rtol=2e-3 if torch_dtype is torch.float16 else 1e-6, atol=0, equal_nan=True,
        msg=lambda message: f"{case}\n{message}",
    )
    print(case, "PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend

    torch.npu.set_device(args.device)
    for name in ("log2", "log10"):
        for torch_dtype, dtype in ((torch.float16, tla.Float16), (torch.float32, tla.Float32)):
            for mode in (None, tla.params.LogAlgo.FLUSH_TO_ZERO, tla.params.LogAlgo.SUBNORMAL):
                run_case(name, torch_dtype, dtype, mode)
        run_case(name, torch.bfloat16, tla.BFloat16, None)


if __name__ == "__main__":
    main()
