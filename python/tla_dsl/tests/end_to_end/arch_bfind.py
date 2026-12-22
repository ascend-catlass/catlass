"""Check scalar bit indices on both core types with the same input bit patterns."""

import argparse
import random

from catlass import tla


@tla.kernel
def bfind_kernel(src: tla.Tensor, out: tla.Tensor, size: tla.Constexpr, cube: tla.Constexpr):
    if cube:
        with tla.cube():
            for i in tla.range(size):
                out[i] = tla.arch.bfind(src[i])
            tla.pipe_barrier(tla.pipes.ALL)
    else:
        with tla.vector():
            for i in tla.range(size):
                out[i] = tla.arch.bfind(src[i])
            tla.pipe_barrier(tla.pipes.ALL)


def inputs_and_reference(width, signed, size):
    import torch

    mask = (1 << width) - 1
    sign = 1 << (width - 1)
    bits = [0, mask, 1, mask - 1, 12, sign, sign - 1]
    for i in range(width):
        bits.extend((1 << i, mask ^ (1 << i)))
    rng = random.Random(3510)
    bits.extend(rng.getrandbits(width) for _ in range(size - len(bits)))
    raw = [x - (1 << width) if x & sign else x for x in bits]
    data = torch.tensor(raw, dtype=getattr(torch, f"int{width}"))
    if not signed:
        data = data.view(getattr(torch, f"uint{width}"))
    # With a negative signed value, search the complemented input for a one.
    expected = [(~x if x < 0 else x).bit_length() - 1 for x in (raw if signed else bits)]
    return data, torch.tensor(expected, dtype=torch.int32)


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    for width in (32, 64):
        for signed in (True, False):
            data, expected = inputs_and_reference(width, signed, 4096)
            source = data.npu()
            src = tla.from_dlpack(source, layout_tag=tla.arch.RowMajor)
            for cube in (False, True):
                result = torch.full_like(expected, -2, device="npu")
                out = tla.from_dlpack(result.view(torch.uint32), layout_tag=tla.arch.RowMajor)
                kernel = tla.compile(bfind_kernel, src, out, data.numel(), cube, options="--npu-arch 3510")
                kernel(src, out, block_num=1)
                torch.npu.synchronize()
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
                core = "aic" if cube else "aiv"
                print(f"{core} {data.dtype} {data.numel()} passed {kernel.kernel_binary_path}", flush=True)


if __name__ == "__main__":
    main()
