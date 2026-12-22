"""Verify UB DCCI through scalar reads of two cache lines."""

import argparse

from catlass import tla


@tla.kernel
def maintain_ub(src: tla.Tensor, updates: tla.Tensor, observed: tla.Tensor, ctrl: tla.Tensor, mode: tla.Constexpr):
    data = tla.make_tensor_like(
        tla.allocate(128, tla.Int32, tla.AddressSpace.ub, 256),
        src,
        tla.arch.RowMajor,
    )
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.SCALAR)
    updated = tla.flag("updated", tla.pipes.MTE2, tla.pipes.SCALAR)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(ub_dcache=True))
        tla.copy(data, src)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        observed[0] = data[3]
        observed[1] = data[67]
        tla.copy(data, updates)
        tla.set_flag(updated)
        tla.wait_flag(updated)
        if mode == 1:
            tla.arch.dcci_cacheline(data.ptr + 3)
        if mode == 2:
            tla.arch.dcci_cacheline(data.ptr + 67)
        if mode == 3:
            tla.arch.dcci_cachelines(tla.params.DcciTarget.UB)
        tla.data_sync_barrier(tla.params.DsbTarget.UB)
        ctrl[0] = tla.arch.get_ctrl(start_bit=49, end_bit=49)
        observed[2] = data[3]
        observed[3] = data[67]
        tla.pipe_barrier(tla.pipes.ALL)


def main():
    import torch
    import torch_npu  # noqa: F401

    from catlass.tla.runtime import from_dlpack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    source = torch.arange(128, dtype=torch.int32)
    updates = source + 1000
    cases = (
        (0, "no-maintenance", [3, 67, 3, 67]),
        (1, "single-line-3", [3, 67, 1003, 67]),
        (2, "single-line-67", [3, 67, 3, 1067]),
        (3, "entire-ub", [3, 67, 1003, 1067]),
    )
    for mode, name, expected in cases:
        src = source.npu()
        update = updates.npu()
        observed = torch.full((4,), -1, dtype=torch.int32).npu()
        ctrl = torch.zeros(1, dtype=torch.uint64).npu()
        inputs = [from_dlpack(buf, layout_tag=tla.arch.RowMajor) for buf in (src, update, observed, ctrl)]
        artifact = tla.compile(maintain_ub, *inputs, mode, options="--npu-arch 3510")
        artifact(*inputs, block_num=1)
        torch.npu.synchronize()
        torch.testing.assert_close(observed.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(ctrl.cpu(), torch.ones(1, dtype=torch.uint64), rtol=0, atol=0)
        print(f"PASS: {name}, before={expected[:2]}, after={expected[2:]}", flush=True)


if __name__ == "__main__":
    main()
