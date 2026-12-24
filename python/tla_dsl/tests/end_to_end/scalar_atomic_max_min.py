"""PIPE_S scalar atomic_max / atomic_min on Ascend 950."""

from __future__ import annotations

import argparse
import json

import numpy as np

from catlass import tla

BLOCKS = 8
OLD_STRIDE = 32  # 128B (32-bit) / 256B (64-bit) spacing to avoid cacheline sharing.
_HI32 = 1 << 40
_KIND_VIEW = {"u32": "uint32", "u64": "uint64"}


def _make_kernel(op, *, cube: bool = False):
    @tla.kernel
    def kernel(dst: tla.Tensor, values: tla.Tensor, old: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        if cube:
            with tla.cube():
                old[block * OLD_STRIDE] = op(dst.ptr, values[block])
        else:
            with tla.vector():
                old[block * OLD_STRIDE] = op(dst.ptr, values[block])

    return kernel


def _storage(torch, kind, values):
    if kind == "f32":
        return torch.tensor([float(v) for v in values], dtype=torch.float32, device="npu")
    if kind == "u32":
        bits = np.array([int(v) for v in values], dtype=np.uint32).view(np.int32)
        return torch.tensor(bits.copy(), dtype=torch.int32, device="npu")
    if kind == "u64":
        bits = np.array([int(v) for v in values], dtype=np.uint64).view(np.int64)
        return torch.tensor(bits.copy(), dtype=torch.int64, device="npu")
    return torch.tensor([int(v) for v in values], dtype=torch.int32 if kind == "i32" else torch.int64, device="npu")


def _logical(kind, tensor):
    arr = tensor.detach().cpu().contiguous().numpy()
    if kind in _KIND_VIEW:
        arr = arr.view(getattr(np, _KIND_VIEW[kind]))
    return [arr.reshape(-1)[i].item() for i in range(arr.size)]


def _wrap(torch, from_dlpack, tensor, kind):
    exposed = tensor.view(getattr(torch, _KIND_VIEW[kind])) if kind in _KIND_VIEW else tensor
    return from_dlpack(exposed, layout_tag=tla.arch.RowMajor)


def _linearizable(op_name, init, values, recorded, final):
    """Check there exists a serial execution order explaining all old values."""
    extreme = max if op_name == "max" else min
    count = len(values)
    reachable = {0: init}
    for mask in range(1 << count):
        if mask not in reachable:
            continue
        state = reachable[mask]
        for i, v in enumerate(values):
            bit = 1 << i
            if not (mask & bit) and recorded[i] == state:
                reachable[mask | bit] = extreme(state, v)
    full = (1 << count) - 1
    return full in reachable and reachable[full] == final and final == extreme(init, *values)


def _run_case(torch, from_dlpack, kind, op_name, init, values, kernel, arch, label):
    blocks = len(values)
    guard = -99 if kind in ("i32", "i64", "f32") else 0x11111111
    expected = (max if op_name == "max" else min)([init, *values])
    dst = _storage(torch, kind, [init])
    incoming = _storage(torch, kind, values)
    old = _storage(torch, kind, [guard] * (blocks * OLD_STRIDE + 4))
    args = [_wrap(torch, from_dlpack, t, kind) for t in (dst, incoming, old)]
    artifact = tla.compile(kernel, *args, options=f"--npu-arch {arch}")
    artifact(*args, block_num=blocks)
    torch.npu.synchronize()

    final = _logical(kind, dst)[0]
    seen = _logical(kind, old)
    used = {b * OLD_STRIDE for b in range(blocks)}
    for idx, val in enumerate(seen):
        if idx not in used and val != guard:
            raise AssertionError(f"{label}: guard at {idx} changed to {val}")
    recorded = [seen[b * OLD_STRIDE] for b in range(blocks)]
    if final != expected or not _linearizable(op_name, init, values, recorded, final):
        raise AssertionError(f"{label}: final={final} expected={expected} old={recorded}")
    return {"case": label, "passed": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--npu-arch", default="3510")
    args = parser.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from catlass.tla.runtime import from_dlpack

    torch.npu.set_device(args.device)
    arch = args.npu_arch

    i32_vals = [-1, 1, -100, 50, 0, 7, -3, 2]
    u32_vals = [(1 << 31) + i for i in range(BLOCKS)]
    f32_vals = [float(i) - 3.0 for i in range(BLOCKS)]
    i64_vals = [_HI32, -(1 << 41), 3, -8, 0, 9, -(1 << 20), 1 << 33]
    u64_vals = [_HI32 + i for i in range(BLOCKS)]

    cases = (
        ("i32", "max", -50, i32_vals),
        ("i32", "min", 40, i32_vals),
        ("u32", "max", 1, u32_vals),
        ("u32", "min", (1 << 32) - 1, u32_vals),
        ("f32", "max", -100.0, f32_vals),
        ("f32", "min", 100.0, f32_vals),
        ("i64", "max", -1, i64_vals),
        ("i64", "min", _HI32, i64_vals),
        ("u64", "max", 1, u64_vals),
        ("u64", "min", (1 << 63) + _HI32, u64_vals),
    )
    aiv_max = _make_kernel(tla.arch.atomic_max)
    aiv_min = _make_kernel(tla.arch.atomic_min)

    results = []
    for kind, op_name, init, vals in cases:
        k = aiv_max if op_name == "max" else aiv_min
        results.append(_run_case(torch, from_dlpack, kind, op_name, init, vals, k, arch, f"{op_name}-{kind}"))
    results.append(_run_case(torch, from_dlpack, "i32", "max", -50, i32_vals, _make_kernel(tla.arch.atomic_max, cube=True), arch, "aic-max-i32"))
    results.append(_run_case(torch, from_dlpack, "f32", "min", 100.0, f32_vals, _make_kernel(tla.arch.atomic_min, cube=True), arch, "aic-min-f32"))

    for r in results:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
