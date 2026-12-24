"""PIPE_S scalar atomic_cas on Ascend 950."""

from __future__ import annotations

import argparse
import json

import numpy as np

from catlass import tla

BLOCKS = 8
OLD_STRIDE = 32  # 128B (u32) / 256B (u64) spacing to avoid cacheline sharing.
_HI32 = 1 << 40
_KIND_VIEW = {"u32": "uint32", "u64": "uint64"}


def _lock_kernel(*, cube: bool = False):
    @tla.kernel
    def kernel(dst: tla.Tensor, old: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        if cube:
            with tla.cube():
                old[block * OLD_STRIDE] = tla.arch.atomic_cas(dst.ptr, 0, 1)
        else:
            with tla.vector():
                old[block * OLD_STRIDE] = tla.arch.atomic_cas(dst.ptr, 0, 1)

    return kernel


def _spin_kernel(dtype):
    @tla.kernel
    def kernel(dst: tla.Tensor, old: tla.Tensor) -> None:
        block = tla.arch.block_idx()
        with tla.vector():
            zero, one, limit = dtype(0), dtype(1), dtype(4096)
            current = recorded = success = tries = zero
            while tries < limit and success == zero:
                desired = current + one
                seen = tla.arch.atomic_cas(dst.ptr, current, desired)
                if seen == current:
                    recorded, success, current = seen, one, desired
                else:
                    recorded, success, current = recorded, success, seen
                tries = tries + one
            old[block * OLD_STRIDE] = recorded

    return kernel


@tla.kernel
def _cas_pair(dst: tla.Tensor, expected: tla.Tensor, desired: tla.Tensor, old: tla.Tensor) -> None:
    with tla.vector():
        old[0] = tla.arch.atomic_cas(dst.ptr, expected[0], desired[0])


@tla.kernel
def _cas_recast(scores: tla.Tensor, old: tla.Tensor) -> None:
    bits = tla.recast_ptr(scores.ptr, dtype=tla.UInt32)
    with tla.vector():
        old[0] = tla.arch.atomic_cas(bits, 0xBF800000, 0x3F800000)


@tla.kernel
def _cas_coord(dst: tla.Tensor, old: tla.Tensor) -> None:
    view = tla.tile_view(dst, tla.make_shape(1), tla.make_coord(2))
    with tla.vector():
        old[0] = tla.arch.atomic_cas(view.ptr_with_coord, 0, 1)


def _storage(torch, kind, values):
    np_u, np_s, th_s = (np.uint32, np.int32, torch.int32) if kind == "u32" else (np.uint64, np.int64, torch.int64)
    bits = np.array([int(v) for v in values], dtype=np_u).view(np_s)
    return torch.tensor(bits.copy(), dtype=th_s, device="npu")


def _logical(kind, tensor):
    arr = tensor.detach().cpu().contiguous().numpy().view(getattr(np, _KIND_VIEW[kind]))
    return [arr.reshape(-1)[i].item() for i in range(arr.size)]


def _wrap(torch, from_dlpack, tensor, kind):
    exposed = tensor.view(getattr(torch, _KIND_VIEW[kind])) if kind in _KIND_VIEW else tensor
    return from_dlpack(exposed, layout_tag=tla.arch.RowMajor)


def _launch(torch, kernel, args, arch, blocks):
    artifact = tla.compile(kernel, *args, options=f"--npu-arch {arch}")
    artifact(*args, block_num=blocks)
    torch.npu.synchronize()


def _check_slots(seen, blocks, guard, label):
    used = {b * OLD_STRIDE for b in range(blocks)}
    for idx, val in enumerate(seen):
        if idx not in used and val != guard:
            raise AssertionError(f"{label}: guard at {idx} changed to {val}")
    return sorted(seen[b * OLD_STRIDE] for b in range(blocks))


def _run_lock(torch, from_dlpack, kind, kernel, arch, label):
    guard = 0x11111111
    dst = _storage(torch, kind, [0])
    old = _storage(torch, kind, [guard] * (BLOCKS * OLD_STRIDE + 4))
    _launch(torch, kernel, [_wrap(torch, from_dlpack, dst, kind), _wrap(torch, from_dlpack, old, kind)], arch, BLOCKS)
    final, recorded = _logical(kind, dst)[0], _check_slots(_logical(kind, old), BLOCKS, guard, label)
    if final != 1 or recorded != [0] + [1] * (BLOCKS - 1):
        raise AssertionError(f"{label}: final={final} old={recorded}")
    return {"case": label, "passed": True}


def _run_spin(torch, from_dlpack, kind, arch):
    guard = 0x11111111
    dst = _storage(torch, kind, [0])
    old = _storage(torch, kind, [guard] * (BLOCKS * OLD_STRIDE + 4))
    kernel = _spin_kernel(tla.UInt32 if kind == "u32" else tla.UInt64)
    _launch(torch, kernel, [_wrap(torch, from_dlpack, dst, kind), _wrap(torch, from_dlpack, old, kind)], arch, BLOCKS)
    final, recorded = _logical(kind, dst)[0], _check_slots(_logical(kind, old), BLOCKS, guard, f"cas-spin-{kind}")
    if final != BLOCKS or recorded != list(range(BLOCKS)):
        raise AssertionError(f"cas-spin-{kind}: final={final} old={recorded}")
    return {"case": f"cas-spin-{kind}", "passed": True}


def _run_pair(torch, from_dlpack, init, compare, desired, arch, label):
    tensors = [_storage(torch, "u64", [v]) for v in (init, compare, desired, 0)]
    _launch(torch, _cas_pair, [_wrap(torch, from_dlpack, t, "u64") for t in tensors], arch, 1)
    final, seen = _logical("u64", tensors[0])[0], _logical("u64", tensors[3])[0]
    expect = desired if compare == init else init
    if final != expect or seen != init:
        raise AssertionError(f"{label}: final={final} old={seen}, expected {expect} and {init}")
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

    results = []
    for kind in ("u32", "u64"):
        results.append(_run_lock(torch, from_dlpack, kind, _lock_kernel(), arch, f"cas-lock-{kind}"))
        results.append(_run_spin(torch, from_dlpack, kind, arch))
        results.append(_run_lock(torch, from_dlpack, kind, _lock_kernel(cube=True), arch, f"aic-cas-lock-{kind}"))

    results.append(_run_pair(torch, from_dlpack, _HI32, _HI32, _HI32 + 1, arch, "cas-u64-high-hit"))
    results.append(_run_pair(torch, from_dlpack, _HI32 + 7, 7, 1, arch, "cas-u64-high-miss"))

    scores = torch.tensor([-1.0], dtype=torch.float32, device="npu")
    old = _storage(torch, "u32", [0])
    _launch(torch, _cas_recast, [_wrap(torch, from_dlpack, scores, "f32"), _wrap(torch, from_dlpack, old, "u32")], arch, 1)
    if float(scores.detach().cpu()[0].item()) != 1.0 or _logical("u32", old)[0] != 0xBF800000:
        raise AssertionError("cas-f32-recast failed")
    results.append({"case": "cas-f32-recast", "passed": True})

    dst = _storage(torch, "u32", [0] * 8)
    old = _storage(torch, "u32", [0])
    _launch(torch, _cas_coord, [_wrap(torch, from_dlpack, dst, "u32"), _wrap(torch, from_dlpack, old, "u32")], arch, 1)
    if _logical("u32", dst) != [0, 0, 1, 0, 0, 0, 0, 0] or _logical("u32", old)[0] != 0:
        raise AssertionError("cas-u32-coord failed")
    results.append({"case": "cas-u32-coord", "passed": True})

    for r in results:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
