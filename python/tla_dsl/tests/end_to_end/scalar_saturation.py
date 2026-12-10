"""Ascend 950 device conformance for scalar saturation controls."""

import argparse

import torch
import torch_npu  # noqa: F401 - register the NPU device

from catlass import tla
from catlass.tla.runtime import from_dlpack


_NATIVE = r"""
#include "kernel_operator.h"

extern "C" __aicore__ __attribute__((always_inline)) void store_native_state(
    uint64_t address, int32_t flagIndex, int32_t snapshotIndex) {
    auto out = reinterpret_cast<__gm__ int32_t*>(address);
    uint64_t ctrl = get_ctrl();
    // Decode the public A5 field layout directly so the reference also
    // runs on packages that predate the Ascend C saturation wrappers.
    out[flagIndex] = (((ctrl >> 48) & 1) ^ 1) |
        ((((ctrl >> 50) & 1) ^ 1) << 1) |
        (((ctrl >> 53) & 1) << 2) |
        ((((ctrl >> 59) & 1) ^ 1) << 3);
    out[snapshotIndex] = static_cast<int32_t>(ctrl);
    out[snapshotIndex + 1] = static_cast<int32_t>(ctrl >> 32);
}
"""


@tla.extern(name="store_native_state", source=_NATIVE)
def _store_native_state(
    out: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    flag_index: tla.Int32,
    snapshot_index: tla.Int32,
) -> None: ...


@tla.jit
def _observe_and_restore(
    out: tla.Tensor, raw: tla.Tensor, value: tla.Int32, mode: tla.Constexpr
):
    old = tla.arch.get_saturation_mode(mode)
    saved_strategy = tla.arch.get_saturation_strategy()
    _store_native_state(out.ptr, 0, 6)
    tla.arch.set_saturation_mode(mode, value != 0)
    tla.arch.set_saturation_strategy(tla.params.OverrideStrategy.USE_API)
    _store_native_state(out.ptr, 1, 8)
    out[2] = tla.arch.get_saturation_mode(mode).to(tla.Int32)
    raw[0] = tla.arch.get_ctrl(start_bit=mode.value, end_bit=mode.value)
    out[5] = (
        tla.arch.get_saturation_strategy() == tla.params.OverrideStrategy.USE_API
    ).to(tla.Int32)
    tla.arch.set_saturation_strategy(saved_strategy)
    tla.arch.set_saturation_mode(mode, old)
    _store_native_state(out.ptr, 4, 10)


@tla.kernel
def _readback(
    out: tla.Tensor, raw: tla.Tensor, value: tla.Int32, mode: tla.Constexpr, cube: tla.Constexpr
):
    if cube:
        with tla.cube():
            _observe_and_restore(out, raw, value, mode)
    else:
        with tla.vector():
            _observe_and_restore(out, raw, value, mode)


_TRAIT = tla.params.CastParams(sat_mode=tla.params.SatMode.SAT)


@tla.kernel
def _cast(src: tla.Tensor, dst: tla.Tensor, iterations: tla.Int32, raw: tla.Constexpr):
    a = tla.make_tensor_like(
        tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256), src, tla.arch.RowMajor
    )
    b = tla.make_tensor_like(
        tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 256), dst, tla.arch.RowMajor
    )
    with tla.vector():
        tla.copy(a, src)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.arch.set_saturation_mode(tla.params.SaturationMode.CAST, False)
        tla.arch.set_saturation_strategy(tla.params.OverrideStrategy.USE_API)
        for i in tla.range(iterations):
            if i == 0:
                if raw:
                    tla.arch.set_ctrl(1, start_bit=60, end_bit=60)
                else:
                    tla.arch.set_saturation_strategy(tla.params.OverrideStrategy.USE_GLOBAL)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            b.store(a.load().to(tla.Int16, _TRAIT).to(tla.Int32, tla.params.CastParams()))
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(dst, b)
        tla.pipe_barrier(tla.pipes.ALL)


def _tensor(value):
    return from_dlpack(value, layout_tag=tla.arch.RowMajor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    out = torch.full((16,), -1, dtype=torch.int32, device="npu")
    out_arg = _tensor(out)
    raw = torch.zeros((8,), dtype=torch.uint64).npu()
    raw_arg = _tensor(raw)
    for cube in (False, True):
        for index, mode in enumerate(tla.params.SaturationMode):
            artifact = tla.compile(
                _readback, out_arg, raw_arg, tla.Int32(0), mode, cube, options="--npu-arch 3510"
            )
            for enabled in (0, 1):
                out.fill_(-1)
                artifact(out_arg, raw_arg, tla.Int32(enabled), block_num=1)
                result = out.cpu().tolist()
                initial, patched, observed, _, restored = result[:5]
                expected = (initial & ~(1 << index)) | (enabled << index)
                actual = (patched, observed, raw.cpu().tolist()[0], restored)
                raw_mode = enabled if mode is tla.params.SaturationMode.INT else 1 - enabled
                wanted = (expected, enabled, raw_mode, initial)
                if actual != wanted:
                    raise RuntimeError(
                        f"CTRL readback {cube=}, {mode=}, {enabled=}: {actual} != {wanted}"
                    )
                before, updated, after = (
                    (result[i] & 0xFFFFFFFF) | (result[i + 1] & 0xFFFFFFFF) << 32
                    for i in (6, 8, 10)
                )
                mask = (1 << mode.value) | (1 << 60)
                if result[5] != 1 or updated & (1 << 60):
                    raise RuntimeError(f"CTRL strategy readback {cube=}: {updated:#x}")
                if before != after or (updated & ~mask) != (before & ~mask):
                    raise RuntimeError(
                        f"CTRL preservation {cube=}, {mode=}, {enabled=}: "
                        f"{before:#x} -> {updated:#x} -> {after:#x}"
                    )

            print(
                f"{'AIC' if cube else 'AIV'} {mode.name}: native readback passed",
                flush=True,
            )

    src = torch.full((64,), 65537, dtype=torch.int32, device="npu")
    dst = torch.zeros_like(src)
    params = (_tensor(src), _tensor(dst))
    for raw in (False, True):
        artifact = tla.compile(
            _cast, *params, tla.Int32(0), raw, options="--npu-arch 3510"
        )
        for iterations, expected in ((0, 32767), (1, 1), (2, 1)):
            dst.fill_(-1)
            artifact(*params, tla.Int32(iterations), block_num=1)
            actual = dst.cpu()
            torch.testing.assert_close(
                actual, torch.full_like(actual, expected), rtol=0, atol=0
            )
            print(f"AIV cast {raw=} {iterations=}: {expected}", flush=True)


if __name__ == "__main__":
    main()
