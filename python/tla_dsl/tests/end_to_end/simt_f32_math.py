"""Check SIMT scalar math against float64 references."""

import argparse

import numpy as np
import catlass.tla as tla


THREADS = 256


@tla.kernel
def _log1p(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.log1p(src[tid])
            dst[tid + THREADS] = tla.log1p(src[tid + THREADS])


@tla.kernel
def _rsqrt(src: tla.Tensor, dst: tla.Tensor) -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=THREADS):
            tid, _, _ = tla.arch.thread_idx()
            dst[tid] = tla.math.rsqrt(src[tid])
            dst[tid + THREADS] = tla.rsqrt(src[tid + THREADS])


def inputs_for_both_aliases(edge, samples):
    return np.concatenate([np.concatenate((edge, chunk)) for chunk in samples])


def log1p_inputs():
    rng = np.random.default_rng(20261215)
    edge = np.array([
        0.0, -0.0, -1.0, np.nextafter(np.float32(-1), np.float32(0)),
        np.nextafter(np.float32(-1), np.float32(-np.inf)), -2.0,
        np.inf, -np.inf, np.nan, np.finfo(np.float32).max,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        np.nextafter(np.float32(0), np.float32(1)),
        np.nextafter(np.float32(0), np.float32(-1)),
        np.nextafter(np.finfo(np.float32).tiny, np.float32(0)),
        2.0**-25, -(2.0**-25), 2.0**-30, -(2.0**-30),
        -0.75, -0.5, 0.125, 1.0, 10.0,
    ], dtype=np.float32)
    random_values = np.concatenate([
        rng.uniform(-0.999, 1, 180),
        rng.uniform(1, 1e6, 150),
        np.ldexp(rng.uniform(-1, 1, 180), rng.integers(-149, 1, 180)),
    ]).astype(np.float32)
    samples_per_alias = THREADS - len(edge)
    samples = random_values[: 2 * samples_per_alias].reshape(2, samples_per_alias)
    return inputs_for_both_aliases(edge, samples)


def ordered_bits(values, dtype):
    if dtype == "f16":
        bits = values.astype(np.float16).view(np.uint16)
    elif dtype == "bf16":
        bits = values.view(np.uint32) >> 16
    else:
        bits = values.view(np.uint32)
    sign = 0x80000000 if dtype == "f32" else 0x8000
    bits = bits.astype(np.int64)
    return np.where(bits & sign, sign - (bits & (sign - 1)), sign + bits)


def rsqrt_f32_inputs():
    rng = np.random.default_rng(20261216)
    edge = np.array([
        0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x00800000,
        0x7f7fffff, 0x80000001, 0x807fffff, 0xbf800000, 0x7fc00000,
        0x7f800000, 0xff800000, 0x3e800000, 0x3f800000, 0x40000000,
        0x40800000, 0x40400000,
    ], dtype=np.uint32)
    samples = []
    for _ in range(2):
        bits = np.concatenate([
            rng.integers(1, 0x00800000, 80, dtype=np.uint32),
            rng.integers(0x00800000, 0x7f800000, 120, dtype=np.uint32),
            rng.integers(0x80000001, 0xff800000, 39, dtype=np.uint32),
        ])
        samples.append(bits)
    return inputs_for_both_aliases(edge, samples).view(np.float32)


def rsqrt_low_precision_inputs(dtype):
    import torch

    rng = np.random.default_rng(20261216)
    edge = np.array([0.0, -0.0, -1.0, np.inf, -np.inf, np.nan, 0.25, 1.0, 2.0, 4.0], dtype=np.float32)
    max_subnormal = 0x03FF if dtype == torch.float16 else 0x007F
    subnormal_bits = np.array([0x0001, max_subnormal, 0x8001], dtype=np.uint16)
    count = len(subnormal_bits)
    samples = np.exp2(rng.uniform(-14, 15, (2, THREADS - len(edge) - count))).astype(np.float32)
    regular = torch.from_numpy(inputs_for_both_aliases(edge, samples)).to(dtype).reshape(2, -1)
    # Reinterpret the raw bits so neither dtype conversion rounds the subnormals.
    subnormals = torch.from_numpy(subnormal_bits.view(np.int16)).view(dtype)
    src = torch.cat((subnormals.expand(2, -1), regular), dim=1)
    actual_bits = src[:, :count].view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(actual_bits, np.broadcast_to(subnormal_bits, (2, count)))
    return src.flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--op", choices=["log1p", "rsqrt"], default="log1p")
    parser.add_argument("--dtype", choices=["f32", "f16", "bf16"], default="f32")
    args = parser.parse_args()
    if args.op == "log1p" and args.dtype != "f32":
        parser.error("log1p requires f32")
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if args.op == "log1p":
        src_cpu = torch.from_numpy(log1p_inputs())
    elif args.dtype == "f32":
        src_cpu = torch.from_numpy(rsqrt_f32_inputs())
    else:
        src_cpu = rsqrt_low_precision_inputs(dtype)
    values = src_cpu.numpy() if args.dtype == "f32" else src_cpu.double().numpy()
    ulp_limit = 1 if args.op == "log1p" else 2
    with np.errstate(divide="ignore", invalid="ignore"):
        wide = values.astype(np.float64, copy=False)
        reference = np.log1p(wide) if args.op == "log1p" else 1.0 / np.sqrt(wide)
    expected = torch.from_numpy(reference).to(dtype).float().numpy()
    src_torch = src_cpu.to("npu")
    dst_torch = torch.empty_like(src_torch)
    src = tla.from_dlpack(src_torch, layout_tag=tla.arch.RowMajor)
    dst = tla.from_dlpack(dst_torch, layout_tag=tla.arch.RowMajor)
    operation = _log1p if args.op == "log1p" else _rsqrt
    kernel = tla.compile(operation, src, dst, options="--npu-arch 3510")
    kernel(src, dst, block_num=1)
    torch.npu.synchronize()
    actual = dst_torch.cpu().float().numpy()

    finite = np.isfinite(expected)
    distance = np.abs(ordered_bits(actual, args.dtype) - ordered_bits(expected, args.dtype))
    finite_fail = finite & (~np.isfinite(actual) | (distance > ulp_limit))
    zero = expected == 0
    zero_fail = zero & ((actual != 0) | (np.signbit(actual) != np.signbit(expected)))
    nonzero_fail = finite & (expected != 0) & (actual == 0)
    nan_fail = np.isnan(expected) & ~np.isnan(actual)
    inf_fail = np.isinf(expected) & (actual != expected)
    failed = finite_fail | zero_fail | nonzero_fail | nan_fail | inf_fail
    valid = finite & np.isfinite(actual)
    max_index = np.flatnonzero(valid)[np.argmax(distance[valid])] if np.any(valid) else None
    print(f"cases={len(values)} passed={np.count_nonzero(~failed)} failed={np.count_nonzero(failed)}")
    if max_index is not None:
        print(f"max_ulp={distance[max_index]} input={values[max_index]!r} expected={expected[max_index]!r} actual={actual[max_index]!r}")
    for index in np.flatnonzero(failed)[:20]:
        print(f"FAIL index={index} input={values[index]!r} expected={expected[index]!r} actual={actual[index]!r} ulp={distance[index]}")
    if np.any(failed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
