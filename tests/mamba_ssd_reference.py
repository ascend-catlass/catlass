# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""SSD 样例的 CPU FP64 Golden 和同精度分块参考。"""

import argparse
from pathlib import Path
import subprocess

import numpy as np


def quantize(value, dtype):
    value = np.asarray(value, dtype=np.float32)
    if dtype == "fp16":
        return value.astype(np.float16).astype(np.float32)
    # 有限输入按 BF16 最近偶数舍入，保留实现中的低精度转换点。
    bits = value.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def read_tensor(path, name, shape, dtype):
    if name == "prefix":
        return np.fromfile(path / "prefix.bin", dtype="<f4").reshape(shape)
    raw = np.fromfile(path / (name + ".bin"), dtype="<u2").reshape(shape)
    if dtype == "fp16":
        return raw.view("<f2").astype(np.float32)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def high_reference(ref):
    # 逐 token 递推，不构造 W 或 BTilde，也不对状态做低精度舍入。
    x = ref["x"].astype(np.float64).swapaxes(1, 2)
    heads, chunks, width, length = x.shape
    mapping = np.arange(heads) // (heads // ref["b"].shape[0])
    b = ref["b"][mapping].astype(np.float64).swapaxes(1, 2)
    c = ref["c"][mapping].astype(np.float64).swapaxes(1, 2)
    prefix, delta = ref["prefix"].astype(np.float64), ref["delta"].astype(np.float64)
    state = ref["initial"].astype(np.float64).copy()
    y = np.empty_like(x)
    states = np.empty((heads, chunks, width, state.shape[-1]), np.float64)
    for chunk in range(chunks):
        previous = np.zeros(heads, np.float64)
        for token in range(length):
            current = prefix[:, chunk, token]
            state *= np.exp(current - previous)[:, None, None]
            state += x[:, chunk, :, token, None] * b[:, chunk, None, :, token] * delta[:, chunk, token, None, None]
            y[:, chunk, :, token] = np.einsum("hdn,hn->hd", state, c[:, chunk, :, token])
            previous = current
        states[:, chunk] = state
    if "d" in ref:
        y += x * ref["d"].astype(np.float64)[:, None, :, None]
    if "z" in ref:
        z = ref["z"].astype(np.float64).swapaxes(1, 2)
        e = np.exp(-np.abs(z))
        y *= z * np.where(z >= 0, 1 / (1 + e), e / (1 + e))
    return {"y": y, "final": states[:, -1], "intermediate": states}


def low_reference(ref, dtype):
    # FP32 分块计算，在 W、BTilde、状态快照和外部输出处模拟低精度转换。
    x = ref["x"].swapaxes(1, 2)
    heads, chunks, width, length = x.shape
    mapping = np.arange(heads) // (heads // ref["b"].shape[0])
    b, c = (ref[name][mapping].swapaxes(1, 2) for name in ("b", "c"))
    state = ref["initial"].copy()
    y = np.empty_like(x)
    states = np.empty((heads, chunks, width, state.shape[-1]), np.float32)
    causal = np.tri(length, dtype=bool)
    for chunk in range(chunks):
        prefix, delta = ref["prefix"][:, chunk], ref["delta"][:, chunk]
        decay = np.zeros((heads, length, length), np.float32)
        np.exp(prefix[:, :, None] - prefix[:, None, :], out=decay, where=causal)
        m = c[:, chunk].swapaxes(-1, -2) @ b[:, chunk]
        w = quantize((decay * delta[:, None, :]) * m, dtype)
        beta = np.exp(prefix[:, -1:] - prefix) * delta
        bt = quantize(b[:, chunk] * beta[:, None, :], dtype)
        snapshot = quantize(state, dtype)
        y_state = (snapshot @ c[:, chunk]) * np.exp(prefix)[:, None, :]
        y[:, chunk] = y_state + x[:, chunk] @ w.swapaxes(-1, -2)
        state = state * np.exp(prefix[:, -1])[:, None, None] + x[:, chunk] @ bt.swapaxes(-1, -2)
        states[:, chunk] = state
    if "d" in ref:
        y = y + x * ref["d"][:, None, :, None]
    if "z" in ref:
        z = ref["z"].swapaxes(1, 2)
        y = y * (z / (np.float32(1) + np.exp(-z)))
    return {
        name: quantize(value, dtype) for name, value in (("y", y), ("final", states[:, -1]), ("intermediate", states))
    }


def error_metrics(value, golden):
    if golden.size == 0:
        return np.zeros(3)
    error = np.abs(value.astype(np.float64) - golden)
    relative = error / (np.abs(golden) + 1e-7)
    return np.array([relative.max(), relative.mean(), np.sqrt(np.mean(error * error))])


def check_precision(actual, baseline, golden, dtype, name):
    np.testing.assert_(actual.shape == baseline.shape == golden.shape, name)
    np.testing.assert_(all(np.isfinite(value).all() for value in (actual, baseline, golden)), name)
    # 沿用 SSD 自验的双标杆判据：MARE/MERE/RMSE 比值上限为 2/1.2/1.2。
    # 小值域分别为 FP16 的 2^-11、BF16 的 2^-8，绝对误差门限为 2^-16。
    small = np.abs(golden) < (2**-11 if dtype == "fp16" else 2**-8)
    device_error = error_metrics(actual[~small], golden[~small])
    cpu_error = error_metrics(baseline[~small], golden[~small])
    np.testing.assert_(
        np.all(device_error <= np.array([2.0, 1.2, 1.2]) * cpu_error),
        f"{name}: MARE/MERE/RMSE device={device_error}, CPU={cpu_error}",
    )
    device_small = np.count_nonzero(np.abs(actual[small].astype(np.float64) - golden[small]) > 2**-16)
    cpu_small = np.count_nonzero(np.abs(baseline[small].astype(np.float64) - golden[small]) > 2**-16)
    np.testing.assert_(
        device_small <= 2 * max(cpu_small, 1), f"{name}: small-value errors device={device_small}, CPU={cpu_small}"
    )


def check_outputs(args):
    path, dtype = args.check_dir, args.dtype
    batch, heads, groups, chunks, length, width, state_dim = args.shape
    dmode, has_z = args.d_mode, args.has_z
    initial, store = args.has_initial_state, args.store_intermediate_state
    xshape = (batch, heads, width, chunks, length)
    ref = {
        "x": read_tensor(path, "x", xshape, dtype),
        "b": read_tensor(path, "b", (batch, groups, state_dim, chunks, length), dtype),
        "c": read_tensor(path, "c", (batch, groups, state_dim, chunks, length), dtype),
        "delta": read_tensor(path, "delta", (batch, heads, chunks, length), dtype),
        "prefix": read_tensor(path, "prefix", (batch, heads, chunks, length), dtype),
    }
    ref["initial"] = (
        read_tensor(path, "initial", (batch, heads, width, state_dim), dtype)
        if initial
        else np.zeros((batch, heads, width, state_dim), np.float32)
    )
    if has_z:
        ref["z"] = read_tensor(path, "z", xshape, dtype)
    residual = read_tensor(path, "d", (heads, width if dmode == 2 else 1), dtype) if dmode else None
    outputs = {
        "y": read_tensor(path, "y", xshape, dtype).swapaxes(2, 3),
        "final": read_tensor(path, "final", (batch, heads, width, state_dim), dtype),
    }
    if store:
        outputs["intermediate"] = read_tensor(path, "intermediate", (batch, heads, chunks, width, state_dim), dtype)
        np.testing.assert_array_equal(outputs["intermediate"][:, :, -1], outputs["final"])
    for name, enabled in (("d", dmode), ("z", has_z), ("initial", initial), ("intermediate", store)):
        np.testing.assert_((path / (name + ".bin")).exists() == bool(enabled), name)
    goldens, baselines = {name: [] for name in outputs}, {name: [] for name in outputs}
    for index in range(batch):
        local = {name: value[index] for name, value in ref.items()}
        if dmode:
            local["d"] = residual
        golden, low = high_reference(local), low_reference(local, dtype)
        for name in outputs:
            goldens[name].append(golden[name])
            baselines[name].append(low[name])
    for name, value in outputs.items():
        check_precision(value, np.stack(baselines[name]), np.stack(goldens[name]), dtype, name)


def main():
    parser = argparse.ArgumentParser(description="Run the SSD example and verify its outputs.")
    parser.add_argument("--check-dir", type=Path, help="Verify outputs already exported by the SSD example")
    parser.add_argument("--shape", type=int, nargs=7, metavar=("B", "EH", "G", "NC", "L", "D", "N"))
    parser.add_argument("--dtype", choices=("fp16", "bf16"))
    parser.add_argument("--d-mode", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--has-z", type=int, choices=(0, 1), default=0)
    parser.add_argument("--has-initial-state", type=int, choices=(0, 1), default=0)
    parser.add_argument("--store-intermediate-state", type=int, choices=(0, 1), default=0)
    parser.add_argument("executable", type=Path, nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed to the SSD example")
    args = parser.parse_args()
    if args.check_dir is not None:
        if args.shape is None or args.dtype is None:
            parser.error("--check-dir requires --shape and --dtype")
        try:
            check_outputs(args)
        except (AssertionError, OSError, ValueError) as error:
            print(f"[verify] RESULT: FAIL\n{error}")
            return 1
        print("[verify] RESULT: PASS")
        return 0
    if args.executable is None:
        parser.error("executable or --check-dir is required")
    try:
        subprocess.run([str(args.executable.resolve()), *args.arguments, "--verify", "1"], check=True)
    except (subprocess.CalledProcessError, OSError) as error:
        print(f"[verify] RESULT: FAIL\n{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
