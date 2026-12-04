# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Helper script for CatlassAclnn.cmake: compile one CATLASS kernel for ACLNN.

This is an auxiliary tool shipped next to the CMake module, not a module of the
``catlass`` Python package. It turns a ``@tla.kernel`` function into the ``.o``
plus companion ``.json`` that CANN's operator package expects. The user project
keeps its own kernel, Host registration, ACLNN API generation, indexing, and
packaging; only device binary generation is delegated here.

Invoked by ``CatlassAclnn.cmake`` as::

    python <project>/cmake/compile_kernel.py --config <config.json>

The config is written by the CMake helper and records the kernel target, the
specialization samples, the CANN ops-info file, and the output directory.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

__all__ = ["compile_from_config", "main"]


# CANN's ``coreType`` / ``magic`` pairing, keyed by the CATLASS kernel mode.
# Source: asc_op_compile_base/asc_op_compiler/cce_runtime.py.
_CORE_TYPE_BY_MODE: dict[str, tuple[str, str]] = {
    "aic": ("AiCore", "RT_DEV_BINARY_MAGIC_ELF"),
    "aiv": ("VectorCore", "RT_DEV_BINARY_MAGIC_ELF_AIVEC"),
    "mix": ("MIX", "RT_DEV_BINARY_MAGIC_ELF"),
}


def _resolve_samples(spec: dict[str, Any]) -> tuple[Any, ...]:
    """Build the ``tla.compile`` type samples from a config entry.

    ``address`` entries model one ACLNN address parameter (an 8-byte value the
    kernel rebuilds into a pointer). ``tensor`` entries model a typed GM tensor
    sample and carry an explicit dtype, shape, and stride.
    """
    import catlass.tla as tla

    dtype_by_name = {
        name: getattr(tla, name)
        for name in (
            "Float16",
            "BFloat16",
            "Float32",
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
        )
    }
    samples: list[Any] = []
    for entry in spec:
        kind = entry.get("kind")
        if kind == "address":
            samples.append(tla.Int64(0))
        elif kind == "tensor":
            dtype = dtype_by_name.get(str(entry["dtype"]))
            if dtype is None:
                raise ValueError(f"Unsupported sample dtype {entry['dtype']!r}")
            shape = tuple(int(v) for v in entry["shape"])
            stride = tuple(int(v) for v in entry["stride"])
            samples.append(tla.make_fake_tensor(dtype, shape, stride))
        else:
            raise ValueError(f"Unsupported sample kind {kind!r}")
    return tuple(samples)


def _check_abi(abi: Any, spec: dict[str, Any]) -> None:
    """Reject an entry layout the ACLNN launcher cannot drive."""
    expected_size = 0
    for index, (argument, entry) in enumerate(zip(abi.arguments, spec, strict=True)):
        offset = expected_size
        if argument.offset != offset:
            raise RuntimeError(f"argument {index} is at offset {argument.offset}, expected {offset}")
        expected_size += argument.storage_size
        if entry.get("kind") == "address":
            if argument.storage_size != 8:
                raise RuntimeError(f"address argument {index} is {argument.storage_size} bytes, expected 8")
            if argument.scalar is None or argument.scalar.bit_width != 64:
                raise RuntimeError(f"address argument {index} must be a 64-bit value")
    if abi.total_size != expected_size:
        raise RuntimeError(f"argument region is {abi.total_size} bytes, expected {expected_size}")


def _add_support_info(metadata_path: Path, ops_info_path: Path, op_type: str, tiling_key: int) -> None:
    """Fill ``supportInfo`` and matching keys with CANN's own OPC implementation.

    Reusing the installed ``asc_opc_tool`` keeps the simplified and static keys
    identical to what the Ascend C path would produce, instead of re-deriving
    CANN's hashing rules here.
    """
    toolkit = Path(os.environ["ASCEND_HOME_PATH"])
    sys.path.insert(0, str(toolkit / "python/site-packages/asc_opc_tool"))
    from constant import OpcCompileMode, OpcOptions
    from single_op_post_compile import SingleOpPostCompile

    ops_info = json.loads(ops_info_path.read_text())[op_type]

    def descriptors(prefix: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        index = 0
        while f"{prefix}{index}" in ops_info:
            desc = ops_info[f"{prefix}{index}"]
            result.append(
                {
                    "name": desc["name"],
                    "index": index,
                    "dtype": desc["dtype"],
                    "format": desc["format"],
                    "paramType": desc["paramType"],
                    # One binary handles the shapes Host tiling accepts.
                    "shape": [-2],
                    "format_match_mode": "FormatAgnostic",
                }
            )
            index += 1
        if not result:
            raise ValueError(f"ops-info for {op_type!r} has no {prefix} entries")
        return result

    op = {"inputs": descriptors("input"), "outputs": descriptors("output")}
    op_info = {
        **op,
        "op_type": op_type,
        "impl_mode": "high_performance",
        "int64_mode": False,
        "optional_impl_mode_flag": True,
        "status_check": "true",
    }
    options = {
        **OpcOptions.OpcOptionDefaultValueDict,
        OpcOptions.OP_COMPILE_MODE: OpcCompileMode.SINGLE_OP_DICT_MODE,
        OpcOptions.OP_MODE: "dynamic",
        OpcOptions.SIMPLE_KEY_MODE: 0,
        OpcOptions.OPTIONAL_INPUT_MODE: "gen_placeholder",
        OpcOptions.OPTIONAL_OUTPUT_MODE: "gen_placeholder",
    }
    post_compile = SingleOpPostCompile(options, False, False, "0")
    post_compile.update_info_to_json_file(op, op_info, str(metadata_path))
    del tiling_key  # The TilingKey lives in the Host, not in supportInfo.


def compile_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Compile one kernel and emit the CANN ``.o``/``.json`` pair."""
    import catlass.tla as tla

    output_dir = Path(config["output_dir"])
    op_type = config["op_type"]
    compute_unit = config["compute_unit"]
    kernel_dir_name = config["kernel_dir_name"]
    op_file = config["op_file"]
    samples_spec = config["samples"]

    kernel = _load_kernel(config["kernel_module"], config["kernel_function"])
    samples = _resolve_samples(samples_spec)
    compiled = tla.compile(kernel, *samples, options=f"--npu-arch {config['npu_arch']}")

    abi = compiled.execution_args.kernel_abi
    if abi is None:
        raise RuntimeError("Compiler produced no kernel ABI")
    if len(abi.arguments) != len(samples_spec):
        raise RuntimeError(f"kernel has {len(abi.arguments)} arguments, config declares {len(samples_spec)}")
    _check_abi(abi, samples_spec)

    core_type, magic = _CORE_TYPE_BY_MODE.get(compiled.kernel_mode, (None, None))
    if core_type is None:
        raise RuntimeError(f"Unsupported kernel mode {compiled.kernel_mode!r}")

    digest = hashlib.sha256(compiled.kernel_binary_path.read_bytes()).hexdigest()
    # The indexing stage derives OpType from the file name prefix.
    binary_name = f"{op_type}_{digest[:32]}"
    kernel_dir = output_dir / compute_unit / kernel_dir_name
    kernel_dir.mkdir(parents=True, exist_ok=True)
    for previous in kernel_dir.glob(f"{op_type}_*"):
        if previous.suffix in {".o", ".json"}:
            previous.unlink()

    binary = kernel_dir / f"{binary_name}.o"
    shutil.copyfile(compiled.kernel_binary_path, binary)
    metadata = {
        "binFileName": binary_name,
        "binFileSuffix": ".o",
        "blockDim": -1,
        "coreType": core_type,
        "intercoreSync": 0,
        "kernelName": op_file,
        "kernelList": [{"kernelName": compiled.entrypoint}],
        "magic": magic,
        # CANN's normal Tiling path: sizeof(tiling struct) + 8.
        "opParaSize": int(config["tiling_bytes"]) + 8,
        # The parameter list excludes the separate tiling pointer.
        "parameters": [None] * (len(samples_spec) - 1),
        "sha256": digest,
        "workspace": {"num": 1, "size": [-1], "type": [0]},
        "optionalInputMode": "gen_placeholder",
        "optionalOutputMode": "gen_placeholder",
        "compileInfo": {},
    }
    metadata_path = binary.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    _add_support_info(
        metadata_path,
        Path(config["ops_info_json"]),
        op_type,
        int(config["tiling_key"]),
    )

    info = {
        "entrypoint": compiled.entrypoint,
        "kernel_mode": compiled.kernel_mode,
        "kernel_abi": asdict(abi),
        "binary": str(binary),
        "metadata": str(metadata_path),
    }
    (output_dir / "catlass-artifact.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"CATLASS: {compiled.entrypoint}, {core_type}, {len(samples_spec)} args / {abi.total_size} bytes -> {binary}")
    return info


def _load_kernel(module_path: str, function_name: str) -> Any:
    """Import the kernel function from the user's source file."""
    import importlib.util

    path = Path(module_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"kernel module not found: {path}")
    spec = importlib.util.spec_from_file_location(f"_catlass_kernel_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import kernel module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = getattr(module, function_name, None)
    if kernel is None:
        raise AttributeError(f"{path} defines no {function_name!r}")
    return kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    compile_from_config(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
