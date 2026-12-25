# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compilation and execution support for TLA Python kernels."""

from __future__ import annotations

import ctypes
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import shlex
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Sequence

from .base_dsl.arch import (
    DEFAULT_NPU_ARCH,
    TlaKernelTarget,
    arch_scope_for_target as _arch_scope_for_target_impl,
    get_kernel_target as _get_kernel_target,
    parse_arch_scope as _parse_arch_scope_impl,
    resolve_npu_arch as _resolve_npu_arch,
)
from .base_dsl import BaseDSL, DSLLocation
from .bc_compile import (
    _lock_path,
    get_bc_paths as _get_bc_paths,
    system_counter_build_id as _system_counter_build_id,
)
from .base_dsl.typing import Numeric, _signaling_nan_bits
from .compiler_bridge import (
    BridgeDiagnostic,
    BridgeLoweringError,
    BridgeUnavailableError,
    KernelAbiArgumentKind,
    KernelAbiIntegerSignedness,
    KernelAbiLayout,
    KernelAbiScalarCategory,
    KernelAbiScalarDescriptor,
    _only_generic_backend_failure,
    compile_module_to_kernel,
    kernel_abi_from_dict,
    kernel_abi_to_dict,
    lower_tlair_module_to_mlir,
    render_bridge_diagnostic,
    resolve_bridge_extension_path,
)
from .file_lock import file_lock as _file_lock
from .frontend_diagnostics import verbose_errors_enabled
from .types import dtype_size_bytes
from .tla.runtime import _Tensor as _HostTensor
from .compiler_metadata import (
    KernelRuntimeMetadata,
    PrintTensorMetadata as _PrintTensorMetadata,
)

#: Default address extraction of the built-in host Tensor.  A class-level
#: replacement (subclass, monkeypatch) must keep going through the generic
#: provider path instead of the direct-data_ptr fast path.
_HOST_TENSOR_C_POINTERS = _HostTensor.__c_pointers__

if TYPE_CHECKING:
    from .base_dsl.jit_executor import JitCompiledFunction
    from .execution_lowering import ExternCompileSpec

_LOG = logging.getLogger(__name__)

#: CATLASS_DSL_KEEP tokens: one per compile artifact, each named after the
#: pipeline stage that produces it (see _parse_keep_tokens).  Every token stands
#: for exactly one artifact, so no token can quietly turn on work the caller did
#: not ask for.
_KEEP_CANONICAL_TOKENS: frozenset[str] = frozenset({"tla-ir", "tla-passes", "hivmc-input", "kernel"})
_POINTER_ABI_SIZE = 8
_DYNAMIC_GM_MEMREF_FIELDS = (
    "allocated",
    "aligned",
    "offset",
    "size0",
    "size1",
    "size2",
    "size3",
    "stride0",
    "stride1",
    "stride2",
    "stride3",
    "originShape0",
    "originShape1",
)
_DYNAMIC_GM_MEMREF_PACKER = struct.Struct("<13Q")
_DEBUG_PRINT_WORKSPACE_SENTINEL_TEXT = b"TLA_PRNT"
_DEBUG_PRINT_WORKSPACE_SENTINEL = int.from_bytes(_DEBUG_PRINT_WORKSPACE_SENTINEL_TEXT, byteorder="big")
_PRINT_TENSOR_WORKSPACE_SENTINEL_TEXT = b"TLA_TPRN"
_PRINT_TENSOR_WORKSPACE_SENTINEL = int.from_bytes(_PRINT_TENSOR_WORKSPACE_SENTINEL_TEXT, byteorder="big")
_DEBUG_TUNNEL_STATE_SENTINEL = int.from_bytes(b"TLA_DTUN", byteorder="big")
# Cache compatibility tokens; change only when the corresponding ABI changes.
_DEBUG_PRINT_WORKSPACE_ABI_REVISION = "debug-print-shared-fifo-layout-v4"
_PRINT_TENSOR_WORKSPACE_ABI_REVISION = "print-tensor-shared-fifo-v2"
_DEBUG_TUNNEL_STATE_ABI_REVISION = "debug-tunnel-state-i64-v1"
_PRINT_TENSOR_HELPER_ABI_MARKER = b"tla_print_tensor_abi_shared_v2"
_PRINT_TENSOR_MAX_BLOCKS = 1 << 16  # uint16_t block_idx
_PRINT_TENSOR_CORE_RECORDS = 108  # RuntimeWrapper::kDebugCoreRecords
_PRINT_TENSOR_FIFO_BYTES = 1 << 20  # kRingBufferBytes
_PRINT_TENSOR_SHAPE_HEADER_BYTES = 48  # sizeof(PrintShapeTlv)
_PRINT_TENSOR_HEADER_BYTES = 72  # sizeof(PrintTensorTlv)
_PRINT_TENSOR_PAYLOAD_ALIGNMENT = 32  # tensor payload alignment
_PRINT_TENSOR_MAX_F32_ELEMENTS = 262_112
_NATIVE_PRINT_TENSOR_RECORD_RE = re.compile(
    r"^tla\.print: call=(?P<call>\d+), block=(?P<block>\d+), "
    r"(?:desc=(?P<desc>[0-9]{1,10}), )?"
    r"(?:subblock=(?P<subblock>[01]), )?"
    r"data_type=(?P<dtype>[A-Za-z0-9_]+), "
    r"position=(?P<position>[A-Za-z0-9_]+), "
    r"shape=\[(?P<shape>[\d,\s]+)\] dump_size=(?P<count>\d+) "
    r"\[(?P<values>[^\]]*)\]$"
)
_FLOAT_LITERAL_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf(?:inity)?)$",
    re.IGNORECASE,
)
_INTEGER_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_HIVM_TEMPLATE_BITCODE_ATTRS = {
    "meta_op.aic.c310.bc": ("hivm.aic_bitcode", "hivm.aic_bitcode"),
    "meta_op.aiv.c310.bc": ("hivm.aiv_bitcode", "hivm.aiv_bitcode"),
    "meta_op.aic.print.c310.bc": ("hivm.aic_bitcode", "hivm.aic_bitcode"),
    "meta_op.aiv.print.c310.bc": ("hivm.aiv_bitcode", "hivm.aiv_bitcode"),
    "meta_op.aic.icache.c310.bc": ("hivm.aic_bitcode", "hivm.aic_bitcode"),
    "meta_op.aic.print.icache.c310.bc": ("hivm.aic_bitcode", "hivm.aic_bitcode"),
    "meta_op.aiv.icache.c310.bc": ("hivm.aiv_bitcode", "hivm.aiv_bitcode"),
    "meta_op.aiv.print.icache.c310.bc": ("hivm.aiv_bitcode", "hivm.aiv_bitcode"),
}
_MAX_KERNEL_ABI_PAYLOAD_SIZE = 1 << 20
# Device target the A5 HIVMC pipeline compiles for; the in-process entry keeps
# the exact value the external ``hivmc-a5`` command used to receive.
_HIVMC_A5_TARGET = "Ascend950PR_9589"
# Bump when compiler options or cached launch metadata changes. Version 13
# retains the HIVMC alias-analysis workaround and requires schema-v2 runtime
# metadata, including the compiler-produced MIX AIV subblock count.
_ONLINE_CACHE_ABI_VERSION = 13


class TlaExecutionError(RuntimeError):
    """Base class for execution and toolchain failures."""


class TlaCompilerBridgeUnavailableError(TlaExecutionError):
    """Raised when the typed Tla compiler bridge cannot be resolved."""


class TlaBackendCompilerNotFoundError(TlaExecutionError):
    """Raised when the backend compiler cannot be resolved."""


class TlaKernelCompileError(TlaExecutionError):
    """Raised when kernel lowering or backend compilation fails."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: Sequence[BridgeDiagnostic] = (),
        pass_ir_dump: str = "",
        compiler_output: Sequence[str] = (),
        verbose_detail: str = "",
        diagnostic_input_mlir: str = "",
    ) -> None:
        super().__init__(message)
        self.diagnostics = tuple(diagnostics)
        self.pass_ir_dump = pass_ir_dump
        # Optional backend output; native stderr is not redirected by the
        # in-process A5 compiler path.
        self.compiler_output = tuple(compiler_output)
        self.verbose_detail = verbose_detail
        self.diagnostic_input_mlir = diagnostic_input_mlir

    def format(self, *, verbose: bool = False) -> str:
        """Render compiler output, retaining bulky implementation detail on demand."""

        rendered = "\n".join(
            render_bridge_diagnostic(diagnostic, input_mlir=self.diagnostic_input_mlir)
            for diagnostic in self.diagnostics
        )
        backend_output = "\n".join(output.rstrip() for output in self.compiler_output if output.rstrip())
        if not rendered:
            rendered = backend_output
        elif backend_output and (verbose or _only_generic_backend_failure(self.diagnostics)):
            rendered += "\n\n" + backend_output
        if not rendered:
            rendered = str(self.args[0])
        if verbose:
            details = [detail.rstrip() for detail in (self.verbose_detail, self.pass_ir_dump) if detail]
            if details:
                rendered += "\n\n" + "\n\n".join(details)
        return rendered

    def __str__(self) -> str:
        return self.format(verbose=verbose_errors_enabled())


class TlaRuntimeUnavailableError(TlaExecutionError):
    """Raised when Ascend runtime dependencies are unavailable."""


class TlaUnsupportedAbiError(TlaExecutionError):
    """Raised when attempting to execute an unsupported ABI shape."""


@dataclass(frozen=True)
class _PrintTensorDTypeSpec:
    native_name: str
    numeric_kind: str
    minimum: int | None = None
    maximum: int | None = None


@dataclass(frozen=True)
class _NativePrintTensorRecord:
    native_dtype: str
    position: str
    declared_count: int
    values_text: str
    shape: tuple[int, ...]
    call: int
    block: int
    subblock: int | None
    desc: int | None


_PRINT_TENSOR_DTYPES = {
    "f16": _PrintTensorDTypeSpec("float16", "float"),
    "f32": _PrintTensorDTypeSpec("float32", "float"),
    "i8": _PrintTensorDTypeSpec("int8", "integer", -128, 127),
    "i16": _PrintTensorDTypeSpec("int16", "integer", -32768, 32767),
    "i32": _PrintTensorDTypeSpec("int32", "integer", -2147483648, 2147483647),
    "u8": _PrintTensorDTypeSpec("uint8", "integer", 0, 255),
    "u16": _PrintTensorDTypeSpec("uint16", "integer", 0, 65535),
    "u32": _PrintTensorDTypeSpec("uint32", "integer", 0, 4294967295),
    "i1": _PrintTensorDTypeSpec("bool", "integer", 0, 1),
    "i64": _PrintTensorDTypeSpec("int64", "integer", -(1 << 63), (1 << 63) - 1),
    "u64": _PrintTensorDTypeSpec("uint64", "integer", 0, (1 << 64) - 1),
    "bf16": _PrintTensorDTypeSpec("bfloat16", "float"),
    "f8e4m3fn": _PrintTensorDTypeSpec("float8_e4m3fn", "float"),
    "f8e5m2": _PrintTensorDTypeSpec("float8_e5m2", "float"),
    "f8e8m0": _PrintTensorDTypeSpec("float8_e8m0", "float"),
    "hif8": _PrintTensorDTypeSpec("hifloat8", "float"),
}
_PRINT_TENSOR_DTYPES_BY_NATIVE = {spec.native_name: token for token, spec in _PRINT_TENSOR_DTYPES.items()}


@dataclass(frozen=True)
class TlaExecutionResult:
    binary_handle: int
    function_handle: int
    device: int


@dataclass(frozen=True)
class TlaCompileOption:
    cache_enabled: bool = True
    cache_dir: Path | None = None
    force_recompile: bool = False
    kernel_mode: str = "aiv"
    # Placeholder until ``_resolve_compile_option_from_metadata``; derived from
    # public ``--npu-arch`` default (not a separate Host knob).
    arch_scope: str = _arch_scope_for_target_impl(
        target_arch=_resolve_npu_arch(DEFAULT_NPU_ARCH),
        core_type="aiv",
    )
    #: When True, dump IR across the lowering pipeline (env ``CATLASS_DSL_PRINT_IR``).
    print_ir: bool = False
    # Unified Buffer the compiler holds back from the kernel, and which these
    # release. Both are spelled exactly as bisheng spells them, since that is
    # where they are ultimately understood.
    #
    # The reserve is 8 KB in total: 2 KB for Ascend C and 6 KB of VF stack that
    # the compiler spills vector registers into. Releasing either hands those
    # bytes to the kernel, and releasing the VF stack means the kernel must not
    # provoke a spill -- nothing checks, and the consequence is a silent write
    # into whatever sits above.
    cce_disable_asc_reserved_ubuf: bool = False
    cce_disable_vf_stack_reserved_ubuf: bool = False
    debug_info: bool = False


@dataclass(frozen=True)
class _PreparedAbiSlot:
    argument: Any
    logical_index: int
    start: int
    end: int


@dataclass(frozen=True)
class _PreparedMemrefRun:
    logical_index: int
    start: int
    packer: struct.Struct
    value_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _PreparedAbiPacker:
    logical_count: int
    host_size: int
    slots: tuple[_PreparedAbiSlot, ...]
    memref_runs: tuple[_PreparedMemrefRun, ...]
    #: Logical indices that own exactly one POINTER slot.  Those can read a
    #: built-in Tensor's address directly instead of resolving through the
    #: generic provider path; repeated indices keep the provider cache.
    single_pointer_indices: frozenset[int] = frozenset()


_MEMORY_COMPILE_CACHE_LOCK = threading.RLock()
_MEMORY_COMPILE_CACHE: dict[str, JitCompiledFunction] = {}
_NATIVE_PRINT_TENSOR_STDOUT_LOCK = threading.RLock()

#: Seconds a waiter blocks for one cache key's publication/read lock.
_CACHE_ARTIFACT_LOCK_TIMEOUT_S = 60.0
_CACHE_ARTIFACT_LOCK_INITIAL_BACKOFF_S = 0.001
_CACHE_ARTIFACT_LOCK_MAX_BACKOFF_S = 0.008


#: Compile options that carry no value: naming one turns it on.
_VALUELESS_COMPILE_OPTIONS = frozenset(
    {
        "cce_disable_asc_reserved_ubuf",
        "cce_disable_vf_stack_reserved_ubuf",
    }
)


def _cache_artifact_retry_delay(attempt: int) -> float:
    return min(
        _CACHE_ARTIFACT_LOCK_INITIAL_BACKOFF_S * (2 ** min(attempt, 3)),
        _CACHE_ARTIFACT_LOCK_MAX_BACKOFF_S,
    )


@contextmanager
def _cache_artifact_lock(artifact_dir: Path, *, shared: bool = False, timeout: float | None = None) -> Iterator[bool]:
    """Synchronize per-cache-key publication and reads across processes.

    Readers take a shared lock so concurrent cache hits proceed in parallel;
    publication takes an exclusive lock for the short window replacing the
    artifact generation and its manifest. Compilation itself happens outside
    the lock. The lock file is kept beside the artifact directory and never
    unlinked, so two processes cannot lock different inodes after a cache
    directory is removed. If a missing lock file cannot be created, shared
    readers use optimistic snapshot validation instead. Reader permissions
    alone cannot establish whether another process can publish into the cache.
    """
    lock_path = _lock_path(artifact_dir)
    if timeout is None:
        timeout = _CACHE_ARTIFACT_LOCK_TIMEOUT_S
    with _file_lock(
        lock_path,
        shared=shared,
        timeout=timeout,
        retry_delay=_cache_artifact_retry_delay,
        allow_read_only=True,
        timeout_message=(f"timed out after {timeout:.0f}s waiting for compilation cache lock {lock_path}"),
    ) as acquired:
        yield acquired


def _parse_compile_options_from_str(options: Any) -> dict[str, str]:
    """Parse an ``options="--key value"`` token string.

    Most options are a key and a value. The few in
    ``_VALUELESS_COMPILE_OPTIONS`` are switches instead: writing one turns it
    on, and it takes no value.
    """
    if options is None:
        return {}
    if not isinstance(options, str):
        raise TypeError(
            f"compile options must be a string (e.g. options=\"--npu-arch 3510\"), got {type(options).__name__}"
        )
    text = options.strip()
    if not text:
        return {}
    tokens = shlex.split(text)
    parsed: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "-g":
            parsed[token] = ""
            index += 1
            continue
        if token.startswith("--") and "=" in token:
            key, value = token[2:].split("=", 1)
            parsed[key.replace("-", "_")] = value
            index += 1
            continue
        if token.startswith("--"):
            key = token[2:].replace("-", "_")
            if key in _VALUELESS_COMPILE_OPTIONS:
                parsed[key] = ""
                index += 1
                continue
            if index + 1 >= len(tokens) or tokens[index + 1].startswith("-"):
                raise ValueError(f"Missing value for compile option {token!r}")
            parsed[key] = tokens[index + 1]
            index += 2
            continue
        raise ValueError(f"Unexpected token in compile options: {token!r}")
    return parsed


def _compile_kernel(
    fn: Any,
    *,
    kind: str,
    options: Mapping[str, Any],
    compile_option: TlaCompileOption,
    cleanup: ExitStack,
    type_args: Sequence[Any] | None = None,
    decorator_location: DSLLocation | None = None,
) -> "JitCompiledFunction":
    lower_options = dict(options)
    if "npu_arch" not in lower_options:
        target_arch_token, _ = _parse_arch_scope(compile_option.arch_scope)
        lower_options["npu_arch"] = target_arch_token
    lowered = BaseDSL()._lower(
        fn,
        kind=kind,
        options=lower_options,
        type_args=type_args,
        location=decorator_location,
    )
    extern_compile_specs = lowered.extern_compile_specs
    if compile_option.debug_info:
        # A source-only edit must invalidate a binary carrying the old line table.
        tlair_mlir = lowered.module.operation.get_asm(print_generic_op_form=True, enable_debug_info=True)
    else:
        tlair_mlir = lowered.asm(generic=True)
    entrypoint = lowered.entrypoint
    # Everything below needs CANN; the frontend IR does not, so flush it first.
    _write_early_tlair_dump(entrypoint, tlair_mlir)
    compiler_bridge_path = resolve_bridge_extension_path()
    target = _resolve_kernel_target(compile_option)
    cache_dir = compile_option.cache_dir or _default_cache_dir()
    lowered_argument_trees = lowered.argument_trees
    original_signature = BaseDSL()._get_signature(fn)

    # Only a specialized module with communication ops needs the optional plugin and SHMEM BC.
    pipeline_extension = None
    dist_bitcodes = {}
    communication_inputs = ()
    plugin = sys.modules.get(f"{__package__}.tla_dist._pipeline")
    if plugin is not None and '"tla_dist.' in tlair_mlir and plugin.contains_communication(lowered.module):
        from ._mlir import ir
        from .tla_dist._bc_compile import get_bitcodes
        from .tla_dist._rdma import get_rdma_config

        pipeline_extension = plugin.extension
        lowered.module.operation.attributes["tla_dist.rdma_backend"] = ir.StringAttr.get(
            get_rdma_config().backend, context=lowered.module.context
        )
        try:
            dist_bitcodes = get_bitcodes()
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            raise TlaKernelCompileError(f"Failed to prepare SHMEM bitcode: {exc}") from exc
        # The final kernel mode is determined by lowering after cache lookup.
        communication_inputs = (Path(plugin.__file__), *dist_bitcodes.values())

    cache_key = _cache_key(
        tlair_mlir=tlair_mlir,
        entrypoint=entrypoint,
        compile_option=compile_option,
        compiler_bridge_path=compiler_bridge_path,
        target=target,
        extern_compile_specs=extern_compile_specs,
        communication_inputs=communication_inputs,
    )
    artifact_dir = cache_dir / cache_key
    manifest = artifact_dir / "manifest.json"

    cached_compiled = None
    if compile_option.cache_enabled and not compile_option.force_recompile:
        snapshot_deadline = time.monotonic() + _CACHE_ARTIFACT_LOCK_TIMEOUT_S
        snapshot_attempt = 0
        while True:
            if snapshot_attempt and time.monotonic() >= snapshot_deadline:
                raise TlaKernelCompileError(f"Cannot restore a consistent cache snapshot at {manifest}")
            # Dependency scans invoke ccec and must not hold the publication lock.
            cached = _load_manifest(manifest) if extern_compile_specs else None
            dependency_groups = {}
            if cached is not None and isinstance(cached.get("extern_dependency_groups"), list):
                dependency_groups = _scan_extern_dependency_groups(extern_compile_specs, target.target_arch)
            remaining = max(0.0, snapshot_deadline - time.monotonic())
            with _cache_artifact_lock(artifact_dir, shared=True, timeout=remaining) as cache_locked:
                snapshot_changed = False
                if extern_compile_specs:
                    snapshot_changed = _load_manifest(manifest) != cached
                    if snapshot_changed:
                        cached = None
                    else:
                        cached = _load_current_extern_cache_manifest(
                            manifest,
                            cache_key=cache_key,
                            target_arch=target.target_arch,
                            extern_compile_specs=extern_compile_specs,
                            current_dependency_groups=dependency_groups,
                        )
                else:
                    cached = _load_manifest(manifest)
                if cached is not None:
                    manifest_generation = _manifest_generation(cached)
                    # For all kernels, check the memory cache, and reuse it only
                    # when it matches the validated on-disk publication.
                    cached_memory = _get_memory_cached_function(
                        cache_key,
                        manifest_generation=manifest_generation,
                    )
                    if cached_memory is not None:
                        cached_compiled = _new_jit_compiled_function_from_cached(
                            cached_memory,
                            argument_trees=lowered_argument_trees,
                            original_signature=original_signature,
                        )
                    else:
                        try:
                            kernel_binary_path = artifact_dir / str(cached["kernel_binary"])
                            mlir_path = artifact_dir / str(cached["lowered_mlir"])
                            cached_pass_dump = cached.get("pass_ir_dump")
                            pass_dump_path = artifact_dir / str(cached_pass_dump) if cached_pass_dump else None
                            static_metadata = _runtime_metadata_from_manifest(cached, entrypoint=entrypoint)
                            if (
                                static_metadata is not None
                                and _cache_manifest_has_current_workspace_abis(cached)
                                and kernel_binary_path.is_file()
                                and mlir_path.is_file()
                            ):
                                lowered_llvm = _read_verified_manifest_artifact(
                                    mlir_path, cached, "lowered_mlir"
                                ).decode()
                                kernel_binary_data = _read_verified_manifest_artifact(
                                    kernel_binary_path, cached, "kernel_binary"
                                )
                                pass_ir_dump = (
                                    _read_verified_manifest_artifact(pass_dump_path, cached, "pass_ir_dump").decode()
                                    if pass_dump_path is not None
                                    else ""
                                )
                                expected_entrypoint = static_metadata.entrypoint
                                cached_kernel_abi, cached_abi_packer = _prepared_kernel_abi_from_manifest(
                                    cached, expected_entrypoint=expected_entrypoint
                                )
                                cached_compiled = _new_jit_compiled_function(
                                    cache_key=cache_key,
                                    cache_dir=artifact_dir,
                                    tlair_mlir=tlair_mlir,
                                    lowered_llvm=lowered_llvm,
                                    entrypoint=entrypoint,
                                    compiler_bridge_path=compiler_bridge_path,
                                    kernel_binary_path=kernel_binary_path,
                                    kernel_binary_data=kernel_binary_data,
                                    compile_option=_resolve_compile_option_from_metadata(
                                        compile_option,
                                        static_metadata,
                                    ),
                                    pass_ir_dump=pass_ir_dump,
                                    kernel_abi=cached_kernel_abi,
                                    abi_packer=cached_abi_packer,
                                    runtime_metadata=static_metadata,
                                    ub_static_bytes=int(cached.get("ub_static_bytes", 0)),
                                    ub_programmable_bytes=int(cached.get("ub_programmable_bytes", 0)),
                                    ub_dynamic_base=int(cached.get("ub_dynamic_base", -1)),
                                    uses_dynamic_ub_size=bool(cached.get("uses_dynamic_ub_size", False)),
                                    argument_trees=lowered_argument_trees,
                                    original_signature=original_signature,
                                    cache_manifest_generation=manifest_generation,
                                )
                        except (OSError, KeyError, TypeError, ValueError, TlaKernelCompileError) as exc:
                            if cache_locked:
                                _LOG.warning("Cannot restore compilation cache at %s; rebuilding: %s", manifest, exc)
                            else:
                                _LOG.debug("Retrying compilation cache snapshot at %s: %s", manifest, exc)
                if cached_compiled is not None:
                    if not cache_locked and _load_manifest(manifest) != cached:
                        cached_compiled = None
                    else:
                        _set_memory_cached_function(cached_compiled)
            if cached_compiled is not None or (cache_locked and not snapshot_changed):
                break
            # Retry a changed manifest or an interrupted lockless read using
            # the original deadline, rather than rebuilding from a mixed snapshot.
            remaining = snapshot_deadline - time.monotonic()
            if remaining <= 0:
                raise TlaKernelCompileError(f"Cannot restore a consistent cache snapshot at {manifest}")
            time.sleep(min(_cache_artifact_retry_delay(snapshot_attempt), remaining))
            snapshot_attempt += 1
    if cached_compiled is not None:
        _copy_kept_artifacts(cached_compiled)
        return cached_compiled

    artifact_dir.mkdir(parents=True, exist_ok=True)
    build_dir = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=artifact_dir, prefix=".compile-")))
    mlir_path = build_dir / "lowered.mlir"
    pass_dump_path = build_dir / "pass-ir-dump.mlir"
    kernel_binary_path = artifact_dir / "kernel.o"
    staged_kernel_binary = build_dir / kernel_binary_path.name

    try:
        lowering_result = _run_tla_lowering_to_mlir(
            lowered_module=lowered.module,
            mlir_path=mlir_path,
            compile_option=compile_option,
            pipeline_extension=pipeline_extension,
        )
    except TlaKernelCompileError as exc:
        if exc.pass_ir_dump:
            failure_dump_path = artifact_dir / "failed-pass-ir-dump.mlir"
            _write_pass_ir_dump(failure_dump_path, exc.pass_ir_dump)
            _write_early_lowering_dump(entrypoint, None, exc.pass_ir_dump)
            raise TlaKernelCompileError(
                str(exc),
                diagnostics=exc.diagnostics,
                pass_ir_dump=exc.pass_ir_dump,
                compiler_output=exc.compiler_output,
                verbose_detail="\n".join(
                    detail
                    for detail in (
                        exc.verbose_detail,
                        f"pass IR dump: {failure_dump_path}",
                    )
                    if detail
                ),
                diagnostic_input_mlir=exc.diagnostic_input_mlir,
            ) from None
        raise
    if lowering_result.pass_ir_dump:
        _write_pass_ir_dump(pass_dump_path, lowering_result.pass_ir_dump)
    # Compile from the in-memory lowered MLIR. The lowering step already persisted
    # the on-disk ``lowered.mlir`` artifact (kept for cache reload and ``--keep``
    # inspection), so the device-compile path must not round-trip through it.
    lowered_llvm = lowering_result.lowered_mlir
    if not lowered_llvm.strip():
        raise TlaKernelCompileError("Compiler produced empty lowered MLIR.")
    # The pass pipeline is done and needed no CANN, so flush its IR before the
    # device-code step, which does. After the emptiness check, so a failed
    # lowering is reported as that rather than exported as an empty artifact.
    _write_early_lowering_dump(entrypoint, lowered_llvm, lowering_result.pass_ir_dump)
    static_metadata = lowering_result.runtime_metadata
    if static_metadata is None or static_metadata.entrypoint != entrypoint:
        raise TlaKernelCompileError(
            "Missing or inconsistent compiler-produced runtime metadata; rebuild the matching DSL."
        )
    resolved_option = _resolve_compile_option_from_metadata(
        compile_option,
        static_metadata,
    )
    kernel_abi = getattr(lowering_result, "kernel_abi", None)
    # Already accounts for a released reserve: the module is stamped before
    # lowering, so the pass and the host agree on one number.
    ub_programmable_bytes = lowering_result.ub_programmable_bytes
    expected_entrypoint = static_metadata.entrypoint
    abi_packer = _prepare_compiled_abi_packer(kernel_abi, expected_entrypoint=expected_entrypoint)
    # Everything above this point ran without CANN and has already exported its
    # IR. This is the first step that needs the device compiler; any failure from
    # here on is reported as a TlaKernelCompileError.
    variant = _select_bc_aggregate_variant(static_metadata)
    icache_cores = lowering_result.icache_prefetch_cores
    if icache_cores:
        template_bitcodes = _resolve_hivm_template_bitcode(resolved_option, variant=variant, icache_cores=icache_cores)
    else:
        template_bitcodes = _resolve_hivm_template_bitcode(resolved_option, variant=variant)
    if dist_bitcodes:
        template_bitcodes += f",{dist_bitcodes[resolved_option.kernel_mode]}"
    helper_bitcode_files = template_bitcodes.split(",")
    user_bitcodes: list[Path] = []
    # Group dependencies by source content and compile target, because even if
    # the same source is compiled for multiple targets, the dependencies may differ.
    # For example:
    # {
    #     ("<source-sha256>", "aic.c310"): frozenset({Path("/path/to/aic.h")}),
    #     ("<source-sha256>", "aiv.c310"): frozenset({Path("/path/to/aiv.h")}),
    # }
    extern_dependency_groups: dict[tuple[str, str], frozenset[Path]] = {}
    for source_index, spec in enumerate(extern_compile_specs):
        _bitcodes, dependencies_by_target = _compile_ascendc_extern_source(
            spec.source,
            source_index=source_index,
            artifact_dir=build_dir,
            targets=_resolve_extern_targets(
                core_types=spec.core_types,
                target_arch=target.target_arch,
            ),
            user_include_dirs=spec.include_dirs,
        )
        user_bitcodes.extend(_bitcodes)
        source_sha256 = _extern_source_sha256(spec.source)
        for target_name, dependencies in dependencies_by_target.items():
            extern_dependency_groups[(source_sha256, target_name)] = dependencies
    link_bitcodes = template_bitcodes
    if user_bitcodes:
        link_bitcodes = ",".join((template_bitcodes, *(str(path) for path in user_bitcodes)))
    try:
        # Compile the in-memory ModuleOp directly -- no MLIR text is
        # serialised or re-parsed. Only the template-bitcode module attrs are
        # needed; the print-bitcode ABI is validated before handing off.
        compile_module_to_kernel(
            lowered.module,
            output_path=staged_kernel_binary,
            target=_HIVMC_A5_TARGET,
            bitcode_paths=[path for path in link_bitcodes.split(",") if path],
            stamp_attrs=_hivmc_stamp_attrs(static_metadata, template_bitcodes),
            disable_ffts=True,
            compile_hivm=(resolved_option.kernel_mode == "mix"),
            enable_debug_info=resolved_option.debug_info,
            append_bisheng_options=_append_bisheng_options(resolved_option),
        )
    except BridgeLoweringError as exc:
        raise TlaKernelCompileError(
            "In-process hivmc compile failed.",
            diagnostics=exc.diagnostics,
            compiler_output=(exc.compiler_output,) if exc.compiler_output else (),
            diagnostic_input_mlir=lowered_llvm,
            verbose_detail=(f"hivmc input MLIR:\n{lowered_llvm}" if verbose_errors_enabled() else ""),
        ) from None
    except TlaKernelCompileError:
        raise
    except Exception as exc:
        # A missing binding or a stamping/validation failure must reach the
        # caller through the same exception type as an hivmc diagnostic.
        raise TlaKernelCompileError(
            f"In-process hivmc compile failed: {exc}",
            diagnostic_input_mlir=lowered_llvm,
            verbose_detail=(f"hivmc input MLIR:\n{lowered_llvm}" if verbose_errors_enabled() else ""),
        ) from exc
    if not staged_kernel_binary.is_file():
        raise TlaKernelCompileError(
            f"hivmc completed but output kernel artifact was not created at {staged_kernel_binary}"
        )
    kernel_binary_data = staged_kernel_binary.read_bytes()
    if not kernel_binary_data:
        raise TlaKernelCompileError(f"hivmc completed but output kernel artifact was empty at {staged_kernel_binary}")
    artifact_paths = [mlir_path]
    if lowering_result.pass_ir_dump:
        artifact_paths.append(pass_dump_path)
    artifact_sha256 = {kernel_binary_path.name: hashlib.sha256(kernel_binary_data).hexdigest()}
    for path in artifact_paths:
        if not path.stat().st_size:
            raise TlaKernelCompileError(f"Compiled artifact was empty at {path}")
        artifact_sha256[path.name] = _file_sha256(path)

    manifest_data = {
        "cache_key": cache_key,
        "debug_print_workspace_abi_revision": (_DEBUG_PRINT_WORKSPACE_ABI_REVISION),
        "print_tensor_workspace_abi_revision": (_PRINT_TENSOR_WORKSPACE_ABI_REVISION),
        "debug_tunnel_state_abi_revision": _DEBUG_TUNNEL_STATE_ABI_REVISION,
        "entrypoint": entrypoint,
        "kernel_binary": kernel_binary_path.name,
        "lowered_mlir": mlir_path.name,
        "pass_ir_dump": pass_dump_path.name if lowering_result.pass_ir_dump else None,
        "compiler_bridge": (str(compiler_bridge_path) if compiler_bridge_path else None),
        "hivmc": "in-process",
        # Historical compile inputs for inspection, not cache validity checks.
        "bc_aggregate_variant": variant,
        "helper_bitcode_files": helper_bitcode_files,
        "arch_scope": resolved_option.arch_scope,
        "kernel_abi": kernel_abi_to_dict(kernel_abi),
        "runtime_metadata": static_metadata.to_dict(),
        # Read back on a cache hit, where lowering never runs to produce them.
        "ub_static_bytes": lowering_result.ub_static_bytes,
        "ub_programmable_bytes": ub_programmable_bytes,
        "ub_dynamic_base": lowering_result.ub_dynamic_base,
        "uses_dynamic_ub_size": lowering_result.uses_dynamic_ub_size,
        "artifact_sha256": artifact_sha256,
    }
    if extern_compile_specs:
        _, builtin_include_roots = _ascendc_compiler_inputs()
        manifest_data["extern_dependency_groups"] = _snapshot_extern_dependency_groups(
            extern_dependency_groups,
            builtin_include_roots=builtin_include_roots,
        )
    staged_manifest = build_dir / "manifest.json"
    staged_manifest.write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n")
    manifest_generation = _manifest_generation(manifest_data)
    compiled = _new_jit_compiled_function(
        cache_key=cache_key,
        cache_dir=artifact_dir,
        tlair_mlir=tlair_mlir,
        lowered_llvm=lowered_llvm,
        entrypoint=entrypoint,
        compiler_bridge_path=compiler_bridge_path,
        kernel_binary_path=kernel_binary_path,
        kernel_binary_data=kernel_binary_data,
        pass_ir_dump=lowering_result.pass_ir_dump,
        compile_option=resolved_option,
        kernel_abi=kernel_abi,
        abi_packer=abi_packer,
        runtime_metadata=static_metadata,
        ub_static_bytes=lowering_result.ub_static_bytes,
        ub_programmable_bytes=ub_programmable_bytes,
        ub_dynamic_base=lowering_result.ub_dynamic_base,
        uses_dynamic_ub_size=lowering_result.uses_dynamic_ub_size,
        argument_trees=lowered_argument_trees,
        original_signature=original_signature,
    )
    with _cache_artifact_lock(artifact_dir):
        _drop_memory_cached_function(cache_key)
        # Invalidate the old generation before changing any artifact. A failed
        # or interrupted publication must also invalidate peer memory caches.
        try:
            manifest.unlink(missing_ok=True)
        except IsADirectoryError:
            # This path cannot contain a valid manifest. Keep the completed
            # binary fallback without removing an unexpected directory.
            pass
        # Each compiler owns its intermediates. Replace complete files on the same
        # filesystem, keeping the published kernel intact until compilation succeeds.
        for path in artifact_paths:
            os.replace(path, artifact_dir / path.name)
        os.replace(staged_kernel_binary, kernel_binary_path)
        try:
            os.replace(staged_manifest, manifest)
        except OSError as exc:
            _LOG.warning("Cannot publish compilation cache at %s; using completed artifacts: %s", manifest, exc)
        else:
            compiled.cache_manifest_generation = manifest_generation
            if compile_option.cache_enabled:
                _set_memory_cached_function(compiled)
    _copy_kept_artifacts(compiled)
    return compiled


def compile_and_cache(
    fn: Any,
    *,
    kind: str,
    options: Mapping[str, Any],
    compile_option: TlaCompileOption,
    type_args: Sequence[Any] | None = None,
    decorator_location: DSLLocation | None = None,
) -> "JitCompiledFunction":
    """Compile or load one kernel and return an independent JIT owner."""
    with ExitStack() as cleanup:
        return _compile_kernel(
            fn,
            kind=kind,
            options=options,
            compile_option=compile_option,
            cleanup=cleanup,
            type_args=type_args,
            decorator_location=decorator_location,
        )


def _new_jit_compiled_function(
    *,
    cache_key: str,
    cache_dir: Path,
    tlair_mlir: str,
    lowered_llvm: str,
    entrypoint: str,
    compiler_bridge_path: Path | None,
    kernel_binary_path: Path,
    compile_option: TlaCompileOption,
    pass_ir_dump: str,
    kernel_abi: KernelAbiLayout | None,
    abi_packer: _PreparedAbiPacker | None,
    runtime_metadata: KernelRuntimeMetadata,
    ub_static_bytes: int = 0,
    ub_programmable_bytes: int = 0,
    ub_dynamic_base: int = -1,
    uses_dynamic_ub_size: bool = False,
    argument_trees: Sequence[Any | None] | None = None,
    original_signature: inspect.Signature | None = None,
    kernel_binary_data: bytes | None = None,
    cache_manifest_generation: str | None = None,
) -> "JitCompiledFunction":
    """Build a compiled function from validated, device-independent state."""
    from .base_dsl.jit_executor import (
        ExecutionArgs,
        JitCompiledFunction,
        JitFunctionArtifacts,
        JitModule,
        _PrintLaunchConfig,
    )

    if abi_packer is None:
        raise TlaUnsupportedAbiError("kernel ABI was not validated while constructing the compiled function")

    runtime_metadata.validate()
    if runtime_metadata.entrypoint != entrypoint or runtime_metadata.kernel_mode != compile_option.kernel_mode:
        raise TlaUnsupportedAbiError("runtime metadata does not match the launch entrypoint or core type")
    print_metadata = runtime_metadata.tensor_records if runtime_metadata.uses_tensor_print else None

    return JitCompiledFunction(
        jit_module=JitModule(
            kernel_binary_path=kernel_binary_path,
            kernel_binary_data=kernel_binary_data,
            entrypoint=entrypoint,
            kernel_mode=compile_option.kernel_mode,
            execution_args=ExecutionArgs(
                original_signature=original_signature,
                kernel_abi=kernel_abi,
                abi_packer=abi_packer,
                argument_trees=(None if argument_trees is None else tuple(argument_trees)),
            ),
            print_config=_PrintLaunchConfig(
                uses_scalar_print=runtime_metadata.uses_scalar_print,
                mixed_core=runtime_metadata.is_mixed,
                aiv_subblock_count=runtime_metadata.aiv_subblock_count,
                print_metadata=print_metadata,
                print_helper_core=runtime_metadata.print_helper_core,
                print_tensor_position=(
                    runtime_metadata.local_print_positions[0] if runtime_metadata.local_print_positions else None
                ),
                simt_print_formats=(
                    bytes.fromhex(runtime_metadata.simt_print_formats)
                    if runtime_metadata.simt_print_formats is not None
                    else None
                ),
                print_argument_layout=runtime_metadata.print_argument_layout,
                tensor_tags=runtime_metadata.tensor_tags,
            ),
            ub_static_bytes=ub_static_bytes,
            ub_programmable_bytes=ub_programmable_bytes,
            ub_dynamic_base=ub_dynamic_base,
            uses_dynamic_ub_size=uses_dynamic_ub_size,
        ),
        artifacts=JitFunctionArtifacts(
            MLIR=tlair_mlir,
            LLVM=lowered_llvm,
            BINARY=kernel_binary_path,
            PASS_IR_DUMP=pass_ir_dump or None,
            cache_key=cache_key,
            cache_dir=cache_dir,
            compiler_bridge_path=compiler_bridge_path,
        ),
        cache_manifest_generation=cache_manifest_generation,
    )


def _new_jit_compiled_function_from_cached(
    cached: "JitCompiledFunction",
    *,
    argument_trees: Sequence[Any | None],
    original_signature: inspect.Signature,
) -> "JitCompiledFunction":
    """Reuse compiled artifacts while binding the current Python arguments."""
    from .base_dsl.jit_executor import JitCompiledFunction

    execution_args = replace(
        cached.execution_args,
        original_signature=original_signature,
        signature=None,
        argument_trees=tuple(argument_trees),
    )
    return JitCompiledFunction(
        jit_module=replace(cached.jit_module, execution_args=execution_args),
        artifacts=cached.artifacts,
        cache_manifest_generation=getattr(cached, "cache_manifest_generation", None),
    )


def _get_memory_cached_function(
    cache_key: str,
    *,
    manifest_generation: str | None = None,
) -> "JitCompiledFunction | None":
    with _MEMORY_COMPILE_CACHE_LOCK:
        compiled = _MEMORY_COMPILE_CACHE.get(cache_key)
    if compiled is None:
        return None
    if manifest_generation is not None and getattr(compiled, "cache_manifest_generation", None) != manifest_generation:
        _drop_memory_cached_function(cache_key)
        return None
    if not compiled.kernel_binary_path.exists():
        _drop_memory_cached_function(cache_key)
        return None
    return compiled


def _set_memory_cached_function(compiled: "JitCompiledFunction") -> None:
    with _MEMORY_COMPILE_CACHE_LOCK:
        _MEMORY_COMPILE_CACHE[compiled.cache_key] = compiled


def _drop_memory_cached_function(cache_key: str) -> None:
    with _MEMORY_COMPILE_CACHE_LOCK:
        _MEMORY_COMPILE_CACHE.pop(cache_key, None)


def _checked_print_tensor_block_count(block_num: int) -> int:
    block_count = int(block_num)
    if block_count <= 0 or block_count > _PRINT_TENSOR_MAX_BLOCKS:
        raise TlaExecutionError(
            "tla.print_tensor 16-bit block identity requires a positive "
            f"block_num with at most {_PRINT_TENSOR_MAX_BLOCKS} blocks; "
            f"got {block_num}"
        )
    return block_count


def _print_tensor_native_wire_bytes(metadata: _PrintTensorMetadata) -> int:
    count = _PRINT_TENSOR_MAX_F32_ELEMENTS if metadata.count is None else metadata.count
    element_bytes = dtype_size_bytes(metadata.dtype)
    if element_bytes <= 0:
        raise TlaExecutionError(
            f"tla.print_tensor FIFO capacity calculation encountered unsupported dtype {metadata.dtype!r}"
        )
    payload_bytes = count * element_bytes
    aligned_payload_bytes = (payload_bytes + _PRINT_TENSOR_PAYLOAD_ALIGNMENT - 1) // _PRINT_TENSOR_PAYLOAD_ALIGNMENT
    return (
        _PRINT_TENSOR_SHAPE_HEADER_BYTES
        + _PRINT_TENSOR_HEADER_BYTES
        + aligned_payload_bytes * _PRINT_TENSOR_PAYLOAD_ALIGNMENT
    )


def _validate_print_tensor_fifo_capacity(
    metadata: Sequence[_PrintTensorMetadata],
    block_num: int,
    *,
    helper_core: str,
    mixed: bool,
    aiv_subblock_count: int = 1,
    bounded: bool = False,
) -> None:
    block_count = _checked_print_tensor_block_count(block_num)
    records_per_block = aiv_subblock_count if helper_core in {"aiv", "both"} and mixed else 1
    core_records = block_count * records_per_block
    if core_records > _PRINT_TENSOR_CORE_RECORDS:
        raise TlaExecutionError(
            "tla.print_tensor fixed 1 MiB FIFO workspace supports at most "
            f"{_PRINT_TENSOR_CORE_RECORDS} core records; got {core_records} "
            f"from {block_count} blocks"
        )
    static_bytes = 0
    dynamic_sites = 0
    for item in metadata:
        record_bytes = _print_tensor_native_wire_bytes(item)
        if item.dynamic_execution or item.count is None:
            dynamic_sites += 1
        else:
            static_bytes += record_bytes
        if item.count is not None and record_bytes > _PRINT_TENSOR_FIFO_BYTES:
            raise TlaExecutionError(
                "tla.print_tensor record exceeds the per-print FIFO capacity: "
                f"{record_bytes} bytes, capacity is {_PRINT_TENSOR_FIFO_BYTES} bytes"
            )
    if static_bytes > _PRINT_TENSOR_FIFO_BYTES and not bounded:
        raise TlaExecutionError(
            "statically executed tla.print_tensor aggregate output exceeds the per-core "
            f"FIFO capacity: {static_bytes} bytes, capacity is "
            f"{_PRINT_TENSOR_FIFO_BYTES} bytes"
        )
    if dynamic_sites and not bounded:
        warnings.warn(
            "tla.print_tensor uses runtime length, dynamic shape, or runtime "
            "control flow; aggregate use of the fixed 1 MiB per-core FIFO "
            "cannot be validated and excessive output may be truncated or omitted",
            RuntimeWarning,
            stacklevel=3,
        )


def _runtime_arg_values(arg: Any) -> list[int]:
    try:
        if hasattr(arg, "__c_pointers__"):
            return [int(ptr) for ptr in arg.__c_pointers__()]
        data_ptr = getattr(arg, "data_ptr", None)
        if callable(data_ptr):
            return [int(data_ptr())]
        if data_ptr is not None:
            return [int(data_ptr)]
    except (TypeError, ValueError, OverflowError) as exc:
        raise TlaUnsupportedAbiError("Launch argument cannot provide exactly one concrete host value.") from exc
    raise TlaUnsupportedAbiError("Launch arguments must provide exactly one host value.")


def _align_payload(payload: bytearray, alignment: int) -> None:
    payload.extend(b"\0" * (-len(payload) % alignment))


def _scalar_storage_size(descriptor: KernelAbiScalarDescriptor) -> int:
    if descriptor.category is KernelAbiScalarCategory.INDEX:
        return 8
    return max(1, descriptor.bit_width // 8)


def _pack_scalar_argument(
    value: Any,
    descriptor: KernelAbiScalarDescriptor,
    mlir_type: str,
    storage_size: int,
) -> bytes:
    expected_size = _scalar_storage_size(descriptor)
    if storage_size != expected_size:
        raise TlaUnsupportedAbiError(
            f"kernel ABI scalar {mlir_type} declares unsupported storage size {storage_size}; expected {expected_size}"
        )
    if not isinstance(value, Numeric):
        value_type = type(value)
        if value_type is bool and descriptor.category is KernelAbiScalarCategory.INTEGER and descriptor.bit_width == 1:
            return bytes((int(value),))
        if (
            value_type is int
            and descriptor.category is KernelAbiScalarCategory.INTEGER
            and descriptor.bit_width == 32
            and descriptor.integer_signedness is KernelAbiIntegerSignedness.SIGNLESS
        ):
            lower, upper = -(1 << 31), (1 << 31) - 1
            if value < lower or value > upper:
                raise TlaUnsupportedAbiError(f"scalar value for {mlir_type} does not fit in its declared type")
            return value.to_bytes(storage_size, byteorder="little", signed=True)
        if (
            value_type is float
            and descriptor.category is KernelAbiScalarCategory.FLOAT
            and descriptor.float_format is not None
            and descriptor.float_format.value == "f32"
        ):
            bits = _signaling_nan_bits("f32", value)
            if bits is not None:
                return bits.to_bytes(storage_size, byteorder="little")
            try:
                return struct.pack("<f", value)
            except (OverflowError, struct.error) as exc:
                raise TlaUnsupportedAbiError(f"scalar value for {mlir_type} does not fit in its declared type") from exc
        # Numeric subclasses use their base value. Keep primitive values allocation-free.
        if value_type is not int and value_type is not bool and isinstance(value, int):
            return _pack_scalar_argument(int(value), descriptor, mlir_type, storage_size)
        if value_type is not float and isinstance(value, float):
            return _pack_scalar_argument(float(value), descriptor, mlir_type, storage_size)
        raise TlaUnsupportedAbiError(f"plain Python {value_type.__name__} does not match kernel ABI type {mlir_type}")
    host_type = type(value)
    host_dtype = str(getattr(host_type, "dtype", "")).lower()
    host_is_float = bool(getattr(host_type, "is_float", False))
    type_matches = host_is_float == (descriptor.category is KernelAbiScalarCategory.FLOAT)
    if descriptor.category is KernelAbiScalarCategory.FLOAT:
        if descriptor.float_format is None:
            raise TlaUnsupportedAbiError(f"kernel ABI float scalar {mlir_type} has no format")
        type_matches = type_matches and host_dtype == descriptor.float_format.value
    elif descriptor.category is KernelAbiScalarCategory.INDEX:
        type_matches = type_matches and host_dtype == "index"
    else:
        type_matches = type_matches and int(getattr(host_type, "width", 0)) == descriptor.bit_width
        if descriptor.integer_signedness is KernelAbiIntegerSignedness.SIGNED:
            type_matches = type_matches and bool(getattr(host_type, "signed", False))
        elif descriptor.integer_signedness is KernelAbiIntegerSignedness.UNSIGNED:
            type_matches = type_matches and not bool(getattr(host_type, "signed", True))
    if not type_matches:
        raise TlaUnsupportedAbiError(
            f"typed host scalar {host_dtype or type(value).__name__} does not match kernel ABI type {mlir_type}"
        )
    if descriptor.category is not KernelAbiScalarCategory.FLOAT:
        host_value = getattr(value, "value", None)
        if not isinstance(host_value, (bool, int)):
            raise TlaUnsupportedAbiError(f"kernel ABI scalar {mlir_type} requires a concrete integer host value")
        width = int(getattr(host_type, "width", storage_size * 8))
        if width == 1:
            lower, upper = 0, 1
        elif bool(getattr(host_type, "signed", False)):
            lower, upper = -(1 << (width - 1)), (1 << (width - 1)) - 1
        else:
            lower, upper = 0, (1 << width) - 1
        if int(host_value) < lower or int(host_value) > upper:
            raise TlaUnsupportedAbiError(f"scalar value for {mlir_type} does not fit in its declared type")
    values = _runtime_arg_values(value)
    if len(values) != 1:
        raise TlaUnsupportedAbiError("each logical launch argument must provide exactly one host value")
    bits = int(values[0])
    if bits < 0 or bits >= (1 << (storage_size * 8)):
        raise TlaUnsupportedAbiError(f"scalar value for {mlir_type} does not fit in {storage_size} bytes")
    return bits.to_bytes(storage_size, byteorder="little", signed=False)


def _logical_launch_arg_count(layout: KernelAbiLayout) -> int:
    if not layout.arguments:
        return 0
    return 1 + max(
        (argument.index if argument.logical_index is None else argument.logical_index) for argument in layout.arguments
    )


def _prepare_abi_packer(
    layout: KernelAbiLayout | None, *, expected_entrypoint: str | None = None
) -> _PreparedAbiPacker:
    if expected_entrypoint is None:
        _validate_kernel_abi_layout(layout)
    else:
        _validate_kernel_abi_layout(layout, expected_entrypoint=expected_entrypoint)
    if layout is None:
        raise TlaUnsupportedAbiError("kernel ABI layout is missing")
    logical_count = _logical_launch_arg_count(layout)
    host_offsets: list[int] = []
    host_size = 0
    for argument in layout.arguments:
        host_alignment = 8 if argument.storage_size == 8 else 4
        host_size = ((host_size + host_alignment - 1) // host_alignment) * host_alignment
        host_offsets.append(host_size)
        host_size += argument.storage_size
    host_size = ((host_size + 7) // 8) * 8
    if host_size > _MAX_KERNEL_ABI_PAYLOAD_SIZE:
        raise TlaUnsupportedAbiError("kernel ABI host payload exceeds the supported maximum size")
    all_slots = []
    for index, argument in enumerate(layout.arguments):
        logical_index = argument.index if argument.logical_index is None else argument.logical_index
        start = host_offsets[index]
        end = start + argument.storage_size
        all_slots.append(_PreparedAbiSlot(argument, logical_index, start, end))

    slots: list[_PreparedAbiSlot] = []
    memref_runs: list[_PreparedMemrefRun] = []
    memref_logical_indices: set[int] = set()
    index = 0
    while index < len(all_slots):
        slot = all_slots[index]
        if slot.argument.kind is not KernelAbiArgumentKind.MEMREF_FIELD:
            slots.append(slot)
            index += 1
            continue
        fields = []
        run_start = slot.start
        logical_index = slot.logical_index
        if logical_index in memref_logical_indices:
            raise TlaUnsupportedAbiError("memref fields must form one contiguous group per logical argument")
        memref_logical_indices.add(logical_index)
        previous_end = slot.start
        while index < len(all_slots):
            candidate = all_slots[index]
            argument = candidate.argument
            if (
                argument.kind is not KernelAbiArgumentKind.MEMREF_FIELD
                or candidate.logical_index != logical_index
                or candidate.start != previous_end
            ):
                break
            if argument.field is None:
                raise TlaUnsupportedAbiError(f"kernel ABI memref_field argument {argument.index} requires a field name")
            if argument.mlir_type != slot.argument.mlir_type:
                raise TlaUnsupportedAbiError("memref fields in a logical group must have the same MLIR type")
            fields.append(argument.field)
            previous_end = candidate.end
            index += 1
        field_order = tuple(fields)
        value_indices = None
        run_packer = _DYNAMIC_GM_MEMREF_PACKER
        if field_order != _DYNAMIC_GM_MEMREF_FIELDS:
            # General strided memrefs use 3 + 2R fields, not the
            # rank-4 Dynamic-GM descriptor plus its two origin parameters.
            # Type validity is checked by the compiler; ABI fields define packing.
            rank = (len(field_order) - 3) // 2
            expected = (
                ("allocated", "aligned", "offset")
                + tuple(f"size{dim}" for dim in range(rank))
                + tuple(f"stride{dim}" for dim in range(rank))
            )
            if not 1 <= rank <= 4 or field_order != expected:
                raise TlaUnsupportedAbiError(
                    "memref fields must be one contiguous canonical 13-field run "
                    "or a rank-1..4 descriptor group, "
                    f"got {field_order!r} for {slot.argument.mlir_type}"
                )
            value_indices = tuple(_DYNAMIC_GM_MEMREF_FIELDS.index(field) for field in field_order)
            run_packer = struct.Struct(f"<{len(value_indices)}Q")
        memref_runs.append(
            _PreparedMemrefRun(
                logical_index=logical_index,
                start=run_start,
                packer=run_packer,
                value_indices=value_indices,
            )
        )
    pointer_counts: dict[int, int] = {}
    for slot in slots:
        if slot.argument.kind is KernelAbiArgumentKind.POINTER:
            pointer_counts[slot.logical_index] = pointer_counts.get(slot.logical_index, 0) + 1
    single_pointer_indices = frozenset(logical_index for logical_index, count in pointer_counts.items() if count == 1)
    return _PreparedAbiPacker(
        logical_count,
        host_size,
        tuple(slots),
        tuple(memref_runs),
        single_pointer_indices,
    )


def _pack_launch_args_prepared(
    args: Sequence[Any],
    packer: _PreparedAbiPacker,
    *,
    scratch: "_LaunchScratch | None" = None,
) -> bytes:
    """Pack ``args`` into the host launch payload.

    ``scratch`` selects the steady-state incremental path: a persistent buffer
    is reused, pointer slots are written with ``pack_into``, and scalar slots
    whose value is unchanged since the last call are skipped.  Without
    ``scratch`` a fresh ``bytearray`` is built and every slot is re-encoded.

    A re-entrant call on the same scratch (a provider callback launches the
    same kernel again) gets a private buffer for its own pack, leaving the
    outer pack's slots intact.
    """
    if len(args) != packer.logical_count:
        raise TlaUnsupportedAbiError(
            f"kernel launch argument count does not match ABI layout: got {len(args)}, expected {packer.logical_count}"
        )
    if scratch is not None and scratch.in_use:
        # A pointer/descriptor provider resolved while an outer pack is still
        # writing this buffer re-entered the same executor on this thread.
        # Pack into a private buffer instead of clobbering the outer slots.
        scratch = _LaunchScratch(packer.host_size)
    if scratch is not None:
        scratch.in_use = True
    try:
        return _pack_launch_args_with_scratch(args, packer, scratch)
    finally:
        if scratch is not None:
            scratch.in_use = False


def _pack_launch_args_with_scratch(
    args: Sequence[Any],
    packer: _PreparedAbiPacker,
    scratch: "_LaunchScratch | None",
) -> bytes:
    scalar_sig = scratch.scalar_sig if scratch is not None else None
    payload = scratch.buffer if scratch is not None else bytearray(packer.host_size)
    pointer_values: dict[int, list[int]] | None = None
    single_pointer_indices = packer.single_pointer_indices
    for slot in packer.slots:
        argument = slot.argument
        logical_index = slot.logical_index
        value = args[logical_index]
        if argument.kind is KernelAbiArgumentKind.POINTER:
            if isinstance(value, Numeric) or type(value) in (bool, int, float):
                raise TlaUnsupportedAbiError(f"kernel ABI argument {argument.index} requires a pointer")
            if (
                type(value) is _HostTensor
                and type(value).__c_pointers__ is _HOST_TENSOR_C_POINTERS
                and "__c_pointers__" not in value.__dict__
                and logical_index in single_pointer_indices
            ):
                # Built-in Tensor with no per-instance override: read the
                # address directly instead of building the one-element list
                # ``__c_pointers__`` returns and copying it again.
                value._require_bound()
                try:
                    pointer = int(value.data_ptr)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise TlaUnsupportedAbiError(
                        "Launch argument cannot provide exactly one concrete host value."
                    ) from exc
            else:
                if pointer_values is None:
                    pointer_values = {}
                values = pointer_values.get(logical_index)
                if values is None:
                    values = _runtime_arg_values(value)
                    pointer_values[logical_index] = values
                if len(values) != 1:
                    raise TlaUnsupportedAbiError("each logical launch argument must provide exactly one host value")
                pointer = int(values[0])
            if argument.storage_size != _POINTER_ABI_SIZE:
                raise TlaUnsupportedAbiError(f"unsupported pointer storage size {argument.storage_size}")
            if pointer < 0 or pointer >= (1 << (argument.storage_size * 8)):
                raise TlaUnsupportedAbiError(f"pointer value does not fit in {argument.storage_size} bytes")
            if scratch is not None:
                # Write straight into the persistent buffer; no ``to_bytes`` + slice copy.
                struct.pack_into("<Q", payload, slot.start, pointer)
                continue
            encoded = pointer.to_bytes(argument.storage_size, byteorder="little", signed=False)
        elif argument.kind is KernelAbiArgumentKind.SCALAR:
            if argument.scalar is None:
                raise TlaUnsupportedAbiError(f"kernel ABI scalar argument {argument.index} has no scalar descriptor")
            if scalar_sig is not None:
                signature = _scalar_value_signature(value)
                if signature is not None and scalar_sig.get(slot.start) == signature:
                    # Buffer already holds the correct bytes for this value.
                    continue
                encoded = _pack_scalar_argument(
                    value,
                    argument.scalar,
                    argument.mlir_type,
                    argument.storage_size,
                )
                payload[slot.start : slot.end] = encoded
                if signature is None:
                    scalar_sig.pop(slot.start, None)
                else:
                    scalar_sig[slot.start] = signature
                continue
            encoded = _pack_scalar_argument(
                value,
                argument.scalar,
                argument.mlir_type,
                argument.storage_size,
            )
        else:
            raise TlaUnsupportedAbiError(f"unsupported kernel ABI argument kind {argument.kind!r}")
        payload[slot.start : slot.end] = encoded

    for run in packer.memref_runs:
        value = args[run.logical_index]
        values = value.build_memref_launch_fields()
        if run.value_indices is not None:
            # Projection would hide missing or extra canonical fields.
            field_count = len(values)
            if field_count != len(_DYNAMIC_GM_MEMREF_FIELDS):
                raise TlaUnsupportedAbiError(
                    f"kernel ABI argument {run.logical_index} descriptor provider "
                    f"returned {field_count} fields, expected "
                    f"{len(_DYNAMIC_GM_MEMREF_FIELDS)} canonical fields"
                )
            values = tuple(values[index] for index in run.value_indices)
        run.packer.pack_into(payload, run.start, *values)
    return bytes(payload)


class _LaunchScratch:
    """Per-thread reusable payload buffer for the steady-state launch path.

    ``_pack_launch_args_prepared`` rebuilds the whole host-args ``bytearray`` on
    every call and re-encodes every scalar slot.  On a decode loop the scalars
    (shape/stride tails) are constant across calls while only the pointer slots
    move, so a persistent buffer that re-encodes a scalar only when its value
    changes produces byte-identical payloads for a fraction of the work.

    One instance belongs to one ``JitExecutor`` (one ``abi_packer``, one
    ``host_size``); it lives on a ``threading.local`` so concurrent launches
    each get their own buffer.  ``in_use`` guards against re-entrant launches
    on the same thread (e.g. a pointer provider that launches the same kernel):
    a re-entrant pack falls back to a private buffer instead of reusing this
    one.
    """

    __slots__ = ("buffer", "scalar_sig", "in_use")

    def __init__(self, host_size: int) -> None:
        # Padding between slots stays zero, exactly as a fresh ``bytearray``.
        self.buffer = bytearray(host_size)
        # slot.start -> signature of the scalar value last written there.
        self.scalar_sig: dict[int, tuple] = {}
        # True while a pack is writing this buffer. A provider callback can
        # launch the same kernel again on this thread; the re-entrant pack must
        # not reuse the buffer the outer pack is still filling.
        self.in_use = False


def _scalar_value_signature(value: Any) -> tuple | None:
    """Cheap, comparable signature of a scalar launch argument.

    Equality of signatures guarantees the same ``_pack_scalar_argument`` output,
    so a scratch buffer can skip re-encoding an unchanged scalar slot.  The
    concrete type is part of the signature so a change of declared width still
    re-encodes.  Floats compare by their bit pattern: ``0.0 == -0.0`` but their
    encodings differ.

    Signatures follow the conversion the ABI encoding actually performs, on
    plain values: a Python scalar subclass is reduced with ``int()`` /
    ``float()`` (never its custom ``__eq__``/``__hash__``), and a ``Numeric``
    wrapper is reduced per its family, matching ``IntegerMeta``'s
    ``int(self.value)`` (``bool(self.value)`` for 1-bit) and ``Float``'s
    ``float(self.value)``.  A custom numeric conversion (e.g. an ``int``
    subclass with a scaling ``__float__``) therefore yields a distinct
    signature per encoded value.  Values outside those rules, or whose
    conversion raises, fall back to uncacheable (``None``) so the next call
    re-encodes and reports the error.
    """
    if isinstance(value, Numeric):
        value_type = type(value)
        raw = getattr(value, "value", None)
        try:
            if getattr(value_type, "is_float", False):
                if not isinstance(raw, (bool, int, float)):
                    return None
                # ``Float.__c_pointers__`` encodes ``float(self.value)``.
                raw = struct.pack("<d", float(raw))
            elif getattr(value_type, "is_integer", False):
                if not isinstance(raw, (bool, int)):
                    return None
                # ``IntegerMeta`` encodes ``int(self.value)`` (or ``bool()``
                # for 1-bit); the range check also works on ``int()``.
                if getattr(value_type, "width", 0) == 1:
                    raw = (int(raw), bool(raw))
                else:
                    raw = int(raw)
            else:
                return None
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        value_type, raw = type(value), value
        try:
            if isinstance(raw, bool):
                raw = bool(raw)
            elif isinstance(raw, int):
                raw = int(raw)
            elif isinstance(raw, float):
                raw = struct.pack("<d", float(raw))
            elif type(raw) is not bytes:
                return None
        except (TypeError, ValueError, OverflowError):
            return None
    return (value_type, raw)


def _pack_launch_args(args: Sequence[Any], layout: KernelAbiLayout | None = None) -> bytes:
    return _pack_launch_args_prepared(args, _prepare_abi_packer(layout))


def _append_debug_print_workspace_payload(
    payload: bytes,
    *,
    enabled: bool,
) -> bytes:
    if not enabled:
        return payload
    extension = bytearray(payload)
    _align_payload(extension, _POINTER_ABI_SIZE)
    extension.extend(_DEBUG_PRINT_WORKSPACE_SENTINEL.to_bytes(_POINTER_ABI_SIZE, byteorder="little", signed=False))
    return bytes(extension)


def _validate_kernel_abi_layout(layout: KernelAbiLayout | None, *, expected_entrypoint: str | None = None) -> None:
    if layout is None or layout.schema_version not in (3, 4):
        raise TlaUnsupportedAbiError("A supported compiler-produced kernel ABI layout is required before launch.")
    if not layout.entrypoint.strip():
        raise TlaUnsupportedAbiError("kernel ABI layout entrypoint must be nonempty")
    if expected_entrypoint is not None and layout.entrypoint != expected_entrypoint:
        raise TlaUnsupportedAbiError(
            "kernel ABI layout entrypoint does not match launch artifact: "
            f"{layout.entrypoint!r} != {expected_entrypoint!r}"
        )
    if layout.total_size < 0:
        raise TlaUnsupportedAbiError("kernel ABI layout has an invalid total size")
    if layout.total_size > _MAX_KERNEL_ABI_PAYLOAD_SIZE:
        raise TlaUnsupportedAbiError("kernel ABI payload exceeds the supported maximum size")
    if layout.total_size % 8 != 0:
        raise TlaUnsupportedAbiError("kernel ABI total size must be rounded to 8 bytes")
    logical_count = _logical_launch_arg_count(layout)
    previous_end = 0
    for index, argument in enumerate(layout.arguments):
        if argument.index != index:
            raise TlaUnsupportedAbiError("kernel ABI arguments must be ordered by contiguous index")
        if argument.alignment != 4:
            raise TlaUnsupportedAbiError(f"kernel ABI argument {index} must declare 4-byte alignment")
        if argument.offset < previous_end or argument.offset % 4 != 0:
            raise TlaUnsupportedAbiError(
                f"kernel ABI argument {index} offset must be ordered, non-overlapping, and 4-byte aligned"
            )
        if argument.storage_size <= 0:
            raise TlaUnsupportedAbiError(f"kernel ABI argument {index} storage size must be positive")
        logical_index = argument.index if argument.logical_index is None else argument.logical_index
        if logical_index < 0 or logical_index >= logical_count:
            raise TlaUnsupportedAbiError(f"kernel ABI argument {index} logical_index {logical_index} is out of range")
        if argument.kind is KernelAbiArgumentKind.POINTER:
            if argument.scalar is not None:
                raise TlaUnsupportedAbiError(f"kernel ABI pointer argument {index} cannot have a scalar descriptor")
            if argument.storage_size != _POINTER_ABI_SIZE:
                raise TlaUnsupportedAbiError(f"unsupported pointer storage size {argument.storage_size}")
        elif argument.kind is KernelAbiArgumentKind.MEMREF_FIELD:
            if argument.scalar is not None:
                raise TlaUnsupportedAbiError(
                    f"kernel ABI memref_field argument {index} cannot have a scalar descriptor"
                )
            if argument.field is None:
                raise TlaUnsupportedAbiError(f"kernel ABI memref_field argument {index} requires a field name")
            if argument.storage_size != _POINTER_ABI_SIZE:
                raise TlaUnsupportedAbiError(f"unsupported memref_field storage size {argument.storage_size}")
        elif argument.kind is KernelAbiArgumentKind.SCALAR:
            if argument.scalar is None:
                raise TlaUnsupportedAbiError(f"kernel ABI scalar argument {index} requires a scalar descriptor")
            expected_size = _scalar_storage_size(argument.scalar)
            if argument.storage_size != expected_size:
                raise TlaUnsupportedAbiError(
                    f"kernel ABI scalar {argument.mlir_type} declares unsupported "
                    f"storage size {argument.storage_size}; expected {expected_size}"
                )
        else:
            raise TlaUnsupportedAbiError(f"unsupported kernel ABI argument kind {argument.kind!r}")
        previous_end = argument.offset + argument.storage_size
        if previous_end > layout.total_size:
            raise TlaUnsupportedAbiError(f"kernel ABI argument {index} storage does not fit in payload")
    required_size = ((previous_end + 7) // 8) * 8
    if layout.total_size != required_size:
        raise TlaUnsupportedAbiError("kernel ABI total size is not exactly sufficient for its arguments")


def _prepare_compiled_abi_packer(layout: KernelAbiLayout | None, *, expected_entrypoint: str) -> _PreparedAbiPacker:
    try:
        return _prepare_abi_packer(layout, expected_entrypoint=expected_entrypoint)
    except TlaUnsupportedAbiError as exc:
        raise TlaKernelCompileError(f"Invalid compiler-produced kernel ABI descriptor: {exc}") from exc


def _capture_c_stdout(launch: Callable[[], None]) -> str:
    libc = ctypes.CDLL(None)
    with _NATIVE_PRINT_TENSOR_STDOUT_LOCK:
        sys.stdout.flush()
        libc.fflush(None)
        saved_stdout = os.dup(1)
        try:
            with tempfile.TemporaryFile(mode="w+b") as captured:
                os.dup2(captured.fileno(), 1)
                try:
                    launch()
                finally:
                    libc.fflush(None)
                    sys.stdout.flush()
                    os.dup2(saved_stdout, 1)
                captured.seek(0)
                return captured.read().decode("utf-8", errors="replace")
        finally:
            os.close(saved_stdout)


def _print_tensor_decode_error(detail: str) -> TlaExecutionError:
    return TlaExecutionError(f"tla.print_tensor native initialization or decoding failed: {detail}")


def _parse_native_print_tensor_records(output: str) -> list[_NativePrintTensorRecord]:
    records: list[_NativePrintTensorRecord] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("tla.print:"):
            continue
        match = _NATIVE_PRINT_TENSOR_RECORD_RE.fullmatch(line)
        if match is None:
            raise _print_tensor_decode_error("malformed native record")
        shape = tuple(int(item.strip()) for item in match.group("shape").split(","))
        desc = int(match.group("desc")) if match.group("desc") is not None else None
        if desc is not None and desc >= 2**32:
            raise _print_tensor_decode_error("malformed native record")
        records.append(
            _NativePrintTensorRecord(
                native_dtype=match.group("dtype"),
                position=match.group("position"),
                declared_count=int(match.group("count")),
                values_text=match.group("values"),
                shape=shape,
                call=int(match.group("call")),
                block=int(match.group("block")),
                subblock=(int(match.group("subblock")) if match.group("subblock") is not None else None),
                desc=desc,
            )
        )
    return records


def _print_tensor_integer_bounds(dtype: str, spec: _PrintTensorDTypeSpec) -> tuple[int, int]:
    if spec.minimum is None or spec.maximum is None:
        raise TlaExecutionError(f"tla.print tensor dtype metadata is missing integer bounds (dtype={dtype})")
    return spec.minimum, spec.maximum


def _decode_print_tensor_record_values(record: _NativePrintTensorRecord, *, dtype: str) -> list[float | int]:
    spec = _PRINT_TENSOR_DTYPES[dtype]
    items = [item.strip() for item in record.values_text.split(",")] if record.values_text.strip() else []
    if len(items) != record.declared_count:
        raise _print_tensor_decode_error(
            f"payload count is {len(items)}, record declares {record.declared_count}",
        )
    if spec.numeric_kind == "float":
        if any(_FLOAT_LITERAL_RE.fullmatch(item) is None for item in items):
            raise _print_tensor_decode_error(f"invalid {dtype} numeric syntax")
        return [float(item) for item in items]
    if any(_INTEGER_LITERAL_RE.fullmatch(item) is None for item in items):
        raise _print_tensor_decode_error(f"invalid {dtype} numeric syntax")
    values = [int(item, 10) for item in items]
    minimum, maximum = _print_tensor_integer_bounds(dtype, spec)
    if any(value < minimum or value > maximum for value in values):
        raise _print_tensor_decode_error(f"{dtype} integer value outside [{minimum}, {maximum}]")
    return values


def _decode_native_print_tensor_records(
    output: str,
    *,
    metadata: Sequence[_PrintTensorMetadata],
    block_count: int = 1,
    expected_subblocks: tuple[int | None, ...] = (None,),
) -> list[tuple[_PrintTensorMetadata, _NativePrintTensorRecord, list[float | int]]]:
    records = _parse_native_print_tensor_records(output)
    expected_metadata = {item.call: item for item in metadata}
    valid_blocks = set(range(block_count))
    valid_subblocks = set(expected_subblocks)
    record_values: dict[int, list[float | int]] = {}
    malformed_identities: set[tuple[int, int, int | None]] = set()
    for record in records:
        identity = (record.call, record.block, record.subblock)
        metadata_item = expected_metadata.get(record.call)
        dtype = (
            metadata_item.dtype
            if metadata_item is not None
            else _PRINT_TENSOR_DTYPES_BY_NATIVE.get(record.native_dtype)
        )
        if dtype is None:
            malformed_identities.add(identity)
            continue
        try:
            record_values[id(record)] = _decode_print_tensor_record_values(record, dtype=dtype)
        except TlaExecutionError:
            malformed_identities.add(identity)
    if malformed_identities:
        raise _print_tensor_decode_error(f"malformed records {_sort_print_tensor_identities(malformed_identities)}")

    # A dynamic branch can produce no record and a loop can repeat one. Native
    # output is therefore best-effort: validate every observed record without
    # requiring a one-to-one correspondence with statically lowered calls.
    identities = [(record.call, record.block, record.subblock) for record in records]
    unexpected_identities = _sort_print_tensor_identities(
        {
            identity
            for identity in identities
            if (
                identity[0] not in expected_metadata
                or identity[1] not in valid_blocks
                or identity[2] not in valid_subblocks
            )
        }
    )
    if unexpected_identities:
        raise _print_tensor_decode_error(
            f"unexpected call/block/subblock identities {unexpected_identities}",
        )

    mismatches: dict[str, set[tuple[int, int, int | None]]] = {
        "native dtype": set(),
        "position": set(),
        "declared count": set(),
        "shape": set(),
    }
    for record in records:
        identity = (record.call, record.block, record.subblock)
        item = expected_metadata[record.call]
        if record.native_dtype != _PRINT_TENSOR_DTYPES[item.dtype].native_name:
            mismatches["native dtype"].add(identity)
        if record.position != item.position:
            mismatches["position"].add(identity)
        if item.count is not None and record.declared_count != item.count:
            mismatches["declared count"].add(identity)
        if (
            len(record.shape) != len(item.shape)
            or any(extent < 1 for extent in record.shape)
            or math.prod(record.shape) < record.declared_count
            or any(
                expected != -1 and expected != actual for expected, actual in zip(item.shape, record.shape, strict=True)
            )
        ):
            mismatches["shape"].add(identity)
    for label, mismatch in mismatches.items():
        if mismatch:
            raise _print_tensor_decode_error(f"unexpected {label} records {_sort_print_tensor_identities(mismatch)}")

    return [(expected_metadata[record.call], record, record_values[id(record)]) for record in records]


def _sort_print_tensor_identities(
    identities: Iterable[tuple[int, int, int | None]],
) -> list[tuple[int, int, int | None]]:
    return sorted(
        identities,
        key=lambda identity: (
            identity[0],
            identity[1],
            -1 if identity[2] is None else identity[2],
        ),
    )


def _format_print_tensor_record(
    values: Sequence[float | int],
    *,
    shape: Sequence[int],
    dtype: str = "f32",
    call: int | None = None,
    block: int | None = None,
    position: str | None = None,
    subblock: int | None = None,
    desc: int | None = None,
) -> str:
    spec = _PRINT_TENSOR_DTYPES.get(dtype)
    if spec is None:
        raise TlaExecutionError(f"tla.print tensor formatting failed (dtype={dtype}): unsupported dtype")
    count = len(values)
    rendered_shape = ",".join(str(int(extent)) for extent in shape)
    if spec.numeric_kind == "float":
        rendered_values = ", ".join(str(float(value)) for value in values)
    else:
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise TlaExecutionError(
                f"tla.print tensor formatting failed (dtype={dtype}): integer dtype requires integer values"
            )
        minimum, maximum = _print_tensor_integer_bounds(dtype, spec)
        if any(value < minimum or value > maximum for value in values):
            raise TlaExecutionError(
                f"tla.print tensor formatting failed (dtype={dtype}): integer value outside [{minimum}, {maximum}]"
            )
        rendered_values = ", ".join(str(value) for value in values)
    public_dtype = "float32" if dtype == "f32" else dtype
    identity = "" if call is None else f"call={call} block={block} "
    rendered_desc = f"desc={desc} " if desc is not None else ""
    rendered_position = f"position={position} " if position is not None else ""
    rendered_subblock = f"subblock={subblock} " if subblock is not None else ""
    return (
        f"tla.print {identity}{rendered_desc}dtype={public_dtype} "
        f"{rendered_position}{rendered_subblock}"
        f"shape=[{rendered_shape}] count={count} "
        f"values=[{rendered_values}]"
    )


def compile_option_from_kwargs(kwargs: Mapping[str, Any]) -> TlaCompileOption:
    """Build compile options from Host compile/launch kwargs.

    Public arch selection::

        tla.compile(fn, *args, options="--npu-arch 3510")

    Add `-g` to include device source locations for instruction profiling.
    AIC/AIV is not a Host compile knob; it is inferred from lowered MLIR.
    Cache / cache dir / force-recompile / IR dump use env vars
    (``CATLASS_DSL_CACHE``, ``CATLASS_DSL_CACHE_DIR``, ``CATLASS_DSL_FORCE_RECOMPILE``,
    ``CATLASS_DSL_PRINT_IR``, ``CATLASS_DSL_KEEP``, ``CATLASS_DSL_DUMP_DIR``).
    """
    parsed_options = _parse_compile_options_from_str(kwargs.get("options"))
    npu_arch = str(parsed_options.get("npu_arch", DEFAULT_NPU_ARCH))
    target_arch = _resolve_npu_arch(npu_arch)
    # Placeholder until ``_resolve_compile_option_from_metadata`` reads core type.
    arch_scope = _arch_scope_for_target(target_arch=target_arch, core_type="aiv")
    _, core_type = _parse_arch_scope(arch_scope)
    cache_dir_env = os.getenv("CATLASS_DSL_CACHE_DIR")
    return TlaCompileOption(
        cache_enabled=_env_truthy("CATLASS_DSL_CACHE", default="1"),
        cache_dir=(Path(cache_dir_env).expanduser().resolve() if cache_dir_env else None),
        force_recompile=_env_truthy("CATLASS_DSL_FORCE_RECOMPILE", default="0"),
        kernel_mode=core_type,
        arch_scope=arch_scope,
        # Asking to keep the pass dump is asking for it to be produced, so the
        # token alone is enough; CATLASS_DSL_PRINT_IR stays an independent knob.
        print_ir=(
            _env_truthy("CATLASS_DSL_PRINT_IR", default="0")
            or "tla-passes" in _parse_keep_tokens(os.getenv("CATLASS_DSL_KEEP", ""))
        ),
        debug_info="-g" in parsed_options,
        cce_disable_asc_reserved_ubuf="cce_disable_asc_reserved_ubuf" in parsed_options,
        cce_disable_vf_stack_reserved_ubuf="cce_disable_vf_stack_reserved_ubuf" in parsed_options,
    )


def compile_option_for_launch(
    compile_option: TlaCompileOption,
) -> TlaCompileOption:
    if compile_option.cache_dir is not None:
        return compile_option
    if compile_option.cache_enabled:
        return replace(compile_option, cache_dir=_default_cache_dir())
    temp_dir = Path(tempfile.mkdtemp(prefix="tla-dsl-kernel-")).resolve()
    return replace(compile_option, cache_enabled=False, cache_dir=temp_dir)


def _resolve_compile_option_from_metadata(
    compile_option: TlaCompileOption, metadata: KernelRuntimeMetadata
) -> TlaCompileOption:
    return replace(
        compile_option,
        kernel_mode=metadata.kernel_mode,
        arch_scope=_arch_scope_for_target(
            target_arch=metadata.target_arch,
            core_type="aic" if metadata.is_mixed else metadata.kernel_mode,
        ),
    )


def _cache_key(
    *,
    tlair_mlir: str,
    entrypoint: str,
    compile_option: TlaCompileOption,
    compiler_bridge_path: Path | None,
    target: TlaKernelTarget,
    extern_compile_specs: Sequence[ExternCompileSpec] = (),
    communication_inputs: Sequence[Path] = (),
) -> str:
    extern_compile_environment = None if not extern_compile_specs else _ascendc_compile_environment_identity()
    extern_compile_identities = sorted(
        (
            _extern_source_sha256(spec.source),
            tuple(sorted(spec.core_types)),
            tuple(str(path) for path in spec.include_dirs),
        )
        for spec in extern_compile_specs
    )
    key_payload = {
        "debug_print_workspace_abi_revision": _DEBUG_PRINT_WORKSPACE_ABI_REVISION,
        "print_tensor_workspace_abi_revision": _PRINT_TENSOR_WORKSPACE_ABI_REVISION,
        "cache_abi_version": _ONLINE_CACHE_ABI_VERSION,
        "entrypoint": entrypoint,
        "kernel_mode": compile_option.kernel_mode,
        "arch_scope": compile_option.arch_scope,
        "cce_arch": target.cce_arch,
        "compiler_bridge": str(compiler_bridge_path) if compiler_bridge_path else None,
        "hivmc_backend": "in-process",
        "compiler_bridge_fingerprint": _tool_fingerprint(compiler_bridge_path),
        "mlir": tlair_mlir,
        "print_ir": compile_option.print_ir,
        "cce_disable_asc_reserved_ubuf": compile_option.cce_disable_asc_reserved_ubuf,
        "cce_disable_vf_stack_reserved_ubuf": compile_option.cce_disable_vf_stack_reserved_ubuf,
        # Fixed HIVMC override; bump with ``_ONLINE_CACHE_ABI_VERSION`` if changed.
        "cce_vf_auto_sync": "fused",
        "cce_enable_dynamic_misched": True,
        "cce_vf_aa_between_iters": False,
        "extern_compile_specs": extern_compile_identities,
        "extern_compile_environment": extern_compile_environment,
    }
    if communication_inputs:
        key_payload["communication_inputs"] = [(str(path), _tool_fingerprint(path)) for path in communication_inputs]
    if compile_option.debug_info:
        key_payload["debug_info"] = True
    if "tla.arch.get_system_cycle" in tlair_mlir:
        key_payload["system_counter_build"] = _system_counter_build_id()
    elif "!tla.vector_x2<" in tlair_mlir or re.search(
        r'"tla\.(?:abs|neg|adds?|subs?|muls?|divs?|mins?|bitwise_(?:and|or|xor|not))"'
        r"\([^\n]*!tla\.vector<(?:[0-9]+|\?)xu?i64>"
        r'|"tla\.maxs?"\([^\n]*!tla\.vector<(?:[0-9]+|\?)xui64>',
        tlair_mlir,
    ):
        key_payload["b64_vector_helper_build"] = _system_counter_build_id()
    elif re.search(
        r'"tla\.simt_(?:sin|cos|tan|asin|acos|atan|sinh|cosh|tanh|erfc|erfinv|expm1|signbit|log1p|rsqrt|fma|rem|isnan|isinf|isfinite)"'
        r'|"tla\.arch\.popc"',
        tlair_mlir,
    ):
        key_payload["simt_math_helper_build"] = _system_counter_build_id()
    # The generic TLAIR prints the cast and its operand and result types on one line.
    if "!tla.f8e8m0" in tlair_mlir and any(
        '"tla.cast"' in line and "!tla.f8e8m0" in line for line in tlair_mlir.splitlines()
    ):
        # Covers the 0x00 decoding fix and saturation of BF16 infinities.
        key_payload["e8m0_cast_revision"] = 2
    return hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _extern_source_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _tool_version(binary: Path) -> str:
    try:
        proc = subprocess.run([str(binary), "--version"], check=False, capture_output=True, text=True)
    except OSError:
        return "unknown"
    text = (proc.stdout or "") + (proc.stderr or "")
    text = text.strip()
    if not text:
        return f"exit:{proc.returncode}"
    return text.splitlines()[0][:200]


def _string_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tool_fingerprint(binary: Path | None) -> str:
    if binary is None:
        return "unresolved"
    try:
        stat = binary.stat()
    except OSError:
        return "missing"
    try:
        digest = _file_sha256(binary)
    except OSError:
        return f"stat:{stat.st_size}:{stat.st_mtime_ns}"
    return f"{stat.st_size}:{stat.st_mtime_ns}:{digest}"


def _default_cache_dir() -> Path:
    cache = os.getenv("CATLASS_DSL_CACHE_DIR")
    if cache:
        return Path(cache).expanduser().resolve()
    xdg = os.getenv("XDG_CACHE_HOME")
    if xdg:
        return (Path(xdg) / "catlass").expanduser().resolve()
    return (Path.home() / ".cache" / "catlass").resolve()


def _write_pass_ir_dump(pass_dump_path: Path, text: str) -> None:
    """Write the pass IR dump to its cache path.

    Export to ``CATLASS_DSL_DUMP_DIR`` is the ``tla-passes`` keep token's job,
    which names the file after the kernel; this used to mirror here too, under
    one unstemmed name that two kernels sharing a dump directory would
    overwrite in turn.
    """
    pass_dump_path.write_text(text)


def _parse_keep_tokens(raw: str) -> frozenset[str]:
    """Parse ``CATLASS_DSL_KEEP`` into canonical artifact tokens.

    Tokens (comma-separated, case-insensitive), one per artifact:
      tla-ir        — frontend TLA IR (``*.tlair.mlir``)
      tla-passes    — the TLA pass pipeline, before/after each pass
                      (``*.tla-passes.mlir``); turns the pipeline's IR printing
                      on, which is the one token that costs compile work
      hivmc-input   — the MLIR handed to hivmc (``*.mlir``)
      kernel        — device object (``*.o``)
      all           — expand to every token above

    Each token enables only the work its own artifact needs, so asking for one
    artifact never produces another.  Unknown tokens are ignored, which retires
    the former ``ir`` and ``ir-debug`` spellings: ``ir-debug`` stood for two
    artifacts at once, and keeping it as an alias for the pair would have made it
    turn IR printing on for callers who never asked for the pass dump.
    """
    tokens = frozenset(t.strip().lower() for t in raw.split(",") if t.strip())
    if "all" in tokens:
        return _KEEP_CANONICAL_TOKENS
    return tokens & _KEEP_CANONICAL_TOKENS


def _resolve_keep_dump_dir(tokens: frozenset[str]) -> Path | None:
    """Resolve the ``CATLASS_DSL_DUMP_DIR`` (or CWD) target for kept artifacts."""
    if not tokens:
        return None
    dump_dir_env = os.getenv("CATLASS_DSL_DUMP_DIR")
    dump_dir = Path(dump_dir_env).expanduser().resolve() if dump_dir_env else Path.cwd().resolve()
    dump_dir.mkdir(parents=True, exist_ok=True)
    return dump_dir


def _write_early_tlair_dump(stem: str, tlair_mlir: str) -> None:
    """Flush the frontend TLA IR before any CANN-dependent compile step.

    The frontend IR is complete as soon as the kernel has been lowered, which
    happens before the bridge extension and hivmc are resolved.  Writing it
    here keeps ``CATLASS_DSL_KEEP=tla-ir`` useful without a CANN
    installation, and keeps the dump available when a later stage fails.
    ``_copy_kept_artifacts`` rewrites the same file with identical content once
    a compile succeeds.
    """
    tokens = _parse_keep_tokens(os.getenv("CATLASS_DSL_KEEP", ""))
    if "tla-ir" not in tokens:
        return
    try:
        dump_dir = _resolve_keep_dump_dir(tokens)
    except OSError as exc:
        print(
            f"warning: could not write TLA IR dump for {stem}: {exc}",
            file=sys.stderr,
        )
        return
    if dump_dir is None:
        return
    try:
        (dump_dir / f"{stem}.tlair.mlir").write_text(tlair_mlir)
    except OSError as exc:
        print(
            f"warning: could not write TLA IR dump for {stem}: {exc}",
            file=sys.stderr,
        )


def _write_early_lowering_dump(stem: str, lowered_llvm: str | None, pass_ir_dump: str | None) -> None:
    """Flush available TLA pass pipeline artifacts before the device-code step.

    Companion to ``_write_early_tlair_dump`` one stage later: the lowered MLIR
    and the pass-by-pass dump are complete once the pipeline succeeds, which is
    still before hivmc is needed. A failing pipeline has only the pass-by-pass
    dump, but it is still exported for ``tla-passes``. ``_copy_kept_artifacts``
    rewrites the same files with identical content once a compile succeeds.
    """
    tokens = _parse_keep_tokens(os.getenv("CATLASS_DSL_KEEP", ""))
    try:
        dump_dir = _resolve_keep_dump_dir(tokens)
    except OSError as exc:
        print(
            f"warning: could not write lowered IR dump for {stem}: {exc}",
            file=sys.stderr,
        )
        return
    if dump_dir is None:
        return
    if "hivmc-input" in tokens and lowered_llvm:
        try:
            (dump_dir / f"{stem}.mlir").write_text(lowered_llvm)
        except OSError as exc:
            print(
                f"warning: could not write lowered IR dump for {stem}: {exc}",
                file=sys.stderr,
            )
            return
    if "tla-passes" in tokens and pass_ir_dump:
        try:
            (dump_dir / f"{stem}.tla-passes.mlir").write_text(pass_ir_dump)
        except OSError as exc:
            print(
                f"warning: could not write lowered IR dump for {stem}: {exc}",
                file=sys.stderr,
            )


def _copy_kept_artifacts(compiled: "JitCompiledFunction") -> None:
    """Copy selected compile artifacts to DUMP_DIR (or CWD) when KEEP is set."""
    tokens = _parse_keep_tokens(os.getenv("CATLASS_DSL_KEEP", ""))
    dump_dir = _resolve_keep_dump_dir(tokens)
    if dump_dir is None:
        return
    artifacts = compiled.artifacts
    stem = compiled.entrypoint or compiled.cache_key
    if "hivmc-input" in tokens:
        (dump_dir / f"{stem}.mlir").write_text(artifacts.LLVM)
    if "tla-ir" in tokens:
        (dump_dir / f"{stem}.tlair.mlir").write_text(artifacts.MLIR)
    if "tla-passes" in tokens and artifacts.PASS_IR_DUMP:
        (dump_dir / f"{stem}.tla-passes.mlir").write_text(artifacts.PASS_IR_DUMP)
    if "kernel" in tokens:
        kernel_binary_data = getattr(compiled.jit_module, "kernel_binary_data", None)
        if kernel_binary_data is not None:
            (dump_dir / f"{stem}.o").write_bytes(kernel_binary_data)
        elif artifacts.BINARY.exists():
            shutil.copy2(artifacts.BINARY, dump_dir / f"{stem}.o")


def _parse_arch_scope(arch_scope: str) -> tuple[str, str]:
    try:
        return _parse_arch_scope_impl(arch_scope)
    except ValueError as exc:
        raise TlaExecutionError(str(exc)) from exc


def _core_type_from_arch_scope(arch_scope: str) -> str:
    return _parse_arch_scope(arch_scope)[1]


def _arch_scope_for_target(*, target_arch: str, core_type: str) -> str:
    try:
        return _arch_scope_for_target_impl(target_arch=target_arch, core_type=core_type)
    except ValueError as exc:
        raise TlaExecutionError(str(exc)) from exc


def _resolve_kernel_target(compile_option: TlaCompileOption) -> TlaKernelTarget:
    target_arch, core_type = _parse_arch_scope(compile_option.arch_scope)
    try:
        return _get_kernel_target(
            target_arch=target_arch,
            core_type=core_type,
            arch_scope=compile_option.arch_scope,
        )
    except ValueError as exc:
        raise TlaExecutionError(str(exc)) from exc


def _resolve_ccec() -> Path:
    """Resolve ``ccec`` from PATH / ``ASCEND_HOME_PATH`` after ``set_env.sh``."""
    which = shutil.which("ccec")
    if which:
        return Path(which).resolve()
    ascend_home = os.getenv("ASCEND_HOME_PATH")
    if ascend_home:
        candidate = Path(ascend_home).expanduser().resolve() / "bin" / "ccec"
        if candidate.exists():
            return candidate.resolve()
    raise TlaBackendCompilerNotFoundError(
        "ccec not found on PATH. Source the CANN toolkit set_env.sh so user "
        "Ascend C external functions can be compiled."
    )


def _ascendc_builtin_include_dirs(ascend_home: Path) -> list[Path]:
    asc_root = (ascend_home / "asc").resolve()
    highlevel_api = asc_root.parent / "ascendc" / "include" / "highlevel_api"
    return [
        path.resolve()
        for path in (
            ascend_home / "include",
            asc_root,
            asc_root / "impl" / "adv_api",
            asc_root / "impl" / "basic_api",
            asc_root / "impl" / "basic_api" / "reg_compute",
            asc_root / "impl" / "c_api",
            asc_root / "impl" / "micro_api",
            asc_root / "impl" / "simt_api",
            asc_root / "impl" / "utils",
            asc_root / "include",
            asc_root / "include" / "adv_api",
            asc_root / "include" / "adv_api" / "matmul",
            asc_root / "include" / "aicpu_api",
            asc_root / "include" / "basic_api",
            asc_root / "include" / "basic_api" / "reg_compute",
            asc_root / "include" / "c_api",
            asc_root / "include" / "interface",
            asc_root / "include" / "micro_api",
            asc_root / "include" / "simt_api",
            asc_root / "include" / "tiling",
            asc_root / "include" / "utils",
            asc_root / "include" / "utils" / "debug",
            ascend_home / "include" / "ascendc" / "highlevel_api",
            highlevel_api,
            Path(__file__).resolve().parents[3] / "include",
        )
        if path.is_dir()
    ]


def _ascendc_compiler_inputs() -> tuple[Path, list[Path]]:
    compiler = _resolve_ccec()
    ascend_home_env = os.getenv("ASCEND_HOME_PATH")
    if not ascend_home_env:
        raise TlaBackendCompilerNotFoundError(
            "ASCEND_HOME_PATH is not set. Source the CANN toolkit set_env.sh so Ascend C headers can be found."
        )
    ascend_home = Path(ascend_home_env).expanduser().resolve()
    return compiler, _ascendc_builtin_include_dirs(ascend_home)


def _resolve_extern_targets(
    *,
    core_types: Iterable[str],
    target_arch: str,
) -> tuple[TlaKernelTarget, ...]:
    core_types = frozenset(core_types)
    if not core_types:
        raise TlaKernelCompileError("external source has no call target")
    unsupported = core_types.difference(("aic", "aiv"))
    if unsupported:
        raise TlaKernelCompileError(f"unsupported external function core types: {sorted(unsupported)}")

    targets = tuple(
        _get_kernel_target(target_arch=target_arch, core_type=core_type)
        for core_type in ("aic", "aiv")
        if core_type in core_types
    )
    return targets


def _ascendc_compile_environment_identity() -> dict[str, object]:
    """Return the resolved Ascend C compile environment tracked by the cache."""

    compiler, builtin_include_dirs = _ascendc_compiler_inputs()
    return {
        "ccec": str(compiler),
        "ccec_version": _tool_version(compiler),
        "ccec_fingerprint": _tool_fingerprint(compiler),
        "builtin_include_dirs": [str(path) for path in builtin_include_dirs],
    }


def _parse_ascendc_depfile(depfile: Path, *, cwd: Path) -> set[Path]:
    try:
        dependency_text = re.sub(r"\\\r?\n", " ", depfile.read_text(encoding="utf-8")).split(":", 1)[1]
        raw_paths = shlex.split(dependency_text, comments=False, posix=True)
    except (OSError, IndexError, ValueError) as exc:
        raise TlaKernelCompileError(f"invalid CCEC dependency file {depfile}: {exc}") from exc

    dependencies: set[Path] = set()
    for raw_path in raw_paths:
        path = Path(raw_path.replace("$$", "$"))
        dependencies.add((path if path.is_absolute() else cwd / path).resolve())
    return dependencies


def _snapshot_extern_dependency_groups(
    dependency_groups: Mapping[tuple[str, str], frozenset[Path]],
    *,
    builtin_include_roots: Sequence[Path] = (),
) -> list[dict[str, object]]:
    unique_dependencies = {path for dependencies in dependency_groups.values() for path in dependencies}
    dependency_snapshots: dict[Path, dict[str, object]] = {}
    for path in unique_dependencies:
        if any(path.is_relative_to(root) for root in builtin_include_roots):
            stat = path.stat()
            dependency_snapshots[path] = {
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        else:
            dependency_snapshots[path] = {
                "path": str(path),
                "sha256": _file_sha256(path),
            }
    return [
        {
            "source_sha256": source_sha256,
            "target": target,
            "dependency_snapshots": [
                dependency_snapshots[path] for path in sorted(dependency_groups[(source_sha256, target)], key=str)
            ],
        }
        for source_sha256, target in sorted(dependency_groups)
    ]


def _ascendc_extern_base_command(
    source_path: Path,
    *,
    user_include_dirs: Sequence[Path],
) -> list[str]:
    compiler, builtin_include_dirs = _ascendc_compiler_inputs()
    command = [
        str(compiler),
        "-O2",
        "-x",
        "cce",
        "--cce-auto-sync=off",
        "--cce-aicore-only",
        "--cce-generic-addrspace=off",
        str(source_path),
        "-DCATLASS_ARCH=3510",
        "-DTILING_KEY_VAR",
        "-Wno-ignored-attributes",
        "-std=c++17",
    ]
    for include_dir in (*user_include_dirs, *builtin_include_dirs):
        command.extend(["-I", str(include_dir)])
    return command


def _parse_ascendc_dependencies(
    depfile: Path,
    *,
    cwd: Path,
    source_path: Path,
) -> set[Path]:
    source_path = source_path.resolve()
    return {dependency for dependency in _parse_ascendc_depfile(depfile, cwd=cwd) if dependency != source_path}


def _scan_ascendc_extern_source_dependencies(
    source: str,
    *,
    source_index: int,
    targets: Sequence[TlaKernelTarget],
    user_include_dirs: Sequence[Path],
) -> dict[str, frozenset[Path]]:
    with tempfile.TemporaryDirectory(prefix="catlass-extern-deps-") as temp_dir:
        scan_dir = Path(temp_dir)
        source_path = scan_dir / f"extern.{source_index}.cpp"
        source_path.write_text(source, encoding="utf-8")
        command = _ascendc_extern_base_command(
            source_path,
            user_include_dirs=user_include_dirs,
        )

        dependencies_by_target: dict[str, frozenset[Path]] = {}
        for target in targets:
            depfile = scan_dir / f"extern.{source_index}.{target.arch_scope}.scan.d"
            scan_command = [
                *command,
                f"--cce-aicore-arch={target.cce_arch}",
                "-M",
                "-MF",
                str(depfile),
            ]
            _run_checked(
                scan_command,
                label=f"ccec external source dependency scan {source_index}",
                cwd=scan_dir,
            )
            dependencies_by_target[target.arch_scope] = frozenset(
                _parse_ascendc_dependencies(
                    depfile,
                    cwd=scan_dir,
                    source_path=source_path,
                )
            )
        return dependencies_by_target


def _compile_ascendc_extern_source(
    source: str,
    *,
    source_index: int,
    artifact_dir: Path,
    targets: Sequence[TlaKernelTarget],
    user_include_dirs: Sequence[Path],
) -> tuple[tuple[Path, ...], dict[str, frozenset[Path]]]:
    # ``targets`` is produced by ``_resolve_extern_targets`` in the compile path.
    targets = tuple(targets)
    assert 1 <= len(targets) <= 2
    source_path = artifact_dir / f"extern.{source_index}.cpp"
    source_path.write_text(source, encoding="utf-8")
    command = _ascendc_extern_base_command(
        source_path,
        user_include_dirs=user_include_dirs,
    )
    command.extend(
        [
            "-emit-llvm",
            "-c",
            "-mllvm",
            "-disable-llvm-optzns",
        ]
    )

    outputs_and_depfiles = tuple(
        (
            artifact_dir / f"extern.{source_index}.{target.arch_scope}.bc",
            artifact_dir / f"extern.{source_index}.{target.arch_scope}.d",
        )
        for target in targets
    )
    dependencies_by_target: dict[str, frozenset[Path]] = {}
    for target, (output, depfile) in zip(targets, outputs_and_depfiles, strict=True):
        target_command = [
            *command,
            f"--cce-aicore-arch={target.cce_arch}",
            "-MD",
            "-MF",
            str(depfile),
            "-MT",
            str(output),
            "-o",
            str(output),
        ]
        _run_checked(
            target_command,
            label=f"ccec external source {source_index}",
            cwd=artifact_dir,
        )
        if not output.exists():
            raise TlaKernelCompileError(f"ccec completed but external source bitcode was not created at {output}")
        dependencies_by_target[target.arch_scope] = frozenset(
            _parse_ascendc_dependencies(
                depfile,
                cwd=artifact_dir,
                source_path=source_path,
            )
        )
        depfile.unlink()

    return (
        tuple(output.resolve() for output, _ in outputs_and_depfiles),
        dependencies_by_target,
    )


def _append_bisheng_options(compile_option: TlaCompileOption) -> str:
    """Build the ``--append-bisheng-options`` value forwarded to bisheng."""
    reserve_flags = []
    if compile_option.cce_disable_asc_reserved_ubuf:
        reserve_flags.append("--cce-disable-asc-reserved-ubuf")
    if compile_option.cce_disable_vf_stack_reserved_ubuf:
        reserve_flags.extend(["-mllvm", "-cce-vf-stack-size=0"])
    # VF auto-sync (whole-kernel; later ``-mllvm`` overrides HIVMC's injected
    # ``global``). Always force ``fused``; no developer override knob.
    reserve_flags.extend(["-mllvm", "--cce-vf-auto-sync=fused"])
    # Dynamic scheduling (whole-kernel). Kept in the same options string so a
    # single occurrence reaches bisheng.
    reserve_flags.extend(["-mllvm", "-cce-enable-dynamic-misched=true"])
    # Work around the `ccec` cross-iteration alias analysis crash, which is
    # set to `true` by default in hivmc-a5, will cause the ccec compilation to
    # fail in some cases. So we force it to `false` here.
    reserve_flags.extend(["-mllvm", "-cce-vf-aa-between-iters=false"])
    # hivmc has no option of its own for these; it forwards whatever this
    # carries on to bisheng, which is where they are understood.
    return " ".join(reserve_flags)


def _hivmc_stamp_attrs(metadata: KernelRuntimeMetadata, bitcodes: str) -> list[tuple[str, str]]:
    """Validate print-bitcode ABI and return ``(attr-name, raw-path)`` pairs.

    The C++ side builds the HIVM bitcode attribute from the raw path, so no
    MLIR/JSON string escaping is involved and paths with non-ASCII characters
    work unchanged.
    """
    if _select_bc_aggregate_variant(metadata) == "normal" and not any(
        ".icache." in Path(path).name for path in bitcodes.split(",")
    ):
        return []
    if metadata.uses_tensor_print:
        helper_core = metadata.print_helper_core
        for core in ("aic", "aiv") if helper_core == "both" else (helper_core,):
            candidates = [
                Path(path)
                for path in bitcodes.split(",")
                if Path(path).name
                in {
                    f"meta_op.{core}.print.c310.bc",
                    f"meta_op.{core}.print.icache.c310.bc",
                }
            ]
            if len(candidates) != 1:
                raise TlaRuntimeUnavailableError(f"C310 {core} aggregate print tensor bitcode was not selected")
            if _PRINT_TENSOR_HELPER_ABI_MARKER not in candidates[0].read_bytes():
                raise TlaRuntimeUnavailableError(
                    "C310 aggregate print tensor bitcode does not provide the required ABI marker"
                )
    attrs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_path in bitcodes.split(","):
        path = Path(raw_path)
        attr = _HIVM_TEMPLATE_BITCODE_ATTRS.get(path.name)
        if attr is None or attr[0] in seen:
            continue
        seen.add(attr[0])
        attrs.append((attr[0], str(path)))
    return attrs


def _select_bc_aggregate_variant(
    static_metadata: KernelRuntimeMetadata,
) -> str:
    """Select one BC aggregate variant for all cores after lowering on a cache miss."""
    if (
        static_metadata.uses_scalar_print
        or static_metadata.uses_tensor_print
        or static_metadata.uses_debug_tunnel
        or static_metadata.uses_simt_print
    ):
        return "print"
    return "normal"


def _resolve_hivm_template_bitcode(
    compile_option: TlaCompileOption,
    *,
    variant: str = "print",
    icache_cores: frozenset[str] = frozenset(),
) -> str:
    if icache_cores:
        return _get_bc_paths(compile_option.kernel_mode, variant=variant, icache_cores=icache_cores)
    return _get_bc_paths(compile_option.kernel_mode, variant=variant)


def _run_checked(
    command: list[str],
    *,
    label: str,
    cwd: Path,
    stdin_text: str | None = None,
) -> None:
    try:
        subprocess.run(
            command,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            input=stdin_text,
        )
    except subprocess.CalledProcessError as exc:
        compiler_output = tuple(output for output in (exc.stderr or "", exc.stdout or "") if output.strip())
        raise TlaKernelCompileError(
            f"{label} failed with exit code {exc.returncode}",
            compiler_output=compiler_output,
            verbose_detail=(
                f"{label} failed with exit code {exc.returncode}\n"
                f"cmd: {' '.join(command)}\n"
                f"stdout:\n{exc.stdout or ''}\n"
                f"stderr:\n{exc.stderr or ''}"
            ),
        ) from None


def _run_tla_lowering_to_mlir(
    *,
    lowered_module: Any | None,
    mlir_path: Path,
    compile_option: TlaCompileOption | None = None,
    pipeline_extension: Any = None,
) -> Any:
    return _run_typed_bridge_to_mlir(
        lowered_module=lowered_module,
        mlir_path=mlir_path,
        compile_option=compile_option,
        pipeline_extension=pipeline_extension,
    )


def _validate_vf_debug_environment(lowered_module: Any, compile_option: "TlaCompileOption | None") -> None:
    """VF debug bitcode uses CANN's default reserved-UB buffer address."""
    operation = getattr(lowered_module, "operation", None)
    if operation is None:
        return

    def has_vf_print(op: Any, in_vf: bool = False) -> bool:
        in_vf = in_vf or (op.name == "tla.vec.func" and str(op.attributes["mode"]).strip('"') == "simd")
        if in_vf and op.name in {
            "tla.debug_print",
            "tla.print_vector",
            "tla.print_tensor",
        }:
            return True
        return any(
            has_vf_print(child, in_vf) for region in op.regions for block in region.blocks for child in block.operations
        )

    if not has_vf_print(operation):
        return
    if compile_option is not None and (
        compile_option.cce_disable_asc_reserved_ubuf or compile_option.cce_disable_vf_stack_reserved_ubuf
    ):
        raise TlaKernelCompileError(
            "Printing inside SIMD vec.func requires CANN's default reserved UB; "
            "neither reserved-UB disabling option may be enabled."
        )
    ascend_home = os.getenv("ASCEND_HOME_PATH")
    if not ascend_home or not (Path(ascend_home) / "asc/include/utils/debug/asc_printf.h").is_file():
        raise TlaKernelCompileError(
            "Printing inside SIMD vec.func requires the CANN VF debug headers (asc/include/utils/debug/asc_printf.h)."
        )


def _mark_ub_reserve_released(lowered_module: Any, compile_option: "TlaCompileOption | None") -> None:
    """Tell the pass the caller took the compiler's 8 KB UB reserve.

    The UB ceiling is enforced in ``tla-lower-ptr``, which sees only the module
    -- bisheng options never reach it. Without this a kernel that legitimately
    fills the whole buffer, having asked for the reserve, is refused before the
    host can say otherwise.

    Only both switches together release it; one alone leaves the other half of
    the reserve in place, and assuming otherwise would let a kernel through that
    faults at launch instead of failing to compile.
    """
    if compile_option is None:
        return
    if not (compile_option.cce_disable_asc_reserved_ubuf and compile_option.cce_disable_vf_stack_reserved_ubuf):
        return
    from catlass._mlir import ir as mlir_ir

    operation = getattr(lowered_module, "operation", None)
    if operation is None:
        return
    with lowered_module.context:
        operation.attributes["tla.ub_reserve_released"] = mlir_ir.UnitAttr.get()


def _run_typed_bridge_to_mlir(
    *,
    lowered_module: Any | None,
    mlir_path: Path,
    compile_option: TlaCompileOption | None = None,
    pipeline_extension: Any = None,
) -> Any:
    if lowered_module is None:
        raise TlaCompilerBridgeUnavailableError(
            "Python runtime compilation requires a live MLIR module. String TLA MLIR lowering is not supported."
        )
    _validate_vf_debug_environment(lowered_module, compile_option)
    _mark_ub_reserve_released(lowered_module, compile_option)
    try:
        # Host surface is a single PRINT_IR switch; bridge still takes
        # pass-print flags — enable full pipeline dump when requested.
        print_ir = bool(compile_option.print_ir) if compile_option else False
        result = lower_tlair_module_to_mlir(
            lowered_module,
            pipeline_extension=pipeline_extension,
            mlir_print_ir_before=(),
            mlir_print_ir_after=(),
            mlir_print_ir_before_all=print_ir,
            mlir_print_ir_after_all=print_ir,
        )
    except BridgeUnavailableError as exc:
        raise TlaCompilerBridgeUnavailableError(str(exc)) from exc
    except BridgeLoweringError as exc:
        raise TlaKernelCompileError(
            "In-process Tla compiler bridge failed.",
            diagnostics=exc.diagnostics,
            pass_ir_dump=exc.pass_ir_dump,
            diagnostic_input_mlir=exc.input_mlir,
        ) from None
    except Exception as exc:
        raise TlaKernelCompileError(f"In-process Tla compiler bridge failed.\nerror:\n{exc}") from exc
    mlir_path.write_text(result.lowered_mlir)
    return result


def _load_manifest(path: Path) -> dict[str, Any] | None:
    try:
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError("cache manifest must be an object")
        return manifest
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        _LOG.warning("Cannot read compilation cache at %s; rebuilding: %s", path, exc)
        return None


def _manifest_generation(manifest: Mapping[str, Any]) -> str:
    """Stable identity for one published manifest generation."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _read_verified_manifest_artifact(path: Path, manifest: Mapping[str, Any], field: str) -> bytes:
    name = manifest.get(field)
    artifact_sha256 = manifest.get("artifact_sha256")
    if not isinstance(name, str) or not name:
        raise ValueError(f"cache manifest has no {field} artifact name")
    if not isinstance(artifact_sha256, dict):
        raise ValueError("cache manifest has no artifact_sha256 map")
    expected = artifact_sha256.get(name)
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"cache manifest has no artifact_sha256 for {name}")
    content = path.read_bytes()
    if not content:
        raise ValueError(f"cached artifact {name} is empty")
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"cached artifact {name} does not match manifest sha256")
    return content


def _manifest_extern_dependency_groups_match_current_files(
    manifest: Mapping[str, Any],
    *,
    current_dependency_groups: Mapping[tuple[str, str], frozenset[Path]],
) -> bool:
    groups = manifest.get("extern_dependency_groups")
    if not isinstance(groups, list):
        return False
    try:
        manifest_groups = {
            (group["source_sha256"], group["target"]): {
                Path(snapshot["path"]): snapshot for snapshot in group["dependency_snapshots"]
            }
            for group in groups
        }
        # Check the (source, target)s match or not.
        if set(manifest_groups) != set(current_dependency_groups):
            return False
        # Check the dependencies path for each (source, target) match or not.
        for key, current_dependencies in current_dependency_groups.items():
            if set(manifest_groups[key].keys()) != set(current_dependencies):
                return False
        # Check the dependency snapshots for each path match or not.
        all_dependency_snapshots = {
            path: snapshot for dependencies in manifest_groups.values() for path, snapshot in dependencies.items()
        }
        for path, snapshot in all_dependency_snapshots.items():
            if "sha256" in snapshot:
                if _file_sha256(path) != snapshot["sha256"]:
                    return False
            else:
                stat = path.stat()
                if stat.st_size != snapshot["size"] or stat.st_mtime_ns != snapshot["mtime_ns"]:
                    return False
        return True
    except (KeyError, TypeError, OSError):
        return False


def _scan_extern_dependency_groups(
    extern_compile_specs: Sequence[ExternCompileSpec], target_arch: str
) -> dict[tuple[str, str], frozenset[Path]]:
    # Re-resolve every source/target so a newly shadowing header changes its
    # dependency group even when the previously selected file is intact.
    groups: dict[tuple[str, str], frozenset[Path]] = {}
    for source_index, spec in enumerate(extern_compile_specs):
        dependencies_by_target = _scan_ascendc_extern_source_dependencies(
            spec.source,
            source_index=source_index,
            targets=_resolve_extern_targets(core_types=spec.core_types, target_arch=target_arch),
            user_include_dirs=spec.include_dirs,
        )
        source_sha256 = _extern_source_sha256(spec.source)
        for target_name, dependencies in dependencies_by_target.items():
            groups[(source_sha256, target_name)] = dependencies
    return groups


def _load_current_extern_cache_manifest(
    path: Path,
    *,
    cache_key: str,
    target_arch: str,
    extern_compile_specs: Sequence[ExternCompileSpec],
    current_dependency_groups: Mapping[tuple[str, str], frozenset[Path]] | None = None,
) -> dict[str, Any] | None:
    manifest = _load_manifest(path)
    if manifest is not None and isinstance(manifest.get("extern_dependency_groups"), list):
        if current_dependency_groups is None:
            current_dependency_groups = _scan_extern_dependency_groups(extern_compile_specs, target_arch)
        if _manifest_extern_dependency_groups_match_current_files(
            manifest,
            current_dependency_groups=current_dependency_groups,
        ):
            return manifest
    _drop_memory_cached_function(cache_key)
    return None


def _cache_manifest_has_current_debug_print_workspace_abi(
    manifest: Mapping[str, Any],
) -> bool:
    return manifest.get("debug_print_workspace_abi_revision") == _DEBUG_PRINT_WORKSPACE_ABI_REVISION


def _cache_manifest_has_current_print_tensor_workspace_abi(
    manifest: Mapping[str, Any],
) -> bool:
    return manifest.get("print_tensor_workspace_abi_revision") == _PRINT_TENSOR_WORKSPACE_ABI_REVISION


def _cache_manifest_has_current_workspace_abis(
    manifest: Mapping[str, Any],
) -> bool:
    return (
        _cache_manifest_has_current_debug_print_workspace_abi(manifest)
        and _cache_manifest_has_current_print_tensor_workspace_abi(manifest)
        and manifest.get("debug_tunnel_state_abi_revision") == _DEBUG_TUNNEL_STATE_ABI_REVISION
    )


def _runtime_metadata_from_manifest(manifest: Mapping[str, Any], *, entrypoint: str) -> KernelRuntimeMetadata | None:
    try:
        metadata = KernelRuntimeMetadata.from_dict(manifest.get("runtime_metadata"))
        if metadata.entrypoint != entrypoint:
            return None
        return metadata
    except (KeyError, TypeError, ValueError):
        # Recompile old/incomplete metadata; never infer missing launch facts
        # from cached IR text or interpret them as a kernel without printing.
        return None


def _prepared_kernel_abi_from_manifest(
    manifest: Mapping[str, Any], *, expected_entrypoint: str | None = None
) -> tuple[KernelAbiLayout, _PreparedAbiPacker]:
    if "kernel_abi" not in manifest or manifest["kernel_abi"] is None:
        raise TlaKernelCompileError(
            "Cached artifact has no compiler-produced kernel_abi descriptor; "
            "the cache predates the current kernel ABI contract."
        )
    try:
        layout = kernel_abi_from_dict(manifest["kernel_abi"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TlaKernelCompileError(f"Invalid cached kernel ABI descriptor: {exc}") from exc
    if layout is None:
        raise TlaKernelCompileError("Invalid cached kernel ABI descriptor: decoded to no layout")
    try:
        packer = _prepare_abi_packer(
            layout,
            expected_entrypoint=(
                expected_entrypoint if expected_entrypoint is not None else str(manifest.get("entrypoint", ""))
            ),
        )
    except TlaUnsupportedAbiError as exc:
        raise TlaKernelCompileError(f"Invalid cached kernel ABI descriptor: {exc}") from exc
    return layout, packer


def _kernel_abi_from_manifest(
    manifest: Mapping[str, Any], *, expected_entrypoint: str | None = None
) -> KernelAbiLayout:
    layout, _ = _prepared_kernel_abi_from_manifest(manifest, expected_entrypoint=expected_entrypoint)
    return layout


def _env_truthy(name: str, *, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    return value in {"1", "true", "yes", "on", "y"}


from .base_dsl.runtime.ascend import (  # noqa: E402
    launch_kernel as launch_kernel,
    load_acl as load_acl,
    load_binary as load_binary,
)
