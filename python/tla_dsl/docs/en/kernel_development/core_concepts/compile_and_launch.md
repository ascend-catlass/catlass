---
nav_order: 45
---

# Compile and Launch

This document describes the behavior observable on the Host side when using `tla.compile` and launching a kernel, including compile samples,
the compilation cache, repeated launches, and stream selection. For how to create a Host tensor, see
[Python Tensor Integration](tensor_binding.md); for the complete interface signatures, see the
[Program Lifecycle Reference](../../api/runtime/index.md).

For how to pass composite arguments such as tuple/list and dataclass, see [Structured Kernel Arguments](structured_arguments.md).

---

## Basic Flow

First compile using Host tensors as type samples, then launch with tensors bound to real NPU buffers:

```python
import torch
import torch_npu
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

# vadd is a function decorated with @tla.kernel.
torch.npu.set_device(0)
a = torch.rand(64, dtype=torch.float32, device="npu")
b = torch.rand(64, dtype=torch.float32, device="npu")
out = torch.zeros(64, dtype=torch.float32, device="npu")

ta = from_dlpack(a, layout_tag=tla.arch.RowMajor)
tb = from_dlpack(b, layout_tag=tla.arch.RowMajor)
tout = from_dlpack(out, layout_tag=tla.arch.RowMajor)

compiled = tla.compile(vadd, ta, tb, tout, options="--npu-arch 3510")
compiled(ta, tb, tout, block_num=1)
torch.npu.synchronize()
```

The arguments to `tla.compile` determine the compiled type of the kernel. The compile samples can be
real tensors bound with `from_dlpack`, or `make_fake_tensor` without a device pointer; at launch you must pass
tensors bound to real NPU buffers.

The default layout is static, and information such as shape and stride participates in compilation. If the same compiled artifact
must handle different shapes, properly mark the dynamic dimensions on the Host tensors used for compilation and launch; see
[Static and Dynamic Layout](layout.md).

---

## Organizing a Kernel in a Class Instance

Store compile-time configuration such as tile size, stage count, or vector length
on an instance alongside the kernel and its compile entry. Define the kernel as
an instance method. Its first argument, `self`, is omitted from the launch ABI,
and reads of `self.attr` fold to constants at compile time.

```python
from functools import cache

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor

VL_ELE = 64               # SIMD vector length for f32


class VectorAddWithStaticLength:
    """gm_c = gm_a + gm_b，The length n_ele is fixed at compile time."""

    def __init__(self, n_ele: int, vl_ele: int = VL_ELE) -> None:
        self.n_ele = n_ele
        self.vl_ele = vl_ele

    @tla.jit
    def __call__(self, gm_a, gm_b, gm_c):
        self.kernel(gm_a, gm_b, gm_c)

    @tla.kernel
    def kernel(self, gm_a, gm_b, gm_c):
        ub_a = tla.make_tensor_like(
            tla.allocate(self.n_ele, tla.Float32, tla.AddressSpace.ub, 256),
            gm_a, tla.arch.RowMajor,
        )
        ...                                    # The rest of the kernel is omitted.

        with tla.vec.func(mode="simd"):
            for i in tla.range(self.n_ele // self.vl_ele):
                ...                            # The upper bound is a compile-time constant.

    @staticmethod
    @cache
    def compile(n_ele: int, vl_ele: int = VL_ELE):
        fake = make_fake_tensor(tla.Float32, (n_ele,), (1,))
        return tla.compile(
            VectorAddWithStaticLength(n_ele, vl_ele), fake, fake, fake,
            options="--npu-arch 3510",
        )


compiled = VectorAddWithStaticLength.compile(n_ele=384)
compiled(gm_a, gm_b, gm_c, block_num=1)
```

### Writing the Compile Entry

| Form | How the entry is resolved | When to use it |
| --- | --- | --- |
| `tla.compile(instance, gm_a, gm_b, gm_c)` | Uses the class's own `@tla.jit __call__` and compiles the kernel method it forwards to in one statement. The method may have any name. | Default form |
| `tla.compile(instance.kernel, gm_a, gm_b, gm_c)` | Selects the kernel method directly. Access through the instance binds that instance as the receiver. | Choose one kernel when the class defines multiple kernels. |

Both forms produce the same compiled artifact. The instance is inserted as
the first compile-time sample and bound to the kernel's `self` parameter. It
occupies no launch ABI slot. `n_ele` and `vl_ele` are compile-time inputs.
Instances with different configuration values produce different compiled
artifacts. Pass `gm_a`, `gm_b`, and `gm_c` as tensors at launch.

See [vector_add_with_static_length.py](../../../../../../examples/python/tla_dsl/dsl_tutorials/kernel_in_class/vector_add_with_static_length.py) for the full runnable sample.

Constraints:

- A kernel's first parameter named `self` carries compile-time configuration
  and occupies no launch ABI slot. Position and name identify the receiver
  even when the function is defined outside a class. A parameter named `cls`
  requires a classmethod host.
- An `@tla.jit __call__` entry must consist of a single forward to
  `self.<kernel>(...)` and pass its own arguments in order.

Invalid entry diagnostics:

| Condition | Diagnostic |
| --- | --- |
| The class defines no `@tla.jit __call__`. | `declares no @tla.jit __call__`, with a valid form. |
| `__call__` is more than a single forward. | Identifies the statement count, keyword arguments, arguments other than its own parameter names, or incorrect argument order. |
| The target is not an `@tla.kernel` method of the class. | `not one of that class's @tla.kernel methods` |
| The forwarded argument count differs from the kernel's runtime argument count. | `forwards N parameters to 'kernel', which takes M (self excluded)` |

---

## Objects the User Needs to Know

The following objects are encountered during compilation and launch:

| Object | How to obtain it | How the user uses it |
|------|----------|--------------|
| `TlaJitFunction` | obtained after a Python function is decorated with `@tla.kernel` | as the first argument of `tla.compile`; usually does not need to be constructed manually |
| `JitCompiledFunction` | the return value of `tla.compile(...)` | call it directly to launch the kernel; the first call lazily creates the executor, and later calls reuse it |
| `JitExecutor` | created internally by `JitCompiledFunction` on its first launch | carries the loaded binary and launch state; the user does not need to construct or call it directly |
| `TlaExecutionResult` | returned after calling `compiled(...)` | inspect the run information of this launch; computation results are still written to the kernel's output tensors |

### `JitCompiledFunction`

`JitCompiledFunction` represents the result of one `tla.compile`. It holds device-independent compiled artifacts,
but when it is first returned it has not yet created an executor or loaded a binary.

Common user operations include:

- `compiled(*args, block_num=...)`: launch using the internal executor; the executor is created only on the first call,
  and later calls reuse it;
- `compiled.cache_key`: inspect the cache key for this compilation;
- `compiled.kernel_binary_path`: inspect the device binary path;
- `compiled.artifacts`: inspect compilation artifact information such as MLIR, backend IR, and cache directory during debugging.

Every call to `tla.compile(...)` returns a new `JitCompiledFunction`. Even if the compilation cache is hit, the new
object does not inherit the executor or launch state already created by the old object.

### `JitExecutor`

`JitExecutor` is the execution object used internally by `JitCompiledFunction`. On the first call to `compiled(...)`
it loads the binary; later calls reuse the same executor and loaded execution state.

```python
result = compiled(ta, tb, tout, block_num=1)
```

The user does not need to obtain or call `JitExecutor` directly. Repeated launches, argument passing, and stream selection are all done through
`JitCompiledFunction`.

Objects such as `JitModule` and `ExecutionArgs` carry the launch information prepared by the framework. Ordinary users do not need to directly
construct or modify them; use `tla.compile(...)` for compilation, and call the return value directly at launch.

---

## Compilation Cache

The compilation cache is enabled by default. Every call to `tla.compile` first generates the compilation
representation from the kernel and the compiled type samples, and computes a cache key from it. The main contents affecting the cache key include:

- the kernel code, and compile-time inputs such as static shape and `constexpr`;
- the kernel mode, target architecture, and compilation options;
- the compilation toolchain and runtime ABI version;
- external Ascend C source files used by the kernel.

Device pointers, input data, `block_num`, and stream are launch state and do not enter the cache key. Therefore, merely
switching input buffers does not trigger recompilation; changing the static shape, `constexpr`, target architecture, or kernel code
usually produces a new key.

The cache is looked up in the following order:

1. **Read the disk manifest**: read `manifest.json` to identify the currently published cache generation. Kernels using `tla.extern` also rescan and validate external source dependencies; the scan runs outside the cache lock, and the manifest is checked again for changes before reading artifacts.
2. **Reuse the in-process cache**: when both the key and the disk manifest generation match, reuse that generation's verified binary bytes and launch descriptors.
3. **Restore the disk cache**: when there is no in-process hit, read the disk artifacts and validate their SHA-256 hashes recorded in the manifest, runtime metadata, and launch ABI before restoring the in-process cache.
4. **Recompile**: when no reusable generation is available, run the backend compilation and publish new disk artifacts and a manifest.

Multiple processes can share the cache directory set by `CATLASS_DSL_CACHE_DIR` on a file system that supports cross-process locking with `flock` and atomic file replacement. Each process compiles in a private temporary directory, takes an exclusive lock on the cache entry to publish its artifacts, and replaces `manifest.json` last. Processes that miss the same cache entry may each compile the kernel.

When the disk manifest is missing or corrupt, the old in-process cache is not reused. When restoring from disk, missing files, an expired cache version, failed artifact validation, and an invalid launch ABI are treated as cache misses; a writable cache is rebuilt automatically. A valid read-only cache remains reusable; an error is reported if recompilation is needed but the cache is not writable. During concurrent publication, readers retry to obtain a consistent cache snapshot and report an error when the wait limit is exceeded, rather than using artifacts from different generations.

Whether or not the cache is hit, every explicit call to `tla.compile(...)` returns a new
`JitCompiledFunction`:

| Reused | Not reused |
|------|------|
| the compiled device binary and its launch descriptor | previously created executor |
| compilation diagnostics and artifact information in the cache | loaded execution state and stream |

In other words, a cache hit only saves the repeated backend compilation; it does not carry the executor or stream used by the previous launch
into the new `JitCompiledFunction`.

Common cache switches are listed below; for the complete list see [Environment Variables](env_vars.md):

| Environment variable | Effect |
|------|------|
| `CATLASS_DSL_CACHE=0` | disable the compilation cache |
| `CATLASS_DSL_CACHE_DIR=/path/to/cache` | specify the disk cache directory |
| `CATLASS_DSL_FORCE_RECOMPILE=1` | ignore the existing cache and force recompilation |

---

## First Launch and Repeated Launch

| Call pattern | Behavior |
|------|------|
| first call to `compiled(...)` | lazily create the executor and load the binary |
| another call to the same `compiled(...)` | reuse the executor and the loaded execution state |

For repeated launches, reuse `compiled` directly:

```python
compiled(ta, tb, tout, block_num=1)
compiled(ta2, tb2, tout2, block_num=1)
```

---

## Selecting a Stream

When `stream=` is not passed explicitly, the executor queries the current NPU stream on its device at **every launch**.
Therefore the same executor can follow changes in the stream context:

```python
with torch.npu.stream(stream_a):
    compiled(ta, tb, tout, block_num=1)

with torch.npu.stream(stream_b):
    compiled(ta2, tb2, tout2, block_num=1)
```

When `stream=` is passed explicitly, that argument takes precedence. A stream change does not trigger recompilation and does not create a new
executor.

---

## Usage Recommendations

- Repeated launches: reuse the same `compiled(...)` directly.
- Different streams: reuse the same `compiled` and switch the stream context before launching.
- Type samples only: compile with `make_fake_tensor` and switch to real bound tensors at launch.
- Reuse across shapes: properly mark the dynamic layout; do not rely on the cache ignoring static shape differences.
- Encapsulate configuration in instance attributes and pass the instance as the first argument to `tla.compile`.
