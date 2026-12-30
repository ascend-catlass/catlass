---
nav_order: 95
---

<!--
Manually maintained English Language reference.
The page follows the same structure as the SIMD language reference.
-->

# One-Sided Remote Memory Access

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

`tla_dist.rma` provides scalar `p/g`, blocking and non-blocking tile transfers, and SIMT transfers in warp or block scope.

## Symbols on this page

| Symbol | Description |
|------|------|
| [`tla_dist.p`](#tla_dist.p) | Write one scalar to symmetric GM on a selected PE. |
| [`tla_dist.g`](#tla_dist.g) | Read one scalar from symmetric GM on a selected PE. |
| [`tla_dist.put`](#tla_dist.put) | Blocking tile write that returns after completion. |
| [`tla_dist.get`](#tla_dist.get) | Blocking tile read that returns after the local destination is written. |
| [`tla_dist.put_nbi`](#tla_dist.put_nbi) | Submit a non-blocking tile write. |
| [`tla_dist.get_nbi`](#tla_dist.get_nbi) | Submit a non-blocking tile read. |
| [`tla_dist.put_warp`](#tla_dist.put_warp) | Blocking MTE write in warp scope. |
| [`tla_dist.get_warp`](#tla_dist.get_warp) | Blocking MTE read in warp scope. |
| [`tla_dist.put_block`](#tla_dist.put_block) | Blocking MTE write in block scope. |
| [`tla_dist.get_block`](#tla_dist.get_block) | Blocking MTE read in block scope. |
| [`tla_dist.put_nbi_warp`](#tla_dist.put_nbi_warp) | Non-blocking MTE or UDMA write in warp scope. |
| [`tla_dist.get_nbi_warp`](#tla_dist.get_nbi_warp) | Non-blocking MTE or UDMA read in warp scope. |
| [`tla_dist.put_nbi_block`](#tla_dist.put_nbi_block) | Non-blocking MTE or UDMA write in block scope. |
| [`tla_dist.get_nbi_block`](#tla_dist.get_nbi_block) | Non-blocking MTE or UDMA read in block scope. |
| [`RemoteCopyParams`](#remotecopyparams) | Base type for transport parameter objects. |
| [`MTERemoteCopyParams`](#mteremotecopyparams) | MTE transport parameters. |
| [`UDMARemoteCopyParams`](#udmaremotecopyparams) | UDMA queue and submission-policy parameters. |
| [`RDMARemoteCopyParams`](#rdmaremotecopyparams) | RDMA queue and completion-resource parameters. |
| [`Action`](#action) | Immediate, deferred, or batch-submit policy for UDMA requests. |
| [`Order`](#order) | UDMA WQE ordering domain. |
| [`UDMAOpConfig`](#udmaopconfig) | Compile-time UDMA WQE configuration. |
| [`SubmitState`](#submitstate) | Kernel-local state for a UDMA batch. |

## Common constraints

- Remote endpoints must be in SHMEM symmetric GM.
- Views have logical rank 1 or 2 and matching source/destination dtypes. Blocking `put/get` and SIMT variants require statically known logical extents and physically contiguous storage; scalar-region `put_nbi/get_nbi` require `RowMajor` with innermost stride `1` and allow strided 2D rows.
- Scalar-vector `put/get/put_nbi/get_nbi` calls are issued from the AIV scalar body.
- UDMA/RDMA NBI requests require `quiet` on the same PE/QP before queue or data reuse.
- MTE GM-to-UB results require an MTE2 dependency before consumption. Reusing an MTE3 source or workspace requires an MTE3-to-MTE2 dependency.

<a id="tla_dist.p"></a>

## `tla_dist.p`

**Source:** [`rma.p`](../../../../../catlass/tla_dist/rma.py)

Description:

Write one scalar to a one-element symmetric-GM tensor on the target PE.

Prototype:

```python
tla_dist.p(dst: tla.Tensor, src: Numeric | float, pe: IndexLike) -> None
```

Parameters:

- `dst` (`tla.Tensor`): One-element symmetric-GM destination on the target PE.
- `src` (`Numeric | float`): Scalar value to write. A tensor is not accepted.
- `pe` (`IndexLike`): Target PE.

Constraints:

- May be called from scalar vector scope or a `tla.vec.func(mode="simt")` scope.
- Supports Float16, BFloat16, Float32, Int8/16/32/64, and UInt8/16/32/64. Float64 is not supported.

Synchronization scope:

- The scalar operation completes its own write. It is not a team or all-PE barrier, and it does not create a remote-consumer ready protocol.

Effect scope:

- One scalar symmetric-GM word on the selected PE is updated by the calling AIV or SIMT thread.

Example:

```python
@tla.kernel
def write_scalar(flag: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        tla_dist.p(flag, 1, peer)
```

<a id="tla_dist.g"></a>

## `tla_dist.g`

**Source:** [`rma.g`](../../../../../catlass/tla_dist/rma.py)

Description:

Read one scalar from a one-element symmetric-GM tensor on the target PE and return it.

Prototype:

```python
tla_dist.g(src: tla.Tensor, pe: IndexLike) -> Numeric
```

Parameters:

- `src` (`tla.Tensor`): One-element symmetric-GM source on the target PE.
- `pe` (`IndexLike`): Target PE.

Constraints:

- May be called from scalar vector scope or a `tla.vec.func(mode="simt")` scope.
- The source must be a one-element symmetric-GM view. Type restrictions match `p`.

Synchronization scope:

- The calling AIV or SIMT thread waits for this scalar read result. It is not a team or all-PE barrier.

Effect scope:

- One scalar value is read from the selected PE and returned to the caller. No remote memory is modified.

Example:

```python
@tla.kernel
def read_scalar(flag: tla.Tensor, out: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        out[0] = tla_dist.g(flag, peer)
```

<a id="tla_dist.put"></a>

## `tla_dist.put`

**Source:** [`rma.put`](../../../../../catlass/tla_dist/rma.py)

Description:

Write a local tile to symmetric GM on `pe` and wait for the request to complete. The source tile and communication resources may be reused after return.

Prototype:

```python
tla_dist.put(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

Parameters:

- `dst`: Remote symmetric-GM destination view.
- `src`: Local GM view. A local UB view is also allowed in SIMT thread scope.
- `pe`: Target PE.
- `params`: MTE, UDMA, or RDMA parameters in scalar vector scope. Omit in a SIMT thread and use MTE.

Constraints:

- Scalar-vector scope supports GM-to-GM only and requires an explicit workspace and event ID.
- Blocking `put/get` support `Float16`, `BFloat16`, `Float32`, and signed or unsigned `Int8/16/32/64`; `Float64` is not supported.
- GM-to-GM workspace requirements are 128 Byte minimum and source-dtype matching for MTE, 256 Byte minimum for UDMA, and 128 Byte minimum for RDMA; the workspace base must be 32-byte aligned.
- Blocking UDMA requires `Action.IMMEDIATE` and the default `UDMAOpConfig`.
- The transferred count is the smaller source/destination element count and must be a positive `uint32`-range value.

Synchronization scope:

- The calling AIV waits for this one PE/QP transfer. It does not synchronize any other AIV or PE.

Effect scope:

- One tile in symmetric GM on the selected PE is overwritten or updated according to the selected transport parameters.

Example:

```python
@tla.kernel
def blocking_put(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0
        )
        tla_dist.put(dst, src, peer, params)
```

<a id="tla_dist.get"></a>

## `tla_dist.get`

**Source:** [`rma.get`](../../../../../catlass/tla_dist/rma.py)

Description:

Read a tile from symmetric GM on `pe` into a local destination and wait for completion. The destination tile can be consumed after return.

Prototype:

```python
tla_dist.get(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

Parameters:

- `dst`: Local GM destination. A local UB destination is also allowed in SIMT thread scope.
- `src`: Remote symmetric-GM source view.
- `pe`: PE that owns the source.
- `params`: MTE, UDMA, or RDMA parameters in scalar vector scope. Omit in a SIMT thread and use MTE.

Constraints:

- Scalar-vector scope supports GM-to-GM only and requires an explicit workspace and event ID.
- Blocking `put/get` support `Float16`, `BFloat16`, `Float32`, and signed or unsigned `Int8/16/32/64`; `Float64` is not supported.
- GM-to-GM workspace requirements are 128 Byte minimum and source-dtype matching for MTE, 256 Byte minimum for UDMA, and 128 Byte minimum for RDMA; the workspace base must be 32-byte aligned.
- The destination tile is ready for local consumption after return.

Synchronization scope:

- The calling AIV waits for this one PE/QP read. It does not synchronize any other AIV or PE.

Effect scope:

- One local destination tile is written with data read from the selected PE.

Example:

```python
@tla.kernel
def blocking_get(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.RDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0
        )
        tla_dist.get(dst, src, peer, params)
```

<a id="tla_dist.put_nbi"></a>

## `tla_dist.put_nbi`

**Source:** [`rma.put_nbi`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a tile write and return before completion. UDMA/RDMA requires `quiet` before queue or source reuse. MTE requires its corresponding pipe dependency.

Prototype:

```python
tla_dist.put_nbi(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

Parameters:

- `dst`, `src`, and `pe`: Same endpoint roles as `put`.
- `params`: Select MTE, UDMA, or RDMA. In SIMT thread scope omit `params` and use MTE. Scalar GM-to-GM transfers require a workspace and event ID. Direct UB transfers may omit them.

Constraints:

- Scalar-region `put_nbi` requires `RowMajor` tensors with innermost stride `1`, and supports `Float16`, `BFloat16`, `Float32`, `Float64`, and signed or unsigned `Int8/16/32/64`. SIMT thread scope requires statically sized contiguous views and does not support `Float64`.
- UDMA and RDMA NBI support GM-to-GM only.
- MTE GM-to-GM requires a 32-byte-aligned UB workspace of the same dtype as `src`, large enough to hold the transferred tile with each row padded up to a multiple of 32 Byte.
- `MTERemoteCopyParams(compact=True)` is valid only for UB-to-GM `put_nbi`; multi-row non-compact UB-to-GM transfers require a 32-byte-aligned UB row stride.

Synchronization scope:

- Submission does not wait. `quiet` waits the selected PE/QP for UDMA/RDMA, while MTE uses pipe dependencies before source or workspace reuse.

Effect scope:

- One tile is queued for writing to symmetric GM on the selected PE. Remote consumption still needs a separate ready protocol.

Example:

```python
@tla.kernel
def nonblocking_put(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.RDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0
        )
        tla_dist.put_nbi(dst, src, peer, params)
        tla_dist.quiet(peer, params)
```

<a id="tla_dist.get_nbi"></a>

## `tla_dist.get_nbi`

**Source:** [`rma.get_nbi`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a tile read from remote symmetric GM and return before completion. Complete the matching synchronization before consuming the local destination.

Prototype:

```python
tla_dist.get_nbi(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

Parameters:

- `dst`, `src`, and `pe`: Same endpoint roles as `get`.
- `params`: Select MTE, UDMA, or RDMA. In SIMT thread scope omit `params` and use MTE. GM-to-GM transfers require a workspace and event ID.

Constraints:

- Scalar-region `get_nbi` requires `RowMajor` tensors with innermost stride `1`, and supports `Float16`, `BFloat16`, `Float32`, `Float64`, and signed or unsigned `Int8/16/32/64`. SIMT thread scope requires statically sized contiguous views and does not support `Float64`.
- UDMA and RDMA NBI support GM-to-GM only.
- MTE GM-to-GM requires a 32-byte-aligned UB workspace of the same dtype as `src`, large enough to hold the transferred tile with each row padded up to a multiple of 32 Byte.
- Multi-row direct MTE GM-to-UB transfers require a 32-byte-aligned UB row stride, and MTE GM-to-UB results require an MTE2 dependency before consumption.

Synchronization scope:

- Submission does not wait. `quiet` waits the selected PE/QP for UDMA/RDMA, while MTE2 protects the local destination before consumption.

Effect scope:

- One local tile is queued for filling from the selected PE.

Example:

```python
@tla.kernel
def nonblocking_get(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, params: tla_dist.params.UDMARemoteCopyParams):
    with tla.vector():
        tla_dist.get_nbi(dst, src, peer, params)
        tla_dist.quiet(peer, params)
```

<a id="tla_dist.put_warp"></a>

## `tla_dist.put_warp`

**Source:** [`rma.put_warp`](../../../../../catlass/tla_dist/rma.py)

Description:

Execute an immediately complete MTE write in SIMT warp scope. All warp threads must execute consistently.

Prototype:

```python
tla_dist.put_warp(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

Constraints:

- Call only inside `tla.vec.func(mode="simt")`.
- The remote endpoint is symmetric GM and the local endpoint is GM or UB.

Synchronization scope:

- The warp participates in the operation. There is no team or all-PE synchronization.

Effect scope:

- The selected warp writes one contiguous view to the selected PE.

Example:

```python
@tla.kernel
def put_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tla_dist.put_warp(dst, src, peer)
```

<a id="tla_dist.get_warp"></a>

## `tla_dist.get_warp`

**Source:** [`rma.get_warp`](../../../../../catlass/tla_dist/rma.py)

Description:

Execute an immediately complete MTE read in SIMT warp scope.

Prototype:

```python
tla_dist.get_warp(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

Constraints:

- Call only inside `tla.vec.func(mode="simt")`, with all warp threads participating consistently.

Synchronization scope:

- The warp participates in the operation. There is no team or all-PE synchronization.

Effect scope:

- The selected warp fills one local view from the selected PE.

Example:

```python
@tla.kernel
def get_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tla_dist.get_warp(dst, src, peer)
```

<a id="tla_dist.put_block"></a>

## `tla_dist.put_block`

**Source:** [`rma.put_block`](../../../../../catlass/tla_dist/rma.py)

Description:

Execute an immediately complete MTE write in SIMT block scope.

Prototype:

```python
tla_dist.put_block(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

Constraints:

- Call only inside `tla.vec.func(mode="simt")`, with all block threads participating consistently.

Synchronization scope:

- The block participates in the operation. The operation has no team or all-PE barrier.

Effect scope:

- The selected block writes one contiguous view to the selected PE.

Example:

```python
@tla.kernel
def put_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        tla_dist.put_block(dst, src, peer)
```

<a id="tla_dist.get_block"></a>

## `tla_dist.get_block`

**Source:** [`rma.get_block`](../../../../../catlass/tla_dist/rma.py)

Description:

Execute an immediately complete MTE read in SIMT block scope.

Prototype:

```python
tla_dist.get_block(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

Constraints:

- Call only inside `tla.vec.func(mode="simt")`, with all block threads participating consistently.

Synchronization scope:

- The block participates in the operation. The operation has no team or all-PE barrier.

Effect scope:

- The selected block fills one local view from the selected PE.

Example:

```python
@tla.kernel
def get_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        tla_dist.get_block(dst, src, peer)
```

<a id="tla_dist.put_nbi_warp"></a>

## `tla_dist.put_nbi_warp`

**Source:** [`rma.put_nbi_warp`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a non-blocking MTE or UDMA write in SIMT warp scope. UDMA requires a subsequent `quiet_warp`.

Prototype:

```python
tla_dist.put_nbi_warp(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

Constraints:

- All warp threads must execute consistently.
- UDMA uses only `qp_idx`. Workspace, event, atomic, and batch fields are rejected.

Synchronization scope:

- Submission is asynchronous. `quiet_warp` waits the UDMA queue for the selected PE within each warp. MTE completion uses the corresponding pipe dependency.

Effect scope:

- One warp queues a tile write to the selected PE.

Example:

```python
@tla.kernel
def put_nbi_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.put_nbi_warp(dst, src, peer, params)
        tla_dist.quiet_warp(peer, params)
```

<a id="tla_dist.get_nbi_warp"></a>

## `tla_dist.get_nbi_warp`

**Source:** [`rma.get_nbi_warp`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a non-blocking MTE or UDMA read in SIMT warp scope. UDMA requires a subsequent `quiet_warp`.

Prototype:

```python
tla_dist.get_nbi_warp(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

Constraints:

- All warp threads must execute consistently.
- UDMA uses only `qp_idx`. Workspace, event, atomic, and batch fields are rejected.

Synchronization scope:

- Submission is asynchronous. `quiet_warp` waits the UDMA queue for the selected PE. MTE2 protects the local destination before consumption.

Effect scope:

- One warp queues a tile read from the selected PE into local memory.

Example:

```python
@tla.kernel
def get_nbi_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.get_nbi_warp(dst, src, peer, params)
        tla_dist.quiet_warp(peer, params)
```

<a id="tla_dist.put_nbi_block"></a>

## `tla_dist.put_nbi_block`

**Source:** [`rma.put_nbi_block`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a non-blocking MTE or UDMA write in SIMT block scope. UDMA requires a subsequent `quiet_block`.

Prototype:

```python
tla_dist.put_nbi_block(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

Constraints:

- All block threads must execute consistently.
- UDMA uses only `qp_idx`. Workspace, event, atomic, and batch fields are rejected.

Synchronization scope:

- Submission is asynchronous. `quiet_block` waits the UDMA queue and then synchronizes the participating block. MTE uses the matching pipe dependency.

Effect scope:

- One block queues a tile write to the selected PE.

Example:

```python
@tla.kernel
def put_nbi_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.put_nbi_block(dst, src, peer, params)
        tla_dist.quiet_block(peer, params)
```

<a id="tla_dist.get_nbi_block"></a>

## `tla_dist.get_nbi_block`

**Source:** [`rma.get_nbi_block`](../../../../../catlass/tla_dist/rma.py)

Description:

Submit a non-blocking MTE or UDMA read in SIMT block scope. UDMA requires a subsequent `quiet_block`.

Prototype:

```python
tla_dist.get_nbi_block(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

Constraints:

- All block threads must execute consistently.
- UDMA uses only `qp_idx`. Workspace, event, atomic, and batch fields are rejected.

Synchronization scope:

- Submission is asynchronous. `quiet_block` waits the UDMA queue and then synchronizes the participating block. MTE2 protects the local destination before consumption.

Effect scope:

- One block queues a tile read from the selected PE into local memory.

Example:

```python
@tla.kernel
def get_nbi_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.get_nbi_block(dst, src, peer, params)
        tla_dist.quiet_block(peer, params)
```

<a id="remotecopyparams"></a>

## `RemoteCopyParams`

**Source:** [`params.RemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

Description:

Base type for the MTE, UDMA, and RDMA parameter classes. It is used in parameter unions and is not constructed directly.

Prototype:

```python
class RemoteCopyParams:
    ...
```

Synchronization scope:

- No synchronization is performed by the base type.

Effect scope:

- The concrete MTE, UDMA, or RDMA object determines the transport and affected PE/QP.

Example:

```python
def submit(params: tla_dist.params.RemoteCopyParams):
    # Pass a concrete MTE, UDMA, or RDMA parameter object here.
    return params
```

<a id="mteremotecopyparams"></a>

## `MTERemoteCopyParams`

**Source:** [`params.MTERemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

Description:

Select MTE transfer behavior and temporary resources. `compact=True` is valid only for UB-to-GM `put_nbi`.

Prototype:

```python
@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

Parameters:

- `atomic_mode`: `NONE`, or the restricted FP32 GM-destination `ADD` mode.
- `compact`: Pack UB-to-GM rows. It is valid only for `put_nbi`.
- `ub_workspace`: Same dtype as `src` with a 32-byte-aligned base for MTE GM-to-GM. Blocking `put/get` require at least 128 Byte in whole 32-byte blocks; `put_nbi/get_nbi` require capacity for the transferred tile with each row padded up to a multiple of 32 Byte. Omit for direct GM-to-UB and UB-to-GM NBI transfers.
- `event_id`: Compile-time event ID in `0..7`.

Constraints:

- MTE GM-to-GM blocking and NBI transfers require the workspace and event ID.
- Direct GM-to-UB and UB-to-GM NBI transfers may omit both.

Synchronization scope:

- The object does not synchronize by itself. The selected MTE pipe dependencies protect each local source, destination, and workspace.

Effect scope:

- Parameters affect one MTE transfer issued by the calling AIV or SIMT group.

Example:

```python
with tla.vector():
    params = tla_dist.params.MTERemoteCopyParams(
        ub_workspace=mte_workspace, event_id=0
    )
    tla_dist.put_nbi(remote_dst, local_src, peer, params)
```

<a id="udmaremotecopyparams"></a>

## `UDMARemoteCopyParams`

**Source:** [`params.UDMARemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

Description:

Select the UDMA QP, temporary UB, event ID, and scalar submission policy.

Prototype:

```python
@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
    action: Action = field(default=Action.IMMEDIATE, kw_only=True)
    submit_state: SubmitState | None = field(default=None, kw_only=True)
    op_config: UDMAOpConfig | None = field(default=None, kw_only=True)
```

Parameters:

- `qp_idx`: Non-negative integer in `0 <= qp_idx < 56`, within the QP count initialized by the Host.
- `ub_workspace`: 32-byte-aligned contiguous UB view. Reserve at least 256 Byte for one request or 64 Byte per request in a batch.
- `event_id`: Compile-time event ID in `0..7`.
- `action`: `IMMEDIATE`, `DEFER`, or `SUBMIT`.
- `submit_state`: Batch state shared by `DEFER` and `SUBMIT`.
- `op_config`: Optional WQE configuration.

Constraints:

- `DEFER` and `SUBMIT` use separately constructed parameter objects that share one state.
- SIMT accepts only `qp_idx`. Other resources and batch fields are rejected.

Synchronization scope:

- The object does not wait. `quiet` on the same PE/QP is the completion operation for UDMA NBI.

Effect scope:

- The object selects one UDMA queue and its request resources for the calling AIV or SIMT group.

Example:

```python
with tla.vector():
    params = tla_dist.params.UDMARemoteCopyParams(
        qp_idx=1, ub_workspace=udma_workspace, event_id=2
    )
    tla_dist.put_nbi(remote_dst, local_src, peer, params)
```

<a id="rdmaremotecopyparams"></a>

## `RDMARemoteCopyParams`

**Source:** [`params.RDMARemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

Description:

Select an RDMA QP and the UB workspace and event ID used by `quiet`.

Prototype:

```python
@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

Parameters:

- `qp_idx`: Non-negative integer in `0 <= qp_idx < 56`, within the Host-initialized QP count.
- `ub_workspace`: 32-byte-aligned UB workspace of at least 128 Byte.
- `event_id`: Compile-time event ID in `0..7`.

Constraints:

- Submission and `quiet` must use the same QP, workspace, and event ID.
- RDMA NBI supports GM-to-GM only.

Synchronization scope:

- The object does not wait by itself. `quiet` waits requests for the selected PE/QP and uses this object's completion resources.

Effect scope:

- The object selects one RDMA queue and completion resource set for the calling AIV.

Example:

```python
with tla.vector():
    params = tla_dist.params.RDMARemoteCopyParams(
        qp_idx=0, ub_workspace=rdma_workspace, event_id=0
    )
    tla_dist.get_nbi(local_dst, remote_src, peer, params)
    tla_dist.quiet(peer, params)
```

<a id="action"></a>

## `Action`

**Source:** [`params.Action`](../../../../../catlass/tla_dist/params.py)

Description:

Select the UDMA submission policy. `IMMEDIATE` submits each request, `DEFER` adds a request to a batch, and `SUBMIT` includes the current request and submits the batch.

Synchronization scope:

- The enum does not synchronize. Its selected policy determines when the associated request is submitted.

Effect scope:

- The policy applies to the UDMA request created by one parameter object.

Example:

```python
immediate = tla_dist.params.Action.IMMEDIATE
with tla.vector():
    params = tla_dist.params.UDMARemoteCopyParams(action=immediate, qp_idx=0)
```

<a id="order"></a>

## `Order`

**Source:** [`params.Order`](../../../../../catlass/tla_dist/params.py)

Description:

Select the ordering domain for a UDMA WQE. The values are `NO`, `RO`, and `SO`.

Synchronization scope:

- The enum does not synchronize. It changes ordering constraints for one UDMA WQE.

Effect scope:

- The selected ordering restriction applies to the WQE submitted on one UDMA queue.

Example:

```python
config = tla_dist.params.UDMAOpConfig(odr=tla_dist.params.Order.RO)
```

<a id="udmaopconfig"></a>

## `UDMAOpConfig`

**Source:** [`params.UDMAOpConfig`](../../../../../catlass/tla_dist/params.py)

Description:

Configure CQE, the reserved field, fence, and ordering domain for a UDMA WQE.

Prototype:

```python
@dataclass(frozen=True)
class UDMAOpConfig:
    cqe: int = 1
    se: int = 0
    fence: bool = False
    odr: Order = Order.NO
```

Parameters:

- `cqe`: `0` or `1`, controlling completion-queue event generation.
- `se`: Reserved field. It must remain `0`.
- `fence`: Whether to set the WQE fence bit.
- `odr`: `Order.NO`, `Order.RO`, or `Order.SO`.

Constraints:

- `DEFER` requires `cqe=0`. `IMMEDIATE` and `SUBMIT` require `cqe=1`.
- Blocking UDMA accepts only the default configuration.

Synchronization scope:

- The configuration does not wait. `cqe` controls request completion notification behavior.

Effect scope:

- The configuration applies to each WQE emitted by the associated UDMA parameter object.

Example:

```python
config = tla_dist.params.UDMAOpConfig(cqe=1, fence=True)
params = tla_dist.params.UDMARemoteCopyParams(
    qp_idx=0, ub_workspace=workspace, event_id=0, op_config=config
)
```

<a id="submitstate"></a>

## `SubmitState`

**Source:** [`params.SubmitState`](../../../../../catlass/tla_dist/params.py)

Description:

Create kernel-local UDMA batch state in the scalar body of `tla.vector()`. `DEFER` and `SUBMIT` parameter objects share this state.

Prototype:

```python
@dataclass
class SubmitState:
    ...
```

Constraints:

- One batch uses one QP and one contiguous workspace.
- The request count includes the final `SUBMIT` and must remain below SQ depth.

Synchronization scope:

- Creating the state does not synchronize. Completion still requires `quiet` after the final submission.

Effect scope:

- The state belongs to one kernel and one batch on the calling AIV. It is not a cross-PE state.

Example:

```python
@tla.kernel
def submit_batch(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        state = tla_dist.params.SubmitState()
        defer = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0,
            action=tla_dist.params.Action.DEFER, submit_state=state
        )
        submit = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0,
            action=tla_dist.params.Action.SUBMIT, submit_state=state
        )
        tla_dist.put_nbi(dst, src, peer, defer)
        tla_dist.put_nbi(dst, src, peer, submit)
        tla_dist.quiet(peer, submit)
```
