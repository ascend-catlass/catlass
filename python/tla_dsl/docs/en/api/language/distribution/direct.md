---
nav_order: 93
---

<!--
Manually maintained English Language reference.
The page follows the same structure as the SIMD language reference.
-->

# PE Queries and Completion Waits

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

`tla_dist.direct` provides PE/team queries, UDMA queue-credit queries, and completion waits for UDMA/RDMA requests.

## Symbols on this page

| Symbol | Description |
|------|------|
| [`tla_dist.my_pe`](#tla_dist.my_pe) | Return the calling PE's rank in WORLD. |
| [`tla_dist.n_pes`](#tla_dist.n_pes) | Return the number of PEs in WORLD. |
| [`tla_dist.team_my_pe`](#tla_dist.team_my_pe) | Return the calling PE's rank in a selected team. |
| [`tla_dist.team_n_pes`](#tla_dist.team_n_pes) | Return the number of PEs in a selected team. |
| [`tla_dist.has_credit`](#tla_dist.has_credit) | Query whether a UDMA queue has at least the requested WQE blocks available. |
| [`tla_dist.quiet`](#tla_dist.quiet) | Wait for UDMA or RDMA requests on a selected PE/QP. |
| [`tla_dist.quiet_warp`](#tla_dist.quiet_warp) | Wait for UDMA requests in SIMT warp scope. |
| [`tla_dist.quiet_block`](#tla_dist.quiet_block) | Wait for UDMA requests in SIMT block scope. |

<a id="tla_dist.my_pe"></a>

## `tla_dist.my_pe`

**Source:** [`direct.my_pe`](../../../../../catlass/tla_dist/direct.py)

Description:

Return the calling PE's rank in WORLD. Ranks start at 0.

Prototype:

```python
tla_dist.my_pe() -> tla.Int32
```

Constraints:

- Call from a kernel vector region or a `tla.vec.func(mode="simt")` region.

Synchronization scope:

- No synchronization is performed. The operation only reads the current execution context.

Effect scope:

- Returns the current AIV or SIMT caller rank in WORLD.

Example:

```python
@tla.kernel
def record_rank(out: tla.Tensor):
    with tla.vector():
        rank = tla_dist.my_pe()
        out[0] = rank
```

<a id="tla_dist.n_pes"></a>

## `tla_dist.n_pes`

**Source:** [`direct.n_pes`](../../../../../catlass/tla_dist/direct.py)

Description:

Return the number of PEs in WORLD.

Prototype:

```python
tla_dist.n_pes() -> tla.Int32
```

Constraints:

- Call from a kernel vector region or a `tla.vec.func(mode="simt")` region.

Synchronization scope:

- No synchronization is performed. The operation only reads the current execution context.

Effect scope:

- Returns the WORLD PE count for the current task.

Example:

```python
@tla.kernel
def record_world_size(out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.n_pes()
```

<a id="tla_dist.team_my_pe"></a>

## `tla_dist.team_my_pe`

**Source:** [`direct.team_my_pe`](../../../../../catlass/tla_dist/direct.py)

Description:

Return the calling PE's rank in the selected SHMEM team. An invalid team returns `-1`.

Prototype:

```python
tla_dist.team_my_pe(team: IndexLike) -> tla.Int32
```

Parameters:

- `team` (`IndexLike`): SHMEM team handle.

Constraints:

- Call from a kernel vector region or a `tla.vec.func(mode="simt")` region.

Synchronization scope:

- No synchronization is performed. The operation only reads the current execution context.

Effect scope:

- Returns the current AIV or SIMT caller rank in the selected team.

Example:

```python
@tla.kernel
def record_team_rank(team: tla.Int32, out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.team_my_pe(team)
```

<a id="tla_dist.team_n_pes"></a>

## `tla_dist.team_n_pes`

**Source:** [`direct.team_n_pes`](../../../../../catlass/tla_dist/direct.py)

Description:

Return the number of PEs in the selected SHMEM team. An invalid team returns `-1`.

Prototype:

```python
tla_dist.team_n_pes(team: IndexLike) -> tla.Int32
```

Parameters:

- `team` (`IndexLike`): SHMEM team handle.

Constraints:

- Call from a kernel vector region or a `tla.vec.func(mode="simt")` region.

Synchronization scope:

- No synchronization is performed. The operation only reads the current execution context.

Effect scope:

- Returns the PE count of the selected team.

Example:

```python
@tla.kernel
def record_team_size(team: tla.Int32, out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.team_n_pes(team)
```

<a id="tla_dist.has_credit"></a>

## `tla_dist.has_credit`

**Source:** [`direct.has_credit`](../../../../../catlass/tla_dist/direct.py)

Description:

Query whether the UDMA queue for `pe` and `params.qp_idx` has at least `wqe_bb_cnt` WQE blocks available. The operation only queries credit and does not submit a request.

Prototype:

```python
tla_dist.has_credit(
    pe: IndexLike,
    wqe_bb_cnt: IndexLike,
    params: UDMARemoteCopyParams,
) -> tla.Bool
```

Parameters:

- `pe` (`IndexLike`): Target PE.
- `wqe_bb_cnt` (`IndexLike`): Integer in `[1, 2**31)`. `Bool` is rejected.
- `params` (`UDMARemoteCopyParams`): Provides the target QP.

Constraints:

- Call from a kernel vector region or a `tla.vec.func(mode="simt")` region.
- Only applies to UDMA. Scalar scope reads `params.qp_idx` only; SIMT scope rejects workspace, event, atomic, and batch fields on `params`.

Synchronization scope:

- No synchronization is performed. The operation only queries queue state.

Effect scope:

- Queries UDMA credit for one selected PE/QP and submits no request.

Example:

```python
@tla.kernel
def submit_if_ready(peer: tla.Int32, out: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        out[0] = tla_dist.has_credit(peer, 1, params)
```

<a id="tla_dist.quiet"></a>

## `tla_dist.quiet`

**Source:** [`direct.quiet`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait for UDMA or RDMA requests submitted to `pe` on `params.qp_idx`. `quiet` does not submit deferred requests. A batch must first submit its last non-empty tile with `Action.SUBMIT`.

Prototype:

```python
tla_dist.quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
) -> None
```

Parameters:

- `pe` (`IndexLike`): Target PE.
- `params` (`UDMARemoteCopyParams | RDMARemoteCopyParams`): Use the same QP as submission. RDMA also requires the same UB workspace and event ID.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- Submission and quiet must use the same PE and QP.

Synchronization scope:

- The calling AIV waits for UDMA/RDMA requests on the selected PE/QP. Other AIVs and PEs do not participate.

Effect scope:

- Drains submitted requests on one PE/QP queue.

Example:

```python
@tla.kernel
def put_and_quiet(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.UDMARemoteCopyParams(
            qp_idx=0, ub_workspace=workspace, event_id=0
        )
        tla_dist.put_nbi(dst, src, peer, params)
        tla_dist.quiet(peer, params)
```

<a id="tla_dist.quiet_warp"></a>

## `tla_dist.quiet_warp`

**Source:** [`direct.quiet_warp`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait for UDMA requests in SIMT warp scope. Lane 0 in each warp polls completion, and the warp proceeds in lockstep.

Prototype:

```python
tla_dist.quiet_warp(pe: IndexLike, params: UDMARemoteCopyParams) -> None
```

Parameters:

- `pe` (`IndexLike`): Target PE used by the submission.
- `params` (`UDMARemoteCopyParams`): Use the same `qp_idx` as `put_nbi_warp` or `get_nbi_warp`.

Constraints:

- All warp threads must execute the operation consistently in SIMT scope.
- UDMA only. Workspace, event, atomic, and batch fields are not accepted.

Synchronization scope:

- Lane 0 in each warp waits for the selected PE/QP while warp threads proceed consistently.

Effect scope:

- Applies to one UDMA PE/QP queue used by the current warp.

Example:

```python
@tla.kernel
def warp_transfer(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.put_nbi_warp(dst, src, peer, params)
        tla_dist.quiet_warp(peer, params)
```

<a id="tla_dist.quiet_block"></a>

## `tla_dist.quiet_block`

**Source:** [`direct.quiet_block`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait for UDMA requests in SIMT block scope. Thread 0 polls completion, then a block barrier lets all threads return together.

Prototype:

```python
tla_dist.quiet_block(pe: IndexLike, params: UDMARemoteCopyParams) -> None
```

Parameters:

- `pe` (`IndexLike`): Target PE used by the submission.
- `params` (`UDMARemoteCopyParams`): Use the same `qp_idx` as `put_nbi_block` or `get_nbi_block`.

Constraints:

- All block threads must execute the operation consistently in SIMT scope.
- UDMA only. Workspace, event, atomic, and batch fields are not accepted.

Synchronization scope:

- Thread 0 waits for the selected PE/QP, then a block barrier synchronizes the current block. Other PEs do not participate.

Effect scope:

- Applies to one UDMA PE/QP queue and the current SIMT block.

Example:

```python
@tla.kernel
def block_transfer(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.put_nbi_block(dst, src, peer, params)
        tla_dist.quiet_block(peer, params)
```
