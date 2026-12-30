---
nav_order: 92
---

<!--
Manually maintained English Language reference.
The page follows the same structure as the SIMD language reference.
-->

# Collective Synchronization

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

`tla_dist.collective` provides arrival synchronization within a team or across all PEs. `sync` waits for arrival only. `barrier` also drains the selected transport first.

## Symbols on this page

| Symbol | Description |
|------|------|
| [`tla_dist.sync`](#tla_dist.sync) | Wait for participating AIVs in a selected team to arrive. |
| [`tla_dist.sync_all`](#tla_dist.sync_all) | Wait for participating AIVs on all PEs to arrive. |
| [`tla_dist.barrier`](#tla_dist.barrier) | Drain the selected transport, then wait for a team to arrive. |
| [`tla_dist.barrier_all`](#tla_dist.barrier_all) | Drain the selected transport, then wait for all PEs to arrive. |
| [`SyncParams`](#syncparams) | Select the synchronization transport, UB workspace, and event ID. |

<a id="tla_dist.sync"></a>

## `tla_dist.sync`

**Source:** [`collective.sync`](../../../../../catlass/tla_dist/collective.py)

Description:

Wait until all participating AIVs in `team` reach the same point. Previously submitted UDMA/RDMA requests remain outstanding.

Prototype:

```python
tla_dist.sync(team: IndexLike, *, params: SyncParams) -> None
```

Parameters:

- `team` (`IndexLike`): SHMEM team handle.
- `params` (`SyncParams`): Selects `mte`, `auto`, or `rdma` and its resources.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- With `transport="mte"`, omit the UB workspace and event ID.
- With `transport="auto"` or `transport="rdma"`, each participating AIV needs a 32-byte-aligned UB workspace of at least 128 Byte and an event ID in `0..7`.
- All participants must call matching collectives in the same order.

Synchronization scope:

- Waits for participating AIVs in `team` to arrive. Outstanding UDMA/RDMA requests are not drained.

Effect scope:

- Affects the AIVs in the selected `team` that execute the collective.

Example:

```python
@tla.kernel
def sync_team(team: tla.Int32):
    with tla.vector():
        params = tla_dist.params.SyncParams(transport="mte")
        tla_dist.sync(team, params=params)
```

<a id="tla_dist.sync_all"></a>

## `tla_dist.sync_all`

**Source:** [`collective.sync_all`](../../../../../catlass/tla_dist/collective.py)

Description:

Wait until participating AIVs on all PEs reach the same point. Outstanding transport requests are not drained.

Prototype:

```python
tla_dist.sync_all(*, params: SyncParams) -> None
```

Parameters:

- `params` (`SyncParams`): Synchronization transport and resources.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- All PEs must call this operation in the same order or the kernel can deadlock.
- MTE supports `sync_all`, but not `barrier_all`.

Synchronization scope:

- Waits for participating AIVs on all PEs to arrive. Outstanding transfers are not drained.

Effect scope:

- Affects the AIVs on all PEs that execute the collective.

Example:

```python
@tla.kernel
def sync_world():
    with tla.vector():
        tla_dist.sync_all(params=tla_dist.params.SyncParams(transport="mte"))
```

<a id="tla_dist.barrier"></a>

## `tla_dist.barrier`

**Source:** [`collective.barrier`](../../../../../catlass/tla_dist/collective.py)

Description:

Drain the transport selected by `params`, then wait for participating AIVs in `team` to arrive.

Prototype:

```python
tla_dist.barrier(team: IndexLike, *, params: SyncParams) -> None
```

Parameters:

- `team` (`IndexLike`): SHMEM team handle.
- `params` (`SyncParams`): Synchronization transport and completion resources.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- `transport="mte"` is rejected. Use `sync` for MTE arrival synchronization.
- All participants must call the same collective in the same order.

Synchronization scope:

- First waits for the transport selected by `params`, then waits for participating AIVs in `team` to arrive.

Effect scope:

- Affects the selected team and drains the corresponding transport requests.

Example:

```python
@tla.kernel
def barrier_team(team: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SyncParams(
            transport="rdma", ub_workspace=workspace, event_id=0
        )
        tla_dist.barrier(team, params=params)
```

<a id="tla_dist.barrier_all"></a>

## `tla_dist.barrier_all`

**Source:** [`collective.barrier_all`](../../../../../catlass/tla_dist/collective.py)

Description:

Drain the selected transport, then wait for participating AIVs on all PEs to arrive.

Prototype:

```python
tla_dist.barrier_all(*, params: SyncParams) -> None
```

Parameters:

- `params` (`SyncParams`): Select `auto` or `rdma` and its completion resources.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- `transport="mte"` is rejected.
- All PEs must call this operation in the same order.

Synchronization scope:

- First waits for the selected transport, then waits for participating AIVs on all PEs to arrive.

Effect scope:

- Affects all PEs that execute the collective and drains their corresponding transport requests.

Example:

```python
@tla.kernel
def barrier_world(workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SyncParams(
            transport="auto", ub_workspace=workspace, event_id=1
        )
        tla_dist.barrier_all(params=params)
```

<a id="syncparams"></a>

## `SyncParams`

**Source:** [`params.SyncParams`](../../../../../catlass/tla_dist/params.py)

Description:

Pass the collective transport, temporary UB workspace, and event ID explicitly to lowering.

Prototype:

```python
@dataclass
class SyncParams:
    transport: str = "auto"
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

Parameters:

- `transport` (`str`): `"mte"`, `"auto"`, or `"rdma"`.
- `ub_workspace` (`tla.Tensor | None`): Required for `auto` or `rdma`, with at least 128 Byte per participating AIV. Omit for `mte`.
- `event_id` (`int | None`): Required for `auto` or `rdma`, in `0..7`. Omit for `mte`.

Constraints:

- MTE supports `sync` and `sync_all`. MTE `barrier` and `barrier_all` are rejected.
- The workspace base must be 32-byte aligned.

Synchronization scope:

- The parameter object does not synchronize by itself.

Effect scope:

- Its transport, UB, and event ID are used by one collective on each participating AIV.

Example:

```python
with tla.vector():
    mte_params = tla_dist.params.SyncParams(transport="mte")
    rdma_params = tla_dist.params.SyncParams(
        transport="rdma", ub_workspace=sync_workspace, event_id=0
    )
```
