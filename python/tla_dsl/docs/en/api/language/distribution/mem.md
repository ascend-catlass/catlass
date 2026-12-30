---
nav_order: 94
---

<!--
Manually maintained English Language reference.
The page follows the same structure as the SIMD language reference.
-->

# Symmetric-Memory Views

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

`tla_dist.mem` provides borrowed views of remote symmetric GM. It only translates an address. It does not move data or synchronize.

## Symbols on this page

| Symbol | Description |
|------|------|
| [`tla_dist.get_peer_tensor`](#tla_dist.get_peer_tensor) | Obtain a borrowed view of a symmetric-GM tensor on a selected PE. |

<a id="tla_dist.get_peer_tensor"></a>

## `tla_dist.get_peer_tensor`

**Source:** [`mem.get_peer_tensor`](../../../../../catlass/tla_dist/mem.py)

Description:

Use the local tensor layout to create a borrowed view of the same symmetric-GM location on `pe`. The operation translates the address only. It does not copy data or insert synchronization.

Prototype:

```python
tla_dist.get_peer_tensor(tensor: tla.Tensor, pe: IndexLike) -> tla.Tensor
```

Parameters:

- `tensor` (`tla.Tensor`): Local symmetric-GM tensor or one of its tile views.
- `pe` (`IndexLike`): Target PE.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- Keep the symmetric allocation alive while the view is used.
- Dynamic GM extents, strides, and accumulated coordinates must fit signed 32-bit integers.
- If the source tensor is selected by `scf.if`, call `get_peer_tensor` separately inside each branch instead of passing the `scf.if`-selected tensor directly.
- The returned object is borrowed. Pass it only to ordinary local GM operations such as `tla.copy` or element access.
- Do not pass the returned view to `tla_dist.put`, `get`, `put_nbi`, `get_nbi`, `p`, `g`, or `signal_op`, because those APIs would apply the remote PE offset a second time.

Synchronization scope:

- No synchronization is performed. A separate ready protocol is required before consuming data written by another PE.

Effect scope:

- The view refers to one selected PE's symmetric-GM address and remains local to the calling AIV. It does not affect any other PE by itself.

Example:

```python
@tla.kernel
def read_peer(local_symmetric: tla.Tensor, out: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        remote_view = tla_dist.get_peer_tensor(local_symmetric, peer)
        tla.copy(out, remote_view)
```
