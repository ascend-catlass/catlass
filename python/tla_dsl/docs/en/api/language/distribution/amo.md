---
nav_order: 91
---

<!--
Manually maintained English Language reference.
The page follows the same structure as the SIMD language reference.
-->

# Atomic and Signal Operations

[Language Reference](../index.md) | [API Quick Reference](../../quick_reference.md)

The atomic and signal APIs under `tla_dist` publish state to remote signal words and wait for local signal conditions. They are implemented in `direct.py`; signal words must reside in symmetric GM managed by SHMEM.

## Symbols on this page

| Symbol | Description |
|------|------|
| [`tla_dist.signal_op`](#tla_dist.signal_op) | Apply SET or ADD to one `Int32` signal word on a selected PE. |
| [`tla_dist.signal_wait`](#tla_dist.signal_wait) | Block until a local `Int32` signal word satisfies a comparison and return the observed value. |
| [`tla_dist.wait_op`](#tla_dist.wait_op) | Wait until a local signal word satisfies an explicit comparison. |
| [`tla_dist.wait`](#tla_dist.wait) | Wait until a local integer or `Float32` signal word changes from a target value. |
| [`SignalParams`](#signalparams) | Supply the UB workspace and event ID for `signal_op`. |
| [`SignalOp`](#signalop) | Signal update operation enum. |
| [`SIGNAL_SET`](#signal_set) | Overwrite a remote signal word. |
| [`SIGNAL_ADD`](#signal_add) | Atomically add to a remote signal word. |
| [`ComparisonType`](#comparisontype) | Comparison enum used by local waits. |
| [`CMP_EQ`](#cmp_eq), [`CMP_NE`](#cmp_ne), [`CMP_GT`](#cmp_gt) | Equal, not equal, and greater than. |
| [`CMP_GE`](#cmp_ge), [`CMP_LT`](#cmp_lt), [`CMP_LE`](#cmp_le) | Greater or equal, less than, and less or equal. |

<a id="tla_dist.signal_op"></a>

## `tla_dist.signal_op`

**Source:** [`direct.signal_op`](../../../../../catlass/tla_dist/direct.py)

Description:

Write a value to one `Int32` signal word in symmetric GM on `pe`, or atomically add to its current value, to publish a ready flag or completion count after a payload completes.

Prototype:

```python
tla_dist.signal_op(
    signal_var: tla.Tensor,
    signal_val: IndexLike,
    signal_op: SignalOp,
    pe: IndexLike,
    *,
    params: SignalParams,
) -> None
```

Parameters:

- `signal_var` (`tla.Tensor`): One-element symmetric-GM `Int32` view.
- `signal_val` (`IndexLike`): Value to write or add.
- `signal_op` (`SignalOp`): `SIGNAL_SET` or `SIGNAL_ADD`.
- `pe` (`IndexLike`): Target PE.
- `params` (`SignalParams`): 32-byte-aligned UB workspace and an event ID in `0..7`.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- `SIGNAL_ADD` requires a link with remote atomic support.
- Complete the payload before publishing its ready value.

Synchronization scope:

- No team or all-PE rendezvous is performed. The calling AIV only waits for resources needed by this signal operation.

Effect scope:

- Updates one symmetric-GM `Int32` signal word on the selected PE.

Example:

```python
@tla.kernel
def publish_ready(flag: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SignalParams(workspace, event_id=0)
        tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="tla_dist.signal_wait"></a>

## `tla_dist.signal_wait`

**Source:** [`direct.signal_wait`](../../../../../catlass/tla_dist/direct.py)

Description:

Repeatedly read the local `Int32` signal word and block until the comparison is true, then return the observed value.

Prototype:

```python
tla_dist.signal_wait(
    signal_var: tla.Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike,
) -> tla.Int32
```

Parameters:

- `signal_var` (`tla.Tensor`): Local GM `Int32` signal word.
- `signal_op` (`ComparisonType`): Comparison operation.
- `signal_val` (`IndexLike`): Comparison value.

Constraints:

- Call only from the scalar body of `tla.vector()`.
- Only an `Int32` signal word is accepted. A remote update must be issued separately by `signal_op` or another communication operation.
- This is a blocking wait and does not return until the condition is true.

Synchronization scope:

- The calling AIV waits only on the local signal word, not on another AIV or PE.

Effect scope:

- Reads one local GM signal word and returns the observed value without changing remote memory.

Example:

```python
@tla.kernel
def read_ready(flag: tla.Tensor):
    with tla.vector():
        observed = tla_dist.signal_wait(flag, tla_dist.CMP_GE, 1)
```

<a id="tla_dist.wait_op"></a>

## `tla_dist.wait_op`

**Source:** [`direct.wait_op`](../../../../../catlass/tla_dist/direct.py)

Description:

Block until a local signal word satisfies the selected comparison. The operation has no return value.

Prototype:

```python
tla_dist.wait_op(
    signal_var: tla.Tensor,
    signal_op: ComparisonType,
    signal_val: Numeric | int | float,
) -> None
```

Parameters:

- `signal_var` (`tla.Tensor`): Local GM signal word.
- `signal_op` (`ComparisonType`): Comparison operation.
- `signal_val` (`Numeric | int | float`): Comparison value.

Constraints:

- Signed and unsigned 8/16/32/64-bit integers and `Float32` are supported.
- Call only from the scalar body of `tla.vector()`.
- The operation waits on a local address. The caller must arrange the remote update separately.

Synchronization scope:

- The calling AIV waits only on the local signal word, not on another AIV or PE.

Effect scope:

- Applies to one local GM signal word observed by the calling AIV.

Example:

```python
@tla.kernel
def wait_count(flag: tla.Tensor):
    with tla.vector():
        tla_dist.wait_op(flag, tla_dist.CMP_GE, 4)
```

<a id="tla_dist.wait"></a>

## `tla_dist.wait`

**Source:** [`direct.wait`](../../../../../catlass/tla_dist/direct.py)

Description:

Block until the first local integer or `Float32` signal word is no longer equal to the target value.

Prototype:

```python
tla_dist.wait(signal_var: tla.Tensor, signal_val: Numeric | int | float) -> None
```

Parameters:

- `signal_var` (`tla.Tensor`): Local GM signal word.
- `signal_val` (`Numeric | int | float`): Old value to wait for the word to leave.

Constraints:

- Signed and unsigned 8/16/32/64-bit integers and `Float32` are supported.
- Call only from the scalar body of `tla.vector()`.
- Passing `0` continues after the signal word becomes any non-zero value.

Synchronization scope:

- The calling AIV waits only on the local signal word. No team or all-PE rendezvous is performed.

Effect scope:

- Applies to one local GM signal word observed by the calling AIV.

Example:

```python
@tla.kernel
def wait_change(flag: tla.Tensor):
    with tla.vector():
        tla_dist.wait(flag, 0)
```

<a id="signalparams"></a>

## `SignalParams`

**Source:** [`params.SignalParams`](../../../../../catlass/tla_dist/params.py)

Description:

Explicitly supplies the UB workspace and event ID used by `signal_op`, so communication resources are visible to lowering.

Prototype:

```python
@dataclass
class SignalParams:
    ub_workspace: tla.Tensor
    event_id: int
```

Parameters:

- `ub_workspace` (`tla.Tensor`): 32-byte-aligned UB view. Reserve at least 32 Byte for `SIGNAL_ADD` and 128 Byte for `SIGNAL_SET`.
- `event_id` (`int`): Compile-time event ID in `0..7`.

Constraints:

- Concurrent signal operations on one AIV must use non-overlapping workspaces and event IDs.

Synchronization scope:

- The parameter object does not synchronize by itself.

Effect scope:

- The workspace and event ID belong to the AIV that creates and uses the signal operation.

Example:

```python
with tla.vector():
    signal_params = tla_dist.params.SignalParams(signal_workspace, event_id=2)
    tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_ADD, peer, params=signal_params)
```

<a id="signalop"></a>

## `SignalOp`

**Source:** [`direct.SignalOp`](../../../../../catlass/tla_dist/direct.py)

Description:

Select whether `signal_op` overwrites or atomically adds to a remote signal word.

| Enum member | Meaning | Example |
|------|------|------|
| [`SIGNAL_SET`](#signal_set) | Replace the signal word with `signal_val`. | `tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)` |
| [`SIGNAL_ADD`](#signal_add) | Atomically add `signal_val` to the signal word. | `tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_ADD, peer, params=params)` |

Synchronization scope:

- The enum does not synchronize by itself.

Effect scope:

- Selects overwrite or atomic add for one remote signal word.

Example:

```python
with tla.vector():
    tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="signal_set"></a>

### `SIGNAL_SET`

**Source:** [`direct.SIGNAL_SET`](../../../../../catlass/tla_dist/direct.py)

Description:

Root-namespace alias for `SignalOp.SIGNAL_SET`. It publishes a new ready value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes `signal_op` overwrite one signal word on the selected PE.

Example:

```python
with tla.vector():
    tla_dist.signal_op(flag, round_id, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="signal_add"></a>

### `SIGNAL_ADD`

**Source:** [`direct.SIGNAL_ADD`](../../../../../catlass/tla_dist/direct.py)

Description:

Root-namespace alias for `SignalOp.SIGNAL_ADD`. It accumulates completion counts from multiple senders.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes `signal_op` atomically add to one signal word on the selected PE.

Example:

```python
with tla.vector():
    tla_dist.signal_op(received_count, 1, tla_dist.SIGNAL_ADD, peer, params=params)
```

<a id="comparisontype"></a>

## `ComparisonType`

**Source:** [`direct.ComparisonType`](../../../../../catlass/tla_dist/direct.py)

Description:

Select the comparison used by `signal_wait` and `wait_op`.

| Enum member | Meaning | Example |
|------|------|------|
| [`CMP_EQ`](#cmp_eq) | Equal. | `tla_dist.wait_op(flag, tla_dist.CMP_EQ, 1)` |
| [`CMP_NE`](#cmp_ne) | Not equal. | `tla_dist.wait_op(flag, tla_dist.CMP_NE, 0)` |
| [`CMP_GT`](#cmp_gt) | Greater than. | `tla_dist.wait_op(flag, tla_dist.CMP_GT, 0)` |
| [`CMP_GE`](#cmp_ge) | Greater or equal. | `tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)` |
| [`CMP_LT`](#cmp_lt) | Less than. | `tla_dist.wait_op(flag, tla_dist.CMP_LT, 4)` |
| [`CMP_LE`](#cmp_le) | Less or equal. | `tla_dist.wait_op(flag, tla_dist.CMP_LE, 4)` |

Synchronization scope:

- The enum does not synchronize by itself.

Effect scope:

- Selects the comparison used by a local signal wait.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)
```

<a id="cmp_eq"></a>

### `CMP_EQ`

**Source:** [`direct.CMP_EQ`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word equals the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word for equality.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_EQ, 1)
```

<a id="cmp_ne"></a>

### `CMP_NE`

**Source:** [`direct.CMP_NE`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word differs from the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word for inequality.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_NE, 0)
```

<a id="cmp_gt"></a>

### `CMP_GT`

**Source:** [`direct.CMP_GT`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word is greater than the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word as greater than the target.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GT, 0)
```

<a id="cmp_ge"></a>

### `CMP_GE`

**Source:** [`direct.CMP_GE`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word is greater than or equal to the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word as greater than or equal to the target.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)
```

<a id="cmp_lt"></a>

### `CMP_LT`

**Source:** [`direct.CMP_LT`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word is less than the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word as less than the target.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_LT, 4)
```

<a id="cmp_le"></a>

### `CMP_LE`

**Source:** [`direct.CMP_LE`](../../../../../catlass/tla_dist/direct.py)

Description:

Wait until the signal word is less than or equal to the target value.

Synchronization scope:

- The enum value does not synchronize by itself.

Effect scope:

- Makes a wait operation compare the signal word as less than or equal to the target.

Example:

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_LE, 4)
```
