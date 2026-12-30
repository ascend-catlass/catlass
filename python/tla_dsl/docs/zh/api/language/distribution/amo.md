---
nav_order: 91
---

<!--
Manually maintained Chinese Language reference.
The page follows the same structure as the SIMD language reference.
-->

# 原子与信号

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

`tla_dist` 的原子与信号 API 负责向远端信号字发布状态，并在本地等待信号条件。实现位于 `direct.py`，信号字必须位于 SHMEM 对称 GM。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla_dist.signal_op`](#tla_dist.signal_op) | 向指定 PE 的单个 `Int32` 信号字执行 SET 或 ADD。 |
| [`tla_dist.signal_wait`](#tla_dist.signal_wait) | 等到本地 `Int32` 信号字满足比较条件后返回观测值。 |
| [`tla_dist.wait_op`](#tla_dist.wait_op) | 等待本地信号字满足显式比较条件。 |
| [`tla_dist.wait`](#tla_dist.wait) | 等待本地整数或 `Float32` 信号字离开目标值。 |
| [`SignalParams`](#signalparams) | 为 `signal_op` 提供 UB 工作区和事件号。 |
| [`SignalOp`](#signalop) | 信号更新操作枚举。 |
| [`SIGNAL_SET`](#signal_set) | 覆盖远端信号字。 |
| [`SIGNAL_ADD`](#signal_add) | 原子累加远端信号字。 |
| [`ComparisonType`](#comparisontype) | 本地等待的比较操作枚举。 |
| [`CMP_EQ`](#cmp_eq)、[`CMP_NE`](#cmp_ne)、[`CMP_GT`](#cmp_gt) | 等于、不等于、大于。 |
| [`CMP_GE`](#cmp_ge)、[`CMP_LT`](#cmp_lt)、[`CMP_LE`](#cmp_le) | 大于等于、小于、小于等于。 |

<a id="tla_dist.signal_op"></a>

## `tla_dist.signal_op`

**源码：** [`direct.signal_op`](../../../../../catlass/tla_dist/direct.py)

功能说明：

向 `pe` 的对称 GM 中一个 `Int32` 信号字写入值，或在原值上原子累加，用于在 payload 完成后发布就绪标志或完成计数。

函数原型：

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

参数说明：

- `signal_var`（`tla.Tensor`）：单元素对称 GM `Int32` 视图。
- `signal_val`（`IndexLike`）：写入或累加的值。
- `signal_op`（`SignalOp`）：`SIGNAL_SET` 或 `SIGNAL_ADD`。
- `pe`（`IndexLike`）：目标 PE。
- `params`（`SignalParams`）：32 字节对齐的 UB 工作区和 `0～7` 的事件号。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- `SIGNAL_ADD` 要求链路支持远端原子操作。
- 发布 ready 前，调用方必须先完成 payload 写入。

同步范围：

- 不执行组内或全卡到达同步，当前 AIV 只等待本次信号操作所需的本地流水资源。

作用范围：

- 影响指定 PE 的一个对称 GM `Int32` 信号字。

调用示例：

```python
@tla.kernel
def publish_ready(flag: tla.Tensor, peer: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SignalParams(workspace, event_id=0)
        tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="tla_dist.signal_wait"></a>

## `tla_dist.signal_wait`

**源码：** [`direct.signal_wait`](../../../../../catlass/tla_dist/direct.py)

功能说明：

循环读取本地 `Int32` 信号字并阻塞，直到比较条件成立后返回实际读到的值。

函数原型：

```python
tla_dist.signal_wait(
    signal_var: tla.Tensor,
    signal_op: ComparisonType,
    signal_val: IndexLike,
) -> tla.Int32
```

参数说明：

- `signal_var`（`tla.Tensor`）：本地 GM `Int32` 信号字。
- `signal_op`（`ComparisonType`）：比较操作。
- `signal_val`（`IndexLike`）：比较值。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- 只接受 `Int32` 信号字，远端更新必须由 `signal_op` 或其他通信操作完成。
- 这是阻塞等待，条件成立前不会返回。

同步范围：

- 当前 AIV 只等待本地信号字，不等待其他 AIV 或 PE。

作用范围：

- 读取本地 GM 信号字并返回观测值，不修改远端内存。

调用示例：

```python
@tla.kernel
def read_ready(flag: tla.Tensor):
    with tla.vector():
        observed = tla_dist.signal_wait(flag, tla_dist.CMP_GE, 1)
```

<a id="tla_dist.wait_op"></a>

## `tla_dist.wait_op`

**源码：** [`direct.wait_op`](../../../../../catlass/tla_dist/direct.py)

功能说明：

阻塞等待本地信号字满足指定比较条件，不返回观测值。

函数原型：

```python
tla_dist.wait_op(
    signal_var: tla.Tensor,
    signal_op: ComparisonType,
    signal_val: Numeric | int | float,
) -> None
```

参数说明：

- `signal_var`（`tla.Tensor`）：本地 GM 信号字。
- `signal_op`（`ComparisonType`）：比较操作。
- `signal_val`（`Numeric | int | float`）：比较值。

约束说明：

- 支持有符号或无符号 8/16/32/64 位整数和 `Float32`。
- 只能在 `tla.vector()` 的标量区域调用。
- 只能等待本地地址，远端发布由调用方单独完成。

同步范围：

- 当前 AIV 只等待本地信号字满足条件，不等待其他 AIV 或 PE。

作用范围：

- 作用于调用 AIV 看到的一个本地 GM 信号字。

调用示例：

```python
@tla.kernel
def wait_count(flag: tla.Tensor):
    with tla.vector():
        tla_dist.wait_op(flag, tla_dist.CMP_GE, 4)
```

<a id="tla_dist.wait"></a>

## `tla_dist.wait`

**源码：** [`direct.wait`](../../../../../catlass/tla_dist/direct.py)

功能说明：

阻塞等待本地整数或 `Float32` 信号字不再等于目标值。

函数原型：

```python
tla_dist.wait(signal_var: tla.Tensor, signal_val: Numeric | int | float) -> None
```

参数说明：

- `signal_var`（`tla.Tensor`）：本地 GM 信号字。
- `signal_val`（`Numeric | int | float`）：需要等待离开的旧值。

约束说明：

- 支持有符号或无符号 8/16/32/64 位整数和 `Float32`。
- 只能在 `tla.vector()` 的标量区域调用。
- 例如传入 `0` 时，信号字变成任意非零值后继续执行。

同步范围：

- 当前 AIV 只等待本地信号字变化，不执行组内或全卡同步。

作用范围：

- 作用于调用 AIV 看到的一个本地 GM 信号字。

调用示例：

```python
@tla.kernel
def wait_change(flag: tla.Tensor):
    with tla.vector():
        tla_dist.wait(flag, 0)
```

<a id="signalparams"></a>

## `SignalParams`

**源码：** [`params.SignalParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

为 `signal_op` 显式提供 UB 工作区和事件号，避免通信接口隐式占用流水资源。

函数原型：

```python
@dataclass
class SignalParams:
    ub_workspace: tla.Tensor
    event_id: int
```

参数说明：

- `ub_workspace`（`tla.Tensor`）：32 字节对齐的 UB 视图。`SIGNAL_ADD` 至少 32 Byte，`SIGNAL_SET` 至少 128 Byte。
- `event_id`（`int`）：编译期事件号，取值 `0～7`。

约束说明：

- 同一 AIV 上并发的信号操作必须使用不重叠的工作区和事件号。

同步范围：

- 参数对象本身不执行同步。

作用范围：

- 工作区和事件号只属于创建并使用该对象的 AIV 信号操作。

调用示例：

```python
with tla.vector():
    signal_params = tla_dist.params.SignalParams(signal_workspace, event_id=2)
    tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_ADD, peer, params=signal_params)
```

<a id="signalop"></a>

## `SignalOp`

**源码：** [`direct.SignalOp`](../../../../../catlass/tla_dist/direct.py)

功能说明：

选择 `signal_op` 对远端信号字执行覆盖或原子累加。

| 枚举成员 | 含义 | 调用示例 |
|------|------|------|
| [`SIGNAL_SET`](#signal_set) | 将信号字改写为 `signal_val`。 | `tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)` |
| [`SIGNAL_ADD`](#signal_add) | 将 `signal_val` 原子加到信号字。 | `tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_ADD, peer, params=params)` |

同步范围：

- 枚举本身不执行同步。

作用范围：

- 决定一个远端信号字采用覆盖或原子累加。

调用示例：

```python
with tla.vector():
    tla_dist.signal_op(flag, 1, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="signal_set"></a>

### `SIGNAL_SET`

**源码：** [`direct.SIGNAL_SET`](../../../../../catlass/tla_dist/direct.py)

功能说明：

`SignalOp.SIGNAL_SET` 的根命名空间别名，用于发布一个新的 ready 值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 控制 `signal_op` 覆盖写入指定 PE 的一个信号字。

调用示例：

```python
with tla.vector():
    tla_dist.signal_op(flag, round_id, tla_dist.SIGNAL_SET, peer, params=params)
```

<a id="signal_add"></a>

### `SIGNAL_ADD`

**源码：** [`direct.SIGNAL_ADD`](../../../../../catlass/tla_dist/direct.py)

功能说明：

`SignalOp.SIGNAL_ADD` 的根命名空间别名，用于累计多个发送方的完成数。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 控制 `signal_op` 原子累加指定 PE 的一个信号字。

调用示例：

```python
with tla.vector():
    tla_dist.signal_op(received_count, 1, tla_dist.SIGNAL_ADD, peer, params=params)
```

<a id="comparisontype"></a>

## `ComparisonType`

**源码：** [`direct.ComparisonType`](../../../../../catlass/tla_dist/direct.py)

功能说明：

选择 `signal_wait` 和 `wait_op` 使用的比较条件。

| 枚举成员 | 含义 | 调用示例 |
|------|------|------|
| [`CMP_EQ`](#cmp_eq) | 等于。 | `tla_dist.wait_op(flag, tla_dist.CMP_EQ, 1)` |
| [`CMP_NE`](#cmp_ne) | 不等于。 | `tla_dist.wait_op(flag, tla_dist.CMP_NE, 0)` |
| [`CMP_GT`](#cmp_gt) | 大于。 | `tla_dist.wait_op(flag, tla_dist.CMP_GT, 0)` |
| [`CMP_GE`](#cmp_ge) | 大于等于。 | `tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)` |
| [`CMP_LT`](#cmp_lt) | 小于。 | `tla_dist.wait_op(flag, tla_dist.CMP_LT, 4)` |
| [`CMP_LE`](#cmp_le) | 小于等于。 | `tla_dist.wait_op(flag, tla_dist.CMP_LE, 4)` |

同步范围：

- 枚举本身不执行同步。

作用范围：

- 决定本地信号等待采用哪一种比较条件。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)
```

<a id="cmp_eq"></a>

### `CMP_EQ`

**源码：** [`direct.CMP_EQ`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字等于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否等于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_EQ, 1)
```

<a id="cmp_ne"></a>

### `CMP_NE`

**源码：** [`direct.CMP_NE`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字不等于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否不等于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_NE, 0)
```

<a id="cmp_gt"></a>

### `CMP_GT`

**源码：** [`direct.CMP_GT`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字大于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否大于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GT, 0)
```

<a id="cmp_ge"></a>

### `CMP_GE`

**源码：** [`direct.CMP_GE`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字大于等于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否大于等于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_GE, 1)
```

<a id="cmp_lt"></a>

### `CMP_LT`

**源码：** [`direct.CMP_LT`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字小于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否小于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_LT, 4)
```

<a id="cmp_le"></a>

### `CMP_LE`

**源码：** [`direct.CMP_LE`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待信号字小于等于目标值。

同步范围：

- 枚举值本身不执行同步。

作用范围：

- 让等待接口比较信号字是否小于等于目标值。

调用示例：

```python
with tla.vector():
    tla_dist.wait_op(flag, tla_dist.CMP_LE, 4)
```
