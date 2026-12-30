---
nav_order: 92
---

<!--
Manually maintained Chinese Language reference.
The page follows the same structure as the SIMD language reference.
-->

# 集合同步

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

`tla_dist.collective` 提供 team 内或全部 PE 的到达同步。`sync` 只等待参与者到达，`barrier` 还会先排空指定传输。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla_dist.sync`](#tla_dist.sync) | 等待指定 team 内的参与 AIV 到达。 |
| [`tla_dist.sync_all`](#tla_dist.sync_all) | 等待全部 PE 的参与 AIV 到达。 |
| [`tla_dist.barrier`](#tla_dist.barrier) | 排空指定传输后，等待 team 内参与 AIV 到达。 |
| [`tla_dist.barrier_all`](#tla_dist.barrier_all) | 排空指定传输后，等待全部 PE 到达。 |
| [`SyncParams`](#syncparams) | 指定同步传输类型、UB 工作区和事件号。 |

<a id="tla_dist.sync"></a>

## `tla_dist.sync`

**源码：** [`collective.sync`](../../../../../catlass/tla_dist/collective.py)

功能说明：

等待 `team` 内所有参与 AIV 到达同一点，不等待此前提交的 UDMA/RDMA 请求完成。

函数原型：

```python
tla_dist.sync(team: IndexLike, *, params: SyncParams) -> None
```

参数说明：

- `team`（`IndexLike`）：SHMEM team 句柄。
- `params`（`SyncParams`）：选择 `mte`、`auto` 或 `rdma` 及其资源。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- `transport="mte"` 时省略 UB 工作区和事件号。
- `transport="auto"` 或 `transport="rdma"` 时，每个参与 AIV 需要 32 字节对齐且至少 128 Byte 的 UB 工作区，事件号取 `0～7`。
- 所有参与者必须以相同顺序调用匹配的 collective。

同步范围：

- 等待 `team` 内参与 AIV 到达，不排空此前提交的 UDMA/RDMA。

作用范围：

- 影响指定 `team` 内执行该 collective 的 AIV。

调用示例：

```python
@tla.kernel
def sync_team(team: tla.Int32):
    with tla.vector():
        params = tla_dist.params.SyncParams(transport="mte")
        tla_dist.sync(team, params=params)
```

<a id="tla_dist.sync_all"></a>

## `tla_dist.sync_all`

**源码：** [`collective.sync_all`](../../../../../catlass/tla_dist/collective.py)

功能说明：

等待所有 PE 的参与 AIV 到达同一点，不排空此前提交的传输请求。

函数原型：

```python
tla_dist.sync_all(*, params: SyncParams) -> None
```

参数说明：

- `params`（`SyncParams`）：同步传输类型和资源。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- 所有 PE 必须按相同顺序调用，否则 kernel 可能死锁。
- MTE 支持 `sync_all`，不支持 `barrier_all`。

同步范围：

- 等待全部 PE 的参与 AIV 到达，不排空此前提交的传输。

作用范围：

- 影响所有 PE 中执行该 collective 的 AIV。

调用示例：

```python
@tla.kernel
def sync_world():
    with tla.vector():
        tla_dist.sync_all(params=tla_dist.params.SyncParams(transport="mte"))
```

<a id="tla_dist.barrier"></a>

## `tla_dist.barrier`

**源码：** [`collective.barrier`](../../../../../catlass/tla_dist/collective.py)

功能说明：

先排空 `params.transport` 指定的传输，再等待 `team` 内的参与 AIV 到达。

函数原型：

```python
tla_dist.barrier(team: IndexLike, *, params: SyncParams) -> None
```

参数说明：

- `team`（`IndexLike`）：SHMEM team 句柄。
- `params`（`SyncParams`）：同步传输及其完成资源。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- `transport="mte"` 会被拒绝，MTE 到达同步使用 `sync`。
- 所有参与者必须按相同顺序调用同一个 collective。

同步范围：

- 先等待 `params.transport` 的传输完成，再等待 `team` 内参与 AIV 到达。

作用范围：

- 影响指定 `team` 内执行该 collective 的 AIV，并排空它们对应的传输。

调用示例：

```python
@tla.kernel
def barrier_team(team: tla.Int32, workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SyncParams(transport="rdma", ub_workspace=workspace, event_id=0)
        tla_dist.barrier(team, params=params)
```

<a id="tla_dist.barrier_all"></a>

## `tla_dist.barrier_all`

**源码：** [`collective.barrier_all`](../../../../../catlass/tla_dist/collective.py)

功能说明：

先排空指定传输，再等待所有 PE 的参与 AIV 到达同一点。

函数原型：

```python
tla_dist.barrier_all(*, params: SyncParams) -> None
```

参数说明：

- `params`（`SyncParams`）：选择 `auto` 或 `rdma` 及其完成资源。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- `transport="mte"` 会被拒绝。
- 所有 PE 必须按相同顺序调用。

同步范围：

- 先等待指定传输完成，再等待全部 PE 的参与 AIV 到达。

作用范围：

- 影响所有 PE 中执行该 collective 的 AIV，并排空它们对应的传输。

调用示例：

```python
@tla.kernel
def barrier_world(workspace: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.SyncParams(transport="auto", ub_workspace=workspace, event_id=1)
        tla_dist.barrier_all(params=params)
```

<a id="syncparams"></a>

## `SyncParams`

**源码：** [`params.SyncParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

把集合同步使用的 transport、临时 UB 和事件号显式传给 lowering。

函数原型：

```python
@dataclass
class SyncParams:
    transport: str = "auto"
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

参数说明：

- `transport`（`str`）：`"mte"`、`"auto"` 或 `"rdma"`。
- `ub_workspace`（`tla.Tensor | None`）：`auto` 或 `rdma` 必填，每个参与 AIV 至少 128 Byte；`mte` 省略。
- `event_id`（`int | None`）：`auto` 或 `rdma` 必填，范围为 `0～7`；`mte` 省略。

约束说明：

- MTE 支持 `sync` 和 `sync_all`，MTE `barrier` 和 `barrier_all` 会被拒绝。
- 工作区起始地址必须按 32 字节对齐。

同步范围：

- 参数对象本身不执行同步。

作用范围：

- 其 transport、UB 和事件号供一次 collective 在每个参与 AIV 上使用。

调用示例：

```python
with tla.vector():
    mte_params = tla_dist.params.SyncParams(transport="mte")
    rdma_params = tla_dist.params.SyncParams(
        transport="rdma", ub_workspace=sync_workspace, event_id=0
    )
```
