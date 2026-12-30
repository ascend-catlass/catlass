---
nav_order: 93
---

<!--
Manually maintained Chinese Language reference.
The page follows the same structure as the SIMD language reference.
-->

# PE 查询与完成等待

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

`tla_dist.direct` 提供 PE / team 查询、UDMA 队列额度查询以及 UDMA/RDMA 完成等待。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla_dist.my_pe`](#tla_dist.my_pe) | 返回本卡在 WORLD 中的 PE rank。 |
| [`tla_dist.n_pes`](#tla_dist.n_pes) | 返回 WORLD 中的 PE 数量。 |
| [`tla_dist.team_my_pe`](#tla_dist.team_my_pe) | 返回本卡在指定 team 中的 rank。 |
| [`tla_dist.team_n_pes`](#tla_dist.team_n_pes) | 返回指定 team 的 PE 数量。 |
| [`tla_dist.has_credit`](#tla_dist.has_credit) | 查询 UDMA 队列是否至少剩余指定数量的 WQE block。 |
| [`tla_dist.quiet`](#tla_dist.quiet) | 等待指定 PE/QP 的 UDMA 或 RDMA 请求完成。 |
| [`tla_dist.quiet_warp`](#tla_dist.quiet_warp) | 在 SIMT warp 作用域等待 UDMA 请求完成。 |
| [`tla_dist.quiet_block`](#tla_dist.quiet_block) | 在 SIMT block 作用域等待 UDMA 请求完成。 |

<a id="tla_dist.my_pe"></a>

## `tla_dist.my_pe`

**源码：** [`direct.my_pe`](../../../../../catlass/tla_dist/direct.py)

功能说明：

返回调用者在 WORLD 中的 PE rank，编号从 0 开始。

函数原型：

```python
tla_dist.my_pe() -> tla.Int32
```

约束说明：

- 必须在 kernel 的 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。

同步范围：

- 不执行同步，只读取当前执行位置。

作用范围：

- 返回当前 AIV 或 SIMT 调用者在 WORLD 中的 rank。

调用示例：

```python
@tla.kernel
def record_rank(out: tla.Tensor):
    with tla.vector():
        rank = tla_dist.my_pe()
        out[0] = rank
```

<a id="tla_dist.n_pes"></a>

## `tla_dist.n_pes`

**源码：** [`direct.n_pes`](../../../../../catlass/tla_dist/direct.py)

功能说明：

返回 WORLD 中的 PE 数量。

函数原型：

```python
tla_dist.n_pes() -> tla.Int32
```

约束说明：

- 必须在 kernel 的 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。

同步范围：

- 不执行同步，只读取当前执行位置。

作用范围：

- 返回当前任务的 WORLD PE 数量。

调用示例：

```python
@tla.kernel
def record_world_size(out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.n_pes()
```

<a id="tla_dist.team_my_pe"></a>

## `tla_dist.team_my_pe`

**源码：** [`direct.team_my_pe`](../../../../../catlass/tla_dist/direct.py)

功能说明：

返回调用者在指定 SHMEM team 中的 rank。非法 team 返回 `-1`。

函数原型：

```python
tla_dist.team_my_pe(team: IndexLike) -> tla.Int32
```

参数说明：

- `team`（`IndexLike`）：SHMEM team 句柄。

约束说明：

- 必须在 kernel 的 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。

同步范围：

- 不执行同步，只读取当前执行位置。

作用范围：

- 返回当前 AIV 或 SIMT 调用者在指定 team 中的 rank。

调用示例：

```python
@tla.kernel
def record_team_rank(team: tla.Int32, out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.team_my_pe(team)
```

<a id="tla_dist.team_n_pes"></a>

## `tla_dist.team_n_pes`

**源码：** [`direct.team_n_pes`](../../../../../catlass/tla_dist/direct.py)

功能说明：

返回指定 SHMEM team 的 PE 数量。非法 team 返回 `-1`。

函数原型：

```python
tla_dist.team_n_pes(team: IndexLike) -> tla.Int32
```

参数说明：

- `team`（`IndexLike`）：SHMEM team 句柄。

约束说明：

- 必须在 kernel 的 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。

同步范围：

- 不执行同步，只读取当前执行位置。

作用范围：

- 返回指定 team 的 PE 数量。

调用示例：

```python
@tla.kernel
def record_team_size(team: tla.Int32, out: tla.Tensor):
    with tla.vector():
        out[0] = tla_dist.team_n_pes(team)
```

<a id="tla_dist.has_credit"></a>

## `tla_dist.has_credit`

**源码：** [`direct.has_credit`](../../../../../catlass/tla_dist/direct.py)

功能说明：

查询 `pe` 和 `params.qp_idx` 对应的 UDMA 队列是否至少剩余 `wqe_bb_cnt` 个 WQE block。接口只查询，不提交请求。

函数原型：

```python
tla_dist.has_credit(
    pe: IndexLike,
    wqe_bb_cnt: IndexLike,
    params: UDMARemoteCopyParams,
) -> tla.Bool
```

参数说明：

- `pe`（`IndexLike`）：目标 PE。
- `wqe_bb_cnt`（`IndexLike`）：范围为 `[1, 2**31)` 的整数，不能是 `Bool`。
- `params`（`UDMARemoteCopyParams`）：提供目标 QP。

约束说明：

- 必须在 kernel 的 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。
- 只适用于 UDMA。标量区域只读取 `params.qp_idx`；SIMT 区域拒绝在 `params` 上设置工作区、事件号、原子模式或批量字段。

同步范围：

- 不执行同步，只查询队列状态。

作用范围：

- 查询指定 PE/QP 的 UDMA 队列 credit，不提交请求。

调用示例：

```python
@tla.kernel
def submit_if_ready(peer: tla.Int32, out: tla.Tensor):
    with tla.vector():
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        out[0] = tla_dist.has_credit(peer, 1, params)
```

<a id="tla_dist.quiet"></a>

## `tla_dist.quiet`

**源码：** [`direct.quiet`](../../../../../catlass/tla_dist/direct.py)

功能说明：

等待发往 `pe`、位于 `params.qp_idx` 队列上的 UDMA 或 RDMA 请求完成。`quiet` 不会自动提交延迟请求，批量提交时需先用 `Action.SUBMIT` 提交最后一个非空 tile。

函数原型：

```python
tla_dist.quiet(
    pe: IndexLike,
    params: UDMARemoteCopyParams | RDMARemoteCopyParams,
) -> None
```

参数说明：

- `pe`（`IndexLike`）：目标 PE。
- `params`（`UDMARemoteCopyParams | RDMARemoteCopyParams`）：提交时使用的同一 QP 参数。RDMA 还要求使用同一 UB 工作区和事件号。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- 提交和 quiet 必须使用相同的 PE 与 QP。

同步范围：

- 当前 AIV 等待发往指定 PE、指定 QP 的 UDMA/RDMA 请求完成，不等待其他 AIV 或 PE。

作用范围：

- 排空一个 PE/QP 队列上的已提交请求。

调用示例：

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

**源码：** [`direct.quiet_warp`](../../../../../catlass/tla_dist/direct.py)

功能说明：

在 SIMT warp 作用域等待 UDMA 请求完成。每个 warp 的 lane 0 轮询完成状态，warp 内线程保持一致继续执行。

函数原型：

```python
tla_dist.quiet_warp(pe: IndexLike, params: UDMARemoteCopyParams) -> None
```

参数说明：

- `pe`（`IndexLike`）：提交请求的目标 PE。
- `params`（`UDMARemoteCopyParams`）：使用与 `put_nbi_warp` 或 `get_nbi_warp` 相同的 `qp_idx`。

约束说明：

- 必须在 SIMT 区域由 warp 内所有线程一致调用。
- 只支持 UDMA，不能传 UB 工作区、事件号、原子模式或批量字段。

同步范围：

- 由每个 warp 的 lane 0 等待指定 PE/QP，warp 内线程保持一致继续。

作用范围：

- 作用于当前 warp 使用的一个 UDMA PE/QP 队列。

调用示例：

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

**源码：** [`direct.quiet_block`](../../../../../catlass/tla_dist/direct.py)

功能说明：

在 SIMT block 作用域等待 UDMA 请求完成。thread 0 轮询完成状态，随后执行 block barrier，让所有线程一起返回。

函数原型：

```python
tla_dist.quiet_block(pe: IndexLike, params: UDMARemoteCopyParams) -> None
```

参数说明：

- `pe`（`IndexLike`）：提交请求的目标 PE。
- `params`（`UDMARemoteCopyParams`）：使用与 `put_nbi_block` 或 `get_nbi_block` 相同的 `qp_idx`。

约束说明：

- 必须在 SIMT 区域由 block 内所有线程一致调用。
- 只支持 UDMA，不能传 UB 工作区、事件号、原子模式或批量字段。

同步范围：

- 由 thread 0 等待指定 PE/QP，再做 block 内同步，其他 PE 不参与。

作用范围：

- 作用于当前 SIMT block 使用的一个 UDMA PE/QP 队列和 block 内线程。

调用示例：

```python
@tla.kernel
def block_transfer(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        params = tla_dist.params.UDMARemoteCopyParams(qp_idx=0)
        tla_dist.put_nbi_block(dst, src, peer, params)
        tla_dist.quiet_block(peer, params)
```
