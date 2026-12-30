---
nav_order: 95
---

<!--
Manually maintained Chinese Language reference.
The page follows the same structure as the SIMD language reference.
-->

# 单边远程内存访问

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

`tla_dist.rma` 提供标量 `p/g`、阻塞与非阻塞 tile 搬运，以及 warp/block 作用域的 SIMT 搬运。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla_dist.p`](#tla_dist.p) | 向指定 PE 的对称 GM 写入一个标量。 |
| [`tla_dist.g`](#tla_dist.g) | 从指定 PE 的对称 GM 读取一个标量。 |
| [`tla_dist.put`](#tla_dist.put) | 阻塞写入一个 tile，返回时请求已完成。 |
| [`tla_dist.get`](#tla_dist.get) | 阻塞读取一个 tile，返回时数据已写入本地目标。 |
| [`tla_dist.put_nbi`](#tla_dist.put_nbi) | 非阻塞写入一个 tile。 |
| [`tla_dist.get_nbi`](#tla_dist.get_nbi) | 非阻塞读取一个 tile。 |
| [`tla_dist.put_warp`](#tla_dist.put_warp) | warp 作用域的阻塞 MTE 写入。 |
| [`tla_dist.get_warp`](#tla_dist.get_warp) | warp 作用域的阻塞 MTE 读取。 |
| [`tla_dist.put_block`](#tla_dist.put_block) | block 作用域的阻塞 MTE 写入。 |
| [`tla_dist.get_block`](#tla_dist.get_block) | block 作用域的阻塞 MTE 读取。 |
| [`tla_dist.put_nbi_warp`](#tla_dist.put_nbi_warp) | warp 作用域的非阻塞 MTE 或 UDMA 写入。 |
| [`tla_dist.get_nbi_warp`](#tla_dist.get_nbi_warp) | warp 作用域的非阻塞 MTE 或 UDMA 读取。 |
| [`tla_dist.put_nbi_block`](#tla_dist.put_nbi_block) | block 作用域的非阻塞 MTE 或 UDMA 写入。 |
| [`tla_dist.get_nbi_block`](#tla_dist.get_nbi_block) | block 作用域的非阻塞 MTE 或 UDMA 读取。 |
| [`RemoteCopyParams`](#remotecopyparams) | 传输参数的基类类型。 |
| [`MTERemoteCopyParams`](#mteremotecopyparams) | MTE 传输参数。 |
| [`UDMARemoteCopyParams`](#udmaremotecopyparams) | UDMA 队列和提交策略参数。 |
| [`RDMARemoteCopyParams`](#rdmaremotecopyparams) | RDMA 队列和完成资源参数。 |
| [`Action`](#action) | UDMA 请求的立即、延迟或提交策略。 |
| [`Order`](#order) | UDMA WQE 的排序域。 |
| [`UDMAOpConfig`](#udmaopconfig) | UDMA WQE 的编译期配置。 |
| [`SubmitState`](#submitstate) | UDMA 批量提交的 kernel 内状态。 |

## 通用约束

- 远端端点必须位于 SHMEM 对称 GM。
- view 的逻辑秩为 1 或 2，源和目的 dtype 一致。阻塞式 `put/get` 与 SIMT 变体要求逻辑尺寸编译期已知且物理内存连续；标量 `tla.vector()` 区域的 `put_nbi/get_nbi` 要求 `RowMajor` 且最内层 stride 为 `1`，允许行间带跨步的二维子视图。
- 标量 vector 区域的 `put/get/put_nbi/get_nbi` 只能由 AIV 标量区调用。
- UDMA/RDMA 的 NBI 请求在复用队列或数据前必须对相同 PE/QP 调用 `quiet`。
- MTE 的 GM->UB 结果在消费前需要 MTE2 依赖，复用 UB 源或工作区前需要 MTE3->MTE2 依赖。

<a id="tla_dist.p"></a>

## `tla_dist.p`

**源码：** [`rma.p`](../../../../../catlass/tla_dist/rma.py)

功能说明：

向目标 PE 的对称 GM 单元素 tensor 写入一个标量。

函数原型：

```python
tla_dist.p(dst: tla.Tensor, src: Numeric | float, pe: IndexLike) -> None
```

参数说明：

- `dst`（`tla.Tensor`）：目标 PE 的对称 GM 单元素视图。
- `src`（`Numeric | float`）：待写入的标量，不能传 tensor。
- `pe`（`IndexLike`）：目标 PE。

约束说明：

- 可在标量 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。
- 支持 Float16、BFloat16、Float32、Int8/16/32/64、UInt8/16/32/64，不支持 Float64。

同步范围：

- 当前调用者等待这个标量写操作完成，不执行 team 或全卡同步。

作用范围：

- 更新指定 PE 对称 GM 的一个标量。

调用示例：

```python
@tla.kernel
def write_scalar(flag: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        tla_dist.p(flag, 1, peer)
```

<a id="tla_dist.g"></a>

## `tla_dist.g`

**源码：** [`rma.g`](../../../../../catlass/tla_dist/rma.py)

功能说明：

从目标 PE 的对称 GM 单元素 tensor 读取一个标量并返回。

函数原型：

```python
tla_dist.g(src: tla.Tensor, pe: IndexLike) -> Numeric
```

参数说明：

- `src`（`tla.Tensor`）：目标 PE 的对称 GM 单元素视图。
- `pe`（`IndexLike`）：目标 PE。

约束说明：

- 可在标量 vector 区域或 `tla.vec.func(mode="simt")` 区域调用。
- `src` 必须是对称 GM 单元素视图，类型限制与 `p` 相同。

同步范围：

- 当前调用者等待这个标量读结果，不执行 team 或全卡同步。

作用范围：

- 读取指定 PE 对称 GM 的一个标量并返回。

调用示例：

```python
@tla.kernel
def read_scalar(flag: tla.Tensor, out: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        out[0] = tla_dist.g(flag, peer)
```

<a id="tla_dist.put"></a>

## `tla_dist.put`

**源码：** [`rma.put`](../../../../../catlass/tla_dist/rma.py)

功能说明：

把本地 tile 写入 `pe` 的对称 GM，并等待请求完成。返回后可以复用源 tile 和通信资源。

函数原型：

```python
tla_dist.put(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

参数说明：

- `dst`：远端对称 GM 目标视图。
- `src`：本地 GM 视图。SIMT thread 还允许本地 UB 视图。
- `pe`：目标 PE。
- `params`：标量 vector 区域传入 MTE、UDMA 或 RDMA 参数；SIMT thread 省略并使用 MTE。

约束说明：

- 标量 vector 区域仅支持 GM->GM，必须显式提供工作区和事件号。
- 阻塞式 `put/get` 支持 Float16、BFloat16、Float32，以及有符号或无符号 Int8/16/32/64；不支持 Float64。
- GM->GM 工作区容量要求：MTE 至少 128 Byte 且与源 dtype 一致，UDMA 至少 256 Byte，RDMA 至少 128 Byte；工作区起始地址须按 32 Byte 对齐。
- UDMA 阻塞操作只能使用 `Action.IMMEDIATE` 和默认 `UDMAOpConfig`。
- 元素数取源和目的视图中的较小值，且必须为正的 `uint32` 范围整数。

同步范围：

- 当前 AIV 等待指定 PE/QP 的一个 tile 传输完成，不等待其他 AIV 或 PE。

作用范围：

- 写入指定 PE 对称 GM 的一个 tile。

调用示例：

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

**源码：** [`rma.get`](../../../../../catlass/tla_dist/rma.py)

功能说明：

从 `pe` 的对称 GM 读取 tile 到本地目标，并等待请求完成。返回后可以读取目的 tile。

函数原型：

```python
tla_dist.get(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

参数说明：

- `dst`：本地 GM 目标视图。SIMT thread 还允许本地 UB 视图。
- `src`：远端对称 GM 源视图。
- `pe`：源所在 PE。
- `params`：标量 vector 区域传入 MTE、UDMA 或 RDMA 参数；SIMT thread 省略并使用 MTE。

约束说明：

- 标量 vector 区域仅支持 GM->GM，必须显式提供工作区和事件号。
- 阻塞式 `put/get` 支持 Float16、BFloat16、Float32，以及有符号或无符号 Int8/16/32/64；不支持 Float64。
- GM->GM 工作区容量要求：MTE 至少 128 Byte 且与源 dtype 一致，UDMA 至少 256 Byte，RDMA 至少 128 Byte；工作区起始地址须按 32 Byte 对齐。
- 返回时目的 tile 可以被本地计算读取。

同步范围：

- 当前 AIV 等待指定 PE/QP 的一个 tile 传输完成，不等待其他 AIV 或 PE。

作用范围：

- 把指定 PE 的一个 tile 写入本地目标。

调用示例：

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

**源码：** [`rma.put_nbi`](../../../../../catlass/tla_dist/rma.py)

功能说明：

提交 tile 写入后立即返回。UDMA/RDMA 在复用队列或源数据前需要 `quiet`，MTE 需要相应的 pipe 依赖。

函数原型：

```python
tla_dist.put_nbi(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

参数说明：

- `dst`、`src`、`pe`：端点角色与 `put` 相同。
- `params`：选择 MTE、UDMA 或 RDMA。SIMT thread 作用域省略 `params` 并使用 MTE；标量 GM->GM 传输必须提供工作区与事件号，直接 UB 传输可省略。

约束说明：

- 标量 `tla.vector()` 区域的 `put_nbi` 要求 `RowMajor` 且最内层 stride 为 `1`，支持 `Float16`、`BFloat16`、`Float32`、`Float64` 以及有符号或无符号 `Int8/16/32/64`；SIMT thread 作用域要求编译期尺寸已知的连续视图且不支持 `Float64`。
- UDMA 和 RDMA NBI 只支持 GM->GM。
- MTE GM->GM 要求工作区与 `src` 同 dtype、起始地址按 32 Byte 对齐，且容量足以容纳整个搬运 tile（每行向上补齐至 32 Byte 整数倍）。
- `MTERemoteCopyParams(compact=True)` 只用于 UB->GM 的 `put_nbi`；多行非 `compact` 的 UB->GM 直传要求 UB 行步长按 32 Byte 对齐。

同步范围：

- 提交后不等待。UDMA/RDMA 在复用队列或源数据前对同一 PE/QP 执行 `quiet`，MTE 使用对应 pipe 依赖。

作用范围：

- 把一个 tile 排入指定 PE 的远端对称 GM，远端消费仍需 ready 协议。

调用示例：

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

**源码：** [`rma.get_nbi`](../../../../../catlass/tla_dist/rma.py)

功能说明：

提交从远端读取 tile 后立即返回。消费本地目标前必须完成对应的传输同步。

函数原型：

```python
tla_dist.get_nbi(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: RemoteCopyParams | None = None,
) -> None
```

参数说明：

- `dst`、`src`、`pe`：端点角色与 `get` 相同。
- `params`：选择 MTE、UDMA 或 RDMA。SIMT thread 作用域省略 `params` 并使用 MTE；GM->GM 传输必须提供工作区和事件号。

约束说明：

- 标量 `tla.vector()` 区域的 `get_nbi` 要求 `RowMajor` 且最内层 stride 为 `1`，支持 `Float16`、`BFloat16`、`Float32`、`Float64` 以及有符号或无符号 `Int8/16/32/64`；SIMT thread 作用域要求编译期尺寸已知的连续视图且不支持 `Float64`。
- UDMA 和 RDMA NBI 只支持 GM->GM。
- MTE GM->GM 要求工作区与 `src` 同 dtype、起始地址按 32 Byte 对齐，且容量足以容纳整个搬运 tile（每行向上补齐至 32 Byte 整数倍）。
- 多行直接 MTE GM->UB 传输要求 UB 行步长按 32 Byte 对齐，且消费结果前要建立 MTE2 依赖。

同步范围：

- 提交后不等待。UDMA/RDMA 在消费结果或复用队列前对同一 PE/QP 执行 `quiet`，MTE 在消费目标前使用 MTE2。

作用范围：

- 把指定 PE 的一个 tile 排入本地目标。

调用示例：

```python
@tla.kernel
def nonblocking_get(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, params: tla_dist.params.UDMARemoteCopyParams):
    with tla.vector():
        tla_dist.get_nbi(dst, src, peer, params)
        tla_dist.quiet(peer, params)
```

<a id="tla_dist.put_warp"></a>

## `tla_dist.put_warp`

**源码：** [`rma.put_warp`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT warp 作用域执行立即完成的 MTE 写入。warp 内所有线程必须一致执行。

函数原型：

```python
tla_dist.put_warp(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

约束说明：

- 只能在 `tla.vec.func(mode="simt")` 内调用。
- 远端端点是对称 GM，本地端点为 GM 或 UB。

同步范围：

- 当前 warp 参与传输，不执行 team 或全卡同步。

作用范围：

- 由一个 warp 向指定 PE 写入一个连续视图。

调用示例：

```python
@tla.kernel
def put_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tla_dist.put_warp(dst, src, peer)
```

<a id="tla_dist.get_warp"></a>

## `tla_dist.get_warp`

**源码：** [`rma.get_warp`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT warp 作用域执行立即完成的 MTE 读取。

函数原型：

```python
tla_dist.get_warp(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

约束说明：

- 只能在 `tla.vec.func(mode="simt")` 内调用，warp 内所有线程保持一致。

同步范围：

- 当前 warp 参与传输，不执行 team 或全卡同步。

作用范围：

- 由一个 warp 从指定 PE 读取一个连续视图。

调用示例：

```python
@tla.kernel
def get_by_warp(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tla_dist.get_warp(dst, src, peer)
```

<a id="tla_dist.put_block"></a>

## `tla_dist.put_block`

**源码：** [`rma.put_block`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT block 作用域执行立即完成的 MTE 写入。

函数原型：

```python
tla_dist.put_block(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

约束说明：

- 只能在 `tla.vec.func(mode="simt")` 内调用，block 内所有线程保持一致。

同步范围：

- 当前 block 参与传输，不执行 team 或全卡同步。

作用范围：

- 由一个 SIMT block 向指定 PE 写入一个连续视图。

调用示例：

```python
@tla.kernel
def put_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        tla_dist.put_block(dst, src, peer)
```

<a id="tla_dist.get_block"></a>

## `tla_dist.get_block`

**源码：** [`rma.get_block`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT block 作用域执行立即完成的 MTE 读取。

函数原型：

```python
tla_dist.get_block(dst: tla.Tensor, src: tla.Tensor, pe: IndexLike) -> None
```

约束说明：

- 只能在 `tla.vec.func(mode="simt")` 内调用，block 内所有线程保持一致。

同步范围：

- 当前 block 参与传输，不执行 team 或全卡同步。

作用范围：

- 由一个 SIMT block 从指定 PE 读取一个连续视图。

调用示例：

```python
@tla.kernel
def get_by_block(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32):
    with tla.vec.func(mode="simt", thread_block_dim=128):
        tla_dist.get_block(dst, src, peer)
```

<a id="tla_dist.put_nbi_warp"></a>

## `tla_dist.put_nbi_warp`

**源码：** [`rma.put_nbi_warp`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT warp 作用域提交非阻塞 MTE 或 UDMA 写入。UDMA 需要随后调用 `quiet_warp`。

函数原型：

```python
tla_dist.put_nbi_warp(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

约束说明：

- 所有 warp 线程一致调用。
- UDMA 只使用 `qp_idx`，不能传 workspace、event、atomic 或批量字段。

同步范围：

- 提交后不等待；UDMA 用 `quiet_warp`，MTE 使用 pipe 依赖。

作用范围：

- 由一个 warp 向指定 PE 排入一个 tile 写请求。

调用示例：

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

**源码：** [`rma.get_nbi_warp`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT warp 作用域提交非阻塞 MTE 或 UDMA 读取。UDMA 需要随后调用 `quiet_warp`。

函数原型：

```python
tla_dist.get_nbi_warp(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

约束说明：

- 所有 warp 线程必须一致调用。
- UDMA 只使用 `qp_idx`，不能传入工作区、事件号、原子或批量字段。

同步范围：

- 提交后不等待；UDMA 用 `quiet_warp`，MTE2 保护本地目标消费。

作用范围：

- 由一个 warp 从指定 PE 排入一个 tile 读请求。

调用示例：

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

**源码：** [`rma.put_nbi_block`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT block 作用域提交非阻塞 MTE 或 UDMA 写入。UDMA 需要随后调用 `quiet_block`。

函数原型：

```python
tla_dist.put_nbi_block(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

约束说明：

- 所有 block 线程必须一致调用。
- UDMA 只使用 `qp_idx`，不能传入工作区、事件号、原子或批量字段。

同步范围：

- 提交后不等待；UDMA 用 `quiet_block`，MTE 使用 pipe 依赖。

作用范围：

- 由一个 block 向指定 PE 排入一个 tile 写请求。

调用示例：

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

**源码：** [`rma.get_nbi_block`](../../../../../catlass/tla_dist/rma.py)

功能说明：

在 SIMT block 作用域提交非阻塞 MTE 或 UDMA 读取。UDMA 需要随后调用 `quiet_block`。

函数原型：

```python
tla_dist.get_nbi_block(
    dst: tla.Tensor,
    src: tla.Tensor,
    pe: IndexLike,
    params: MTERemoteCopyParams | UDMARemoteCopyParams,
) -> None
```

约束说明：

- 所有 block 线程必须一致调用。
- UDMA 只使用 `qp_idx`，不能传入工作区、事件号、原子或批量字段。

同步范围：

- 提交后不等待；UDMA 用 `quiet_block`，MTE2 保护本地目标消费。

作用范围：

- 由一个 block 从指定 PE 排入一个 tile 读请求。

调用示例：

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

**源码：** [`params.RemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

MTE、UDMA 和 RDMA 参数类的基类类型，用于标注 `put/get` 的参数联合类型。它不直接构造实例。

函数原型：

```python
class RemoteCopyParams:
    ...
```

同步范围：

- 参数基类本身不执行同步。

作用范围：

- 具体 MTE、UDMA 或 RDMA 子类决定调用者、PE 和 QP 的作用范围。

调用示例：

```python
def submit(params: tla_dist.params.RemoteCopyParams):
    # 由 MTE、UDMA 或 RDMA 的具体参数对象传入。
    return params
```

<a id="mteremotecopyparams"></a>

## `MTERemoteCopyParams`

**源码：** [`params.MTERemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

选择 MTE 传输行为和临时资源。`compact=True` 只适用于 UB->GM 的 `put_nbi`。

函数原型：

```python
@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

参数说明：

- `atomic_mode`：`NONE`，或受限的 FP32 GM 目的 `ADD`。
- `compact`：是否压紧 UB->GM 行，只能用于 `put_nbi`。
- `ub_workspace`：GM->GM MTE 时须与 `src` 同 dtype 且起始地址按 32 Byte 对齐。阻塞式 `put/get` 要求容量至少 128 Byte（按 32 Byte 整块对齐）；非阻塞 `put_nbi/get_nbi` 要求容量足以容纳整个搬运 tile（每行向上补齐至 32 Byte 整数倍）。直接 GM->UB 与 UB->GM NBI 省略该参数。
- `event_id`：编译期事件号 `0～7`。

约束说明：

- GM->GM 的阻塞和 NBI MTE 需要工作区和事件号。
- 直接 GM->UB 和 UB->GM NBI 可以省略二者。

同步范围：

- 参数对象本身不执行同步，MTE 完成由对应的 pipe 依赖保护。

作用范围：

- 参数只影响调用 AIV 或 SIMT 组发起的一次 MTE 传输。

调用示例：

```python
with tla.vector():
    params = tla_dist.params.MTERemoteCopyParams(
        ub_workspace=mte_workspace, event_id=0
    )
    tla_dist.put_nbi(remote_dst, local_src, peer, params)
```

<a id="udmaremotecopyparams"></a>

## `UDMARemoteCopyParams`

**源码：** [`params.UDMARemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

选择 UDMA QP、临时 UB、事件号和标量提交策略。

函数原型：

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

参数说明：

- `qp_idx`：非负整数，范围 `0 <= qp_idx < 56`，且不能超过 Host 初始化的 QP 数量。
- `ub_workspace`：32 字节对齐的连续 UB 视图。单请求至少 256 Byte，批量请求每个请求至少 64 Byte。
- `event_id`：编译期事件号 `0～7`。
- `action`：`IMMEDIATE`、`DEFER` 或 `SUBMIT`。
- `submit_state`：`DEFER` 和 `SUBMIT` 共享的批量状态。
- `op_config`：可选的 WQE 配置。

约束说明：

- `DEFER` 和 `SUBMIT` 必须使用分别构造、但共享状态的参数对象。
- SIMT 只接受 `qp_idx`，其他资源和批量字段都会被拒绝。

同步范围：

- 参数对象本身不等待，UDMA NBI 完成由同一 PE/QP 的 `quiet` 负责。

作用范围：

- 选择调用 AIV 或 SIMT 组使用的一条 UDMA QP 及其资源。

调用示例：

```python
with tla.vector():
    params = tla_dist.params.UDMARemoteCopyParams(
        qp_idx=1, ub_workspace=udma_workspace, event_id=2
    )
    tla_dist.put_nbi(remote_dst, local_src, peer, params)
```

<a id="rdmaremotecopyparams"></a>

## `RDMARemoteCopyParams`

**源码：** [`params.RDMARemoteCopyParams`](../../../../../catlass/tla_dist/params.py)

功能说明：

选择 RDMA QP，以及 `quiet` 使用的 UB 工作区和事件号。

函数原型：

```python
@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: tla.Tensor | None = None
    event_id: int | None = None
```

参数说明：

- `qp_idx`：非负整数，范围 `0 <= qp_idx < 56`，且不能超过 Host 初始化的 QP 数量。
- `ub_workspace`：32 字节对齐、至少 128 Byte 的 UB 工作区。
- `event_id`：编译期事件号 `0～7`。

约束说明：

- 提交和 `quiet` 必须使用同一 QP、工作区和事件号。
- RDMA NBI 只支持 GM->GM。

同步范围：

- 参数对象本身不等待，RDMA NBI 完成由同一 PE/QP 的 `quiet` 负责。

作用范围：

- 选择调用 AIV 使用的一条 RDMA QP 及其完成资源。

调用示例：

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

**源码：** [`params.Action`](../../../../../catlass/tla_dist/params.py)

功能说明：

选择 UDMA 请求提交方式。`IMMEDIATE` 立即提交，`DEFER` 加入批次，`SUBMIT` 包含当前请求并提交批次。

同步范围：

- 枚举本身不执行同步。

作用范围：

- 决定一个 UDMA 请求何时提交。

调用示例：

```python
immediate = tla_dist.params.Action.IMMEDIATE
with tla.vector():
    params = tla_dist.params.UDMARemoteCopyParams(action=immediate, qp_idx=0)
```

<a id="order"></a>

## `Order`

**源码：** [`params.Order`](../../../../../catlass/tla_dist/params.py)

功能说明：

选择 UDMA WQE 的排序域。可选 `NO`、`RO` 和 `SO`。

同步范围：

- 枚举本身不执行同步。

作用范围：

- 改变一条 UDMA WQE 的排序域限制。

调用示例：

```python
config = tla_dist.params.UDMAOpConfig(odr=tla_dist.params.Order.RO)
```

<a id="udmaopconfig"></a>

## `UDMAOpConfig`

**源码：** [`params.UDMAOpConfig`](../../../../../catlass/tla_dist/params.py)

功能说明：

配置 UDMA WQE 的 CQE、保留字段、fence 和排序域。

函数原型：

```python
@dataclass(frozen=True)
class UDMAOpConfig:
    cqe: int = 1
    se: int = 0
    fence: bool = False
    odr: Order = Order.NO
```

参数说明：

- `cqe`：`0` 或 `1`，控制完成队列事件。
- `se`：保留字段，必须为 `0`。
- `fence`：是否设置 WQE fence。
- `odr`：`Order.NO`、`Order.RO` 或 `Order.SO`。

约束说明：

- `DEFER` 要求 `cqe=0`，`IMMEDIATE` 和 `SUBMIT` 要求 `cqe=1`。
- 阻塞 UDMA 只能使用默认配置。

同步范围：

- 配置对象本身不等待，`cqe` 只控制完成事件生成。

作用范围：

- 配置关联 UDMA 参数对象发出的每条 WQE。

调用示例：

```python
config = tla_dist.params.UDMAOpConfig(cqe=1, fence=True)
params = tla_dist.params.UDMARemoteCopyParams(
    qp_idx=0, ub_workspace=workspace, event_id=0, op_config=config
)
```

<a id="submitstate"></a>

## `SubmitState`

**源码：** [`params.SubmitState`](../../../../../catlass/tla_dist/params.py)

功能说明：

在 `tla.vector()` 标量区域创建 kernel 内 UDMA 批量提交状态，由 `DEFER` 和 `SUBMIT` 参数对象共享。

函数原型：

```python
@dataclass
class SubmitState:
    ...
```

约束说明：

- 一个批次使用同一 QP 和连续工作区。
- 请求数包含末次 `SUBMIT`，并且必须小于 SQ 深度。

同步范围：

- 创建状态不执行同步，末次提交后仍需 `quiet` 等待完成。

作用范围：

- 状态只属于当前 kernel、当前 AIV 和当前 UDMA 批次。

调用示例：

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
