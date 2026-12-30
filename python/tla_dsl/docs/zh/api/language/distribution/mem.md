---
nav_order: 94
---

<!--
Manually maintained Chinese Language reference.
The page follows the same structure as the SIMD language reference.
-->

# 对称内存视图

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

`tla_dist.mem` 提供远端对称 GM 的借用视图。它只做地址转换，不发起数据搬运，也不提供同步。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla_dist.get_peer_tensor`](#tla_dist.get_peer_tensor) | 根据对称 GM tensor 和 PE 获取远端借用视图。 |

<a id="tla_dist.get_peer_tensor"></a>

## `tla_dist.get_peer_tensor`

**源码：** [`mem.get_peer_tensor`](../../../../../catlass/tla_dist/mem.py)

功能说明：

使用与本地 tensor 相同的布局，将对称 GM tensor 映射为 `pe` 上的借用视图。接口只转换地址，不复制数据，也不插入同步。

函数原型：

```python
tla_dist.get_peer_tensor(tensor: tla.Tensor, pe: IndexLike) -> tla.Tensor
```

参数说明：

- `tensor`（`tla.Tensor`）：本地对称 GM tensor 或其 tile view。
- `pe`（`IndexLike`）：目标 PE。

约束说明：

- 只能在 `tla.vector()` 的标量区域调用。
- 使用视图期间必须保持对称内存分配有效。
- 动态 GM 的 extent、stride 和累计坐标必须能表示为有符号 32 位整数。
- 如果源 tensor 由 `scf.if` 选择，须在每个分支内分别调用 `get_peer_tensor`，不能把被 `scf.if` 选择的 tensor 直接传入。
- 返回的是借用视图，只能交给普通本地 GM 操作，例如 `tla.copy` 或元素访问。
- 不能把返回视图再次传给 `tla_dist.put`、`get`、`put_nbi`、`get_nbi`、`p`、`g` 或 `signal_op`，否则会重复应用远端 PE 偏移。

同步范围：

- 不执行同步。调用方必须在消费远端写入的数据前建立独立的 ready 协议。

作用范围：

- 只把一个本地对称 GM 地址映射到指定 PE 的借用视图，不主动修改任何 PE 的数据。

调用示例：

```python
@tla.kernel
def read_peer(local_symmetric: tla.Tensor, out: tla.Tensor, peer: tla.Int32):
    with tla.vector():
        remote_view = tla_dist.get_peer_tensor(local_symmetric, peer)
        tla.copy(out, remote_view)
```
