---
nav_order: 32
---

# GM到L1的MX scale数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **GM->L1（MX scale）** 相关说明。

## 功能说明

把 GM 上的 MX 共享指数块拷进 L1。元素类型只有 `f8e8m0`：每 32 个 K 元素共用一个指数。A 侧目的布局是 `zZMxScale`，B 侧是 `nNMxScale`。矩阵本体仍走 [GM->L1](gm_to_l1.md)，两次 `tla.copy` 分开写。随后用 [L1->L0（同时带 scale）](l1_to_l0_mx.md) 把指数和矩阵块一起送进 L0。

## 参数

- `dst`（`Tensor`，必填）：L1 上的 scale tile（`zZMxScale` 或 `nNMxScale`）。
- `src`（`Tensor`，必填）：GM 上同一块 scale（`RowMajorMxScaleA` / `ColMajorMxScaleA` 配 `zZMxScale`；`RowMajorMxScaleB` / `ColMajorMxScaleB` 配 `nNMxScale`）。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。指数本身就是被拷的 tensor，不要再塞进关键字 `scale=`。
- `cache_policy`（仅关键字，默认省略）：可选，打在 GM 源上。取值为 `tla.params.CachePolicy.NORMAL` 或 `tla.params.CachePolicy.DISABLE`。

## 约束

- 逻辑秩为 3 的视图 `(B, M, N)` 走批量拷贝。批次数取自 `origin_shape[0]`，源、目的矩阵间距分别取各自 layout 的首维 stride，以元素为单位。两端逻辑 extent 必须一致，包括运行时值。批次数或矩阵 extent 为零时不发起 DMA。
- 批量拷贝要求省略 `params`，也不传关键字 `scale`。批次数为 0～65535，目的批次 stride 为正、按 32 字节对齐且不超过 65535 个 32 字节块。`f8e8m0` 的源矩阵间距必须保持指数对。运行时几何须满足相同约束。调用方提供足够底层存储，并保证目的矩阵互不重叠。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleA`|`l1`|`zZMxScale`|`f8e8m0`|
|`gm`|`RowMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|
|`gm`|`ColMajorMxScaleB`|`l1`|`nNMxScale`|`f8e8m0`|

## 调用示例

A 的逻辑形状是 `(128, 4)`，每 32 个 K 一个指数，组数 4 为偶数。行主序 GM 用 `RowMajorMxScaleA`，列主序 GM 用 `ColMajorMxScaleA`，目的都是 `zZMxScale`。不传 `scale=`。带 `_addr` 的名字是 kernel 收到的 GM 地址。

```python
with tla.cube():
    # Float8E8M0，A 的行主序 scale -> zZMxScale
    gm_sa = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sa_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((1, 128), (2, 2)),
            tla.make_stride((1, 4), (1, 2)),
            origin_shape=tla.make_shape(128, 4),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_sa, gm_sa)
    # 不经 L2
    tla.copy(l1_sa, gm_sa, cache_policy=tla.params.CachePolicy.DISABLE)
    # 经 L2
    tla.copy(l1_sa, gm_sa, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float8E8M0，A 的列主序 scale -> zZMxScale
    gm_sa_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sa_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((1, 128), (2, 2)),
            tla.make_stride((1, 2), (1, 256)),
            origin_shape=tla.make_shape(128, 4),
            layoutTag=tla.arch.ColMajorMxScaleA,
        ),
    )
    tla.copy(l1_sa, gm_sa_col)
```

B 的逻辑形状是 `(4, 128)`。行主序 GM 用 `RowMajorMxScaleB`，列主序 GM 用 `ColMajorMxScaleB`，目的都是 `nNMxScale`。

```python
with tla.cube():
    # Float8E8M0，B 的行主序 scale -> nNMxScale
    gm_sb = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sb_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((2, 2), (1, 128)),
            tla.make_stride((1, 256), (1, 2)),
            origin_shape=tla.make_shape(4, 128),
            layoutTag=tla.arch.RowMajorMxScaleB,
        ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_sb, gm_sb)

    # Float8E8M0，B 的列主序 scale -> nNMxScale
    gm_sb_col = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_sb_col_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape((2, 2), (1, 128)),
            tla.make_stride((1, 2), (1, 4)),
            origin_shape=tla.make_shape(4, 128),
            layoutTag=tla.arch.ColMajorMxScaleB,
        ),
    )
    tla.copy(l1_sb, gm_sb_col)
```

批量两端逻辑形状都是三维。A 侧 `(2, 128, 4)`，B 侧 `(2, 4, 128)`。源用对应的 `RowMajorMxScale*` / `ColMajorMxScale*`，目的仍是 `zZMxScale` 或 `nNMxScale`。省略 `params` 与 `scale`。

```python
with tla.cube():
    # 批量：Float8E8M0，A 的行主序 scale -> zZMxScale
    gm_batch_sa = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_batch_sa_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, (1, 128), (2, 2)),
            tla.make_stride(512, (1, 4), (1, 2)),
            origin_shape=tla.make_shape(2, 128, 4),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    l1_batch_sa = tla.make_tensor(
        tla.allocate(2 * 128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_batch_sa, gm_batch_sa)

    # 批量：Float8E8M0，B 的列主序 scale -> nNMxScale
    gm_batch_sb = tla.make_tensor(
        tla.make_ptr(tla.Float8E8M0, gm_batch_sb_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, (2, 2), (1, 128)),
            tla.make_stride(512, (1, 2), (1, 4)),
            origin_shape=tla.make_shape(2, 4, 128),
            layoutTag=tla.arch.ColMajorMxScaleB,
        ),
    )
    l1_batch_sb = tla.make_tensor(
        tla.allocate(2 * 4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((2, 4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_batch_sb, gm_batch_sb)
```

---

[数据搬运](index.md)
