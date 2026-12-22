---
nav_order: 35
---

# L1到biasbuf数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L1->biasbuf** 相关说明。

## 功能说明

把 L1 上的 bias 拷进 Cube 的 bias table，供 `tla.mmad(..., bias=...)` 使用。连续数据用一维 `VectorLayout`；按行搬运用 `RowMajor`。不要把一行 bias 写成形状 `(1, N)` 的矩阵。

## 参数

- `dst`（`Tensor`，必填）：`biasbuf` 上的 tile。连续搬运用 `VectorLayout`，按行搬运用 `RowMajor`。
- `src`（`Tensor`，必填）：L1 上相同 layout tag 的 tile。GM->L1 那一跳见 [GM->L1](gm_to_l1.md)。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- 连续搬运时两端都是 rank-1 `VectorLayout`。多行 bias 不能写成一个 `VectorLayout`，先切出单行。
- `RowMajor` 的源和目的须有相同的 `origin_shape`，列步长为 1，行步长至少等于列数。形状、行步长和坐标可以在运行期确定。
- L1 有效地址按 32 字节对齐，BiasTable 有效地址按 64 字节对齐。目的须容纳源的全部元素。
- 支持 `f32`->`f32`、`i32`->`i32`、`f16`->`f32` 和 `bf16`->`f32`。
- 连续的 `RowMajor` 搬运，以及 `VectorLayout` 上的类型转换，要求源的总字节数是 64 的倍数。
- 搬运多行 `RowMajor` 且任一行步长大于列数时，源的每行字节数须为 64 的倍数。把 `stride[0] - origin_shape[1]` 按各自 dtype 换成字节后，L1 的块间隔须为 32 字节的倍数，BiasTable 的块间隔须为 64 字节的倍数，使每个目的行的起始地址按 64 字节对齐。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
| `l1` | `VectorLayout` | `biasbuf` | `VectorLayout` | `f32`->`f32`，`i32`->`i32`，`f16`->`f32`，`bf16`->`f32` |
| `l1` | `RowMajor` | `biasbuf` | `RowMajor` | 同上 |

## 调用示例

连续搬运两端都是长度 128 的 `VectorLayout`。128 个 Float32 是 512 字节，128 个 Float16 是 256 字节，都是 64 的倍数。Float16 源拷到 Float32 的 bias table。Int32 两端类型相同。

```python
with tla.cube():
    # Float32，两端都是一维向量
    l1_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_f32 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_f32, l1_f32)

    # Float16 写成 Float32
    l1_f16 = tla.make_tensor(
        tla.allocate(128, tla.Float16, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_from_f16 = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_from_f16, l1_f16)

    # Int32，两端都是一维向量
    l1_i32 = tla.make_tensor(
        tla.allocate(128, tla.Int32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    bias_i32 = tla.make_tensor(
        tla.allocate(128, tla.Int32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(bias_i32, l1_i32)
```

按行搬运是 2×64 的 Float32，列步长 1。连续行的行距等于 64。留空隙时行距是 80：多出来的 16 个 Float32 是 64 字节，L1 侧是 2 个 32 字节块，bias table 侧是 1 个 64 字节块。

```python
with tla.cube():
    # Float32，两端都是行主序
    l1_rows = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    bias_rows = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(bias_rows, l1_rows)

    # 行距大于列数
    l1_gap = tla.make_tensor(
        tla.allocate(160, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(80, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    bias_gap = tla.make_tensor(
        tla.allocate(160, tla.Float32, tla.AddressSpace.biasbuf, 64),
        tla.make_layout(
            tla.make_shape(2, 64),
            tla.make_stride(80, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(bias_gap, l1_gap)
```

---

[数据搬运](index.md)
