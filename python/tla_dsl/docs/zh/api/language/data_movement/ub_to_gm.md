---
nav_order: 40
---

# UB到GM数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **UB->GM** 相关说明。

## 功能说明

把 UB 上的行主序矩阵或一维向量写回 GM。默认是覆盖写（在没人打开原子的前提下）。与 GM 旧值做原子运算，或把排紧的 UB 行写回时，使用 `tla.params.CopyUbToGmParams`。

## 参数

- `dst`（`Tensor`，必填）：GM tile。
- `src`（`Tensor`，必填）：UB tile。
- `params`（位置参数，默认省略）：省略，或 `tla.params.CopyUbToGmParams`。省略时各字段取下表默认值。字段见下表「tla.params.CopyUbToGmParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字，默认省略）：可选，打在 GM 目的上。取值为 `tla.params.CachePolicy.NORMAL` 或 `tla.params.CachePolicy.DISABLE`。

### 字段

表：`tla.params.CopyUbToGmParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `atomic_mode` | `tla.params.AtomicMode` | `NONE` | 与 GM 旧值做原子运算。取值见下表「atomic_mode」。 |
| `compact` | `bool` | `False` | 仅 Ascend 950。`True` 时把已经排紧的 UB 行写回 GM。与 `atomic_mode` 非 `NONE` 互斥。 |

表：atomic_mode

| 取值 | 含义 |
|---|---|
| `NONE` | 这次不改 CTRL，沿用当前原子状态。Kernel 入口原子是关的，所以没人开过原子时就是覆盖写。它不是“强制关掉原子”。若之前用 `tla.arch.set_ctrl` 开过原子，`NONE` 或省略 `params` 的 copy 仍会沿用；要恢复覆盖写，把 `atomic_format` 设为 `AtomicFormat.DISABLED`。 |
| `ADD` | 与 GM 旧值原子加。编译器在这次搬运前后自动开关原子。 |
| `MAX` | 与 GM 旧值原子取最大。开关方式同 `ADD`。 |
| `MIN` | 与 GM 旧值原子取最小。开关方式同 `ADD`。 |

原子写回支持的 GM 元素类型：i8、i16、i32、f16、bf16、f32。

## 约束

- `compact=True` 时，源和目的都是有效尺寸、元素类型相同的 RowMajor。两端列 stride 都是 1，UB 行 stride 等于有效行宽，GM 行 stride 可以更大。运行时由调用方保证 GM 行 stride 盖住有效行宽，且有效尺寸能一次 DMA 搬完。
- 行主序拷贝时，主导维（行宽）的字节长度优先取 32 的倍数（C0 为 32 字节）。若行宽的字节长度达不到 32 的倍数：`origin_shape` 仍记真实有效尺寸，分配与 stride 按向上取整后的物理范围覆盖完整行；不要把有效尺寸改写成对齐后的假尺寸。
- packed fp4 按字节搬运：两个 fp4 元素共用一个字节。各 tile 最内层的 `origin_shape`、最内维起始坐标，以及 `RowMajor` 的行 stride，均须为偶数，任一为奇数都会错开半个字节。只在运行期才确定、无法证明为偶数的取值一并拒绝。
- 复数搬运使用同类型的一维连续 `RowMajor` tile。两端 tile 形状均为静态，且静态 `origin_shape` 相同。使用 `params=None` 和 `scale=None`。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`gm`|`RowMajor`|`ComplexFloat16`,`ComplexFloat32`,`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`ub`|`VectorLayout`|`gm`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

## 调用示例

行主序与一维向量都是两端同布局、同元素类型。4×16 的 Float32 行距 16。向量长度 64。带 `_addr` 的名字是 kernel 收到的 GM 地址。`ADD`、`MAX` 与 `MIN` 用这块 Float32 GM，元素类型在原子写回支持的范围内。

```python
with tla.vector():
    # Float32，两端都是行主序
    ub_row = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_row, ub_row)
    # 原子加
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
    # 原子取最大
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.MAX))
    # 原子取最小
    tla.copy(gm_row, ub_row, tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.MIN))
    # 不经 L2
    tla.copy(gm_row, ub_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # 经 L2
    tla.copy(gm_row, ub_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float32，两端都是一维向量
    ub_vec = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(gm_vec, ub_vec)
```

排紧写回不与非 `NONE` 的 `atomic_mode` 同用。UB 有效宽 8、行距 8；GM 有效宽 8、行距 16。两端列步长都是 1。

```python
with tla.vector():
    # 排紧写回：UB 行距等于有效宽
    ub_pack = tla.make_tensor(
        tla.allocate(32, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_gap = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_gap_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_gap, ub_pack, tla.params.CopyUbToGmParams(compact=True))
```

此前开过原子时，恢复覆盖写把 `atomic_format` 设为 `DISABLED`。打包 fp4 的最内维与行距取偶数。

```python
with tla.vector():
    # 关掉原子，恢复覆盖写
    tla.arch.set_ctrl(tla.params.CTRLValue(atomic_format=tla.params.AtomicFormat.DISABLED))

    # Float4E2M1x2，两端都是行主序
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1x2, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_fp4 = tla.make_tensor(
        tla.make_ptr(tla.Float4E2M1x2, gm_fp4_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_fp4, ub_fp4)
```

---

[数据搬运](index.md)
