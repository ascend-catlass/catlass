---
nav_order: 39
---

# GM到UB数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **GM->UB** 相关说明。最内维左右填充也在本页，不另开通路。

## 功能说明

把 GM 上的行主序矩阵，或一维 `VectorLayout` 数据，按元素拷进 UB。拷完后若要进向量寄存器，再用 `load`。排紧行使用 `tla.params.CopyGmToUbParams`，左右填充使用 `tla.params.CopyPadParams`，二者互斥。

## 参数

- `dst`（`Tensor`，必填）：UB tile。
- `src`（`Tensor`，必填）：GM tile。
- `params`（位置参数，默认省略）：省略表示按原 stride 拷贝。排紧行取 `tla.params.CopyGmToUbParams`，左右填充取 `tla.params.CopyPadParams`，二者互斥。省略时各字段取下表默认值。字段见下表「tla.params.CopyGmToUbParams」与「tla.params.CopyPadParams」。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字，默认省略）：可选，打在 GM 源上。取值为 `tla.params.CachePolicy.NORMAL` 或 `tla.params.CachePolicy.DISABLE`。

### 字段

表：`tla.params.CopyGmToUbParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `compact` | `bool` | `False` | 仅 Ascend 950。`True` 时按有效行宽把目的 UB 行排紧。源和目的均为有效尺寸、元素类型相同的 RowMajor。 |

表：`tla.params.CopyPadParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `left_padding` | 编译期 `int`，或运行期整型 / index SSA | `0` | 最内维左侧填充的元素个数。不得为 `bool` / `tla.Bool` / `i1`。仅用于本页「支持表」的「最内维左右填充」。 |
| `right_padding` | 同 `left_padding` | `0` | 最内维右侧填充的元素个数。 |
| `padding_value` | 按源元素 dtype，见「约束」 | `0` | 填充区写入值。`0` 为零填充。 |

## 约束

- `compact=True` 时，两端列 stride 都是 1，UB 行 stride 等于有效行宽，GM 行 stride 可以更大。运行时几何要由调用方保证 GM 行 stride 盖住有效行宽，且有效尺寸能一次 DMA 搬完。紧凑载入的 UB 目的地址按 32 字节对齐。支持的元素类型见本页「支持表」里「按原样或紧凑行拷贝」。
- 行主序拷贝时，主导维（行宽）的字节长度优先取 32 的倍数（C0 为 32 字节）。若行宽的字节长度达不到 32 的倍数：`origin_shape` 仍记真实有效尺寸，分配与 stride 按向上取整后的物理范围覆盖完整行；不要把有效尺寸改写成对齐后的假尺寸。
- packed fp4 按字节搬运：两个 fp4 元素共用一个字节。各 tile 最内层的 `origin_shape`、最内维起始坐标，以及被折半的 stride，均须为偶数，任一为奇数都会错开半个字节。被折半的 stride 是 `RowMajor` 的行 stride。只在运行期才确定、无法证明为偶数的取值一并拒绝。
- 左右填充：侧边计数不得为 bool/`tla.Bool`/i1；静态侧边须满足 pad 字节 ≤32B；两端 extent 亦为静态时，目的最内维 ≥ src + left + right。
- 静态 `padding_value` 按源元素 dtype 传入。`i1` 使用 `bool` 或 `tla.Bool`，整数类型使用裸 `int` 或同类型 Numeric，`f16`、`bf16`、`f32` 和 `f64` 使用裸 `float` 或同类型 Numeric。对于 `hif8`、`f8e4m3fn`、`f8e5m2`、`f4e2m1x2`、`f4e1m2x2` 和 `i4x2`，向 `padding_value` 传入整数，取 `padding_value` 的低 8 位作为填充字节。
- 运行期 `padding_value` 接受整型或 `index` 值，其二进制位按源元素 dtype 解释。`i1` 的填充值必须是静态值。
- `i64`、`u64` 和 `f64` 只支持零填充。静态填充值须为 `0`，传入运行期值时后端始终填 `0`。
- 复数搬运使用同类型的一维连续 `RowMajor` tile。两端 tile 形状均为静态，且静态 `origin_shape` 相同。使用 `params=None` 和 `scale=None`。

## 支持表

表：按原样或紧凑行拷贝

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`ComplexFloat16`,`ComplexFloat32`,`i64`,`u64`,`f64`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`i1`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f8e8m0`,`f4e2m1`,`f4e1m2`,`i4x2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`i64`,`u64`,`f64`,`i1`,`f32`,`f16`,`bf16`,`i32`,`i16`,`i8`,`u32`,`u16`,`u8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`,`hif8`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

表：最内维左右填充

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`gm`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|
|`gm`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i32`,`u32`,`i16`,`u16`,`i8`,`u8`,`i1`,`i64`,`u64`,`f64`,`hif8`,`f8e4m3fn`,`f8e5m2`,`f4e2m1x2`,`f4e1m2x2`,`i4x2`|

## 调用示例

行主序按源 stride 拷贝。这里 GM 与 UB 都是 4×16 的 Float32，行距 16，列步长 1。一维向量两端都是长度 64 的 `VectorLayout`。带 `_addr` 的名字是 kernel 收到的 GM 地址。

```python
with tla.vector():
    # Float32，两端都是行主序
    gm_row = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_row_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_row, gm_row)
    # 不经 L2
    tla.copy(ub_row, gm_row, cache_policy=tla.params.CachePolicy.DISABLE)
    # 经 L2
    tla.copy(ub_row, gm_row, cache_policy=tla.params.CachePolicy.NORMAL)

    # Float32，两端都是一维向量
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(64),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(ub_vec, gm_vec)
```

排紧行时两端列步长都是 1。GM 有效宽 8、行距 16；UB 行距等于有效宽 8。元素类型相同。

```python
with tla.vector():
    # 排紧行：GM 行距大于 UB
    gm_gap = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_gap_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_pack = tla.make_tensor(
        tla.allocate(32, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_pack, gm_gap, tla.params.CopyGmToUbParams(compact=True))
```

左右填充与排紧行互斥。行主序源是 2×7，右侧填 1 列，目的最内维是 8。Float32 的填充值是 `float`，这 1 列是 4 字节。Int8 的填充值是 `int`，这 1 列是 1 字节。一维向量源长 16，左右各填 1 个，目的长 18。

```python
with tla.vector():
    # Float32：右侧填 1 列
    gm_f32 = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_f32_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 7),
            tla.make_stride(7, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_f32 = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_f32, gm_f32, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=0.1))

    # Int8：整数，右侧填 1 列
    gm_i8 = tla.make_tensor(
        tla.make_ptr(tla.Int8, gm_i8_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(2, 7),
            tla.make_stride(7, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_i8 = tla.make_tensor(
        tla.allocate(64, tla.Int8, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_i8, gm_i8, tla.params.CopyPadParams(left_padding=0, right_padding=1, padding_value=1))

    # Float32 向量：左右各填 1 个
    gm_vec = tla.make_tensor(
        tla.make_ptr(tla.Float32, gm_vec_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(16),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(18, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(18),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(ub_vec, gm_vec, tla.params.CopyPadParams(left_padding=1, right_padding=1, padding_value=0.0))
```

打包 fp4 按字节搬运，最内维与行距都取偶数。这里是 4×16 的 `Float4E2M1x2`，行距 16。

```python
with tla.vector():
    # Float4E2M1x2，两端都是行主序
    gm_fp4 = tla.make_tensor(
        tla.make_ptr(tla.Float4E2M1x2, gm_fp4_addr, mem_space=tla.AddressSpace.gm),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1x2, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_fp4, gm_fp4)
```

---

[数据搬运](index.md)
