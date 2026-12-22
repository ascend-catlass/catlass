---
nav_order: 42
---

# UB到L1数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **UB->L1** 相关说明。

## 功能说明

Vector 侧算完后，把 UB tile 送进 L1，给 Cube 用。常见是行主序 UB -> L1 `zN`。也支持 UB 上已经是 `zN` 的原样搬、`f8e8m0` 的 MX scale 布局，以及 M 轴未按 16 对齐的 `zNUnAlign` 收到 L1 `zN`。`zNUnAlign` 在 GM 端的含义不同（给 `img2col` 的 NC1HWC0），不要和这里混。

## 参数

- `dst`（`Tensor`，必填）：L1 tile。
- `src`（`Tensor`，必填）：UB tile。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。MX scale 在这条通路上是被拷的 tensor 本身，不是关键字 `scale=`。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- packed fp4 按字节搬运：两个 fp4 元素共用一个字节。各 tile 最内层的 `origin_shape`、最内维起始坐标，以及被折半的 stride，均须为偶数，任一为奇数都会错开半个字节。被折半的 stride 包括 `RowMajor` 源的行 stride，也包括目的 `zN` tile 的 C0 列间距。只在运行期才确定、无法证明为偶数的取值一并拒绝。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`ub`|`RowMajor`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zN`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`ub`|`zZMxScale`|`l1`|`zZMxScale`|`f8e8m0`|
|`ub`|`nNMxScale`|`l1`|`nNMxScale`|`f8e8m0`|
|`ub`|`zNUnAlign`|`l1`|`zN`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|

## 调用示例

行主序 UB 是 16×32 的 Float16，行距 32，目的 L1 是同形状的 `zN`。UB 上已经是 `zN` 时两端都用 `zN`。`Float4E2M1` 的逻辑形状是 4×16，行距 16，最内维和行距都是偶数。目的 `zN` 的 C0 是 64，分配按 16×64 盖住分形填充。

```python
with tla.vector():
    # Float16，行主序 -> zN
    ub_row = tla.make_tensor(
        tla.allocate(512, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(16, 32),
            tla.make_stride(32, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn, ub_row)

    # Float16，两端都是zN
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l1_zn_src = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_zn_src, ub_zn)

    # Float4E2M1，行主序 -> zN
    ub_fp4 = tla.make_tensor(
        tla.allocate(64, tla.Float4E2M1, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(4, 16),
            tla.make_stride(16, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_fp4 = tla.make_tensor(
        tla.allocate(16 * 64, tla.Float4E2M1, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 16), tla.Float4E2M1, tla.arch.zN),
    )
    tla.copy(l1_fp4, ub_fp4)
```

MX scale 两端同 tag。A 侧 `(128, 4)` 用 `zZMxScale`，B 侧 `(4, 128)` 用 `nNMxScale`。`zNUnAlign` 的 M 取 12，目的 L1 改成 `zN`。

```python
with tla.vector():
    # Float8E8M0，两端都是zZMxScale
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l1_sa, ub_sa)

    # Float8E8M0，两端都是nNMxScale
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l1_sb, ub_sb)

    # Float16，zNUnAlign -> zN
    ub_unalign = tla.make_tensor(
        tla.allocate(12 * 16, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zNUnAlign),
    )
    l1_from_unalign = tla.make_tensor(
        tla.allocate(16 * 16, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((12, 16), tla.Float16, tla.arch.zN),
    )
    tla.copy(l1_from_unalign, ub_unalign)
```

---

[数据搬运](index.md)
