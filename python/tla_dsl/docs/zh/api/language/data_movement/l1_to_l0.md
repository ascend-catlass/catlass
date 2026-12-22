---
nav_order: 33
---

# L1到L0A与L1到L0B数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L1->L0** 相关说明。

## 功能说明

把已经在 L1 上的矩阵块送进 Cube 的 L0A 或 L0B，不附带共享指数。之后用 `tla.mmad` 消费这对 L0 tile。若这次 matmul 是 MX（`mmad_mx`），不要用本通路，改用 [同时带 scale](l1_to_l0_mx.md)。

## 参数

- `dst`（`Tensor`，必填）：`l0a` 或 `l0b`。
- `src`（`Tensor`，必填）：L1 tile，布局见本页「支持表」。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。带共享指数的装入写在 [L1->L0（MX scale）](l1_to_l0_mx.md)。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- 调用形式是 `tla.copy(dst, src)`，须省略 `params`、`scale` 与 `cache_policy`。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`VectorLayout`|`l0a`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zN`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|

## 调用示例

L0A 的目的是 `zN`。源可以是同形状的 `zN`、`nZ`，或长度 32 的 `VectorLayout`。三个可选参数都省略。

```python
with tla.cube():
    # Float16，两端都是zN
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_a = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a, l1_zn)

    # Float16，nZ -> zN
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_a_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a_from_nz, l1_nz)

    # Float16，两端都是一维向量
    l1_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l0_a_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l0_a_vec, l1_vec)
```

L0B 的目的是 `nZ`。源是同形状的 `zN` 或 `nZ`。

```python
with tla.cube():
    # Float16，zN -> nZ
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_b = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b, l1_zn)

    # Float16，两端都是nZ
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_b_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b_from_nz, l1_nz)
```

---

[数据搬运](index.md)
