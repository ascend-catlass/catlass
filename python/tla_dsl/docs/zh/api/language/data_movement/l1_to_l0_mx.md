---
nav_order: 34
---

# L1到L0A与L1到L0B的MX scale数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L1->L0（MX scale）** 相关说明。

## 功能说明

在把 L1 矩阵块送进 L0 的同一次拷贝里，附上已经在 L1 上的 `f8e8m0` 共享指数。硬件因此走 MX 加载。接下来必须用 `tla.mmad_mx` 消费这对带 scale 的 L0；把它们交给 `tla.mmad` 是错误。反过来，没带 scale 的 L0 也不能交给 `tla.mmad_mx`。

## 参数

- `dst`（`Tensor`，必填）：L0A 用 `zN`，L0B 用 `nZ`。
- `src`（`Tensor`，必填）：L1 上的矩阵块。dtype 见本页「支持表」（fp8 或 fp4），不是 `f8e8m0`。
- `params`（省略）：这条通路不带附加选项。
- `scale`（`Tensor`，仅关键字，必填）：位于 L1。L0A 配 `tla.arch.zZMxScale`，L0B 配 `tla.arch.nNMxScale`。存储宽度按 `i8`/`u8`，元素类型是 `f8e8m0`。写在关键字 `scale=` 上。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- 本通路要传 `scale`。由此装入 L0 的 tile 交给 `tla.mmad_mx`。
- scale 的 L1->L0 不支持转置。
- 目的为 `zZMxScale` / `nNMxScale` 时，源 tile 要盖住 L1 整行，并按行堆叠 scale block。行 pitch 只有在编译期是常量时才会检查。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `scale_addr` | `scale_layout` | `dtypes` |
|----------|------------|----------|------------|------------|--------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0a`|`zN`|`l1`|`zZMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZ`|`l0b`|`nZ`|`l1`|`nNMxScale`|`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|

## 调用示例

矩阵块是 128×128 的 `Float8E4M3FN`，盖住 L1 整行。L0A 收 `zN` 源，scale 是 `(128, 4)` 的 `zZMxScale`。L0B 收 `nZ` 源，scale 是 `(4, 128)` 的 `nNMxScale`。两次装入之后交给 `tla.mmad_mx`。

```python
with tla.cube():
    # zN 进 L0A 的 zN，带 scale
    l1_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l0_a, l1_a, scale=l1_sa)

    # nZ 进 L0B 的 nZ，带 scale
    l1_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l0_b, l1_b, scale=l1_sb)

    l0_c = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float32, tla.arch.L0Clayout),
    )

    # 交给 mmad_mx
    tla.mmad_mx(l0_c, l0_a, l0_b, init_c=True, unit_flag=0)
```

另外两行是源布局对调：`nZ` 进 L0A 的 `zN`，`zN` 进 L0B 的 `nZ`。scale 布局不变。

```python
with tla.cube():
    # nZ 进 L0A 的 zN，带 scale
    l1_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l0_a = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(l0_a, l1_a, scale=l1_sa)

    # zN 进 L0B 的 nZ，带 scale
    l1_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.zN),
    )
    l0_b = tla.make_tensor(
        tla.allocate(128 * 128, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024),
        tla.make_layout_with_tag((128, 128), tla.Float8E4M3FN, tla.arch.nZ),
    )
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(l0_b, l1_b, scale=l1_sb)
```

---

[数据搬运](index.md)
