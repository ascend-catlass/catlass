---
nav_order: 43
---

# L1到UB数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L1->UB** 相关说明。

## 功能说明

把 L1 tile 搬入指定向量核的 UB。由 `CopyL12UBParams.l12ub_mode` 选择向量核 0 或 1。

## 参数

- `dst`（`Tensor`，必填）：目标向量核 UB 上的 tile。
- `src`（`Tensor`，必填）：L1 上的 tile。
- `params`（位置参数，可省略）：`tla.params.CopyL12UBParams`。省略时 `l12ub_mode` 取 `NO_SPLIT_VEC_0`。
- `scale`（仅关键字）：省略。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

### 字段

表：`tla.params.CopyL12UBParams`

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `l12ub_mode` | 编译期 `L12UBMode` | `NO_SPLIT_VEC_0` | 仅支持 `NO_SPLIT_VEC_0`、`NO_SPLIT_VEC_1`。`NO_SPLIT_VEC_0` 搬入向量核 0 的 UB；`NO_SPLIT_VEC_1` 搬入向量核 1 的 UB。 |

## 约束

- 在 `tla.cube()` 中调用。
- `@tla.kernel(core_ratio=tla.arch.C1V1)`（Ascend 950 CV 1:1）下拒绝本通路。混合内核上请使用 `core_ratio=tla.arch.C1V2`（CV 1:2），以便按向量核选择目的 UB。
- 形状、步长和坐标可以在运行期确定。有效地址须按 32 字节对齐。调用方须保证访问范围有效，且搬运参数落在 MTE1 的取值范围内。源视图为空时跳过搬运。
- 两端都是 `VectorLayout` 时，搬运长度取源视图的长度。源的总字节数须为 32 的倍数，目的视图须容纳源的全部元素。
- 两端都是 `RowMajor` 时，有效形状 `origin_shape` 须相同，列步长为 1。一条 DMA 指令搬运全部行。若任一端存在行间隔，每行对应一块。源行宽和两端行步长以字节计均须为 32 的倍数，两端行步长均须覆盖行宽。
- 分形通路和 MX scale 通路的两端须有相同的二维有效形状，块步长按 32 字节对齐。分形视图的列坐标按 C0 对齐；MX scale 坐标按 16×2（`zZMxScale`）或 2×16（`nNMxScale`）对齐。分配空间和步长须覆盖完整的 C0 或 scale 分组，含尾部填充。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`l1`|`zN`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`|
|`l1`|`zN`|`ub`|`zNUnAlign`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`RowMajor`|`ub`|`RowMajor`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`VectorLayout`|`ub`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`i1`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`,`f4e2m1`,`f4e1m2`,`f8e8m0`|
|`l1`|`zZMxScale`|`ub`|`zZMxScale`|`f8e8m0`|
|`l1`|`nNMxScale`|`ub`|`nNMxScale`|`f8e8m0`|

## 调用示例

向量两端都是长度 8 的 Float32，共 32 字节。行主序两端都是 2×8，列步长 1，行距 8，行宽 32 字节。省略 `params` 进向量核 0，`NO_SPLIT_VEC_1` 进向量核 1。

```python
with tla.cube():
    l1_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )

    # Float32，两端都是一维向量
    tla.copy(ub_vec, l1_vec)
    # 进向量核 1
    tla.copy(ub_vec, l1_vec, tla.params.CopyL12UBParams(l12ub_mode=tla.params.L12UBMode.NO_SPLIT_VEC_1))

    # 行主序，进向量核 0
    l1_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(ub_row, l1_row, tla.params.CopyL12UBParams(l12ub_mode=tla.params.L12UBMode.NO_SPLIT_VEC_0))

with tla.vector():
    ub_vec = tla.make_tensor(
        tla.allocate(8, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(8),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_row = tla.make_tensor(
        tla.allocate(16, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(2, 8),
            tla.make_stride(8, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
```

分形与 MX scale 两端同形状。16×32 的 Float16 用 `zN`；MX scale 的 A 侧是 `(128, 4)` 的 `zZMxScale`，B 侧是 `(4, 128)` 的 `nNMxScale`。

```python
with tla.cube():
    # Float16，两端都是zN
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(ub_zn, l1_zn)

    # Float8E8M0，两端都是zZMxScale
    l1_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    tla.copy(ub_sa, l1_sa)

    # Float8E8M0，两端都是nNMxScale
    l1_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    tla.copy(ub_sb, l1_sb)

with tla.vector():
    ub_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    ub_sa = tla.make_tensor(
        tla.allocate(128 * 4, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((128, 4), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    ub_sb = tla.make_tensor(
        tla.allocate(4 * 128, tla.Float8E8M0, tla.AddressSpace.ub, 32),
        tla.make_layout_with_tag((4, 128), tla.Float8E8M0, tla.arch.nNMxScale),
    )
```

---

[数据搬运](index.md)
