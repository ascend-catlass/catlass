---
nav_order: 3
---

# 数据搬运

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

先从下方目录进入接口，再从通路一览进入对应子页。`tla.copy`、`tla.Tensor.load` 与 `tla.Tensor.store` 的函数原型、公共说明和约束写在本页。滑动窗口不是一条内存通路，相关约束也写在本页。

## 目录

- [通路一览](#s1)
  - [`tla.copy`](#s1-1)
  - [`tla.Tensor.load`](#s1-2)
  - [`tla.Tensor.store`](#s1-3)
  - [其它 API](#s1-4)
- [`tla.copy`](#tla-copy)
  - [函数原型](#s2-1)
  - [功能说明](#s2-2)
  - [参数](#s2-3)
  - [约束](#s2-4)
- [`tla.Tensor.load`](#tla-tensor-load)
  - [函数原型](#s3-1)
  - [功能说明](#s3-2)
  - [参数](#s3-3)
  - [约束](#s3-4)
  - [载入时的滑动窗口](#load-post-mode)
- [`tla.Tensor.store`](#tla-tensor-store)
  - [函数原型](#s4-1)
  - [功能说明](#s4-2)
  - [参数](#s4-3)
  - [约束](#s4-4)
  - [写回时推进窗口](#store-post-mode)

<a id="s1"></a>

## 通路一览

<a id="s1-1"></a>

### `tla.copy`

| 通路 | 在做什么 | 子页 |
|---|---|---|
| GM->L1 | 把 GM 上的矩阵块或一维向量拷进 L1。行主序排成 `zN`，列主序排成 `nZ`；GM 上已是分形则按块原样搬。不含 MX scale。一维 `VectorLayout` 可以在最内维左右填充。 | [GM->L1](gm_to_l1.md) |
| GM->L1（MX scale） | 只搬 `f8e8m0` 共享指数到 L1 的 `zZMxScale` / `nNMxScale`。 | [GM->L1（MX scale）](gm_to_l1_mx.md) |
| L1->L0A / L1->L0B | 把 L1 矩阵块送进 L0，不带 scale，供 `tla.mmad`。 | [L1->L0](l1_to_l0.md) |
| L1->L0A / L1->L0B（同时带 MX scale） | 同一次 copy 用 `scale=` 把矩阵块和 `f8e8m0` 一起送进 L0，供 `tla.mmad_mx`。 | [L1->L0（MX scale）](l1_to_l0_mx.md) |
| L1->biasbuf | 把 L1 上的 bias 送进 bias table。一维连续搬运，或按行搬运。 | [L1->biasbuf](l1_to_biasbuf.md) |
| L0C->GM | Fixpipe 写到 GM，可选量化、ReLU、原子写回。 | [L0C->GM](l0c_to_gm.md) |
| L0C->L1 | Fixpipe 写到 L1 `zN`，可选量化与 ReLU。 | [L0C->L1](l0c_to_l1.md) |
| L0C->UB | Fixpipe 写到 UB，可选量化、ReLU、按 M/N 拆分。 | [L0C->UB](l0c_to_ub.md) |
| GM->UB | 把 GM 的行主序矩阵或一维数据拷进 UB，可选把行排紧，或在最内维左右填充。 | [GM->UB](gm_to_ub.md) |
| UB->GM | 把 UB 写回 GM，可选排紧的行和原子写回。 | [UB->GM](ub_to_gm.md) |
| UB->UB | UB 内再拷一份；目的为 `ColumnMajor` 时转置。 | [UB->UB](ub_to_ub.md) |
| UB->L1 | 把 UB tile 送进 L1。 | [UB->L1](ub_to_l1.md) |
| L1->UB | 把 L1 tile 搬入指定向量核的 UB。 | [L1->UB](l1_to_ub.md) |

<a id="s1-2"></a>

### `tla.Tensor.load`（UB -> 寄存器）

| 载入 | 在做什么 | `params` | 子页 |
|---|---|---|---|
| 对齐地址载入 | 从按分布要求对齐的 UB 地址读进向量寄存器。 | 省略，或 `tla.params.NormalLoadParams` | [对齐载入](load_aligned.md) |
| 非对齐地址载入 | 源地址不必满足对齐载入的对齐要求。 | `tla.params.UnalignLoadParams` | [非对齐载入](load_unaligned.md) |
| 按 DataBlock 聚集 | 按 32 字节块的间隔取数。 | `tla.params.BlockLoadParams` | [DataBlock 载入](load_block.md) |
| 载入掩码位 | 把 UB 里的位图读进 mask 寄存器。 | `tla.params.MaskLoadParams` | [掩码载入](load_mask.md) |

`post_mode` 是上表四个 params 里的字段，默认 `POST_MODE_NORMAL`。设为 `POST_MODE_UPDATE` 时和该载入写在同一次调用里，返回值多一个 `next_tile`。步长和拒识在对应子页。原点窗和赋回方式见 [载入时的滑动窗口](#load-post-mode)。

<a id="s1-3"></a>

### `tla.Tensor.store`（寄存器 -> UB）

| 写回 | 在做什么 | `params` | 子页 |
|---|---|---|---|
| 对齐地址写回 | 把向量按 `store_dist` 写回对齐的 UB。 | 省略，或 `tla.params.NormalStoreParams` | [对齐写回](store_aligned.md) |
| 非对齐地址写回 | 目的地址不必满足对齐写回的对齐要求。 | `tla.params.UnalignStoreParams` | [非对齐写回](store_unaligned.md) |
| 按 DataBlock 写回 | 按 32 字节块间隔写出。 | `tla.params.BlockStoreParams` | [DataBlock 写回](store_block.md) |
| 写回掩码寄存器 | 把 mask 寄存器写回对齐位图。 | `tla.params.MaskStoreParams` | [掩码写回](store_mask.md) |
| 掩码压成位图 | 每个 lane 一位，打包进一维连续 UB。 | `tla.params.UnalignMaskStoreParams` | [掩码位图](store_mask_bitmap.md) |

`post_mode` 是上表前四种写回 params 里的字段，不是另一行。掩码压成位图没有这个字段。`POST_MODE_UPDATE_NBYTES` 只属于非对齐写回。原点窗和赋回方式见 [写回时推进窗口](#store-post-mode)。

<a id="s1-4"></a>

### 其它 API

| 操作 | 在做什么 | 子页 |
|---|---|---|
| L1 填常数 | 用编译期常数填当前 L1 tile。 | [L1 填常数](l1_fill.md) |
| 标量读 | 按坐标读 `gm`、`ub` 或 `rmem` 的一个元素。 | [标量读](scalar_get.md) |
| 标量写 | 按坐标写 `gm`、`ub` 或 `rmem` 的一个元素。 | [标量写](scalar_set.md) |

<a id="tlacopy"></a>

## `tla.copy`

<a id="tla-copy"></a>

**源码：** [`catlass.core_api.copy`](../../../../../catlass/core_api.py)

<a id="s2-1"></a>

### 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

<a id="s2-2"></a>

### 功能说明

把 `src` 这个 tile 拷到 `dst`。拷多少由两边的 `origin_shape` 决定。支持哪些地址、布局和 dtype，以及要不要传 `params` / `scale`，全部由具体通路规定。

<a id="s2-3"></a>

### 参数

- `dst`（`Tensor`，必填）：目的 tile。
- `src`（`Tensor`，必填）：源 tile。
- `params`（位置参数，默认 `None`）：这一条通路的附加选项。不传表示“按该通路的默认方式搬”，不是“任意通路都能不传”。哪条通路用哪个类，见下表「各通路的 params 类」。不要把 A 通路的 params 类传给 B 通路。
- `scale`（仅关键字）：只在 [L1->L0 同时带 MX scale](l1_to_l0_mx.md) 时传入。其它通路省略 `scale`。
- `cache_policy`（仅关键字，默认省略）：只在源或目的有一端是 GM 时可以传，给这次拷贝的 GM 端一个 L2 提示。`CachePolicy.NORMAL` 表示经 L2；`CachePolicy.DISABLE` 表示不经 L2。该提示不影响拷贝结果是否正确。`GM->*` 打在源上，`*->GM` 打在目的上。没有 GM->GM。省略时按 `NORMAL` 处理。L1↔L0、UB->UB、UB->L1 等没有 GM 端点的通路，显式传入任意值（含 `NORMAL`）都会报错。

表：各通路的 params 类

| 通路 | `params` 应传入 |
|---|---|
| GM->L1（MX scale）、L1->L0（两种）、L1->biasbuf、UB->UB、UB->L1 | `None`（省略） |
| GM->L1 | `None`；仅一维 `VectorLayout` 可传 `tla.params.CopyPadParams` |
| L0C->GM / L1 / UB | `tla.params.CopyL0C2DstParams`；省略则按不做量化、不 ReLU、不拆分 |
| GM->UB | `None`，或 `tla.params.CopyGmToUbParams`（紧凑行），或 `tla.params.CopyPadParams`（最内维左右填充）。后两个类互斥 |
| UB->GM | `None`，或 `tla.params.CopyUbToGmParams`（紧凑行或原子写回时） |
| L1->UB | `None`，或 `tla.params.CopyL12UBParams`（选择向量核 0 或 1） |

<a id="s2-4"></a>

### 约束

- 在 `@tla.kernel` 函数体内调用。
- 包在 `tla.cube()` 或 `tla.vector()` 里。该用哪一个，见各通路示例。
- 寄存器级、地址可以不对齐的 UB 访问不用 `tla.copy`，改 `tensor.load` / `tensor.store`。

量化枚举、原子写回枚举、32 字节对齐，都写在用到它们的通路里，不放在这里。

<a id="tlatensorload"></a>

## `tla.Tensor.load`

<a id="tla-tensor-load"></a>

**源码：** [`catlass.tla.tensor._Tensor.load`](../../../../../catlass/tla/tensor.py)

<a id="s3-1"></a>

### 函数原型

```python
tla.Tensor.load(params: LoadParams | None = None, *, mask: MaskSSA | None = None) -> MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA] | tuple[MaskSSA | VectorSSA | tuple[VectorSSA, VectorSSA], _Tensor]
```

<a id="s3-2"></a>

### 功能说明

把当前这个 UB tile 读进向量寄存器或 mask 寄存器（`tile.load()`）。整 tile 的 DMA 用 `tla.copy`，不要用 `load`。

<a id="s3-3"></a>

### 参数

- `params`（默认 `None`）：选择载入方式，对应清单里的四种。省略等价于对齐连续载入（`DIST_NORM`）。返回值：向量载入得到 `VectorSSA`；`DIST_DINTLV_*` 得到两个向量；`tla.params.MaskLoadParams` 得到 `MaskSSA`。`post_mode=POST_MODE_UPDATE` 时在上述结果外面再套一层 `(结果, next_tile)`。字段写在对应载入子页。
- `mask`（仅关键字）：只给 [按 DataBlock 聚集](load_block.md) 用。其它载入不要传。语义见该节。

<a id="s3-4"></a>

### 约束

- 在 `@tla.kernel` 内，且在 `tla.vec.func(mode="simd")` 内。源 tile 在 UB。
- 实际读到的地址必须落在可用 UB 里。
- `Int64` / `UInt64` 在 `POST_MODE_NORMAL` 下的 `DIST_NORM` 载入，无论对齐与否，都要求结果为完整的寄存器：未指定 `length` 时，单寄存器要求 tile 为 32 个元素；指定 `length=tla.arch.VLx2` 时，双寄存器要求 tile 为 64 个元素。不带 `length` 的 UPDATE 载入跟随 tile 的 `origin_shape`。

默认对齐 `DIST_NORM`（以及对应的非对齐单寄存器载入）的结果宽度跟着 tile 的 `origin_shape`。其它向量分布在 tile 更小时仍返回满 VL；这不适用于 `tla.params.MaskLoadParams`。具体分布的对齐和 dtype 写在 [对齐地址载入](load_aligned.md)。

<a id="load-post-mode"></a>

### 载入时的滑动窗口

`POST_MODE_UPDATE` 不是第五种载入。它写在上方载入表的四种 params 的 `post_mode` 里，和该载入的 `load_dist` 或 `block_stride` 同一次使用。返回值在原结果外再加 `next_tile`。

窗口须已是原点窗（`coord=0`）。用 `tile_view` 切出所需 tile，UPDATE 不会把非零坐标折回原点。在 `tla.vec.func` 内用 `tla.range` 把 `next_tile` 赋回去（`while` 尚不能嵌在 `vec.func` 内）。哪种分布能打开、步长怎么算，写在对应载入子页。

这一次读的是原点窗。步长取 `origin_shape` 时，下一次整段往后挪。一格是一个元素。

```text
元素下标   0 .......... W-1 | W .......... 2W-1
这一次     [ 读进寄存器     ]
下一次                      [ next_tile 再读这一段 ]
```

#### 和某种载入同时使用

非对齐载入与非对齐写回把 `POST_MODE_UPDATE` 写在同一次 params 里。返回的下一窗口赋回游标。

```python
with tla.vector():
    ub_src = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    ub_dst = tla.make_tensor(
        tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(128),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        src_cursor = tla.tile_view(ub_src, tla.make_shape(64), tla.make_coord(0))
        dst_cursor = tla.tile_view(ub_dst, tla.make_shape(64), tla.make_coord(0))

        for _ in tla.range(2):
            # 非对齐载入，然后推进窗口
            value, src_cursor = src_cursor.load(
                tla.params.UnalignLoadParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
            )

            # 非对齐写回，然后推进窗口
            dst_cursor = dst_cursor.store(
                value,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE),
            )
```

<a id="tlatensorstore"></a>

## `tla.Tensor.store`

<a id="tla-tensor-store"></a>

**源码：** [`catlass.tla.tensor._Tensor.store`](../../../../../catlass/tla/tensor.py)

<a id="s4-1"></a>

### 函数原型

```python
tla.Tensor.store(value: VectorSSA | MaskSSA | tuple[VectorSSA, VectorSSA], params: StoreParams | None = None, *, mask: MaskSSA | None = None) -> _Tensor | None
```

<a id="s4-2"></a>

### 功能说明

把向量寄存器或 mask 寄存器写回当前这个 UB tile（`tile.store(...)`）。整 tile 写回 GM 用 `tla.copy` 的 UB->GM，不要用 `store`。

<a id="s4-3"></a>

### 参数

- `value`（必填）：要写回去的 `VectorSSA` 或 `MaskSSA`。只有 `DIST_INTLV_B8` / `B16` / `B32` 传入二元组 `(even, odd)`，两个向量同类型且都是满 VL。
- `params`（默认 `None`）：选择写回方式，与清单里的五行一一对应。省略等于对齐连续写回。
- `mask`（仅关键字，默认 `None`）：只对部分对齐写回的 `store_dist` 有效。哪些分布拒绝它、lane 怎么数，写在 [对齐地址写回](store_aligned.md)。

<a id="s4-4"></a>

### 约束

- 在 `@tla.kernel` 内，且在 `tla.vec.func(mode="simd")` 内。目的 tile 在 UB。

<a id="store-post-mode"></a>

### 写回时推进窗口

`POST_MODE_UPDATE` 不是另一种写回。它写在对齐写回、非对齐写回、DataBlock 写回、掩码写回这四个 params 的 `post_mode` 里，和该写回的 `store_dist` 或 `block_stride` 同一次使用。`store` 返回下一窗口 tile。掩码压成位图没有 `post_mode`。

调用前窗口须是原点窗（`coord=0`）。在 `tla.vec.func` 内用 `tla.range` 把返回的 tile 赋回去。各分布的步长和拒识写在对应写回子页。按 `squeeze` 记录的字节数追加只属于 [非对齐写回](store_unaligned.md) 的 `POST_MODE_UPDATE_NBYTES`。

`DIST_DINTLV_B16` 返回两个向量，`DIST_INTLV_B16` 再把这对向量写回。滑动窗口是这些 params 上的 `post_mode` 字段。非对齐载入那一节用同一字段推进窗口。

```python
with tla.vector():
    src = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    dst = tla.make_tensor(
        tla.allocate(256, tla.Float16, tla.AddressSpace.ub, 32),
        tla.make_layout(
            tla.make_shape(256),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    with tla.vec.func(mode="simd"):
        window = tla.tile_view(src, tla.make_shape(256), tla.make_coord(0))
        out = tla.tile_view(dst, tla.make_shape(256), tla.make_coord(0))

        # b16 解交织，得到两个向量
        even, odd = window.load(
            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
        )

        # b16 交织写回
        out.store(
            (even, odd),
            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B16),
        )
```

---
