---
nav_order: 8
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/system.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 系统变量访问

[语言参考](index.md) | [API 速查](../quick_reference.md)

`tla.arch` 提供布局标签、向量长度选项和 block 辅助接口，`tla.pipes` 提供 pipe 标识，
`tla.AddressSpace` 提供片上地址空间。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.arch.block_idx`](#tlaarchblock_idx) | 返回当前 AI 核在本次 launch 中的 block 索引（`Int32`）。 |
| [`tla.arch.sub_block_idx`](#tlaarchsub_block_idx) | 返回当前 block 内的 sub-block 索引（`Int32`）。 |
| [`tla.arch.warp_reduce_sync`](#tlaarchwarp_reduce_sync) | 对活跃 warp 线程执行标量归约，包括不足 32 个线程的 warp。 |
| [`tla.arch.dcache_prefetch`](#tlaarchdcache_prefetch) | 在 Ascend 950 的标量 AIV 或 AIC 上，请求包含目标 GM 地址的一条数据缓存行。 |
| [`tla.arch.dcci_cacheline`](#tlaarchdcci_cacheline) | 清理并失效持有 `address` 的那一条 dcache 行。 |
| [`tla.arch.dcci_cachelines`](#tlaarchdcci_cachelines) | 清理并失效本核上某一个域内所有有效的 dcache 行。 |
| [`tla.arch.get_saturation_mode`](#tlaarchget_saturation_mode) | 读取当前执行核上指定的全局饱和标志，返回 `tla.Bool`。 |
| [`tla.arch.set_saturation_mode`](#tlaarchset_saturation_mode) | 设置当前执行核上指定的全局饱和标志。 |
| [`tla.arch.get_saturation_strategy`](#tlaarchget_saturation_strategy) | 读取当前执行核的饱和策略，返回 `StagedOverrideStrategy`。 |
| [`tla.arch.set_saturation_strategy`](#tlaarchset_saturation_strategy) | 将当前执行核的饱和策略设为 `USE_API` 或 `USE_GLOBAL`。 |
| [`tla.arch.dci`](#tlaarchdci) | 失效本核整个 dcache，**不**写回。 |
| [`tla.arch.load_bypass_dcache`](#tlaarchload_bypass_dcache) | 绕过 DCache，从 GM 读取一个整数标量。 |
| [`tla.arch.store_bypass_dcache`](#tlaarchstore_bypass_dcache) | 绕过 DCache，向 GM 写入一个整数标量。 |
| [`tla.arch.atomic_add`](#tlaarchatomic_add) | 对 `ptr` 指向的元素执行原子加（`tla.arch.atomic_add(ptr, value)`），返回该元素的旧值。 |
| [`tla.arch.atomic_cas`](#tlaarchatomic_cas) | 对 `ptr` 指向的元素执行原子比较交换（`tla.arch.atomic_cas(ptr, compare, value)`），返回该元素的旧值。 |
| [`tla.arch.atomic_sub`](#tlaarchatomic_sub) | 对 `ptr` 指向的元素原子减去 `value`（`tla.arch.atomic_sub(ptr, value)`），返回该元素的旧值：元素变为 `old - value`，并返回更新前的内容。 |
| [`tla.arch.atomic_max`](#tlaarchatomic_max) | 对 `ptr` 指向的元素原子替换为 `max(old, value)`（`tla.arch.atomic_max(ptr, value)`），返回该元素的旧值。 |
| [`tla.arch.atomic_or`](#tlaarchatomic_or) | 对 `ptr` 指向的元素与 `value` 执行原子按位或（`tla.arch.atomic_or(ptr, value)`），返回该元素的旧值：元素变为 `old \| value`，并返回更新前的内容。 |
| [`tla.arch.atomic_exch`](#tlaarchatomic_exch) | 把 `ptr` 指向的元素原子替换为 `value`（`tla.arch.atomic_exch(ptr, value)`），返回该元素的旧值。 |
| [`tla.arch.atomic_min`](#tlaarchatomic_min) | 把 `ptr` 指向的元素原子更新为它与 `value` 中的较小者（`tla.arch.atomic_min(ptr, value)`），返回该元素的旧值。 |
| [`tla.arch.get_ctrl`](#tlaarchget_ctrl) | 读取本核 CTRL 寄存器。 |
| [`tla.arch.set_ctrl`](#tlaarchset_ctrl) | 更新一个公开字段，或通过一次读改写更新 `tla.params.CTRLValue` 指定的多个字段。 |
| [`tla.arch.warpsize`](#tlaarchwarpsize) | 返回 SIMT warp 大小，即 `Int32` 常量 32。 |
| [`tla.arch.lane_idx`](#tlaarchlane_idx) | 返回调用线程在其 warp 内的 lane 索引，类型为 `Int32`。 |
| [`tla.arch.activemask`](#tlaarchactivemask) | 查询当前 Warp 中执行到此指令的活跃 Lane。 |
| [`tla.arch.vote_ballot_sync`](#tlaarchvote_ballot_sync) | 返回 Warp 投票掩码。 |
| [`tla.arch.vote_all_sync`](#tlaarchvote_all_sync) | 判断当前执行指令的所有 Lane 的谓词是否均非零。 |
| [`tla.arch.vote_any_sync`](#tlaarchvote_any_sync) | 判断当前执行指令的 Lane 中是否有任一谓词非零。 |
| [`tla.arch.lanemask_eq`](#tlaarchlanemask_eq) | 返回 `UInt32` 掩码，当 `j == lane_idx()` 时第 `j` 位置位。 |
| [`tla.arch.lanemask_lt`](#tlaarchlanemask_lt) | 返回 `UInt32` 掩码，当 `j < lane_idx()` 时第 `j` 位置位。 |
| [`tla.arch.lanemask_le`](#tlaarchlanemask_le) | 返回 `UInt32` 掩码，当 `j <= lane_idx()` 时第 `j` 位置位。 |
| [`tla.arch.lanemask_gt`](#tlaarchlanemask_gt) | 返回 `UInt32` 掩码，当 `j > lane_idx()` 时第 `j` 位置位。 |
| [`tla.arch.lanemask_ge`](#tlaarchlanemask_ge) | 返回 `UInt32` 掩码，当 `j >= lane_idx()` 时第 `j` 位置位。 |
| [`tla.arch.thread_idx`](#tlaarchthread_idx) | 返回调用线程在 thread block 内的索引 `(x, y, z)`。 |
| [`tla.arch.sync_threads`](#tlaarchsync_threads) | 对当前 SIMT `tla.vec.func` 内线程做 barrier。 |
| [`tla.arch.get_ar`](#tlaarchget_ar) | 读取当前 AIV 的 AR 特殊寄存器（`Int64`）。 |
| [`tla.arch.clear_ar`](#tlaarchclear_ar) | 将当前 AIV 的 AR 特殊寄存器清零。 |
| [`tla.arch.sub_block_num`](#tlaarchsub_block_num) | 返回当前配置中每个逻辑 AI Core 上与调用者同类型的核数。 |
| [`tla.arch.block_num`](#tlaarchblock_num) | 返回本次 launch 的 block（AI 核）数量（`Int32`）。 |
| [`tla.arch.get_arch_version`](#tlaarchget_arch_version) | 返回编译目标的 NPU 架构数字版本号（`int`，例如 Ascend 950 返回 `3510`）。 |
| [`tla.arch.dynamic_ub_size`](#tlaarchdynamic_ub_size) | 返回核函数启动时通过 `ub=` 申请的动态 Unified Buffer（UB）字节数。 |
| [`tla.arch.thread_block_dim`](#tlaarchthread_block_dim) | 返回当前 thread block 的 `(x, y, z)` 规模。 |
| [`tla.arch.get_vec_len_in_bytes`](#tlaarchget_vec_len_in_bytes) | 以字节为单位返回向量寄存器的长度，返回类型为 Python `int`。 |
| [`tla.arch.get_datablock_size_in_bytes`](#tlaarchget_datablock_size_in_bytes) | 以字节为单位返回一个 DataBlock 的大小，返回类型为 Python `int`。 |
| [`tla.arch.get_capacity_in_bytes`](#tlaarchget_capacity_in_bytes) | 返回编译目标上某片上存储空间的物理字节容量。 |
| [`tla.arch.get_dyn_ub`](#tlaarchget_dyn_ub) | 返回动态 UB 区域指针（长度由 launch 的 `ub=` 指定）。 |
| [`tla.arch.bcnt0`](#tlaarchbcnt0) | 统计 `UInt64` 值二进制表示中 `0` 位的个数。 |
| [`tla.arch.bcnt1`](#tlaarchbcnt1) | 统计 `UInt64` 值二进制表示中 `1` 位的个数。 |
| [`tla.arch.clz`](#tlaarchclz) | 统计 `UInt64` 值的前导 `0` 位数，即从最高有效位到首个 `1` 位的 `0` 的个数。 |
| [`tla.arch.bfind`](#tlaarchbfind) | 查找无符号标量中最高的 `1` 位，或有符号标量中与符号位不同的最高位。 |
| [`tla.arch.sff0`](#tlaarchsff0) | 从最低有效位开始，查找 `UInt64` 值中首个 `0` 位的位置。 |
| [`tla.arch.sff1`](#tlaarchsff1) | 从最低有效位开始，查找 `UInt64` 值中首个 `1` 位的位置。 |
| [`tla.arch.popc`](#tlaarchpopc) | 统计逐线程 `UInt32` 或 `UInt64` 标量二进制表示中 `1` 的位数。 |
| [`tla.arch.icache_prefetch`](#tlaarchicache_prefetch) | 从调用点的程序计数器地址预取指令。 |
| [`tla.arch.get_icache_prefetch_status`](#tlaarchget_icache_prefetch_status) | 读取发起指令预取请求的当前核的状态。 |
| [`tla.arch.shuffle_sync`](#tlaarchshuffle_sync) | 返回同一 warp 内 lane `src_lane` 所持有的 `value`，类型与 `value` 相同。 |
| [`tla.arch.shuffle_sync_up`](#tlaarchshuffle_sync_up) | 返回比当前 lane 低 `delta` 个位置的 lane 所持有的 `value`，类型与 `value` 相同。 |
| [`tla.arch.shuffle_sync_down`](#tlaarchshuffle_sync_down) | 返回比当前 lane 高 `delta` 个位置的 lane 所持有的 `value`，类型与 `value` 相同。 |
| [`tla.arch.shuffle_sync_bfly`](#tlaarchshuffle_sync_bfly) | 返回 lane id 为当前 lane 异或 `lane_mask` 的那个 lane 所持有的 `value`，类型与 `value` 相同。 |
| [`tla.arch.get_system_cycle`](#tlaarchget_system_cycle) | 读取当前核的系统周期计数器，返回保留 64 位位模式的 `Int64`。 |
| [`tla.arch.get_program_counter`](#tlaarchget_program_counter) | 读取当前执行核的标量程序计数器（`Int64`，低 48 位有效，高 16 位恒为 0）。 |

## 布局标签

`tla.arch` 上的布局标签（`_LayoutTag`），供 `make_layout` / `make_tensor` /
`make_tensor_like` / `copy` 使用，作为 `layoutTag=` / `layout_tag=` 传入。

**源码：** [`catlass.core_api.arch`](../../../../catlass/core_api.py)

| Tag | 用途 |
| --- | --- |
| `tla.arch.RowMajor` | ND 行主序 |
| `tla.arch.ColumnMajor` | ND 列主序 |
| `tla.arch.VectorLayout` | 一维连续平铺 |
| `tla.arch.zN` | 分形 zN（Cube A/B 暂存） |
| `tla.arch.nZ` | 分形 nZ |
| `tla.arch.L0Clayout` | L0C 累加器布局 |
| `tla.arch.zNUnAlign` | 无 M 轴分形分块的 zN |
| `tla.arch.zZMxScale` | L0A 片上 MX scale |
| `tla.arch.nNMxScale` | L0B 片上 MX scale |
| `tla.arch.RowMajorMxScaleA` | GM MX scale A，行主序 |
| `tla.arch.ColMajorMxScaleA` | GM MX scale A，列主序 |
| `tla.arch.RowMajorMxScaleB` | GM MX scale B，行主序 |
| `tla.arch.ColMajorMxScaleB` | GM MX scale B，列主序 |

约束说明：

- token 是 `tla.arch` 上的普通属性，本身不生成 op。
- 各 API 可能只接受子集，见对应条目的约束说明。

调用示例：

```python
tag = tla.arch.RowMajor
```

## 向量长度

在 SIMD 中，将 `tla.arch.VLx2` 传给 `length=`，为 `Int64`、`UInt64`、`ComplexFloat16` 或 `ComplexFloat32` 选择双 VL（`RegTraitNumTwo`）。`tla.params.NormalLoadParams` 用它载入 `VectorSSA[dtype, 2]`。`tla.create_mask` 和 `tla.update_mask` 为 `ComplexFloat16` 生成 128 个 lane 的 `MaskSSA`，为 `Int64`、`UInt64` 或 `ComplexFloat32` 生成 64 个 lane 的 `MaskSSA`。[复数寄存器布局](../../kernel_development/core_concepts/reg_tensor.md#复数寄存器布局)

在 CANN toolkit 9.2.0 环境中，整数 SIMD 使用 `length=None` 和单 VL 的 `VectorSSA`。在 BiSheng 构建 `20261015_201912253` 中，若 SIMD 循环先执行两次对齐的整数双 VL 载入，再通过运行时分支选择载入值或分别写回，设备编译可能失败并报 `Unsupported Inst must be hoisted`。`$ASCEND_HOME_PATH/share/info/bisheng-compiler/version.info` 中的 `timestamp` 字段可用于确认编译器构建号。

`VectorSSA[dtype]` 和 `VectorSSA[dtype, 1]` 都表示单个向量寄存器。

在 `tla.create_mask` 中，`pattern=tla.mask.VL2` 将最低两个 lane 设为有效。
`length=` 参数选择掩码宽度。

```python
load_params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
mask = tla.create_mask(
    pattern=tla.mask.VL2, dtype=tla.Int64, length=tla.arch.VLx2
)
```

## Pipe

`tla.pipes` 上的 pipe 标识，供 `flag` / `pipe_barrier` / `mutex_*` / 跨核同步使用。

**源码：** [`catlass.runtime.pipes`](../../../../catlass/runtime.py)

| Pipe | 用途 |
| --- | --- |
| `tla.pipes.SCALAR` | Scalar pipe |
| `tla.pipes.VECTOR` | Vector pipe |
| `tla.pipes.CUBE` | Cube pipe |
| `tla.pipes.MTE1` | MTE1 |
| `tla.pipes.MTE2` | MTE2 |
| `tla.pipes.MTE3` | MTE3 |
| `tla.pipes.FIX` | Fixpipe |
| `tla.pipes.ALL` | `pipe_barrier` 使用的所有 pipe |

约束说明：

- 可用 pipe 取决于所在 `tla.cube()` / `tla.vector()` 区域，见各同步接口约束。

调用示例：

```python
pipe = tla.pipes.MTE2
```

## 片上 AddressSpace

`tla.AddressSpace` 的片上成员，供 `allocate` / `get_capacity_in_bytes` 使用。

**源码：** [`catlass.address_space.AddressSpace`](../../../../catlass/address_space.py)

| Address space | 用途 |
| --- | --- |
| `tla.AddressSpace.l1` | L1 |
| `tla.AddressSpace.l0a` | L0A |
| `tla.AddressSpace.l0b` | L0B |
| `tla.AddressSpace.l0c` | L0C |
| `tla.AddressSpace.ub` | UB |
| `tla.AddressSpace.biasbuf` | Bias 表（C2），供 `mmad` / `mmad_mx` 的 `bias` |
| `tla.AddressSpace.ssbuf` | [Ascend 950 C1V2 MIX kernel 的标量交接存储区](resources.md#tlaallocate) |

约束说明：

- `allocate` / `get_capacity_in_bytes` 拒绝 `gm`、`generic`。
- 用 `GM`→`L1`→`biasbuf` 的 `tla.copy` 搬入 bias，再把 `biasbuf` tile
  传给 `mmad` / `mmad_mx` 的 `bias=`。
- `make_ptr` 还可使用 `tla.AddressSpace.gm` / `generic`，见该条目。

调用示例：

```python
scope = tla.AddressSpace.ub
```

## 架构辅助

`tla.arch` 上的可调用辅助：block / thread 索引、SIMT `sync_threads`、片上容量与动态 UB。

### `tla.arch.block_idx`

**源码：** [`catlass.core_api.arch_block_idx`](../../../../catlass/core_api.py)

功能说明：

返回当前 AI 核在本次 launch 中的 block 索引（`Int32`）。

函数原型：

```python
tla.arch.block_idx() -> Int32
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。

调用示例：

```python
bid = tla.arch.block_idx()
```

---

### `tla.arch.sub_block_idx`

**源码：** [`catlass.core_api.arch_sub_block_idx`](../../../../catlass/core_api.py)

功能说明：

返回当前 block 内的 sub-block 索引（`Int32`）。

函数原型：

```python
tla.arch.sub_block_idx() -> Int32
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。

调用示例：

```python
sid = tla.arch.sub_block_idx()
```

---

### `tla.arch.warp_reduce_sync`

**源码：** [`catlass.core_api.arch_warp_reduce_sync`](../../../../catlass/core_api.py)

说明：

对活跃 warp 线程执行标量归约，包括不足 32 个线程的 warp。
每个参与线程均获得归约结果，结果类型与输入标量的类型相同。

原型：

```python
tla.arch.warp_reduce_sync(value: Numeric | int | float, kind: str = 'add') -> Numeric
```

参数：

- `value`：Int8/16/32、UInt8/16/32、Float16 或 Float32 标量。
- `kind`：编译期字符串 `"add"`、`"max"` 或 `"min"`。

约束：

- 只能在 kernel 内的 `tla.vec.func(mode="simt")` 中调用；不提供跨 warp 同步。
- 有符号/无符号窄整数分别符号扩展/零扩展为 i32，归约后再截断为原始位宽。
- Float16 使用原生 f16 归约；浮点加法的结合顺序由硬件决定。

示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.warp_reduce_sync(gm_in[tid])
```

---

### `tla.arch.dcache_prefetch`

**源码：** [`catlass.core_api.arch_dcache_prefetch`](../../../../catlass/core_api.py)

功能说明：

在 Ascend 950 的标量 AIV 或 AIC 上，请求包含目标 GM 地址的一条数据缓存行。

函数原型：

```python
tla.arch.dcache_prefetch(address: Pointer, byte_offset: int | Int16 | Int64 = 0) -> None
```

参数说明：

- `address`：带类型的 GM 指针。
- `byte_offset`：有符号字节偏移，默认为 0，接受 Python 整数、`Int16` 或 `Int64`。

约束说明：

- 调用者须确保最终地址有效。该提示不提供同步保证。
- 分块视图提供底层指针。请在字节偏移中计入分块起点。

调用示例：

```python
with tla.vector():
    view = tla.tile_view(src, tla.make_shape(16), tla.make_coord(2))  # contiguous Int32
    tla.arch.dcache_prefetch(view.ptr, byte_offset=128)
```

---

### `tla.arch.dcci_cacheline`

**源码：** [`catlass.core_api.arch_dcci_cacheline`](../../../../catlass/core_api.py)

功能说明：

清理并失效持有 `address` 的那一条 dcache 行。

对于 GM 指针，该行先写回 Global Memory；对于 UB 指针，则写回 Unified Buffer。
随后该行被置为无效，之后的标量读取会从相应存储重新加载。
只影响一条行，即持有 `address` 的那一条，`address` 无需按行边界对齐。
单次操作覆盖多大范围不在此约定：要维护多条行，请逐地址各调用一次，或改用
`tla.arch.dcci_cachelines`。

本操作发布一条行，既不是 barrier，也不做跨核同步：消费方所需的 flag / wait
协议仍由调用方负责。要一次发布整个域，使用 `tla.arch.dcci_cachelines`。

函数原型：

```python
tla.arch.dcci_cacheline(address: Pointer) -> None
```

参数说明：

- `address`（`Pointer`）：指向待维护数据的 GM 或 UB 指针。必选。被维护的是持有该地址
  的那一条行，与指针由什么产生无关。

  张量的 `ptr` 是其背后的指针，因此 `t.ptr` 寻址元素 0，`t.ptr + i` 寻址元素
  `i`。视图暴露的是所视张量的同一个背后指针，而非视图自身的首元素，因此需自行
  加上视图位移：tile 下标为 `c`、tile 形状为 `n` 的 `tla.tile_view`，其首元素
  位于 `view.ptr + c * n`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 或 `tla.vector()` 内，且在 `tla.vec.func` 之外。
- GM 地址对应的缓存维护在 AIC 和 AIV 上均可用；UB 地址对应的缓存维护仅限 AIV，
  须在 `tla.vector()` 内调用。
- UB 地址对应的缓存维护前须显式执行 `tla.arch.set_ctrl(tla.params.CTRLValue(ub_dcache=True))`，
  通过 CTRL[49] 启用 UB dcache。
- UB 地址对应的缓存维护后、执行依赖该维护结果的标量读取前，须调用
  `tla.data_sync_barrier(tla.params.DsbTarget.UB)`，等待缓存维护完成。
- Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    out[0] = tla.Int32(101)
    tla.arch.dcci_cacheline(out.ptr)
    tla.arch.set_ctrl(tla.params.CTRLValue(ub_dcache=True))
    tla.arch.dcci_cacheline(ub.ptr)
    tla.data_sync_barrier(tla.params.DsbTarget.UB)
    value = ub[0]
```

---

### `tla.arch.dcci_cachelines`

**源码：** [`catlass.core_api.arch_dcci_cachelines`](../../../../catlass/core_api.py)

功能说明：

清理并失效本核上某一个域内所有有效的 dcache 行。

所选域内每条行先写回再置为无效。没有地址也没有行数：“cachelines”指整个域，
不是一段地址区间。

域由 `tla.params.DcciTarget` 选择：`ALL` 为本核整个 dcache，`GM_L2` 为持有 GM
地址的行（原生 OUT），`ST_ATOMIC` 为标量原子存储使用的行，即文档所述原子饱和
切换所要求的域。`UB` 表示清理当前 AIV 上所有对应 UB 地址的有效缓存行，并将其置为无效。

与 `tla.arch.dcci_cacheline` 一样，本操作只做 cache 维护：既不是 pipe barrier，
也不做跨核同步；`GM_L2` 不承诺刷新共享 L2。

函数原型：

```python
tla.arch.dcci_cachelines(target: Any = None) -> None
```

参数说明：

- `target`（`tla.params.DcciTarget`）：待处理的域，可按位置或关键字传入。
  可选，默认 `DcciTarget.ALL`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 或 `tla.vector()` 内，且在 `tla.vec.func` 之外。
- `target` 为编译期参数；不接受地址或行数。
- `DcciTarget.UB` 仅限 AIV，须在 `tla.vector()` 内调用。操作前须显式执行
  `tla.arch.set_ctrl(tla.params.CTRLValue(ub_dcache=True))`，通过 CTRL[49] 启用 UB dcache。
- UB 地址对应的缓存维护后、执行依赖该维护结果的标量读取前，须调用
  `tla.data_sync_barrier(tla.params.DsbTarget.UB)`，等待缓存维护完成。
- Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    out[0] = tla.Int32(7)
    tla.arch.dcci_cachelines(tla.params.DcciTarget.GM_L2)
    tla.arch.set_ctrl(tla.params.CTRLValue(ub_dcache=True))
    tla.arch.dcci_cachelines(tla.params.DcciTarget.UB)
    tla.data_sync_barrier(tla.params.DsbTarget.UB)
    value = ub[0]
```

---

### `tla.arch.get_saturation_mode`

**源码：** [`catlass.core_api.arch_get_saturation_mode`](../../../../catlass/core_api.py)

功能说明：

读取当前执行核上指定的全局饱和标志，返回 `tla.Bool`。

函数原型：

```python
tla.arch.get_saturation_mode(mode: SaturationMode) -> Bool
```

参数说明：

- `mode`：编译期 `tla.params.SaturationMode` 成员，可选 `FLOAT`、`FLOAT8`、`INT` 或 `CAST`。

约束说明：

- 仅用于 Ascend 950 的 `tla.vector()` 或 `tla.cube()` 标量代码。

示例：

```python
with tla.vector():
    flag = tla.arch.get_saturation_mode(tla.params.SaturationMode.CAST)
```

---

### `tla.arch.set_saturation_mode`

**源码：** [`catlass.core_api.arch_set_saturation_mode`](../../../../catlass/core_api.py)

功能说明：

设置当前执行核上指定的全局饱和标志。

函数原型：

```python
tla.arch.set_saturation_mode(mode: SaturationMode, enabled: bool | Bool) -> None
```

参数说明：

- `mode`：编译期 `tla.params.SaturationMode` 成员，可选 `FLOAT`、`FLOAT8`、`INT` 或 `CAST`。
- `enabled`：Python `bool` 或运行期 `tla.Bool`。

约束说明：

- 仅用于 Ascend 950 的 `tla.vector()` 或 `tla.cube()` 标量代码。
- 修改或恢复设置前，按指令的流水协议等待相关工作完成。
- 写入 `FLOAT` 时，共用的 CTRL 更新逻辑会清理并失效原子存储缓存，并等待完成。

示例：

```python
with tla.vector():
    tla.arch.set_saturation_mode(tla.params.SaturationMode.CAST, False)
```

---

### `tla.arch.get_saturation_strategy`

**源码：** [`catlass.core_api.arch_get_saturation_strategy`](../../../../catlass/core_api.py)

功能说明：

读取当前执行核的饱和策略，返回 `StagedOverrideStrategy`。可与 `OverrideStrategy` 枚举成员比较，也可传给 `tla.arch.set_saturation_strategy()` 恢复原设置。

函数原型：

```python
tla.arch.get_saturation_strategy() -> StagedOverrideStrategy
```

参数说明：

- 无。

约束说明：

- 仅用于 Ascend 950 的 `tla.vector()` 或 `tla.cube()` 标量代码。

示例：

```python
with tla.vector():
    strategy = tla.arch.get_saturation_strategy()
```

---

### `tla.arch.set_saturation_strategy`

**源码：** [`catlass.core_api.arch_set_saturation_strategy`](../../../../catlass/core_api.py)

功能说明：

将当前执行核的饱和策略设为 `USE_API` 或 `USE_GLOBAL`。

函数原型：

```python
tla.arch.set_saturation_strategy(strategy: OverrideStrategy | StagedOverrideStrategy) -> None
```

参数说明：

- `strategy`：`tla.params.OverrideStrategy` 枚举成员或 getter 返回的 `tla.params.StagedOverrideStrategy`。

约束说明：

- 仅用于 Ascend 950 的 `tla.vector()` 或 `tla.cube()` 标量代码。
- 修改或恢复设置前，按指令的流水协议等待相关工作完成。
- Cast 保留当前策略。需要采用指令自身的饱和设置时，显式选择 `USE_API`。

示例：

```python
with tla.vector():
    tla.arch.set_saturation_strategy(tla.params.OverrideStrategy.USE_GLOBAL)
```

---

### `tla.arch.dci`

**源码：** [`catlass.core_api.arch_dci`](../../../../catlass/core_api.py)

功能说明：

失效本核整个 dcache，**不**写回。

每条行都被置为无效，其中的脏数据被丢弃，之后的访问重新从 Global Memory 取数。

本操作不是更快的发布手段。脏数据会丢失，包括 kernel 未显式写出的标量写，如
编译器溢出，因此仅在确实要丢弃这些值时使用。要发布数据请使用
`tla.arch.dcci_cachelines`，它先清理再失效。本操作不同步其他核、icache
或共享 L2。

函数原型：

```python
tla.arch.dci() -> None
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 或 `tla.vector()` 内，且在 `tla.vec.func` 之外。
- 仅 Ascend 950（架构 3510）；A2 与 A3 没有该指令。
- 调用前须发出 `DSB_ALL` 数据屏障，等待此前发出的内存访问完成。TLA 当前未提供该屏障的公开 API。

调用示例：

```python
# 标量区域中的调用顺序：
# 1. 发出 DSB_ALL 数据屏障。
# 2. 调用 tla.arch.dci()。
```

---

### `tla.arch.load_bypass_dcache`

**源码：** [`catlass.core_api.arch_load_bypass_dcache`](../../../../catlass/core_api.py)

功能说明：

绕过 DCache，从 GM 读取一个整数标量。每次调用执行一次独立读取。

函数原型：

```python
tla.arch.load_bypass_dcache(ptr: Pointer) -> Numeric
```

参数说明：

- `ptr`（`Pointer`）：指向 GM 中 8、16、32 或 64 位有符号或无符号整数的指针。必填。

返回值：

- `Numeric`：类型与指针所指元素一致的标量。

约束：

- 在 Ascend 950 上，须在 `tla.cube()` 或 `tla.vector()` 内调用，并位于 `tla.vec.func()` 外。
- 指针须指向有效的 GM 元素，地址须按元素类型自然对齐。

示例：

```python
@tla.kernel
def read_first(src: tla.Tensor, dst: tla.Tensor):
    with tla.cube():
        dst[0] = tla.arch.load_bypass_dcache(src.ptr)
```

---

### `tla.arch.store_bypass_dcache`

**源码：** [`catlass.core_api.arch_store_bypass_dcache`](../../../../catlass/core_api.py)

功能说明：

绕过 DCache，向 GM 写入一个整数标量。

| GM 元素类型 | 指令 |
| --- | --- |
| `Int8`、`UInt8` | `ST_DEV.b8` |
| `Int16`、`UInt16` | `ST_DEV.b16` |
| `Int32`、`UInt32` | `ST_DEV.b32` |
| `Int64`、`UInt64` | `ST_DEV.b64` |

函数原型：

```python
tla.arch.store_bypass_dcache(ptr: Pointer, value: IndexLike) -> None
```

参数说明：

- `ptr`（`Pointer`）：指向 8 位、16 位、32 位或 64 位有符号或无符号整数的 GM 指针。
- `value`（`IndexLike`）：转换为指针所指元素类型的整数标量。

约束：

- 在 Ascend 950 上，须在 `tla.cube()` 或 `tla.vector()` 内调用，并位于 `tla.vec.func()` 外。
- 指针须指向有效的 GM 元素，并满足该元素类型的自然对齐要求。
- 发布就绪标志前，按需等待生产端流水完成，例如 AIV 上的 MTE3→SCALAR，或 AIC 上的 FIX→SCALAR。

示例：

```python
@tla.kernel
def write_first(dst: tla.Tensor):
    with tla.vector():
        tla.arch.store_bypass_dcache(dst.ptr_with_coord, 1)
```

---

### `tla.arch.atomic_add`

**源码：** [`catlass.core_api.arch_atomic_add`](../../../../catlass/core_api.py)

功能说明：

对 `ptr` 指向的元素执行原子加（`tla.arch.atomic_add(ptr, value)`），返回该元素的旧值。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
读-改-写是原子的，任意多个核或线程同时命中同一元素都不会丢失更新。典型用途是
计数器、直方图桶与归约累加器。

该入口同时服务标量形态与 SIMT 形态：

- 标量形态：位于 `tla.vector()` 或 `tla.cube()` 内、且不在任何 `tla.vec.func` 中。
  原子单元是共享的，AIV/AIC 混合 kernel 可以从任一侧命中同一元素。返回值是更新前
  该元素的内容，类型与指针的元素类型一致：`u32` 指针返回 `UInt32`，`u64` 指针返回
  `UInt64`。
- SIMT 形态：位于 `tla.vec.func(mode="simt")` 内，每个线程各自发起原子加并拿到被
  替换的旧值。指针须在区域内构造，可指向 GM 或 UB；`f16`/`bf16` 的硬件返回值不可
  用，返回 `None`。

函数原型：

```python
tla.arch.atomic_add(ptr: Pointer, value: Any) -> Numeric | None
```

参数说明：

- `ptr`（`Pointer`）：指向被更新元素的指针。必填。
- `value`（`Numeric | int | float`）：加数。宿主字面量会转换为指针的元素类型；
  `Numeric` 必须已是该类型。必填。

返回值：

- `Numeric | None`：更新前该元素的值，类型同元素类型。SIMT 的 `f16`/`bf16` 形态
  返回 `None`。只关心累加结果时可忽略。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 标量形态：须在 `tla.vector()` 或 `tla.cube()` 内，且不得位于任何 `tla.vec.func`
  中；`ptr` 须为 `gm` 指针；元素类型须为 `i32`、`u32`、`i64`、`u64` 或 `f32`。
- SIMT 形态：须在 `tla.vec.func(mode="simt")` 内；`ptr` 须位于 `gm` 或 `ub`，且
  须在区域内构造；元素类型须为 `i32`、`u32`、`i64`、`u64`、`f32`、`f16` 或
  `bf16`，64 位类型仅支持 `gm`。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    old = tla.arch.atomic_add(out.ptr_with_coord, 1)
    out[0] = old  # 同类型直写：u32 -> u32，i32 -> i32

    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        tla.arch.atomic_add(hist.ptr + tid, 1)
```

---

### `tla.arch.atomic_cas`

**源码：** [`catlass.core_api.arch_atomic_cas`](../../../../catlass/core_api.py)

功能说明：

对 `ptr` 指向的元素执行原子比较交换（`tla.arch.atomic_cas(ptr, compare, value)`）：
读取元素旧值，旧值等于 `compare` 时写入 `value`，否则保持不变，并返回旧值。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
比较交换是原子的。多个线程或核以相同 `compare` 竞争同一元素时，只有在成功写入后
元素值变为与 `compare` 不同、且在本轮竞争结束前保持不同时，才保证至多一个成功
（例如用 `线程编号 + 1` 作为占用值，而不是 `线程编号`）。若 `value` 与 `compare`
相同，所有竞争者都可能读到旧值并看起来成功。对整数指针，可用 `old == compare`
（`compare` 须为元素类型）判断是否发生了替换；对 `f32`，请按原始 32 位位模式比较，
因为特殊值在这里不遵循 IEEE 相等语义（见下文）。

在 `tla.vec.func(mode="simt")` 内，每个线程独立执行比较交换。
在标量代码中，AIC 或 AIV 通过 PIPE_S 每次更新一个 GM 元素。

在当前 SIMT lowering 中，`f32` 操作数按原始 32 位位模式比较，而不是 IEEE 数值相等：
位模式完全相同的 `NaN` 比较相等并会替换，`+0.0` 与 `-0.0` 则不相等。
返回的旧值与写入的 `NaN` 都会保持原始位模式不变。

函数原型：

```python
tla.arch.atomic_cas(ptr: Pointer, compare: Any, value: Any) -> Numeric
```

参数说明：

- `ptr`（`Pointer`）：指向被比较和更新元素的指针。必填。
- `compare`（`Numeric | int | float`）：元素期望值。宿主字面量会转换为指针的
  元素类型；`Numeric` 必须已是该类型。必填。
- `value`（`Numeric | int | float`）：旧元素等于 `compare` 时写入的替换值。
  类型规则同 `compare`。必填。

返回值：

- `Numeric`：操作前该元素的值，类型同元素类型：`u32` 指针返回 `UInt32`，
  `u64` 指针返回 `UInt64`。对整数指针，可将返回值与同元素类型的 `compare` 值比较以判断
  是否发生替换（见示例）。Python 字面量会被推断为 `Int32` 或 `Int64`（例如 `0` 为
  `Int32`、`2**40` 为 `Int64`）；`==` 要求两侧类型相同，因此当字面量推断出的类型与
  元素类型不同时会比较失败：例如 `u32`/`u64` 返回 `UInt32`/`UInt64`，`i64` 与 `0`
  比较失败，而 `2**40` 可以编译。对 `f32`，请按原始 32 位位模式比较。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 标量形态在 `tla.vector()` 或 `tla.cube()` 内调用。仅非 MIX 核允许顶层调用，以免拆分后 AIC 和 AIV 重复执行同一原子操作。
- 标量 `ptr` 须指向 `gm` 中的 `u32`（4 字节对齐）或 `u64`（8 字节对齐）元素。动态偏移由调用方保证对齐。对 `f32` 做标量按位比较交换时，先用 `recast_ptr` 转成 `UInt32`。
- 标量形态不得传入 PCIe 宿主内存。该指令绕过 DCache，更新前应清理对应的脏缓存行。跨流水依赖使用 `pipe_barrier` 或 `set_flag` / `wait_flag` 同步。
- 不支持在 `tla.vec.func(mode="simd")` 内调用。
- SIMT 形态：`ptr` 须指向 `gm` 或 `ub`。应在区域内通过 `tensor.ptr` /
  `tensor.ptr_with_coord` 或 `tla.make_ptr` / `inttoptr` 构造；区域外构造的
  指针会被拒绝，但由 `inttoptr` 产生的指针（例如在区域外通过 `tla.make_ptr`
  构造）除外：其整数地址会被捕获，并由 SIMT pass 在区域内重建。元素类型须为
  `i32`、`u32`、`i64`、`u64` 或 `f32`，其中 64 位类型仅支持 `gm`；不支持标量
  `f16` / `bf16` 以及 packed x2 类型。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        compare = tla.Int32(0)
        old = tla.arch.atomic_cas(lock.ptr, compare, tla.Int32(1))
        won = old == compare

with tla.vector():
    old = tla.arch.atomic_cas(owner.ptr, tla.UInt32(0), tla.UInt32(1))
```

---

### `tla.arch.atomic_sub`

**源码：** [`catlass.core_api.arch_atomic_sub`](../../../../catlass/core_api.py)

功能说明：

对 `ptr` 指向的元素原子减去 `value`（`tla.arch.atomic_sub(ptr, value)`），返回该元素的旧值：元素变为 `old - value`，并返回更新前的内容。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
读-改-写是原子的，任意多个核或线程同时命中同一元素都不会丢失更新。

该公共入口在各执行区域间共享。当前仅支持 `tla.vec.func(mode="simt")` 内的 SIMT 形态：支持 `i32`、`u32`、`i64`、`u64`、`f32`、`f16`、`bf16`，可用 `gm`/`ub`（64 位类型仅支持 `gm`），`f16`/`bf16` 返回 `None`。标量 PIPE_S `atomic_sub` 暂未实现；`tla.vec.func(mode="simd")` 与 kernel 顶层调用不支持，会抛出明确错误。

SIMT 形态：

- 支持的元素类型：`i32`、`u32`、`i64`、`u64`、`f32`、`f16`、`bf16`。64 位类型仅支持 `gm`；32 位与浮点类型在 `gm` 与 `ub` 均可用。
- 不支持 x2 packed 类型（如 `i4x2`、`f4e2m1x2`、`f4e1m2x2`）。
- 无符号减法使用有符号原子指令（减法按位等价），下溢时按 `2**32`/`2**64` 取模回绕（在 Ascend 950（架构 3510）实测：`u32` 下 `5 - 10` 得到 `4294967291`，`u64` 下得到 `18446744073709551611`）。返回值类型与指针元素一致：`u32` 指针返回 `UInt32`，`u64` 指针返回 `UInt64`。
- `f32` 形态的特殊值遵循 IEEE 754 算术（在 Ascend 950（架构 3510）实测：`NaN - 1 = NaN`、`+Inf - 1 = +Inf`、`-Inf - 1 = -Inf`、`5 - (-Inf) = +Inf`）。
- 32/64 位整型与 `f32` 形态返回更新前元素的内容；`f16`/`bf16` 的硬件返回值不是原始元素，接口返回 `None`。

函数原型：

```python
tla.arch.atomic_sub(ptr: Pointer, value: Any) -> Numeric | None
```

参数说明：

- `ptr`（`Pointer`）：指向被更新元素的指针。必填。
- `value`（`Numeric | int | float`）：减数。宿主字面量会转换为指针的元素类型；`Numeric` 必须已是该类型。必填。

返回值：

- `Numeric | None`：更新前该元素的值，类型同元素类型。SIMT 的 `f16`/`bf16` 形态返回 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 当前仅支持 `tla.vec.func(mode="simt")` 内的 SIMT 形态；标量 PIPE_S 形态暂未实现，`tla.vec.func(mode="simd")` 与 kernel 顶层调用会抛出明确错误。
- SIMT 形态：`ptr` 须指向 `gm` 或 `ub`。应在区域内通过 `tensor.ptr` / `tensor.ptr_with_coord` 或 `tla.make_ptr` / `inttoptr` 构造；区域外构造的指针会被拒绝，但由 `inttoptr` 产生的指针（例如在区域外通过 `tla.make_ptr` 构造）除外：其整数地址会被捕获，并由 SIMT pass 在区域内重建。元素类型须为 `i32`、`u32`、`i64`、`u64`、`f32`、`f16` 或 `bf16`，64 位类型仅支持 `gm`。x2 packed 类型会被拒绝。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        old = tla.arch.atomic_sub(counter.ptr + tid, 1)
```

---

### `tla.arch.atomic_max`

**源码：** [`catlass.core_api.arch_atomic_max`](../../../../catlass/core_api.py)

功能说明：

对 `ptr` 指向的元素原子替换为 `max(old, value)`（`tla.arch.atomic_max(ptr, value)`），返回该元素的旧值。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
读-改-写是原子的，任意多个核或线程同时命中同一元素都不会丢失更新。

在 `tla.vec.func(mode="simt")` 内，每个线程独立执行更新。在标量代码中，AIC 或 AIV 通过 PIPE_S 每次更新一个 GM 元素。指针的元素类型决定采用有符号整数、无符号整数或浮点数比较。

SIMT 形态：

- 支持的元素类型：`i32`、`u32`、`i64`、`u64`、`f32`、`f16`、`bf16`。64 位类型仅支持 `gm`；32 位与浮点类型在 `gm` 与 `ub` 均可用。
- 不支持 x2 packed 类型（如 `i4x2`、`f4e2m1x2`、`f4e1m2x2`）。
- 有符号与无符号整数使用不同的原子指令：有符号类型按有符号比较（`i32`/`i64`），无符号类型按无符号比较（`u32`/`u64`），因此大于 `2**31 - 1` 的值会大于负的有符号值。
- `f32` 结果遵循 maxNum 语义（在 Ascend 950（架构 3510）实测：NaN 输给任意非 NaN 操作数，因此 `max(-3, NaN) = -3`、`max(NaN, 1) = 1`；`max(+Inf, NaN) = +Inf`；两个操作数均为 NaN 时结果保持 NaN）。`+Inf`/`-Inf` 与有限操作数一样按值比较。
- 单接口覆盖整型与浮点类型，不另设 `atomic_fmax`。返回值类型与指针元素一致：`u32` 指针返回 `UInt32`，`u64` 指针返回 `UInt64`。
- 32/64 位整型与 `f32` 形态返回更新前元素的内容；`f16`/`bf16` 的硬件返回值不是原始元素，接口返回 `None`。

函数原型：

```python
tla.arch.atomic_max(ptr: Pointer, value: Any) -> Numeric | None
```

参数说明：

- `ptr`（`Pointer`）：指向被更新元素的指针。必填。
- `value`（`Numeric | int | float`）：候选最大值。宿主字面量会转换为指针的元素类型；`Numeric` 必须已是该类型。必填。

返回值：

- `Numeric | None`：更新前该元素的值，类型同元素类型。SIMT 的 `f16`/`bf16` 形态返回 `None`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 标量形态在 `tla.vector()` 或 `tla.cube()` 内调用。仅非 MIX 核允许顶层调用，以免拆分后 AIC 和 AIV 重复执行同一原子操作。
- 标量 `ptr` 须指向 `gm` 中的 `i32`、`u32`、`f32`、`i64` 或 `u64` 元素。32 位元素要求 4 字节对齐，64 位元素要求 8 字节对齐。动态偏移由调用方保证对齐。
- 标量形态不得传入 PCIe 宿主内存。该指令绕过 DCache，更新前应清理对应的脏缓存行。跨流水依赖使用 `pipe_barrier` 或 `set_flag` / `wait_flag` 同步。
- 不支持在 `tla.vec.func(mode="simd")` 内调用。
- SIMT 形态：`ptr` 须指向 `gm` 或 `ub`。应在区域内通过 `tensor.ptr` / `tensor.ptr_with_coord` 或 `tla.make_ptr` / `inttoptr` 构造；区域外构造的指针会被拒绝，但由 `inttoptr` 产生的指针（例如在区域外通过 `tla.make_ptr` 构造）除外：其整数地址会被捕获，并由 SIMT pass 在区域内重建。元素类型须为 `i32`、`u32`、`i64`、`u64`、`f32`、`f16` 或 `bf16`，64 位类型仅支持 `gm`。x2 packed 类型会被拒绝。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    old = tla.arch.atomic_max(scores.ptr, local_score)

with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        old = tla.arch.atomic_max(peak.ptr + tid, score)
```

---

### `tla.arch.atomic_or`

**源码：** [`catlass.core_api.arch_atomic_or`](../../../../catlass/core_api.py)

功能说明：

对 `ptr` 指向的元素与 `value` 执行原子按位或（`tla.arch.atomic_or(ptr, value)`），返回该元素的旧值：元素变为 `old | value`，其先前内容作为返回值。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
读-改-写是原子的，任意多个线程同时命中同一元素都不会丢失更新。典型用途是
功能位掩码与标志聚合。

该公共入口在各执行区域间共享。当前仅支持 `tla.vec.func(mode="simt")` 内的
SIMT 形态。按位或对有符号与无符号操作数位等价，因此有符号与无符号元素具有
相同的按位语义；返回值类型同元素类型：`u32` 指针返回 `UInt32`，`u64` 指针返回
`UInt64`。标量 PIPE_S `atomic_or` 暂未实现；`tla.vec.func(mode="simd")` 与 kernel
顶层调用不支持，会抛出明确错误。

SIMT 形态：

- 支持的元素类型：`i32`、`u32`、`i64`、`u64`。64 位类型仅支持 `gm`；32 位类型在
  `gm` 与 `ub` 均可用。不支持浮点类型（`f32`、`f16`、`bf16`）与 x2 packed 类型，
  会被拒绝。
- 所有支持的类型都返回更新前元素的值。

函数原型：

```python
tla.arch.atomic_or(ptr: Pointer, value: Any) -> Numeric
```

参数说明：

- `ptr`（`Pointer`）：指向被更新元素的指针。必填。
- `value`（`Numeric | int`）：要或入的位掩码。宿主字面量会转换为指针的元素类型；
  `Numeric` 必须已是该类型。必填。

返回值：

- `Numeric`：更新前该元素的值，类型同元素类型。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 当前仅支持 `tla.vec.func(mode="simt")` 内的 SIMT 形态；标量 PIPE_S 形态暂未实现，
  `tla.vec.func(mode="simd")` 与 kernel 顶层调用会抛出明确错误。
- SIMT 形态：`ptr` 须指向 `gm` 或 `ub`。应在区域内通过 `tensor.ptr` /
  `tensor.ptr_with_coord` 或 `tla.make_ptr` / `inttoptr` 构造；区域内的 `ptr_add`
  或 `recast_ptr` 不能洗白区域外构造的指针。区域外构造的指针会被拒绝，但由
  `inttoptr` 产生的指针（例如在区域外通过 `tla.make_ptr` 构造）除外：其整数地址
  会被捕获，并由 SIMT pass 在区域内重建。元素类型须为 `i32`、`u32`、`i64` 或
  `u64`，64 位类型仅支持 `gm`。浮点与 x2 packed 类型会被拒绝。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        old = tla.arch.atomic_or(flags.ptr + tid, tla.UInt32(1))
```

---

### `tla.arch.atomic_exch`

**源码：** [`catlass.core_api.arch_atomic_exch`](../../../../catlass/core_api.py)

功能说明：

把 `ptr` 指向的元素原子替换为 `value`（`tla.arch.atomic_exch(ptr, value)`），返回该元素的旧值。

交换是一次原子互换，不是 compare-and-swap：无论元素此前是什么，都会被写成 `value`，旧内容作为返回值给出。适合发布槽位或抢占位置而无需重试循环。

指针同时携带元素类型与地址空间。元素地址由调用方给出：`t.ptr` 是存储基址，
`t.ptr + i` 指向第 `i` 个元素；对视图，`t.ptr_with_coord` 指向它的首元素。
对 `f32`，交换搬运原始 32 位位模式：写入值与返回的旧值都保持完全相同的位模式，
包括 NaN payload 与 `-0.0`。

该入口同时服务标量形态与 SIMT 形态：

- 标量形态：位于 `tla.vector()` 或 `tla.cube()` 内、且不在任何 `tla.vec.func` 中。
  原子单元是共享的，AIV/AIC 混合 kernel 可以从任一侧命中同一元素。`ptr` 须位于
  `gm`，元素类型须为 `u32` 或 `u64`。返回值是交换前该元素的内容，类型与指针的
  元素类型一致：`u32` 返回 `UInt32`，`u64` 返回 `UInt64`，且可直接同类型写回张量。
- SIMT 形态：位于 `tla.vec.func(mode="simt")` 内，每个线程各自发起原子交换并拿到
  旧值。指针须在区域内构造，可指向 `gm` 或 `ub`；元素类型为 `i32`、`u32`、`i64`、
  `u64` 或 `f32`，其中 64 位类型仅支持 `gm`。所有支持类型都返回旧值（`u32` 返回
  `UInt32`，`u64` 返回 `UInt64`）。

函数原型：

```python
tla.arch.atomic_exch(ptr: Pointer, value: Any) -> Numeric
```

参数说明：

- `ptr`（`Pointer`）：指向被交换元素的指针。必选。
- `value`（`Numeric | int | float`）：替换值。宿主字面量会转换为指针的元素类型；
  `Numeric` 必须已是该类型。必选。

返回值：

- `Numeric`：交换前该元素的值，类型同元素类型：`u32` 指针返回 `UInt32`，
  `u64` 指针返回 `UInt64`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 标量形态：须在 `tla.vector()` 或 `tla.cube()` 内，且不得位于任何 `tla.vec.func`
  中；`ptr` 须为 `gm` 指针；元素类型须为 `u32` 或 `u64`。
- SIMT 形态：须在 `tla.vec.func(mode="simt")` 内；`ptr` 须位于 `gm` 或 `ub`，且
  须在区域内通过 `tensor.ptr` / `tensor.ptr_with_coord` 或 `tla.make_ptr` /
  `inttoptr` 构造。区域外构造的指针会被拒绝，但由 `inttoptr` 产生的指针（例如在
  区域外通过 `tla.make_ptr` 构造）除外：其整数地址会被捕获，并由 SIMT pass 在区域内
  重建。元素类型须为 `i32`、`u32`、`i64`、`u64` 或 `f32`，其中 64 位类型仅支持
  `gm`；不支持标量 `f16` / `bf16` 以及 packed x2 类型。
- 在 kernel 顶层或 `tla.vec.func(mode="simd")` 内调用会被拒绝，不会回退为标量或
  SIMD op。
- 仅 Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    old = tla.arch.atomic_exch(flag.ptr_with_coord, tla.UInt32(1))

    with tla.vec.func(mode="simt", thread_block_dim=32):
        tid, _, _ = tla.arch.thread_idx()
        old = tla.arch.atomic_exch(slot.ptr + tid, tla.Float32(1.0))
```

---

### `tla.arch.atomic_min`

**源码：** [`catlass.core_api.arch_atomic_min`](../../../../catlass/core_api.py)

功能说明：

把 `ptr` 指向的元素原子更新为它与 `value` 中的较小者（`tla.arch.atomic_min(ptr, value)`），返回该元素的旧值。

比较方式跟随元素类型：有符号整数、无符号整数或 `f32`。放置位置、对齐要求和返回的旧值与 `tla.arch.atomic_max` 的标量形态相同。

函数原型：

```python
tla.arch.atomic_min(ptr: Pointer, value: Any) -> Numeric
```

参数说明：

- `ptr`（`Pointer`）：指向该元素的 GM 指针。必选。
- `value`（`Numeric | int | float`）：参与比较的候选最小值。宿主字面量会转换为指针的元素类型；`Numeric` 必须已是该类型。必选。

返回值：

- `Numeric`：更新前该元素的值。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 在 MIX 核中，必须在 `tla.vector()` 或 `tla.cube()` 内调用。编译器会拒绝顶层调用，以免拆分后 AIC 和 AIV 重复执行同一原子操作。非 MIX 核也允许在顶层调用。
- 不得在 `tla.vec.func` 内调用，包括 `mode="simt"`。
- `ptr` 须为 `gm` 指针。32 位元素要求 4 字节对齐，64 位元素要求 8 字节对齐。
- 元素类型须为 `i32`、`u32`、`f32`、`i64` 或 `u64`。
- 仅 Ascend 950（架构 3510）。
- `gm` 指针不等同于 PCIe 宿主内存，不得传入 PCIe 地址；前端与 verifier 只检查地址空间。
- 标量原子之间以及与后续 `PIPE_MTE2`、`PIPE_MTE3`、`PIPE_FIX` 之间没有隐式保序；跨流水依赖须显式插入 `pipe_barrier` 或 `set_flag` / `wait_flag`。
- 该指令绕过 DCache；若同一地址在 DCache 中有脏数据，须在原子操作前清理缓存行。

调用示例：

```python
with tla.vector():
    old = tla.arch.atomic_min(indexes.ptr, local_index)
```

---

### `tla.arch.get_ctrl`

**源码：** [`catlass.core_api.arch_get_ctrl`](../../../../catlass/core_api.py)

功能说明：

读取本核 CTRL 寄存器。默认读取完整快照；指定字段时，结果右对齐。

函数原型：

```python
tla.arch.get_ctrl(*, start_bit: Any = 0, end_bit: Any = 63) -> UInt64
```

参数说明：

- `start_bit`、`end_bit`：字段的起始位和结束位，默认分别为 0 和 63。

返回值：

- `UInt64`：完整快照或右对齐的字段值。

约束说明：

仅支持 Ascend 950（arch 3510）。须在 `tla.cube()` 或 `tla.vector()` 内、`tla.vec.func()` 外调用。两端均包含在内，且必须为编译期整数。传入 `(0, 63)` 读取完整快照，或选择 `tla.arch.set_ctrl` 表中一个完整字段。

调用示例：

```python
with tla.vector():
    snapshot = tla.arch.get_ctrl()
```

---

### `tla.arch.set_ctrl`

**源码：** [`catlass.core_api.arch_set_ctrl`](../../../../catlass/core_api.py)

功能说明：

更新一个公开字段，或通过一次读改写更新 `tla.params.CTRLValue` 指定的多个字段。此次写入保留其他字段的原值。

函数原型：

```python
tla.arch.set_ctrl(value: Any, *, start_bit: Any = None, end_bit: Any = None) -> None
```

参数说明：

- `value`：原始值（Python 整数、`Int64` 或 `UInt64`），或 `CTRLValue`。
- `start_bit`、`end_bit`：原始值对应字段的起始位和结束位，两端均包含在内。

返回值：

- `None`。

约束说明：

仅支持 Ascend 950（arch 3510）。须在 `tla.cube()` 或 `tla.vector()` 内、`tla.vec.func()` 外调用。
类型转换保留当前饱和策略 [60]。需要采用指令饱和设置时，须显式选择 `USE_API`。
E4M3 矩阵输入可使编译器选择 E4M3 输入解释 [45]。
随路原子写回请优先用 `tla.copy(..., params=...atomic_mode=ADD|MAX|MIN)`（编译器在本次搬运前后自动开关）。通过本接口手动打开的原子状态会保留：后续默认 `atomic_mode=NONE` 的 copy 仍会沿用；要恢复覆盖写，须将 `atomic_format` 设为 `AtomicFormat.DISABLED`。
MMAD 参数还控制计算顺序 [51] 和 HF32 设置 [46:47]，这些位不属于此接口的可写字段。

原始值须在字段范围内并指定两端；使用 `CTRLValue` 时省略两端。写入位 48 前，编译器清理并无效化原子缓存域，然后执行全流水线屏障。
原子格式和原子操作的原始值必须是编译期整数。单比特字段接受运行时值 0 或 1。浮点饱和与 FP8 NaN 饱和的语义值 `True` 编码为 0。

| `CTRLValue` 字段 | 位 | 参数类型及枚举成员 |
| --- | --- | --- |
| `atomic_format` | 8:6 | `tla.params.AtomicFormat` (`DISABLED`、`F32`、`F16`、`S16`、`S32`、`S8`、`BF16`) |
| `atomic_operation` | 10:9 | `tla.params.AtomicOperation` (`ADD`、`MAX`、`MIN`) |
| `fp8_as_hifloat8` | 45 | `bool` / `tla.Bool` |
| `float_saturation` | 48 | `bool` / `tla.Bool` |
| `ub_dcache` | 49 | `bool` / `tla.Bool` |
| `fp8_nan_saturation` | 50 | `bool` / `tla.Bool` |
| `integer_saturation` | 53 | `bool` / `tla.Bool` |
| `conversion_mode` | 59 | `tla.params.ConversionMode` (`SATURATE`、`TRUNCATE`) |
| `saturation_strategy` | 60 | `tla.params.OverrideStrategy` (`USE_API`、`USE_GLOBAL`) |

调用示例：

```python
with tla.vector():
    tla.arch.set_ctrl(tla.params.CTRLValue(integer_saturation=True))
```

---

### `tla.arch.warpsize`

**源码：** [`catlass.core_api.arch_warpsize`](../../../../catlass/core_api.py)

功能说明：

返回 SIMT warp 大小，即 `Int32` 常量 32。

warp 按 x 维优先的线性顺序将每 32 个连续线程分为一组。
最后一个 warp 的线程数不足 32 时，该常量仍为 32。

函数原型：

```python
tla.arch.warpsize() -> Int32
```

参数说明：

- 无。

返回值：

- `Int32`：常量 32。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅在 `tla.vec.func(mode="simt")` 内可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=48):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.warpsize()
```

---

### `tla.arch.lane_idx`

**源码：** [`catlass.core_api.arch_lane_idx`](../../../../catlass/core_api.py)

功能说明：

返回调用线程在其 warp 内的 lane 索引，类型为 `Int32`。

索引范围为 `[0, 31]`，计算公式为
`(x + y * BX + z * BX * BY) % 32`，其中 `(x, y, z)` 为线程索引，
`(BX, BY, BZ)` 为 `thread_block_dim`。
分支不会重新编号 lane。该查询不执行线程同步。

函数原型：

```python
tla.arch.lane_idx() -> Int32
```

参数说明：

- 无。

返回值：

- `Int32`：调用线程的 lane 索引。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅在 `tla.vec.func(mode="simt")` 内可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=48):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.lane_idx()
```

---

### `tla.arch.activemask`

**源码：** [`catlass.core_api.arch_activemask`](../../../../catlass/core_api.py)

功能说明：

查询当前 Warp 中执行到此指令的活跃 Lane。不足 32 个线程的末尾 Warp 只包含
实际启动的线程。发散分支各自观察其活跃集合。

函数原型：

```python
tla.arch.activemask() -> UInt32
```

参数说明：

- 无。

返回值：

- `UInt32` 掩码。Lane `j` 活跃时，第 `j` 位为 1。

约束：

- 仅在 Ascend 950 的 `tla.vec.func(mode="simt")` 中可用。
- 不接受显式成员掩码，不提供跨 Warp 同步。编译器省略未使用的查询。
- 返回值反映执行该指令时的活跃状态。后端可能将相同的分支体汇合。
  不要将此快照作为同步保证或持久成员掩码。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=(48, 1, 1)):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.activemask()
```

---

### `tla.arch.vote_ballot_sync`

**源码：** [`catlass.core_api.arch_vote_ballot_sync`](../../../../catlass/core_api.py)

功能说明：

返回 Warp 投票掩码。当前执行指令且谓词非零的 Lane `j` 将第 `j` 位置为 1。 整数按原位宽与零比较，不活跃或未启动的 Lane 不参与投票。

函数原型：

```python
tla.arch.vote_ballot_sync(predicate: Any) -> UInt32
```

参数说明：

- `predicate`（`Bool | Integer | bool | int`）：当前线程的谓词。

返回值：

- `UInt32`：参与投票的 Lane 得到相同的结果。

约束：

- 仅支持在 Ascend 950 的 `@tla.kernel` 中的 `tla.vec.func(mode="simt")` 内调用。
- 接口使用当前活跃 Lane，且作用范围为当前 Warp。
- `_sync` 不提供内存屏障。等价的分支体可能在投票前汇合。
- 浮点数须先通过显式比较得到 `Bool`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=48):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.vote_ballot_sync(tid % 2 == 0)
```

---

### `tla.arch.vote_all_sync`

**源码：** [`catlass.core_api.arch_vote_all_sync`](../../../../catlass/core_api.py)

功能说明：

判断当前执行指令的所有 Lane 的谓词是否均非零。 整数按原位宽与零比较，不活跃或未启动的 Lane 不参与投票。

函数原型：

```python
tla.arch.vote_all_sync(predicate: Any) -> Bool
```

参数说明：

- `predicate`（`Bool | Integer | bool | int`）：当前线程的谓词。

返回值：

- `Bool`：参与投票的 Lane 得到相同的结果。

约束：

- 仅支持在 Ascend 950 的 `@tla.kernel` 中的 `tla.vec.func(mode="simt")` 内调用。
- 接口使用当前活跃 Lane，且作用范围为当前 Warp。
- `_sync` 不提供内存屏障。等价的分支体可能在投票前汇合。
- 浮点数须先通过显式比较得到 `Bool`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=48):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.vote_all_sync(tid % 2 == 0).to(tla.Int32)
```

---

### `tla.arch.vote_any_sync`

**源码：** [`catlass.core_api.arch_vote_any_sync`](../../../../catlass/core_api.py)

功能说明：

判断当前执行指令的 Lane 中是否有任一谓词非零。 整数按原位宽与零比较，不活跃或未启动的 Lane 不参与投票。

函数原型：

```python
tla.arch.vote_any_sync(predicate: Any) -> Bool
```

参数说明：

- `predicate`（`Bool | Integer | bool | int`）：当前线程的谓词。

返回值：

- `Bool`：参与投票的 Lane 得到相同的结果。

约束：

- 仅支持在 Ascend 950 的 `@tla.kernel` 中的 `tla.vec.func(mode="simt")` 内调用。
- 接口使用当前活跃 Lane，且作用范围为当前 Warp。
- `_sync` 不提供内存屏障。等价的分支体可能在投票前汇合。
- 浮点数须先通过显式比较得到 `Bool`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=48):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = tla.arch.vote_any_sync(tid % 2 == 0).to(tla.Int32)
```

---

### `tla.arch.lanemask_eq`

**源码：** [`catlass.core_api.arch_lanemask_eq`](../../../../catlass/core_api.py)

功能说明：

返回 `UInt32` 掩码，当 `j == lane_idx()` 时第 `j` 位置位。
位置范围为 0–31，包含非活跃或未启动的 lane；该查询不执行同步。

函数原型：

```python
tla.arch.lanemask_eq() -> UInt32
```

参数说明：

- 无。

约束说明：

- 仅在 `@tla.kernel` 内的 `tla.vec.func(mode="simt")` 中可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    mask = tla.arch.lanemask_eq()
```

---

### `tla.arch.lanemask_lt`

**源码：** [`catlass.core_api.arch_lanemask_lt`](../../../../catlass/core_api.py)

功能说明：

返回 `UInt32` 掩码，当 `j < lane_idx()` 时第 `j` 位置位。
位置范围为 0–31，包含非活跃或未启动的 lane；该查询不执行同步。

函数原型：

```python
tla.arch.lanemask_lt() -> UInt32
```

参数说明：

- 无。

约束说明：

- 仅在 `@tla.kernel` 内的 `tla.vec.func(mode="simt")` 中可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    mask = tla.arch.lanemask_lt()
```

---

### `tla.arch.lanemask_le`

**源码：** [`catlass.core_api.arch_lanemask_le`](../../../../catlass/core_api.py)

功能说明：

返回 `UInt32` 掩码，当 `j <= lane_idx()` 时第 `j` 位置位。
位置范围为 0–31，包含非活跃或未启动的 lane；该查询不执行同步。

函数原型：

```python
tla.arch.lanemask_le() -> UInt32
```

参数说明：

- 无。

约束说明：

- 仅在 `@tla.kernel` 内的 `tla.vec.func(mode="simt")` 中可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    mask = tla.arch.lanemask_le()
```

---

### `tla.arch.lanemask_gt`

**源码：** [`catlass.core_api.arch_lanemask_gt`](../../../../catlass/core_api.py)

功能说明：

返回 `UInt32` 掩码，当 `j > lane_idx()` 时第 `j` 位置位。
位置范围为 0–31，包含非活跃或未启动的 lane；该查询不执行同步。

函数原型：

```python
tla.arch.lanemask_gt() -> UInt32
```

参数说明：

- 无。

约束说明：

- 仅在 `@tla.kernel` 内的 `tla.vec.func(mode="simt")` 中可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    mask = tla.arch.lanemask_gt()
```

---

### `tla.arch.lanemask_ge`

**源码：** [`catlass.core_api.arch_lanemask_ge`](../../../../catlass/core_api.py)

功能说明：

返回 `UInt32` 掩码，当 `j >= lane_idx()` 时第 `j` 位置位。
位置范围为 0–31，包含非活跃或未启动的 lane；该查询不执行同步。

函数原型：

```python
tla.arch.lanemask_ge() -> UInt32
```

参数说明：

- 无。

约束说明：

- 仅在 `@tla.kernel` 内的 `tla.vec.func(mode="simt")` 中可用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    mask = tla.arch.lanemask_ge()
```

---

### `tla.arch.thread_idx`

**源码：** [`catlass.core_api.arch_thread_idx`](../../../../catlass/core_api.py)

功能说明：

返回调用线程在 thread block 内的索引 `(x, y, z)`。

各分量为 `[0, thread_block_dim[i])` 的 `Int32`。未使用的分量解包到 `_`
不产生开销。线程通常据此划分工作，例如用 `tla.range(tid, n, nthreads)`
遍历自己负责的元素。

函数原型：

```python
tla.arch.thread_idx() -> tuple[Int32, Int32, Int32]
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。launch 级 AI 核索引见
  `tla.arch.block_idx()`。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    gm_out[tid] = gm_in[tid]
```

---

### `tla.arch.sync_threads`

**源码：** [`catlass.core_api.arch_sync_threads`](../../../../catlass/core_api.py)

功能说明：

对当前 SIMT `tla.vec.func` 内线程做 barrier。

本 block 内所有线程到达后才继续；此前写入对本 block 其他线程可见。
只同步同一 block 内线程，不是跨核 barrier，也不是 pipe barrier（后者见
同步控制中的 flag / `tla.pipe_barrier`）。

典型用法是两阶段归约：各线程把部分结果写到共享 UB，汇合后再由一线程合并。

函数原型：

```python
tla.arch.sync_threads() -> None
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。
- 本 block 每个线程都必须到达；放在仅部分线程进入的分支会导致挂死。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=THREADS):
    tid, _, _ = tla.arch.thread_idx()
    ub_partial[tid] = my_partial
    tla.arch.sync_threads()
    if tid == 0:
        ...  # thread 0 combines ub_partial[0:THREADS]
```

---

### `tla.arch.get_ar`

**源码：** [`catlass.core_api.arch_get_ar`](../../../../catlass/core_api.py)

功能说明：

读取当前 AIV 的 AR 特殊寄存器（`Int64`）。

AR 保存压缩搬出序列的字节数。该序列使用 `tla.squeeze(..., record_nbytes=True)` 和 `POST_MODE_UPDATE_NBYTES`。

本接口在标量单元上执行，读到的是寄存器当前值。它不等待矢量流水，因此完成
产生该计数的指令序列所需的同步握手仍由调用方负责，与读取同一序列写入的 UB
数据一样。

函数原型：

```python
tla.arch.get_ar() -> Int64
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vector()` 内、`tla.vec.func` 外。
- 仅 AIV 可用；`tla.cube()` 上没有 AR。
- Ascend 950（arch 3510）。

调用示例：

```python
count_ready = tla.flag("count_ready", tla.pipes.VECTOR, tla.pipes.SCALAR)
with tla.vector():
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        ...  # 在 AR 中记录字节数的压缩指令序列
    tla.set_flag(count_ready)
    tla.wait_flag(count_ready)
    count_bytes = tla.arch.get_ar()
```

---

### `tla.arch.clear_ar`

**源码：** [`catlass.core_api.arch_clear_ar`](../../../../catlass/core_api.py)

功能说明：

将当前 AIV 的 AR 特殊寄存器清零。

在压缩指令序列开始前清零 AR，使字节计数从零开始。

写在持有这些搬出指令的 SIMD `tla.vec.func` 内时，清零指令与写 AR 的指令处于
同一个 Vector Function，这也是原生接口文档给出的位置。直接写在 `tla.vector()`
内的标量位置同样可用，清零的是同一个寄存器；该指令所需的 Vector Function 由
实现提供。

清零 AR 不是同步操作，也不等待尚未完成的序列。在序列仍在累计时清零会丢失
它的计数。

函数原型：

```python
tla.arch.clear_ar() -> None
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.vector()` 内，可以直接写在该区域内，也可以写在其中嵌套的
  `tla.vec.func(mode="simd")` 内。
- 仅 AIV 可用；`tla.cube()` 上没有 AR。`tla.vec.func(mode="simt")` 会被拒绝。
- Ascend 950（arch 3510）。

调用示例：

```python
with tla.vector():
    with tla.vec.func(mode="simd"):
        tla.arch.clear_ar()
        ...  # 在 AR 中记录字节数的压缩指令序列
```

---

### `tla.arch.sub_block_num`

**源码：** [`catlass.core_api.arch_sub_block_num`](../../../../catlass/core_api.py)

说明：

返回当前配置中每个逻辑 AI Core 上与调用者同类型的核数。
在分离模式下，MIX kernel 的各侧分别计算自己的 i64 结果。

原型：

```python
tla.arch.sub_block_num() -> Int64
```

参数：

- 无。

约束：

- 在 kernel 标量代码中调用，包括 cube 和 vector 区域。要在 SIMD 或 SIMT 的 `tla.vec.func` 中使用结果，请在区域外计算，再传入标量。

示例：

```python
value = tla.arch.sub_block_num()  # tla.Int64
```

---

### `tla.arch.block_num`

**源码：** [`catlass.core_api.arch_block_num`](../../../../catlass/core_api.py)

功能说明：

返回本次 launch 的 block（AI 核）数量（`Int32`）。

SIMT 区域内的每 block 线程规模见 `tla.arch.thread_block_dim`。

函数原型：

```python
tla.arch.block_num() -> Int32
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。

调用示例：

```python
nblocks = tla.arch.block_num()
```

---

### `tla.arch.get_arch_version`

**源码：** [`catlass.core_api.arch_get_arch_version`](../../../../catlass/core_api.py)

功能说明：

返回编译目标的 NPU 架构数字版本号（`int`，例如 Ascend 950 返回 `3510`）。

该接口为核内编译期常量，直接解析自当前编译的 `--npu-arch` 目标（不读取硬件寄存器）。在 `@tla.kernel` 中用于 `if` 条件判断时，未命中分支在 AST 翻译阶段直接裁剪，不生成运行期 IR。

函数原型：

```python
tla.arch.get_arch_version() -> int
```

参数说明：

- 无。

返回值：

- `int`：公开数字架构版本号（例如 `3510`）。

约束说明：

- 必须在 `@tla.kernel` 装饰的核函数内部调用，拒绝 Host 侧调用。
- 在核内全区域均合法（`tla.cube()`、`tla.vector()`、`tla.vec.func` 及核函数顶层）。

调用示例：

```python
@tla.kernel
def arch_dispatch(out_gm: tla.Tensor):
    if tla.arch.get_arch_version() == 3510:
        out_gm[0] = tla.Int32(tla.arch.get_arch_version())
```

---

### `tla.arch.dynamic_ub_size`

**源码：** [`catlass.core_api.arch_dynamic_ub_size`](../../../../catlass/core_api.py)

功能说明：

返回核函数启动时通过 `ub=` 申请的动态 Unified Buffer（UB）字节数。

该接口返回以 `tla.arch.get_dyn_ub()` 为起点的动态 UB 区域长度，不包含静态 UB 分配与对齐填充。当核函数未通过 `tla.arch.get_dyn_ub()` 声明动态 UB 区域，或启动时传入 `ub=0`（未传 `ub=`）时，返回 `0`。

该值在同一次启动内为常量，多次查询可复用同一结果；支持在 SIMD、SIMT 及 MIX 核函数中使用，包括直接在 `tla.vec.func(mode="simd")` 与 `tla.vec.func(mode="simt")` 内调用。

函数原型：

```python
tla.arch.dynamic_ub_size() -> Int32
```

参数说明：

- 无。

返回值：

- `Int32`：本次启动通过 `ub=` 申请的动态 UB 字节数。

约束说明：

- 必须在 `@tla.kernel` 装饰的核函数内部调用，Host 侧调用报错。
- 仅当核函数通过 `tla.arch.get_dyn_ub()` 声明了动态 UB 区域且启动时传入正值 `ub=` 时返回正值，否则返回 `0`。
- 未通过 `tla.arch.get_dyn_ub()` 声明动态 UB 区域时，启动核函数不允许传入正值 `ub=`。
- Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    dyn_ub = tla.arch.get_dyn_ub(tla.Float16, byte_alignment=256)
    dyn_bytes = tla.arch.dynamic_ub_size()
    max_elems = dyn_bytes // 2  # 每个 Float16 元素占 2 字节。
```

---

### `tla.arch.thread_block_dim`

**源码：** [`catlass.core_api.arch_thread_block_dim`](../../../../catlass/core_api.py)

功能说明：

返回当前 thread block 的 `(x, y, z)` 规模。

编译器将用到的各个分量折叠为 `tla.vec.func(thread_block_dim=...)` 声明的值。
即使循环没有指定展开提示，也会进行折叠。接口返回的 `Int32` 值可用于索引计算，
例如作为每个线程遍历所分配元素时的循环步长。

本次启动的 block 数量见 `tla.arch.block_num()`。

函数原型：

```python
tla.arch.thread_block_dim() -> tuple[Int32, Int32, Int32]
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    tid, _, _ = tla.arch.thread_idx()
    nthreads, _, _ = tla.arch.thread_block_dim()
    for i in tla.range(tid, N, nthreads):
        gm_out[i] = gm_in[i]
```

---

### `tla.arch.get_vec_len_in_bytes`

**源码：** [`catlass.core_api.arch_get_vec_len_in_bytes`](../../../../catlass/core_api.py)

功能说明：

以字节为单位返回向量寄存器的长度，返回类型为 Python `int`。

函数原型：

```python
tla.arch.get_vec_len_in_bytes() -> int
```

参数说明：

无参数。

约束说明：

- 编译目标为 Ascend 950（3510）时，返回值为 256 字节。
- 可在宿主端调用，也可在 kernel 追踪时作为常量求值。

调用示例：

```python
import catlass.tla as tla

vector_bytes = tla.arch.get_vec_len_in_bytes()
```

---

### `tla.arch.get_datablock_size_in_bytes`

**源码：** [`catlass.core_api.arch_get_datablock_size_in_bytes`](../../../../catlass/core_api.py)

功能说明：

以字节为单位返回一个 DataBlock 的大小，返回类型为 Python `int`。

函数原型：

```python
tla.arch.get_datablock_size_in_bytes() -> int
```

参数说明：

无参数。

约束说明：

- 编译目标为 Ascend 950（3510）时，返回值为 32 字节。
- 可在宿主端调用，也可在 kernel 追踪时作为常量求值。

调用示例：

```python
import catlass.tla as tla

datablock_bytes = tla.arch.get_datablock_size_in_bytes()
```

---

### `tla.arch.get_capacity_in_bytes`

**源码：** [`catlass.core_api.arch_get_capacity_in_bytes`](../../../../catlass/core_api.py)

功能说明：

返回编译目标上某片上存储空间的物理字节容量。

在 Ascend 950 上，查询 `tla.AddressSpace.ub` 返回 256 KiB 的物理 UB 容量。默认的通用预留区占 2 KiB，VF 栈占 6 KiB，纯 SIMD 核函数可用 `256 - 2 - 6 = 248` KiB。同时启用 `--cce-disable-asc-reserved-ubuf` 和 `--cce-disable-vf-stack-reserved-ubuf` 可释放全部 8 KiB 预留空间。

包含 SIMT 代码的核函数还需要至少 32 KiB 的 Data Cache。按默认预留量计算，可用 UB 的上界为 `256 - 32 - 8 = 216` KiB。Host 还为 SIMT 运行时开销预留 2 KiB。在核函数内查询启动时通过 `ub=` 申请的动态 UB 字节数，请使用 `tla.arch.dynamic_ub_size()`。

在 Host 侧，`compiled.get_kernel_ub_size()` 返回静态占用量。未声明动态区时，`compiled.max_ub_bytes` 为 0。声明动态区后，该属性返回 `max(0, ub_programmable_bytes - ub_dynamic_base)`，即从可编程预算中扣除对齐后的动态区起始偏移，单位为字节。

函数原型：

```python
tla.arch.get_capacity_in_bytes(mem_scope: AddressSpace) -> int
```

参数说明：

- `mem_scope`（`AddressSpace`）：要查询的片上空间，见
  [片上 AddressSpace](#片上-addressspace)。必填。

约束说明：

- 仅接受片上 `AddressSpace`；拒绝 `gm` / `generic`。
- host 侧常量查询：host 与 `@tla.kernel` 内均可调用；kernel 内在 trace
  时折叠为常量（不生成 runtime op）。

调用示例：

```python
l1_bytes = tla.arch.get_capacity_in_bytes(tla.AddressSpace.l1)
ub_bytes = tla.arch.get_capacity_in_bytes(tla.AddressSpace.ub)
```

---

### `tla.arch.get_dyn_ub`

**源码：** [`catlass.core_api.arch_get_dyn_ub`](../../../../catlass/core_api.py)

功能说明：

返回动态 UB 区域指针（长度由 launch 的 `ub=` 指定）。

函数原型：

```python
tla.arch.get_dyn_ub(dtype: type[Numeric], byte_alignment: int | None = None) -> Pointer
```

参数说明：

- `dtype`（`type[Numeric]`）：指针指向的元素类型。必填。
- `byte_alignment`（`int | None`）：指针字节对齐，写法与 `tla.allocate` 相同。
  可选；默认按元素类型宽度。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅 UB；区域位于静态 `tla.allocate` 之上。
- 每个 kernel 至多一个区域；子缓冲用指针算术切分。
- 按实际用量申请（未占用的 UB 可变为 Data Cache）。
- kernel 内不做越界检查。

调用示例：

```python
base = tla.arch.get_dyn_ub(tla.Float32, byte_alignment=256)
lo = tla.make_tensor(base, layout)
hi = tla.make_tensor(base + HALF, layout)
...
artifact(out, block_num=1, ub=64 * 1024)
```

---

### `tla.arch.bcnt0`

**源码：** [`catlass.core_api.arch_bcnt0`](../../../../catlass/core_api.py)

功能说明：

统计 `UInt64` 值二进制表示中 `0` 位的个数。

它是 `bcnt1` 的标量补集：两者结合可用于统计 64 位掩码中的位数。该查询在核的标量单元上执行，须直接放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。

函数原型：

```python
tla.arch.bcnt0(value: Any) -> Int64
```

参数说明：

- `value`：`UInt64` 标量、可放入 64 位的非负 Python `int`，或运行时 `UInt64` kernel 标量入参。

返回值：

- `Int64`：`0` 位的个数，范围为 `[0, 64]`。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。
- 仅支持 Ascend 950（3510）。

示例：

```python
with tla.vector():
    zeros = tla.arch.bcnt0(mask)
```

---

### `tla.arch.bcnt1`

**源码：** [`catlass.core_api.arch_bcnt1`](../../../../catlass/core_api.py)

功能说明：

统计 `UInt64` 值二进制表示中 `1` 位的个数。

结果即该值的位数统计（population count）。该查询在核的标量单元上执行，须直接放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。

函数原型：

```python
tla.arch.bcnt1(value: Any) -> Int64
```

参数说明：

- `value`：`UInt64` 标量、可放入 64 位的非负 Python `int`，或运行时 `UInt64` kernel 标量入参。

返回值：

- `Int64`：`1` 位的个数，范围为 `[0, 64]`。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。
- 仅支持 Ascend 950（3510）。

示例：

```python
with tla.vector():
    ones = tla.arch.bcnt1(mask)
```

---

### `tla.arch.clz`

**源码：** [`catlass.core_api.arch_clz`](../../../../catlass/core_api.py)

功能说明：

统计 `UInt64` 值的前导 `0` 位数，即从最高有效位到首个 `1` 位的 `0` 的个数。

值为 `0` 时不存在 `1` 位，查询返回 `64`。该查询在核的标量单元上执行，须直接放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。

函数原型：

```python
tla.arch.clz(value: Any) -> Int64
```

参数说明：

- `value`：`UInt64` 标量、可放入 64 位的非负 Python `int`，或运行时 `UInt64` kernel 标量入参。

返回值：

- `Int64`：前导 `0` 的个数，范围为 `[0, 64]`。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。
- 仅支持 Ascend 950（3510）。

示例：

```python
with tla.cube():
    zeros = tla.arch.clz(value)

with tla.vector():
    zeros = tla.arch.clz(value)
```

---

### `tla.arch.bfind`

**源码：** [`catlass.core_api.arch_bfind`](../../../../catlass/core_api.py)

功能说明：

查找无符号标量中最高的 `1` 位，或有符号标量中与符号位不同的最高位。

`bfind` 将 `UInt32` 零扩展为 `UInt64`，将 `Int32` 符号扩展为 `Int64`。
对无符号输入，统计前导零的个数。对有符号输入，从符号位的下一位开始，统计连续与符号位相同的位数。
最后将得到的 `Int64` 计数换算为 `UInt32` 位下标。

函数原型：

```python
tla.arch.bfind(value: Int32 | UInt32 | Int64 | UInt64) -> UInt32
```

参数说明：

- `value`：`Int32`、`UInt32`、`Int64` 或 `UInt64` 标量。

返回值：

- `UInt32`：位下标，最低位的下标为 0。输入为零或有符号的 `-1` 时返回 `0xffffffff`。

约束：

- 须在 `@tla.kernel` 的 `tla.cube()` 或 `tla.vector()` 区域内、`tla.vec.func` 之外调用。仅支持 Ascend 950（3510）。

示例：

```python
with tla.vector():
    pos = tla.arch.bfind(tla.Int64(-2))  # 0
    high = tla.arch.bfind(tla.UInt32(0x80000000))  # 31
```

---

### `tla.arch.sff0`

**源码：** [`catlass.core_api.arch_sff0`](../../../../catlass/core_api.py)

功能说明：

从最低有效位开始，查找 `UInt64` 值中首个 `0` 位的位置。

若所有位均为 `1`，则不存在该位，查询返回 `-1`。该查询在核的标量单元上执行，须直接放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。

函数原型：

```python
tla.arch.sff0(value: Any) -> Int64
```

参数说明：

- `value`：`UInt64` 标量、可放入 64 位的非负 Python `int`，或运行时 `UInt64` kernel 标量入参。

返回值：

- `Int64`：位位置，范围为 `[0, 63]`；未找到时返回 `-1`。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。
- 仅支持 Ascend 950（3510）。

示例：

```python
with tla.vector():
    pos = tla.arch.sff0(value)
```

---

### `tla.arch.sff1`

**源码：** [`catlass.core_api.arch_sff1`](../../../../catlass/core_api.py)

功能说明：

从最低有效位开始，查找 `UInt64` 值中首个 `1` 位的位置。

值为 `0` 时不存在 `1` 位，查询返回 `-1`。该查询在核的标量单元上执行，须直接放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。

函数原型：

```python
tla.arch.sff1(value: Any) -> Int64
```

参数说明：

- `value`：`UInt64` 标量、可放入 64 位的非负 Python `int`，或运行时 `UInt64` kernel 标量入参。

返回值：

- `Int64`：位位置，范围为 `[0, 63]`；未找到时返回 `-1`。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须放置在 `tla.cube()` 或 `tla.vector()` 区域，且在 `tla.vec.func` 之外。
- 仅支持 Ascend 950（3510）。

示例：

```python
with tla.vector():
    pos = tla.arch.sff1(value)
```

---

### `tla.arch.popc`

**源码：** [`catlass.core_api.arch_popc`](../../../../catlass/core_api.py)

功能说明：

统计逐线程 `UInt32` 或 `UInt64` 标量二进制表示中 `1` 的位数。

32 位输入的结果范围为 `[0, 32]`，64 位输入的结果范围为 `[0, 64]`。该查询即 SIMT `__popc`，每个线程调用一次，仅在 SIMT 区域内可用，不在核的标量单元上运行。

函数原型：

```python
tla.arch.popc(value: Any) -> Int32
```

参数说明：

- `value`：`UInt32` 或 `UInt64` 标量、可放入 64 位的非负 Python `int`，或该类型的运行时标量入参。小于 `2**32` 的 Python `int` 按 `UInt32` 处理，否则按 `UInt64` 处理。非字面量整数须使用对应的无符号类型构造。

返回值：

- `Int32`：输入中 `1` 的位数。

约束：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅在 `tla.vec.func(mode="simt")` 内可用。
- 32 位输入调用 Ascend C SIMT `__popc(unsigned int)`；64 位输入调用 `__popc(unsigned long long)`。

示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=32):
    tid, _, _ = tla.arch.thread_idx()
    mask = tla.arch.vote_ballot_sync(tid % 2 == 0)
    n = tla.arch.popc(mask)
```

---

## 指令 Cache 预取

在 Ascend 950 上请求指令 Cache 预取并查询状态。

### `tla.arch.icache_prefetch`

**源码：** [`catlass.core_api.arch_icache_prefetch`](../../../../catlass/core_api.py)

功能说明：

从调用点的程序计数器地址预取指令。

函数原型：

```python
tla.arch.icache_prefetch(prefetch_units: int) -> None
```

参数说明：

- `prefetch_units`：编译期 Python 整数，单位为 2 KiB。必填。

约束说明：

- 须在 kernel 的标量 `tla.vector()` 或 `tla.cube()` 区域内调用。
- 请求的预取长度须严格小于发起请求的核的指令 Cache 容量。
  AIV 的容量为 16 KiB，`tla.vector()` 接受 0～7 个单位。AIC 的容量为
  32 KiB，`tla.cube()` 接受 0～15 个单位。

调用示例：

```python
with tla.vector():
    tla.arch.icache_prefetch(2)
```

---

### `tla.arch.get_icache_prefetch_status`

**源码：** [`catlass.core_api.arch_get_icache_prefetch_status`](../../../../catlass/core_api.py)

功能说明：

读取发起指令预取请求的当前核的状态。

函数原型：

```python
tla.arch.get_icache_prefetch_status() -> Int64
```

参数说明：

- 无。

返回值：

- 可在运行期与 `tla.params.ICachePrefetchStatus.COMPLETE`（0）或
  `INCOMPLETE`（1）比较的 `Int64`。其他状态码与这两个成员均不相等。

约束说明：

- 须在 kernel 的标量 `tla.vector()` 或 `tla.cube()` 区域内调用。
- 查询立即返回。

调用示例：

```python
from catlass.tla.params import ICachePrefetchStatus

with tla.vector():
    tla.arch.icache_prefetch(2)
    status = tla.arch.get_icache_prefetch_status()
    if status == ICachePrefetchStatus.COMPLETE:
        ...
```

---

## Warp 函数

`tla.arch` 上的 warp 内数据交换，仅适用于 SIMT 区域。

一个 warp 为 32 个线程，由硬件按线性顺序从 thread block 中划分。这些接口在同一
warp 的 lane 寄存器之间搬运数值，因此与「UB 暂存 tensor 加
`tla.arch.sync_threads()`」的写法不同，它们不产生访存，也不需要 block 级
barrier。它们之间的唯一区别是各自读取哪个 lane。

每个接口都接受 `width`：它把 warp 划分为该长度的连续 lane 分组，因此一个 kernel
可以在同一 warp 内跑多路互不影响的归约。它不改变执行该指令的线程集合。每个 mode
只校验自身运算可能越过的那一侧边界，源 lane 在该方向上越界时，该 lane 保留自己的
值；`bfly` 两侧都可能越过，但只按本组末尾校验，因此掩码取 `width` 及以上时会读到
编号更小的分组。要把交换限制在组内，需由调用方把 index 取在 `width` 以下。

支持的产品：Ascend 950PR&950DT系列产品。Atlas A2系列产品、Atlas A3系列产品没有
warp shuffle 指令。

### `tla.arch.shuffle_sync`

**源码：** [`catlass.core_api.arch_shuffle_sync`](../../../../catlass/core_api.py)

功能说明：

返回同一 warp 内 lane `src_lane` 所持有的 `value`，类型与 `value` 相同。

源 lane 为组内的 `src_lane % width`，因此让所有 lane 指向同一个源，即可把该
lane 的值广播到整个组。

函数原型：

```python
tla.arch.shuffle_sync(value: Any, src_lane: Any, width: int = 32) -> Any
```

参数说明：

- `value`：要发布给其他 lane 的值。支持 `Int8`/`Int16`/`Int32`/`Int64` 及其
  无符号形式，以及 `Float16`、`Float32`、`BFloat16`；结果类型与 `value` 相同。
  不支持 `Bool`：它是 `i1`，没有可供其扩位的 1 bit shuffle。
- `src_lane`：`Int32`，要读取的 lane，取 `[0, 32)`。常量为负时在编译期报错；
  更大的取值按上文的 `src_lane % width` 当作 lane 号处理，常量与运行时值皆
  如此；运行时值为负时由调用方自行保证，硬件只取其低 5 bit，不作诊断。
- `width`：Python `int`，取 `[2, 32]` 内的 2 的幂。可选，默认 `32`
  （整个 warp）。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。
- warp 内参与交换的每个线程都必须执行到该指令。被分支挡住的线程不提供自己的
  值，从非活跃 lane 读取的结果未定义。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    # warp 内每个 lane 最终都拿到 lane 0 的值
    leader = tla.arch.shuffle_sync(my_value, 0)
```

---

### `tla.arch.shuffle_sync_up`

**源码：** [`catlass.core_api.arch_shuffle_sync_up`](../../../../catlass/core_api.py)

功能说明：

返回比当前 lane 低 `delta` 个位置的 lane 所持有的 `value`，类型与 `value` 相同。

源 lane 为 `laneid - delta`。源 lane 落在组起点之前的线程保留自己的值，这使它
成为实现 inclusive 前缀和的合适原语。

函数原型：

```python
tla.arch.shuffle_sync_up(value: Any, delta: Any, width: int = 32) -> Any
```

参数说明：

- `value`：要发布给其他 lane 的值。支持 `Int8`/`Int16`/`Int32`/`Int64` 及其
  无符号形式，以及 `Float16`、`Float32`、`BFloat16`；结果类型与 `value` 相同。
  不支持 `Bool`：它是 `i1`，没有可供其扩位的 1 bit shuffle。
- `delta`：`Int32`，向下跨越的 lane 数，取 `[0, 32)`。源 lane 落到本组起点之前是允许的
  用法，该 lane 保留自己的值。可以是运行时值；常量超出 `[0, 32)` 时在编译期
  报错，运行时值由调用方自行保证，硬件只取其低 5 bit，不作诊断，因此运行时
  `delta` 为 33 时读到的是距离为 1 的相邻 lane。
- `width`：Python `int`，取 `[2, 32]` 内的 2 的幂。可选，默认 `32`
  （整个 warp）。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。
- warp 内参与交换的每个线程都必须执行到该指令。被分支挡住的线程不提供自己的
  值，从非活跃 lane 读取的结果未定义。
- `delta` 必须取 `[0, 32)`。常量超出该范围时在编译期报错；运行时值由调用方
  自行保证。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    # warp 内的 Kogge-Stone inclusive scan
    lane, _, _ = tla.arch.thread_idx()
    total = my_value
    for offset in (1, 2, 4, 8, 16):
        other = tla.arch.shuffle_sync_up(total, offset)
        total = tla.where(lane % 32 >= offset, total + other, total)
```

---

### `tla.arch.shuffle_sync_down`

**源码：** [`catlass.core_api.arch_shuffle_sync_down`](../../../../catlass/core_api.py)

功能说明：

返回比当前 lane 高 `delta` 个位置的 lane 所持有的 `value`，类型与 `value` 相同。

源 lane 为 `laneid + delta`。源 lane 越过组末尾的线程保留自己的值。把 `delta`
从 16 逐次减半到 1，即可在 lane 0 得到整个 warp 的归约结果。

函数原型：

```python
tla.arch.shuffle_sync_down(value: Any, delta: Any, width: int = 32) -> Any
```

参数说明：

- `value`：要发布给其他 lane 的值。支持 `Int8`/`Int16`/`Int32`/`Int64` 及其
  无符号形式，以及 `Float16`、`Float32`、`BFloat16`；结果类型与 `value` 相同。
  不支持 `Bool`：它是 `i1`，没有可供其扩位的 1 bit shuffle。
- `delta`：`Int32`，向上跨越的 lane 数，取 `[0, 32)`。源 lane 越过本组末尾是允许的
  用法，该 lane 保留自己的值。可以是运行时值；常量超出 `[0, 32)` 时在编译期
  报错，运行时值由调用方自行保证，硬件只取其低 5 bit，不作诊断，因此运行时
  `delta` 为 33 时读到的是距离为 1 的相邻 lane。
- `width`：Python `int`，取 `[2, 32]` 内的 2 的幂。可选，默认 `32`
  （整个 warp）。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。
- warp 内参与交换的每个线程都必须执行到该指令。被分支挡住的线程不提供自己的
  值，从非活跃 lane 读取的结果未定义。
- `delta` 必须取 `[0, 32)`。常量超出该范围时在编译期报错；运行时值由调用方
  自行保证。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    total = my_value
    for offset in (16, 8, 4, 2, 1):
        total = total + tla.arch.shuffle_sync_down(total, offset)
    # 此时每个 warp 的 lane 0 持有该 warp 的和
```

---

### `tla.arch.shuffle_sync_bfly`

**源码：** [`catlass.core_api.arch_shuffle_sync_bfly`](../../../../catlass/core_api.py)

功能说明：

返回 lane id 为当前 lane 异或 `lane_mask` 的那个 lane 所持有的 `value`，类型与
`value` 相同。

源 lane 为 `laneid ^ lane_mask`，即蝶形交换。与 `down` 形式不同，它让每个 lane
都得到结果，因此据此构建的归约无需再做一次广播。

函数原型：

```python
tla.arch.shuffle_sync_bfly(value: Any, lane_mask: Any, width: int = 32) -> Any
```

参数说明：

- `value`：要发布给其他 lane 的值。支持 `Int8`/`Int16`/`Int32`/`Int64` 及其
  无符号形式，以及 `Float16`、`Float32`、`BFloat16`；结果类型与 `value` 相同。
  不支持 `Bool`：它是 `i1`，没有可供其扩位的 1 bit shuffle。
- `lane_mask`：`Int32`，要在 lane id 上翻转的比特，取 `[0, 32)`。分组边界只在一侧
  校验，因此掩码大于 `width` 是允许的用法，两个方向的行为并不相同：源 lane 落到
  本组末尾之后时，该 lane 保留自己的值；源 lane 落入编号更小的分组时，则读取该
  lane 的值。所以要把蝶形交换限制在组内，需取 `lane_mask < width`，这是调用方的
  选择，而非被拒绝的用法。可以是运行时值；常量超出 `[0, 32)` 时在编译期报错，
  运行时值由调用方自行保证，硬件只取其低 5 bit，不作诊断。
- `width`：Python `int`，取 `[2, 32]` 内的 2 的幂。可选，默认 `32`
  （整个 warp）。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 仅可在 `tla.vec.func(mode="simt")` 内使用。
- warp 内参与交换的每个线程都必须执行到该指令。被分支挡住的线程不提供自己的
  值，从非活跃 lane 读取的结果未定义。
- `lane_mask` 必须取 `[0, 32)`。常量超出该范围时在编译期报错；运行时值由调用方
  自行保证。

调用示例：

```python
with tla.vec.func(mode="simt", thread_block_dim=256):
    total = my_value
    for mask in (16, 8, 4, 2, 1):
        total = total + tla.arch.shuffle_sync_bfly(total, mask)
    # 此时 warp 内每个 lane 都持有该 warp 的和
```

## 系统周期计数器

### `tla.arch.get_system_cycle`

**源码：** [`catlass.core_api.arch_get_system_cycle`](../../../../catlass/core_api.py)

功能说明：

读取当前核的系统周期计数器，返回保留 64 位位模式的 `Int64`。

函数原型：

```python
tla.arch.get_system_cycle() -> Int64
```

参数说明：

- 无。

约束说明：

- 仅可在 Kernel 的标量 `tla.cube()` 或 `tla.vector()` 区域中调用。
- 读取不会插入同步。比较同一个物理核的两次读取时，差值按 2 的 64 次方取模。
- 差值单位为目标设备的系统计数器刻度。

调用示例：

```python
with tla.vector():
    before = tla.arch.get_system_cycle()
    after = tla.arch.get_system_cycle()
    ticks = after - before
```

---

### `tla.arch.get_program_counter`

**源码：** [`catlass.core_api.arch_get_program_counter`](../../../../catlass/core_api.py)

功能说明：

读取当前执行核的标量程序计数器（`Int64`，低 48 位有效，高 16 位恒为 0）。

PC 是生成代码中实际执行的读取指令的地址。编译器可能让源码中的多个调用共用同一条读取指令，因此循环内和循环结束后的采样可能返回相同的 PC。地址不保证按执行顺序递增。

函数原型：

```python
tla.arch.get_program_counter() -> Int64
```

参数说明：

- 无。

返回值：

- `Int64`：低 48 位有效、高 16 位为 0 的程序计数器位模式。

约束说明：

- 必须在 `@tla.kernel` 装饰的核函数内部调用。
- 在 `tla.cube()`、`tla.vector()` 或核函数顶层（AIV、AIC 及 MIX 核函数）标量代码中均合法。
- Host 侧与 `tla.vec.func`（包括 `mode="simd"` 与 `mode="simt"`）内不可用：SIMD 向量函数运行在向量单元定序器上，不支持标量 PC 读取指令，且若外提到调用方会读到外层地址而非向量函数内的采样点。
- Ascend 950（架构 3510）。

调用示例：

```python
with tla.vector():
    pc_start = tla.arch.get_program_counter()
    ...
    pc_end = tla.arch.get_program_counter()
    pc_out_gm[0] = pc_start
    pc_out_gm[1] = pc_end
```
