---
nav_order: 5
---

# CATLASS Python API 速查

本页按客户任务组织常用 API，不是完整接口清单。完整签名与约束见
[程序生命周期参考](runtime/index.md) 与 [语言参考](language/index.md)。

上下文标记：**Host** 表示在 `@tla.kernel` 外执行的 Python 脚本；**Kernel** 表示
`@tla.kernel` 函数体；**Cube** / **Vector** 分别指 `tla.cube()` / `tla.vector()`
区域；**SIMD** / **SIMT** 指 `tla.vec.func` 的对应模式。

## 1. 开始使用

| 入口 | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [快速开始](../quick_start.md) | 安装软件包并运行第一个 kernel。 | Host；先确认产品、CANN 与 Python 版本要求。 |
| [语法约束](../kernel_development/core_concepts/syntax_guide.md) | 区分编译期值与展开、运行时值与控制流。 | Kernel 与 `@tla.jit` helper 只支持文档列出的 Python 写法。 |
| [Layout](../kernel_development/core_concepts/layout.md) | 理解静态 / 动态 layout、逻辑尺寸与物理存放。 | Host 侧 layout 元数据参与编译；Kernel 读取生成的 layout。 |
| [编译与启动](../kernel_development/core_concepts/compile_and_launch.md) | 按编译后启动的流程使用 kernel。 | Host；编译使用类型样本，启动使用绑定真实 NPU 缓冲的 tensor。 |

## 2. Host 生命周期

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`@tla.kernel`](runtime/kernel_entry.md#tlakernel) | 声明 kernel 入口并得到 `TlaJitFunction`。 | Host 装饰器；函数体不在 Host 执行，且禁止直接调用。启动前须编译。 |
| [`@tla.jit`](runtime/kernel_entry.md#tlajit) | 声明 kernel lowering 期间内联的 device helper。 | 在 Host 声明；无独立 `compile` / `dump_mlir`，helper 之间不可递归调用。 |
| [`@tla.extern`](runtime/kernel_entry.md#tlaextern) | 声明由内联源码实现的 Ascend C ABI 入口。 | Host 声明；调用位于单个 Cube 或 Vector 区域，可在 SIMD VF 内调用。SIMT VF 不支持 extern 调用。 |
| [`tla.compile`](runtime/compile_launch.md#tlacompile) | 从类型样本编译 kernel，返回 `JitCompiledFunction`。 | Host；类型样本不必绑定 NPU 缓冲。`block_num` / `stream` 等启动参数写在编译结果上。 |
| [`tla.JitCompiledFunction.__call__`](runtime/compile_launch.md#tlajitcompiledfunction__call__) | 启动已编译 kernel，并复用 executor 与二进制。 | Host；tensor 实参须为已绑定的 NPU 缓冲，`make_fake_tensor` 结果不能启动。 |
| [`tla.from_dlpack`](runtime/host_tensor.md#tlafrom_dlpack) | 零拷贝绑定 DLPack tensor 为 TLA Host tensor。 | 所有输入均须显式指定 `layout_tag`，包括四维预打包 NZ 视图。NPU 缓冲可用于启动，CPU 缓冲仅提供编译元数据。 |
| [`tla.make_tensor`](runtime/host_tensor.md#tlamake_tensor) | Host 双模式：由 `tla.make_ptr` + `tla.make_layout` 绑定缓冲。 | Host 路径跳过 DLPack；Kernel 内仍发 IR。 |
| [`tla.make_fake_tensor`](runtime/host_tensor.md#tlamake_fake_tensor) | 创建仅含元数据的编译样本。 | Host；无设备缓冲，不能启动。shape 输入是 Python 整数树，不是 Kernel layout 值。 |

## 3. Tensor、Layout 与 Pointer

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla.make_shape`](language/layout_tensor.md#tlamake_shape) | 构造逻辑或嵌套物理 shape。 | Kernel / Host 同类型；`zN` 等使用显式嵌套物理 shape。 |
| [`tla.make_coord`](language/layout_tensor.md#tlamake_coord) | 构造 coord 树。 | Kernel / Host 同类型；坐标语义由消费接口决定。 |
| [`tla.make_stride`](language/layout_tensor.md#tlamake_stride) | 构造 stride 树。 | Kernel / Host 同类型；嵌套与数值须匹配 shape 与 layout tag。 |
| [`tla.make_layout`](language/layout_tensor.md#tlamake_layout) | 组合 shape、stride、逻辑 origin 与 layout tag。 | Kernel / Host 同类型；Host 用 `make_shape` / `make_stride`。 |
| [`tla.make_layout_with_tag`](language/layout_tensor.md#tlamake_layout_with_tag) | 按元素类型与 layout tag 重映射二维矩阵或三维批量矩阵的扁平逻辑形状。 | Kernel。配合 `make_tensor` 使用，支持片上存储或存放预打包 `zN`、`nZ` 数据的 GM 缓冲区。 |
| [`tla.tile_view`](language/layout_tensor.md#tlatile_view) | 不拷贝源缓冲创建 tile 视图。 | Kernel；坐标使用 tile 粒度。 |
| [`tla.get_tile`](language/layout_tensor.md#tlaget_tile) | 取出与源张量共享缓冲区的二维或三维子 tile。 | Kernel。传入扁平的元素偏移和形状。裁剪只缩短尺寸，越界偏移保持原值。 |
| [`tla.make_tensor`](language/layout_tensor.md#tlamake_tensor) | 组合 pointer、layout 与可选 coord。 | Kernel；pointer dtype 与地址空间须匹配，可运行 kernel 须有底层存储。 |
| [`tla.make_tensor_like`](language/layout_tensor.md#tlamake_tensor_like) | 在另一 pointer 上复用参考 tile 元数据，可改 layout tag。 | Kernel；目标 pointer 指向片上。 |
| [`tla.make_ptr`](language/layout_tensor.md#tlamake_ptr) | 从地址构造带类型的 pointer。 | Kernel / Host 同类型；Host 接受 Python int 地址。 |
| [`tla.recast_ptr`](language/layout_tensor.md#tlarecast_ptr) | 重解释 pointer 的元素类型。 | Kernel；地址与 swizzle 保持不变。 |

## 4. 数据搬运与矩阵计算

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla.copy`](language/data_movement/index.md#tlacopy) | 在支持的全局与片上通路间拷贝 tile。 | Kernel / Cube 或 Vector；受通路、layout、dtype、对齐与 origin shape 约束，SIMT 内不可用。 |
| [`tla.Tensor.load`](language/data_movement/index.md#tlatensorload) | 将 UB tile 加载为 vector 或 mask SSA。 | Kernel / Vector / SIMD；须在 `tla.vec.func` 内，源为 UB tile。 |
| [`tla.Tensor.store`](language/data_movement/index.md#tlatensorstore) | 将 vector 或 mask SSA 存入 UB tile。 | Kernel / Vector / SIMD；须在 `tla.vec.func` 内，目标为 UB tile。 |
| [`tla.Tensor.fill`](language/data_movement/l1_fill.md) | 用数值常量填充 L1 tile。 | Kernel / Cube；16/32 位操作数和 FP4/FP8 使用 `zN`/`nZ`；E8M0 使用 `zZMxScale`/`nNMxScale`，要求能精确表示的正二次幂。 |
| [`tla.Tensor.__getitem__`](language/data_movement/scalar_get.md) | 读取一个元素为标量。 | Kernel；GM、UB 或 rmem，`RowMajor`、`ColumnMajor` 或 `VectorLayout`。GM 与 UB 的逻辑秩为 1 或 2，rmem 的下标个数与逻辑维一致。UB 访问须在 Vector 内；SIMT 使用逐线程元素访问。 |
| [`tla.Tensor.__setitem__`](language/data_movement/scalar_set.md) | 写入一个标量元素。 | Kernel；tensor 限制同元素读取。`Numeric` 值须与 tensor 元素类型完全一致。 |
| [`tla.mmad`](language/matrix.md#tlammad) | 矩阵 tile 乘法累加。 | Kernel / Cube；累加器与操作数须为匹配的 L0 tile，dtype 组合受限。 |
| [`tla.mmad_mx`](language/matrix.md#tlammad_mx) | 微缩放矩阵 tile 乘法累加。 | Kernel / Cube；匹配 L0 tile、fp32 累加器，两个操作数均由 `tla.copy(..., scale=...)` 加载。 |

## 5. SIMD 与 SIMT 向量计算

两种模式都在 `tla.vector()` 内的 `tla.vec.func` 中执行：

- **SIMD** 作用于整向量寄存器与 mask。数据先搬到 UB，再使用 `Tensor.load` /
  `Tensor.store`，适合规则稠密向量计算。
- **SIMT** 以标量算术与元素访问表达单线程程序。使用 `thread_block_dim`，
  允许捕获标量运行期值，以及通过 `t.ptr` / `t.ptr_with_coord` 读取的 tensor
  指针；区域内不允许寄存器向量、mask 操作、
  `Tensor.load` / `Tensor.store` 或 `tla.copy`。

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla.vec.func`](language/scopes.md#tlavecfunc) | 选择 `simd` 或 `simt` 向量执行模式。 | Kernel / Vector；SIMT 需 `thread_block_dim`，每 block 至多 2048 线程；SIMD 拒绝该参数。 |
| [`tla.Tensor.ptr`](language/simt.md#指针访问)、[`tla.Tensor.ptr_with_coord`](language/simt.md#指针访问) | 读取 tensor 的原始存储基址或视图起始地址。 | Kernel / Vector；`ptr_with_coord` 要求线性布局且逻辑秩为 1 或 2；二者都支持元素偏移运算。 |
| [`tla.create_mask`](language/simd/mask.md#tlacreate_mask)、[`tla.update_mask`](language/simd/mask.md#tlaupdate_mask) | 创建固定模式或尾部 mask。 | Kernel / Vector / SIMD；SIMT 无寄存器向量 mask。 |
| [`tla.arch.inplace_mul_add`](language/simd/arithmetic.md#tlaarchinplace_mul_add) | 融合计算 `dst * multiplier + addend`。 | SIMD 寄存器；未选中的结果 lane 为零。 |
| [`tla.add`](language/simd/arithmetic.md#tlaadd)、[`tla.sub`](language/simd/arithmetic.md#tlasub)、[`tla.mul`](language/simd/arithmetic.md#tlamul)、[`tla.div`](language/simd/arithmetic.md#tladiv) | 逐元素算术。 | Kernel / Vector；SIMD 使用 `VectorSSA`，SIMT 使用逐线程 `Numeric` 标量；mask 只作用于向量形态。 |
| [`tla.arch.axpy`](language/simd/arithmetic.md#tlaarchaxpy)、[`tla.arch.sub_abs`](language/simd/arithmetic.md#tlaarchsub_abs)、[`tla.arch.muls_cast`](language/simd/arithmetic.md#tlaarchmuls_cast) | 计算标量乘加、差值绝对值或乘后转 FP16。 | Kernel / Vector / SIMD。 |
| [`tla.arch.mul_inplace_add`](language/simd/arithmetic.md#tlaarchmul_inplace_add) | 计算 `accumulator + lhs * rhs`。 | SIMD 寄存器。未选中的结果 lane 为零。 |
| [`tla.max`](language/simd/arithmetic.md#tlamax)、[`tla.min`](language/simd/arithmetic.md#tlamin) | 逐元素最大值或最小值。 | Kernel / Vector；SIMD 向量与 SIMT 标量形态各有 dtype 规则。 |
| [`tla.math.log2`](language/simd/arithmetic.md#tlamathlog2)（兼容别名 [`tla.log2`](language/simd/arithmetic.md#tlamathlog2)）、[`tla.math.log10`](language/simd/arithmetic.md#tlamathlog10)（兼容别名 [`tla.log10`](language/simd/arithmetic.md#tlamathlog10)） | 分别计算以 2 和 10 为底的对数。 | SIMD 支持 f16/f32 向量，`mask` 和 `mode` 可选。SIMT 支持 f16/bf16/f32 标量，不接受掩码，仅支持默认模式。 |
| [`tla.exp`](language/simd/arithmetic.md#tlaexp)、[`tla.log`](language/simd/arithmetic.md#tlalog)、[`tla.sqrt`](language/simd/arithmetic.md#tlasqrt)、[`tla.math.floor`](language/simd/arithmetic.md#tlamathfloor)（同一函数：[`tla.floor`](language/simd/arithmetic.md#tlamathfloor)）、[`tla.math.trunc`](language/simd/arithmetic.md#tlamathtrunc)（同一函数：[`tla.trunc`](language/simd/arithmetic.md#tlamathtrunc)）、[`tla.math.roundeven`](language/simd/arithmetic.md#tlamathroundeven)（同一函数：[`tla.roundeven`](language/simd/arithmetic.md#tlamathroundeven)）、[`tla.math.round`](language/simd/arithmetic.md#tlamathround)（同一函数：[`tla.round`](language/simd/arithmetic.md#tlamathround)）、[`tla.abs`](language/simd/arithmetic.md#tlaabs) | 一元数学运算。 | Kernel / Vector；SIMD 使用向量，SIMT 使用标量。标量 `exp` / `log` / `floor` / `trunc` / `roundeven` / `round` 仅支持在 `tla.vec.func(mode="simt")` 内调用；`tla.math.floor` 与 `tla.floor` 指向同一个函数对象，`tla.math.trunc` 与 `tla.trunc` 指向同一个函数对象，`tla.math.roundeven` 与 `tla.roundeven` 指向同一个函数对象，`tla.math.round` 与 `tla.round` 指向同一个函数对象；向量与 SIMT 标量形态均支持 f16/f32/bf16。`tla.log` 可通过 `mode=tla.params.LogAlgo.*` 选择 Flush-To-Zero（默认）或次正规数处理。 |
| [`tla.math.ceil`](language/simd/arithmetic.md#tlamathceil)、[`tla.ceil`](language/simd/arithmetic.md#tlamathceil) | 向正无穷取整并保留输入类型。`tla.ceil` 为兼容别名。 | 元素类型为 f16、bf16 或 f32 的 SIMD 向量或 SIMT 标量。仅 SIMD 支持执行掩码，未选中的 lane 置零。 |
| [`tla.math.log1p`](language/simt.md#tlamathlog1p)（同一函数：[`tla.log1p`](language/simt.md#tlamathlog1p)） | 计算逐线程标量的 `log(1 + x)`。 | Kernel / Vector / SIMT；仅支持 f32 标量，不支持 `VectorSSA` 和 `mask`。 |
| [`tla.math.rsqrt`](language/simt.md#tlamathrsqrt)（同一函数：[`tla.rsqrt`](language/simt.md#tlamathrsqrt)） | 计算逐线程标量的平方根倒数。 | Kernel / Vector，支持 SIMT 区域内的 f16、bf16、f32 标量。 |
| [`tla.math.sin`](language/simd/arithmetic.md#tlamathsin)（兼容别名 [`tla.sin`](language/simd/arithmetic.md#tlamathsin)）、[`tla.math.cos`](language/simd/arithmetic.md#tlamathcos)（兼容别名 [`tla.cos`](language/simd/arithmetic.md#tlamathcos)）、[`tla.math.tan`](language/simd/arithmetic.md#tlamathtan)（兼容别名 [`tla.tan`](language/simd/arithmetic.md#tlamathtan)） | 计算逐线程正弦、余弦或正切。 | 仅 SIMT 标量可用。`sin` 与 `cos` 接受 `Float16`、`BFloat16` 与 `Float32`；`tan` 仅接受 `Float32`。 |
| [`tla.math.erfc`](language/simt.md#tlamatherfc)（兼容别名 [`tla.erfc`](language/simt.md#tlamatherfc)）、[`tla.math.erfinv`](language/simt.md#tlamatherfinv)（兼容别名 [`tla.erfinv`](language/simt.md#tlamatherfinv)）、[`tla.math.expm1`](language/simt.md#tlamathexpm1)（兼容别名 [`tla.expm1`](language/simt.md#tlamathexpm1)） | 分别逐线程计算互补误差函数、逆误差函数或 `e**x - 1`。 | 仅用于 SIMT 标量。输入和返回值均为 `Float32`。 |
| [`tla.math.signbit`](language/simt.md#tlamathsignbit)（兼容别名 [`tla.signbit`](language/simt.md#tlamathsignbit)） | 检测逐线程 f32 标量的符号位。 | 仅用于 SIMT 标量。接收 `Float32`，返回 `Int32`，值为 `0` 或 `1`。 |
| [`tla.math.asin`](language/simd/arithmetic.md#tlamathasin)（兼容别名 [`tla.asin`](language/simd/arithmetic.md#tlamathasin)）、[`tla.math.acos`](language/simd/arithmetic.md#tlamathacos)（兼容别名 [`tla.acos`](language/simd/arithmetic.md#tlamathacos)）、[`tla.math.atan`](language/simd/arithmetic.md#tlamathatan)（兼容别名 [`tla.atan`](language/simd/arithmetic.md#tlamathatan)） | 计算逐线程反正弦、反余弦或反正切。 | 仅 SIMT 标量可用，仅接受 `Float32`。 |
| [`tla.math.sinh`](language/simd/arithmetic.md#tlamathsinh)（兼容别名 [`tla.sinh`](language/simd/arithmetic.md#tlamathsinh)）、[`tla.math.cosh`](language/simd/arithmetic.md#tlamathcosh)（兼容别名 [`tla.cosh`](language/simd/arithmetic.md#tlamathcosh)）、[`tla.math.tanh`](language/simd/arithmetic.md#tlamathtanh)（兼容别名 [`tla.tanh`](language/simd/arithmetic.md#tlamathtanh)） | 计算逐线程双曲正弦、双曲余弦或双曲正切。 | 仅 SIMT 标量可用；三者均仅接受 `Float32`。 |
| [`tla.arch.sub_exp`](language/simd/arithmetic.md#tlaarchsub_exp) | 使用原生 ExpSub 指令逐元素计算 `exp(fp32(lhs) - fp32(rhs))`。 | Kernel / Vector / SIMD，接收同为 FP16 或同为 FP32 的向量，返回 FP32 向量。 |
| [`tla.cmp`](language/simd/compare_select.md#tlacmp) | 比较向量元素并产生 `MaskSSA`。 | Kernel / Vector / SIMD；SIMT 使用标量比较运算符并产生 `Bool`。 |
| [`tla.math.isnan`](language/simt.md#tlamathisnan)、[`tla.math.isinf`](language/simt.md#tlamathisinf)、[`tla.math.isfinite`](language/simt.md#tlamathisfinite) | 分别判断输入是否为 NaN、无穷或有限值。每个线程返回一个 `Bool`。 | 仅支持 Kernel / Vector / SIMT。`isnan` 和 `isinf` 支持 f16、bf16 和 f32。`isfinite` 仅支持 f32。`mask` 只能省略或传入 `None`。对应别名为 `tla.isnan`、`tla.isinf` 和 `tla.isfinite`。 |
| [`tla.where`](language/simd/compare_select.md#tlawhere) | 按条件选择两个值。 | Kernel / Vector；SIMD 条件为 `MaskSSA`，SIMT 使用逐线程 `Bool`。 |
| [`tla.full`](language/simd/fill.md#tlafull)、[`tla.arange`](language/simd/fill.md#tlaarange) | 创建常量向量或 lane 索引序列。 | Kernel / Vector / SIMD；SIMT 拒绝这些寄存器向量构造接口。 |
| [`tla.scatter`](language/simd/discrete_aggregate.md#tlascatter) | 按元素索引将寄存器数据离散写入 UB。 | Kernel / Vector / SIMD；源与目标 dtype 一致，使用原生无符号索引，目标基地址须 32 字节对齐；b8 只取源偶数槽。 |
| [`tla.VectorSSA.reduce`](language/simd/discrete_aggregate.md#tlavectorssareduce) | 在 mask 下归约为单 lane。 | Kernel / Vector / SIMD；必须提供 mask，可用 `full` 广播该结果。 |
| [`tla.VectorSSA.to`](language/simd/type_conversion.md#tlavectorssato) | 转换寄存器向量元素类型。 | Kernel / Vector / SIMD；支持类型见完整条目。 |
| [`tla.Numeric.to`](language/values_types.md#tlanumericto) | 转换标量元素类型。 | Kernel；SIMT 中生成逐线程转换。寄存器向量 `tla.cast` 没有逐线程等价接口。 |
| [`tla.ceil_div`](language/values_types.md#tlaceil_div) | 将非负整数相除并向上取整。 | 支持宿主端常量或 kernel 标量。除数为 0 时返回 0。 |

## 6. 同步、资源与调试

### 同步

不确定什么时候需要同步、该选 flag 还是 mutex 时，先看
[同步使用指南](../kernel_development/core_concepts/sync.md)。

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla.flag`](language/sync.md#tlaflag)、[`tla.set_flag`](language/sync.md#tlaset_flag)、[`tla.wait_flag`](language/sync.md#tlawait_flag) | 在核内生产者与消费者流水间同步。 | Kernel / Cube 或 Vector；set 与 wait 须成对作用于同一 flag。 |
| [`tla.cross_flag`](language/sync.md#tlacross_flag)、[`tla.cross_core_set_flag`](language/sync.md#tlacross_core_set_flag)、[`tla.cross_core_wait_flag`](language/sync.md#tlacross_core_wait_flag) | 跨核同步。 | Kernel / Cube 或 Vector；set 与 wait 须指定 pipe；mode 4 要求编译期 `aiv_id` 为 0 或 1（C1V1 仅 0）；mode 0/1/2 须省略 `aiv_id`。 |
| [`tla.pipe_barrier`](language/sync.md#tlapipe_barrier) | 在硬件流水上插入 barrier。 | Kernel / Cube 或 Vector；SIMT 内不可用。 |
| [`tla.nop`](language/sync.md#tlanop) | 在 2 个 `PIPE_ALL` 屏障之间插入编译期确定数量的标量 NOP。 | Kernel / Cube 或 Vector；不在 `tla.vec.func` 内；`count` 须为编译期 Python `int`；非正数不生成操作。 |
| [`tla.sync_all_aiv`](language/sync.md#tlasync_all_aiv) | 同步全部 AIV。 | Kernel / Vector；须在 `tla.vector()` 内；pipe 仅支持 MTE2 / MTE3 / ALL。 |
| [`tla.sync_all`](language/sync.md#tlasync_all) | 同步 MIX kernel 的 AIC 与全部 AIV。 | Kernel / Cube 或 Vector；仅 MIX kernel（声明 `core_ratio`）；cube 与 vector 两侧各写一条并配对。 |
| [`tla.mutex`](language/sync.md#tlamutex)、[`tla.mutex_guard`](language/sync.md#tlamutex_guard)、[`tla.mutex_lock`](language/sync.md#tlamutex_lock)、[`tla.mutex_unlock`](language/sync.md#tlamutex_unlock) | 以显式加锁或作用域 guard 保护命名资源。 | Kernel / Cube 或 Vector；guard 块须产生 `copy` 或 `mmad`，且不得显式加锁或解锁。 |
| [`tla.local_mem_bar`](language/sync.md#tlalocal_mem_bar) | 在本地存储类型之间排序访问。 | Kernel / Vector / SIMD；须在 `tla.vec.func` 内并使用受支持的 `MemType` 组合；SIMT 不可用。 |
| [`tla.data_sync_barrier`](language/sync.md#tladata_sync_barrier) | 等待指定存储域（GM / UB）此前发出的访存完成。 | Kernel / Cube 或 Vector；不得在 `tla.vec.func` 内；`tla.cube()` 内拒绝 `UB`；只覆盖 GM 与 UB，不含 L1/L0 Buffer。跨核可见性适用于绕过 D-cache 的 GM 访问，如 `tla.arch.store_bypass_dcache` 和 `tla.arch.load_bypass_dcache`。 |
| [`tla.arch.sync_threads`](language/system.md#tlaarchsync_threads) | 同步一个 SIMT block 内的线程。 | Kernel / Vector / SIMT；所有线程都须到达 barrier；它不是跨核或 pipe barrier。 |

### 资源与调试

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla.allocate`](language/resources.md#tlaallocate) | 分配片上 scratch 并返回带类型 pointer。 | Kernel；仅支持静态 shape 与片上地址空间。SIMT 若通过 `tensor[i]` 访问 scratch，须在区域外完成分配并建好视图。 |
| [`tla.arch.block_idx`](language/system.md#tlaarchblock_idx)、[`tla.arch.block_num`](language/system.md#tlaarchblock_num) | 读取启动 block 索引或 block 数。 | Kernel；描述 AI Core block，不是 SIMT 线程。 |
| [`tla.arch.sub_block_num`](language/system.md#tlaarchsub_block_num) | 读取每个逻辑 AI Core 上当前核类型的配置核数。 | Kernel 标量代码，返回 `tla.Int64`。 |
| [`tla.arch.thread_idx`](language/system.md#tlaarchthread_idx)、[`tla.arch.thread_block_dim`](language/system.md#tlaarchthread_block_dim) | 读取 SIMT 线程坐标或线程 block 尺寸。 | Kernel / Vector / SIMT。 |
| [`tla.arch.get_capacity_in_bytes`](language/system.md#tlaarchget_capacity_in_bytes) | 查询编译目标的片上存储容量。 | Host 或 Kernel；作为编译期常量折叠。仅限片上地址空间；UB 可用量仍受编译器预留影响。 |
| [`tla.arch.get_vec_len_in_bytes`](language/system.md#tlaarchget_vec_len_in_bytes) | 以字节为单位返回向量寄存器长度。 | Ascend 950（3510）。在宿主端或 kernel 追踪时返回 Python `int`。 |
| [`tla.arch.get_datablock_size_in_bytes`](language/system.md#tlaarchget_datablock_size_in_bytes) | 以字节为单位返回一个 DataBlock 的大小。 | Ascend 950（3510）。在宿主端或 kernel 追踪时返回 Python `int`。 |
| [`tla.arch.get_dyn_ub`](language/system.md#tlaarchget_dyn_ub) | 获取启动时指定大小的动态 UB pointer。 | Kernel；每 kernel 至多一个区域。启动传 `ub=` 指定字节数；kernel 内尺寸不做边界检查。 |
| [`tla.arch.clear_ar`](language/system.md#tlaarchclear_ar)、[`tla.arch.get_ar`](language/system.md#tlaarchget_ar) | 清零 AR 或读取矢量压缩记录的字节数。 | Kernel / Vector，仅 AIV。清零写在 `tla.vec.func(mode="simd")` 内或直接写在 `tla.vector()` 内；读取写在 `tla.vec.func` 外、产生计数的序列完成之后。 |
| [`tla.TlaJitFunction.dump_mlir`](runtime/compile_launch.md#tlatlajitfunctiondump_mlir) | 返回前端 TLA IR，不构建或启动二进制。 | Host；类型样本规则与编译相同。 |
| [`tla.print`](language/debug.md#tlaprint) | 打印标量、格式化字符串或 Tensor／寄存器前缀。 | Kernel / Cube 或 Vector，包括 `vec.func`。SIMD：标量／寄存器／UB；SIMT：标量／GM／UB。dtype、长度和同步规则见 API 说明。 |
| [`tla.trap`](language/debug.md#tlatrap) | 以 trap 异常终止 AI Core，使 kernel 启动失败。 | Kernel / kernel 函数体本身、Cube 或 Vector 内的标量代码；`vec.func` 内不支持。无条件、不返回；输出未定义，stream／context 不可恢复，应退出进程。 |

## 7. `tla_dist` 分布式通信

`tla_dist` 是 CATLASS Python 的分布式通信入口。本节按五个主题分类，详细签名和约束见语言参考中的 [原子与信号](language/distribution/amo.md)、[集合同步](language/distribution/collective.md)、[PE 查询与完成等待](language/distribution/direct.md)、[对称内存视图](language/distribution/mem.md) 和 [单边远程内存访问](language/distribution/rma.md)。

### 原子与信号

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla_dist.signal_op`](language/distribution/amo.md#tla_dist.signal_op) | 向指定 PE 的单元素信号字执行 SET 或 ADD。 | Kernel / Vector；信号字位于对称 GM，ADD 受硬件原子能力和数据类型约束。 |
| [`tla_dist.signal_wait`](language/distribution/amo.md#tla_dist.signal_wait) | 读取本地信号字并阻塞等待比较条件成立，返回观察到的值。 | Kernel / Vector；等待对象是本地 GM 信号字。 |
| [`tla_dist.wait_op`](language/distribution/amo.md#tla_dist.wait_op) | 按显式比较条件读取本地信号字并阻塞等待。 | Kernel / Vector；只能在 `tla.vector()` 的标量区域调用。 |
| [`tla_dist.wait`](language/distribution/amo.md#tla_dist.wait) | 等待本地信号字离开指定值。 | Kernel / Vector；只能在 `tla.vector()` 的标量区域调用。 |
| [`tla_dist.params.SignalParams`](language/distribution/amo.md#signalparams) | 描述信号操作使用的 UB 工作区和事件号。 | 由 `signal_op` 使用，资源需在同一 AIV 的调用间保持不重叠。 |

### 集合同步

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla_dist.sync`](language/distribution/collective.md#tla_dist.sync)、[`tla_dist.sync_all`](language/distribution/collective.md#tla_dist.sync_all) | 等待 team 内或全部 PE 到达同步点。 | Kernel / Vector；只同步到达，不排空未完成传输。 |
| [`tla_dist.barrier`](language/distribution/collective.md#tla_dist.barrier)、[`tla_dist.barrier_all`](language/distribution/collective.md#tla_dist.barrier_all) | 排空指定传输后，再等待 team 或全部 PE 到达。 | Kernel / Vector；`auto` 或 `rdma` 需要 UB 工作区和事件号，MTE 使用 `sync`。 |
| [`tla_dist.params.SyncParams`](language/distribution/collective.md#syncparams) | 指定 collective 使用的 transport、UB 工作区和事件号。 | `mte` 可省略资源，`auto`/`rdma` 需要显式资源。 |

### PE 查询与完成等待

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla_dist.my_pe`](language/distribution/direct.md#tla_dist.my_pe)、[`tla_dist.n_pes`](language/distribution/direct.md#tla_dist.n_pes)、[`tla_dist.team_my_pe`](language/distribution/direct.md#tla_dist.team_my_pe)、[`tla_dist.team_n_pes`](language/distribution/direct.md#tla_dist.team_n_pes) | 查询 WORLD 或 team 中的 PE rank 和数量。 | Kernel / Vector 或 `tla.vec.func(mode="simt")` 区域，返回 device 侧整数。 |
| [`tla_dist.has_credit`](language/distribution/direct.md#tla_dist.has_credit) | 查询 UDMA 队列是否至少剩余指定数量的 WQE block。 | Kernel / Vector 或 `tla.vec.func(mode="simt")` 区域；只适用于 UDMA 参数。 |
| [`tla_dist.quiet`](language/distribution/direct.md#tla_dist.quiet)、[`tla_dist.quiet_warp`](language/distribution/direct.md#tla_dist.quiet_warp)、[`tla_dist.quiet_block`](language/distribution/direct.md#tla_dist.quiet_block) | 等待已提交的远程搬运达到对应完成点。 | Kernel / Vector 或 SIMT；参数和调用范围必须匹配通信接口。 |

### 对称内存视图

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla_dist.get_peer_tensor`](language/distribution/mem.md#tla_dist.get_peer_tensor) | 获取指定 PE 上对称 GM 的借用视图。 | Kernel / Vector；只做地址转换，不搬运和同步，不能再次传给带 `pe` 的通信接口。 |

### 单边远程内存访问

| API | 用途 | 上下文或关键约束 |
| --- | --- | --- |
| [`tla_dist.p`](language/distribution/rma.md#tla_dist.p)、[`tla_dist.g`](language/distribution/rma.md#tla_dist.g) | 对远端对称内存执行标量写入或读取。 | Kernel / Vector 或 `tla.vec.func(mode="simt")` 区域；地址必须属于 SHMEM 对称内存。 |
| [`tla_dist.put`](language/distribution/rma.md#tla_dist.put)、[`tla_dist.get`](language/distribution/rma.md#tla_dist.get) | 提交阻塞式 tile 搬运。 | Kernel / Vector 或 SIMT；标量区域根据参数选择 MTE、UDMA 或 RDMA。 |
| [`tla_dist.put_nbi`](language/distribution/rma.md#tla_dist.put_nbi)、[`tla_dist.get_nbi`](language/distribution/rma.md#tla_dist.get_nbi) | 提交非阻塞 tile 搬运。 | Kernel / Vector 或 SIMT；UDMA/RDMA 在复用队列或数据前需要 `quiet`。 |
| [`tla_dist.put_warp`](language/distribution/rma.md#tla_dist.put_warp)、[`tla_dist.get_warp`](language/distribution/rma.md#tla_dist.get_warp)、[`tla_dist.put_block`](language/distribution/rma.md#tla_dist.put_block)、[`tla_dist.get_block`](language/distribution/rma.md#tla_dist.get_block) | 在 SIMT warp 或 block 作用域执行阻塞式 MTE 搬运。 | Kernel / Vector / SIMT；参与线程必须一致执行。 |
| [`tla_dist.put_nbi_warp`](language/distribution/rma.md#tla_dist.put_nbi_warp)、[`tla_dist.get_nbi_warp`](language/distribution/rma.md#tla_dist.get_nbi_warp)、[`tla_dist.put_nbi_block`](language/distribution/rma.md#tla_dist.put_nbi_block)、[`tla_dist.get_nbi_block`](language/distribution/rma.md#tla_dist.get_nbi_block) | 在 SIMT warp 或 block 作用域提交非阻塞 MTE 或 UDMA 搬运。 | Kernel / Vector / SIMT；参与线程必须一致执行，UDMA 需配合 `quiet_warp` 或 `quiet_block`。 |
| [`tla_dist.params.MTERemoteCopyParams`](language/distribution/rma.md#mteremotecopyparams)、[`tla_dist.params.UDMARemoteCopyParams`](language/distribution/rma.md#udmaremotecopyparams)、[`tla_dist.params.RDMARemoteCopyParams`](language/distribution/rma.md#rdmaremotecopyparams) | 描述各传输方式的工作区、事件号、QP 和提交策略。 | 参数必须与 API、调用区域和传输类型匹配。 |
