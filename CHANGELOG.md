# CHANGELOG

## CATLASS 2.X

### CATLASS 2.4.0

#### CATLASS Python

- 关键特性
  - **通算融合**：原生集成分布式通信模块 `catlass.tla_dist`，与 CATLASS Python 共享编译器与构建体系，支持在同一 Kernel 内表达计算与通信融合。
    - **按需构建与统一编译**：新增 `--enable-dist` 分布式构建选项（默认关闭），由 `tla.compile()` 自动检测通信算子、注入通信 Pass 并构建和缓存设备侧 SHMEM Bitcode。
    - **分布式通信接口**：在 `catlass.tla_dist` 中新增分布式通信接口，覆盖 PE 与 Team 查询、标量读写与条件等待、`MTE`/`UDMA`/`RDMA` 分块异步读写（`get_nbi` / `put_nbi`）、SIMT 线程/Warp/Block 级协作搬运、`UDMA` 批量提交与 ordering/fence，以及远端对称内存视图 `tla_dist.get_peer_tensor`。
    - **同步与资源冲突保护**：编译器自动记录通信操作占用的流水事件号，并在后续事件分配时避让冲突；根据执行模式与通信方式校验 UB 工作区及事件号参数；含通信算子的 Kernel 禁止与 `auto_sync="v0"` 同时使用。
  - **SIMD**：
    - 新增双 VL（`tla.arch.VLx2`）支持，全面扩展 `Int64` 与 `UInt64` 寄存器搬运和矢量计算，覆盖对齐与非对齐 Load/Store、`tla.gather` / `tla.scatter` 索引、算术、复合计算、归约、填充、索引、比较选择、重排、逻辑移位与压缩展开，以及单 VL `Int32`、`Float32` 与双 VL `Int64` 之间的双向类型转换，支持的方向和参数组合见 [API 表](https://gitcode.com/cann/catlass/blob/v2.4.0/python/tla_dsl/docs/zh/api/language/simd/type_conversion.md)。
    - 新增 `ComplexFloat16` 与 `ComplexFloat32` 复数类型，支持多路径 `tla.copy` 数据搬运、单/双 VL 对齐与非对齐寄存器 Load/Store，以及复数逐元素算术与求模。
    - 为六类 `LoadParams` / `StoreParams` 新增可选 `addr_mode` 参数，支持 SIMD 线性 UB 视图的仿射字节寻址；扩展 `tla.gather` 按块离散读取，新增向量对数与取整计算；`tla.copy` 新增 `zNSmallC0` / `nZSmallC0` 布局、无 scale FP4 搬运、L1 到 UB 与 BiasTable 搬运，以及 L0C 到 GM 的 `zN` 写回与 L0C 到 UB 的 `NZ` 写回。
    - 支持 C1V2 MIX Kernel 内的 AIC 与 AIV 间 SSBuf 标量通信；`PIPE_S` 标量区域新增 GM 原子操作 `tla.arch.atomic_cas`、`atomic_max` 与 `atomic_min`。
  - **SIMT**：新增逐线程原子操作（`tla.arch.atomic_cas`、`atomic_sub`、`atomic_max`、`atomic_exch` 与 `atomic_or`）以及三角与反三角、双曲、指数对数、取整、乘加取余和浮点判定等常用数学函数；`tla.range` 新增 `unroll` 与 `unroll_full` 循环展开提示。
  - **框架能力**：进程内集成 `hivmc` 设备编译（直接将 `lowered.mlir` 编译为 `kernel.o`），移除对外部 `hivmc-a5` 子进程的依赖；新增私有寄存器数组 `tla.make_rmem_tensor`。
- 更多样例（Ascend 950 Python 样例新增与增强）
  - [TorchNPU NPUGraph（ACLGraph）图模式示例](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/dsl_tutorials/npu_graph/README.md)：演示将多算子依赖链捕获为固定形状图并复用回放。
  - [Block Sparse Attention](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/tla/kernel/attention/block_sparse_attention/README.md)：实现 `MXFP8` 块稀疏注意力推理，支持 BNSD 布局、E8M0 scale、块掩码及变长输入。
  - [Flash Attention Score Grad Batch Invariant](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_grad_batch_invariant/README.md) 与 [Log Softmax Batch Invariant](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/tla/kernel/vec/log_softmax_batch_invariant/README.md)：分别实现满足 batch 一致性的 Flash Attention 反向训练与 `log_softmax` 正反向纯 Vector 计算。
  - [Soft Sync All AIV](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py)：演示基于软件方式实现全 AIV 核同步的进阶教程样例。
  - [Mixed Quant Sparse Flash MLA](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/python/tla_dsl/tla/kernel/attention/mixed_quant_sparse_flash_mla/README.md)：扩展支持宽 M SWA 与平面窗口页面。
- 文档资料
  - 更新 CATLASS Python 中英文文档首页导读；将 [数据搬运参考](https://gitcode.com/cann/catlass/blob/v2.4.0/python/tla_dsl/docs/zh/api/language/data_movement/index.md) 拆分为入口索引页与按搬运路径划分的子页（中英文同步），并对照源码修正接口契约与构建指南。
- Bugfix&优化
  - 修复多进程并发编译同一 Kernel 时的共享缓存写冲突问题，改为先在独立临时目录编译产物，再通过文件锁与原子替换写入缓存。
  - 修复地址空间映射遗漏、`update_mask` 动态尾块剩余计数下溢、连续 UB 指针转换编译错误、标量常量转换精度异常及静态 `const_expr` 分支变量状态初始化错误。
  - 降低 Host 侧 Kernel 启动开销，优化非对齐写回长度计算、GM 标量写回地址生成及 AIV `ceil_div` 计算；修复部分 Python 样例在数据类型、形状或设备变化时的缓存误复用问题。

#### CATLASS C++

- 关键特性
  - 面向 Ascend 950 扩展 Conv（Tile / Block / Kernel）与注意力、MambaSSD（Tile / Block / Kernel / Epilogue）分层模板组件，并配套样例与 `tests/optest` PyTorch 精度用例。
  - 在 v2.3.0 基础支持之上，完善新代际平台扩展样例适配（覆盖 `48`、`60`、`71`、`80`、`82`、`83`、`84` 号样例），适配 CV 1:1 配比、L0C 到 UB 搬运、跨核同步与 MX ScaleB 地址换算。
- 更多样例
  - 新增 Ascend 950 卷积样例：[`Conv3D`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/106_ascend950_conv3d/README.md)、[`Conv3D Wgrad`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/109_ascend950_conv3d_wgrad/README.md)、[`Conv2D Wgrad`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/110_ascend950_conv2d_wgrad/README.md)、[`Conv3D Dgrad`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/111_ascend950_conv3d_dgrad/README.md) 与 [`Conv2D Dgrad`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/112_ascend950_conv2d_dgrad/README.md)，支持 FP16/BF16 输入输出、FP32 累加与 stride/padding/dilation，权重梯度计算支持 Split-K。
  - 新增 Ascend 950 注意力与 MambaSSD 样例：[`HSTU Backward`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/104_ascend950_hstu_backward/README.md)、[`FMHA Backward`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/105_ascend950_fmha_backward/README.md)、[`MLA`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/107_ascend950_mla/README.md)（支持固定配置的分页 KV 缓存解码及 FlashDecoding 归并）与 [`MambaSSD`](https://gitcode.com/cann/catlass/blob/v2.4.0/examples/108_ascend950_mamba_ssd/README.md)。
- 文档资料
  - 更新首页 README、性能评估文档与 Docker 快速开始指南；批量对齐 40+ 个 Atlas A2/A3 与 Ascend 950 样例的 `CanImplement`、Host 参数校验及中英文 README，并新增 `76_trmm`、`84_ascend950_syrk` 等既有样例的英文文档。
- Bugfix&优化
  - 修复 `BlockSchedulerAswt` 分组尾块重复调度与重复写 GM、`CopyL0CToGmSparseTla` 子视图源步长错误与 `KernelSparseMatmul` 非对齐尾块 GM 越界读写；修复 Conv3D 输出通道数非对齐时 bias 读取越界，以及 `GemvAiv` 的事件同步冲突、非对齐搬运越界与 32 位 GM 偏移溢出。
  - 修复 `TileCastFp8ToFp16Dequant` 将 FP8 E4M3FN NaN 编码误解码为有限值、`TileSwigluAndMxQuant` FP32 到 E4M3 量化溢出未饱和产生异常 NaN，以及 `TileCastInt4ToInt8` 宽 tile UB 容量越界与 int8 `ENABLE_UNIT_FLAG` 路径挂死风险。
  - 修复 `Weight4BitnZ::MakeLayout` 未对齐 TLA `C0=32`、`VectorLayout` UB 形状取整、2201 Conv2D TLA 单点尾块精度、Padding Split-K 冗余 workspace 及新代际 `CFG_NZ_UB` 编译报错；完善 `TileBroadcastInplaceByRow` 尾块与非对齐列宽支持。
  - 修复 `tile_matmul_permute`、`rescale_o_FD` 与 `basic_syrk_symmetric_tla` 的 32 位全局内存偏移溢出（改为 64 位计算）。

### CATLASS 2.3.0

#### CATLASS Python

- 关键特性
  - **矩阵计算**：面向 Ascend 950，`tla.mmad` 支持 HiFloat8 × HiFloat8、FP32 累加，并在 L0A 为一维 `VectorLayout` 时支持 GEMV。
  - **数据搬运**：按搬运路径扩展如下。
    - GM 经 L1 搬入 L0A/L0B：新增 HiFloat8 矩阵数据的搬入支持。
    - GM 与 UB 双向：新增 HiFloat8 与 `tla.Int4x2` 的双向搬运，并新增 `compact=True` 的紧凑搬运。
    - UB 搬入 L1：新增 HiFloat8 搬入支持。
    - GM 搬入 L1：`tla.copy` 支持从三维视图 `(B, M, N)` 将一组矩阵批量做布局转换搬入 L1。
    - 非对齐数据搬运：`tla.copy` 可通过 `CopyPadParams` 进行非对齐数据搬运，GM 到 L1 支持 `VectorLayout`，GM 到 UB 支持 RowMajor 与 `VectorLayout`。
    - L2 缓存：`tla.copy` 可通过 `cache_policy` 为本次搬运的 GM 端指定数据是否进入 L2 缓存，`DISABLE` 表示不进入，默认 `NORMAL` 表示进入。
    - L0C 搬出：搬出至 GM 或 UB 时新增 `f8e4m3fn` 与 `hifloat8` 输出，L0C 到 UB 另支持 `i8`/`u8`；搬出至 L1 时支持 per-tensor 与 per-channel 随路量化，目标布局为 `zN`，目标类型为 `f16`、`bf16` 或 `i8`。
    - 卷积搬运：支持二维卷积所需的 Img2Col 展开搬运能力，可按卷积几何把 L1 特征图展开搬入 L0A/L0B，支持设置填充值与沿展开矩阵的 M/K 轴重复搬入。
    - 随路原子写回：UB 到 GM 与 L0C 到 GM 新增按取最大值与取最小值写回。
  - **SIMD**：
    - **Reg 数据搬运**：
      - **LoadAlign**：新增 `DIST_BRC_B8`、`DIST_DS_B8` / `DIST_DS_B16`、`DIST_UNPACK_B8` / `DIST_UNPACK_B32`、`DIST_UNPACK4_B8`，以及双搬入的 `DIST_DINTLV_B8` / `DIST_DINTLV_B16`。
      - **StoreAlign**：新增 `DIST_PACK4_B32`、`DIST_PACK_B64` 与双搬出的 `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32`。
      - **LoadUnAlign**：新增双搬入的 `DIST_DINTLV_B8` / `DIST_DINTLV_B16` / `DIST_DINTLV_B32`。
      - **StoreUnAlign**：新增双搬出的 `DIST_INTLV_B8` / `DIST_INTLV_B16` / `DIST_INTLV_B32`。
      - **Load/Store**：扩展 `POST_MODE_UPDATE`（含双操作数），并新增 `POST_MODE_UPDATE_NBYTES` 与 `UnalignMaskStoreParams`。
      - **离散搬出**：新增接口 `tla.scatter`。
    - **Reg 矢量计算**：
      - **基础算术**：新增 `tla.relu`、`tla.prelu`、`tla.leaky_relu`，以及 `tla.addc`、`tla.mull`、`tla.subc`；`tla.log` 支持 SubNormal 计算方式。
      - **复合计算**：新增 `tla.arch.axpy`、`tla.arch.sub_abs`、`tla.arch.muls_cast`、`tla.arch.sub_exp` 和融合乘加接口 `tla.arch.mul_inplace_add`、`tla.arch.inplace_mul_add`。
      - **归约计算**：新增 `reduce` 的 `ReduceMode.PAIR_WISE` 与 `ReduceMode.INTRA_BLOCK`。
      - **数据填充**：`tla.full` 支持运行期标量广播。
      - **索引操作**：`tla.arange` 扩展支持浮点类型。
      - **比较与选择**、**数据重排**与**逻辑计算**：扩展了整数类型覆盖。
      - **数据压缩**：新增 `tla.unsqueeze`，按掩码生成压缩前缀索引；`tla.squeeze` 扩展支持 8/16/32 位整数，并支持 `record_nbytes`；`tla.pack` 扩展支持 64 位元素，`tla.unpack` 扩展支持 mask 输入以及 32 位到 64 位的位宽扩展。
    - **类型转换**：扩展 SIMD 寄存器类型转换，支持的方向和参数组合见 [API 表](https://gitcode.com/cann/catlass/blob/v2.3.0/python/tla_dsl/docs/zh/api/language/simd/type_conversion.md)。
    - **MaskReg 计算**：新增 `generate_mask`，可将寄存器中一个 DataBlock 的位序列转换为掩码。
  - **SIMT**：
    - **向量计算**：支持查询 Warp 大小与 Lane 编号、生成 Lane 掩码并查询活跃 Lane；Warp 内协作新增 `shuffle_sync` 系列寄存器数据交换、`warp_reduce_sync` 归约（求和、最大值、最小值）以及投票接口 `vote_ballot_sync`、`vote_all_sync`、`vote_any_sync`；并新增逐线程 `tla.arch.atomic_add`，其中 64 位整数原子加仅支持 GM，FP16/BF16 原子加不返回旧值。
    - **指针访问**：线程可用 `tla.Tensor.ptr` 取得底层存储的起始地址，也可用 `tla.Tensor.ptr_with_coord` 取得当前视图首个元素的地址。
  - **标量计算**：新增向上取整除法接口 `tla.ceil_div`，以及 `tla.fast_div_get_divisor`，可为固定除数预计算参数，配合 `//` 与 `%` 实现无符号整数的快速除法与取余；新增 `tla.arch.bcnt0`、`tla.arch.bcnt1`、`tla.arch.clz`、`tla.arch.sff0` 与 `tla.arch.sff1`，用于 `UInt64` 的位计数、前导零计数和位查找；同时新增绕过数据缓存的 GM 标量读取接口 `tla.arch.load_bypass_dcache` 与写入接口 `tla.arch.store_bypass_dcache`。
  - **原子操作**：在 `tla.vector()` 与 `tla.cube()` 的标量区域内新增 `tla.arch.atomic_add` 与 `tla.arch.atomic_exch`，用于对 GM 执行原子加与原子交换；这与 SIMT 中的逐线程原子加是不同的调用入口。
  - **同步控制**：新增按存储域同步的核内屏障 `tla.data_sync_barrier`；新增核间同步接口 `tla.sync_all`，同步 MIX Kernel 的全部 AIC 与 AIV，`tla.sync_all_aiv` 同步全部 AIV。
  - **缓存控制**：新增数据缓存预取接口 `tla.arch.dcache_prefetch` 与指令缓存预取接口 `tla.arch.icache_prefetch`，以及将 DCache 写回并失效的接口 `tla.arch.dcci_cacheline`、`tla.arch.dcci_cachelines`，和仅失效本核整个 DCache、不写回的接口 `tla.arch.dci`。
  - **特殊寄存器访问**：新增 CTRL 寄存器读取接口 `tla.arch.get_ctrl` 与按字段更新接口 `tla.arch.set_ctrl`；新增 AIV 上 AR 寄存器的读取 `tla.arch.get_ar` 与清零 `tla.arch.clear_ar`。
  - **工具接口**：新增 VL 与 DataBlock 字节数查询接口 `tla.arch.get_vec_len_in_bytes`、`tla.arch.get_datablock_size_in_bytes`；新增系统计数器读取接口 `tla.arch.get_system_cycle`。
  - **调试接口**：`tla.print` 支持在 `tla.vec.func` 的 SIMD 与 SIMT 区域内打印；`tla.trap` 支持在设备侧异常终止当前 Kernel 执行；新增 `tla.prof_scope` 性能采集区间。
  - **框架能力**：支持显式设置 MIX Kernel 的 CV 配比。Host 侧可用 `tla.make_tensor` 直接绑定已有设备内存与布局。Host 侧可用 `tla.from_dlpack` 接入外部框架预打包的四维 zN/nZ 张量。SIMD 向量函数内可通过 `tla.extern` 调用外部函数，并传递向量参数与返回值。
- 更多样例（新增 Ascend 950 Python 样例）
  - [Mixed Quant Sparse Flash MLA](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/mixed_quant_sparse_flash_mla/README.md)：实现混合量化稀疏 MLA 前向，在核内读取并反量化 KV，支持滑动窗口、压缩和稀疏注意力。
  - [Block Mean Attention Score](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/block_mean_attention_score/README.md)：对有效 token 计算注意力概率，输出每对 Query 块和 Key 块的平均概率，用于块级注意力评分。
  - [Flash Attention Score Batch Invariant](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_batch_invariant/README.md)：满足 batch 一致性的 Flash Attention Score 前向。
  - [Batch Invariant Mm](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/mm_batchinvariant/README.md) 与 [Batch Invariant Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/matmul_batchinvariant/README.md)：分别实现满足 batch 一致性的二维矩阵乘与带 batch 广播的矩阵乘。
  - [Fused FFN](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/fused_ffn/README.md)：在一次 Kernel 启动内完成 Up Matmul、激活与 Down Matmul 的融合 FFN，支持 SiLU、GELU 与 SwiGLU 三种激活，Down 侧按 shape 与 Tiling 自动选择 Basic、StreamK 或全载实现。
  - [Batch Invariant Reduce Mean](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/vec/reduce_mean_batch_invariant/README.md)：对 `[batch, m, n]` 输入沿指定轴求均值，batch 维不参与归约，结果满足 batch 一致性。
  - 实验性样例见 [experimental 目录](https://gitcode.com/cann/catlass/tree/v2.3.0/examples/python/tla_dsl/experimental)。
- 文档资料
  - 重构 [CATLASS Python API 参考](https://gitcode.com/cann/catlass/blob/v2.3.0/python/tla_dsl/docs/zh/api/index.md)，按“语言接口”与“程序生命周期”划分结构，分别对应计算、搬运与同步接口，以及 Kernel 入口、编译启动和 Host 张量绑定；并新增按任务和调用上下文查找接口的 [API 速查](https://gitcode.com/cann/catlass/blob/v2.3.0/python/tla_dsl/docs/zh/api/quick_reference.md)。
  - 新增[矩阵加法入门](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/dsl_tutorials/tutorial_matrix_add/README.md)、[Sort/TopK](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/dsl_tutorials/advanced_impl/sort_topk/README.md) 与[掩码结果合并](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/dsl_tutorials/advanced_impl/mask_merging/README.md)教程，以及[同步使用指南](https://gitcode.com/cann/catlass/blob/v2.3.0/python/tla_dsl/docs/zh/kernel_development/core_concepts/sync.md)（说明流水依赖、同步标志和互斥操作的使用方式）。
- Bugfix&优化
  - 统一同步管线标识的获取入口：移除 `tla.arch` 中与 `tla.pipes` 重复的管线别名，同步操作所需的管线标识统一通过 `tla.pipes` 获取，例如将 `tla.arch.MTE2` 改为 `tla.pipes.MTE2`。
  - 将 SIMD `CastParams` 的默认舍入模式调整为 `CAST_NONE`，默认饱和模式为 `UNKNOWN`；部分转换方向现在需要显式指定 `SAT` 或 `NOSAT`。
  - 在 C1V1（AIC:AIV = 1:1）下，前端拒绝 L0C 到 UB 与 L1 到 UB 通路。
  - 修复 `tla.scatter` 与非对齐 UPDATE 之间的 UB 写冲突，以及 MIX Kernel 中 `tla.histograms`、`tla.squeeze` 和选择两个 Mask 的 `tla.where` 因缺少核类型标注导致的编译失败。
  - 修复 packed FP4 搬运在起始位置、跨度或最内维有效长度无法按整字节表示时产生错误数据的问题，现对该类输入显式报错；同时为 `tla.allocate` 增加片上容量检查，并修正 L0A/L0B/L0C 的地址对齐规则。
  - 修复以 `VectorLayout` 绑定 DLPack 时丢失非单位步长、MX 搬运重复计算偏移及 per-channel 量化缺少 `l1quant` 校验的问题。
  - 修复 Int64 SIMD `tla.arange` 在设备侧编译失败的问题。
  - 优化 Host 绑定与编译开销：按张量几何信息复用 DLPack Tile 元数据，按函数对象复用 AST 改写结果，首次导入时自动构建 Bitcode 缓存并通过跨进程锁避免并发重复构建。
  - 为 Python wheel 启用安全编译选项。
  - 修复混合量化稀疏 MLA 在短窗口和拆分解码场景下的问题，并优化前向性能，为 `basic_mixed` 样例新增设备初始化前的输入形状校验。
  - 修复 Fused FFN Down 在空尾块上的计算问题，以及 StreamK 单缓冲覆盖问题。
  - 修复 [多核 Split-K 矩阵乘](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/multi_core_splitk_matmul/README.md) 及其尾块切分变体的精度问题。

#### CATLASS C++

- 关键特性
  - Epilogue Tile 层的 `CopyGm2UbTla` 支持传入 `DataCopyPadExtParams`，用于配置 GM 到 UB 的 Tile 搬运填充。
- 更多样例
  - [Ascend 950 HiFloat8 Quant Batch Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/89_ascend950_hif8_quant_batch_matmul/README.md)：以 HiFloat8 为输入、FP32 为累加类型，通过 Fixpipe 按张量（per-tensor）或按输出通道（per-channel）反量化，输出 BF16。
  - [Ascend 950 BMM Broadcast](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/88_ascend950_bmm_broadcast/README.md)：输入 A、B 各自支持沿 batch 维广播且可独立转置；Bias 支持省略、跨 batch 共享或逐 batch 指定；Kernel 按 M/N 分块调度，大 K 场景可沿 K 维拆分（Split-K）计算。
  - [Ascend 950 SYRK](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/84_ascend950_syrk/README.md)：新增异操作数批量 SYRK（BF16 输入、FP32 输出），以及单遍多项式 SYRK 与其 Split-K 实现（BF16 张量）。
  - [Ascend 950 MX Batch Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/58_ascend950_mx_batch_matmul/README.md)：在已有 FP8 MX 批量矩阵乘的基础上新增 FP4 MX 批量矩阵乘。
  - [Ascend 950 Basic Conv2D Tla](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/56_ascend950_basic_conv2d_tla/README.md)：新增面向 Ascend 950 的 Conv2D + Bias + SiLU 融合实现。
  - [Basic Conv2D](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/33_basic_conv2d/README.md)：新增面向 Atlas A2/A3系列产品的 Conv2D + Bias + SiLU 融合实现。
- 文档资料
  - 对齐批量矩阵乘、Matmul Bias、MLA、Flash Attention Infer、Split-K、StreamK、MX 和 BMM Broadcast 等样例的 README、Host 输入检查与 `CanImplement`，明确数据类型、布局、形状和对齐要求。
- Bugfix&优化
  - 修复 [Matmul Bias](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/20_matmul_bias/README.md) 搬运 Bias 时越界读取 GM 的问题，以及 [Matmul Full LoadA](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/25_matmul_full_loadA/README.md) 中因整数溢出导致 L1 容量检查失效的问题。
  - 修复[多核 Split-K 矩阵乘](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/68_ascend950_multi_core_splitk_matmul/README.md)与[尾块多核 Split-K 矩阵乘](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/69_ascend950_tail_multi_core_splitk_matmul/README.md)的精度问题并新增 `CanImplement` 输入检查；修正 [X-Attention](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/78_x_attention/README.md) 的归约掩码及异步执行时的工作区生命周期。
  - 修复 `MakeConv2dParams` 误将步长参数用作膨胀率以及卷积布局步长计算溢出的问题，并在 Conv3D Bias 中拦截可能导致除零的非法维度。
  - 新增 Group GEMM 的分组数检查、`GemmOptions` 的零维度检查、Matrix Inverse 的 UB 容量检查，以及 Sparse Matmul 的索引布局对齐检查。
  - 修复 HSTU 分行计算的布局构造错误、Flash Attention Chunk Prefill 的 CacheMode 命名冲突及 HiFloat8 解码问题；修正部分样例的构建条件与资源释放逻辑，并修复 `mstuner` 的性能数据读取校验与 Top-N 结果显示问题。
  - 修复 [Ascend 950 Weight Quant A8W4 Grouped MX Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/74_ascend950_weight_quant_a8w4_grouped_mx_matmul/README.md) 的 PyTorch 接口输出类型与原生样例不一致的问题。

### CATLASS 2.2.0

#### CATLASS Python

- 关键特性
  - **SIMD**：面向 Ascend 950 扩展 SIMD OP 及配套搬运与矩阵计算能力：补齐对齐连续、对齐非连续（DataBlock 跨步）、非对齐连续三类场景下 Load/Store 的 `PostModeUpdate` 模式，搬运完成后按步长自动更新地址；支持 Histogram 的 `FREQUENCY` 与 `ACCUMULATE` 两种模式；L0C→GM 与 L0C→UB 搬出均支持随路 ReLU（`relu_enable`）；补齐 PER_TENSOR / PER_CHANNEL 量化及配套 scale 搬入、`tla.gather` Reg→Reg、无符号整数相关搬运/Compare/Cast，以及 L1→BiasTable 与普通 Matmul 带 Bias。
  - **SIMT**：正式上线 SIMT 编程能力：通过 `tla.vec.func(mode="simt", thread_block_dim=...)` 描述逐线程标量计算，支持线程坐标、跨 Block 标量捕获与任务划分、GM/UB 逐线程访问，以及算术、比较、选择、类型转换与浮点数学等线程级运算，并可与 Cube/SIMD 同 Kernel 混用。
  - **框架能力**：支持以类实例组织 Kernel：类内可封装 `tla.kernel` 并访问成员变量，`tla.compile` 可编译类实例或其绑定方法，实例属性作为编译期常量参与编排与缓存。
- 更多样例（新增 Ascend 950 Python 样例）
  - [Flash Attention Infer](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/flash_attention_infer/README.md)：在既有 nomask 路径上完善 KV 分页（块表寻址）与独立 causal mask kernel，覆盖 FP16/BF16、BSND/TND、GQA、页边界与尾块场景。
  - [MX Matmul](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/mx_mmad/README.md)：演示 MX FP8/FP4 数据准备、E8M0 缩放块、GM→L1→L0 带 scale 搬运、`tla.mmad_mx` 与 FP32 结果回写。
  - [SIMT 多 Block 协作](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/simt/multiple_blocks_simt/README.md)：通过 3D 线程坐标线性化与全局步长，将任务分配至多个 Block，覆盖不同 Block 数、线程配置及非整除长度。
  - [SIMT 多数学运算](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/simt/multi_ops_simt/README.md)：提供浮点与整数两条运算路径，覆盖算术、比较、`where`、类型转换以及浮点数学函数。
- Bugfix&优化
  - 将 HIVMC 编译默认注入的 `cce-vf-auto-sync=global` 统一覆盖为 `fused`：`global` 由 CCEC 分析并插入同步，`fused` 由开发者自行保证同步正确性；覆盖后可避免 `global` 在 VF 环内插入多余同步屏障。

#### CATLASS C++

- 更多样例（新增 Ascend 950 样例）
  - [Ascend 950 HSTU Infer](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/83_ascend950_hstu_infer/README.md)：实现 `S=QKᵀ`、`P=siluScale×S×sigmoid(S)`、`O=PV` 计算链路，支持可选 causal 乘法掩码，覆盖 NTD/TND 布局、变长序列与 Paged KV Cache。
- 文档资料
  - 对齐 CanImplement、Host 输入检查与 README 约束：建立输入支持矩阵，使数据类型、布局、形状、对齐、分页和 Mask 约束与实现一致；对非法输入在 Kernel 启动前给出明确诊断，并补齐合法边界与非法输入回归用例（首批覆盖含 Basic Matmul、Grouped Matmul、Optimized Matmul、Quant 系列、Ascend 950 相关样例、X-Attention、Basic SYRK 等）。
- Bugfix&优化
  - 优化 [Broadcast Matmul PerBlock Quant](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/62_ascend950_broadcast_matmul_perblock_quant/README.md) 与 [A8W4 Grouped MX Matmul](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/74_ascend950_weight_quant_a8w4_grouped_mx_matmul/README.md) 的 golden 生成：E4M3 LUT 改为分块向量化 + 二分最近邻，消除 FP4 索引重复重算；产物逐字节一致，Broadcast Matmul PerBlock Quant 单用例耗时由约 37 分钟降至约数秒量级。
  - 修复 [MLA](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/19_mla/README.md) 以加代乘原子重缩放在零值、非规格数与指数下溢边界的精度问题，并补齐 UB 复用同步、移除可能误清合法大数的极值清零逻辑。
  - 修复 Conv3d/Conv2d 输出尺寸计算在 `uint32` 下的无符号下溢，非法 shape（含 `stride=0`）在 CanImplement / Host 入口拦截。
  - 修复 [Ascend 950 Flash Attention Chunk Prefill](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/70_ascend950_flash_attention_chunk_prefill/README.md) 在 `kvHeads != 1` 时的精度问题，并补充约束与 README。
  - 修复 [A8W4 MX Matmul](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/59_ascend950_a8w4_mx_matmul/README.md) optest 与 example 对齐问题。
  - 修复 catlass_cppgen EVG 模板遗漏 Bias 入参的问题。

### CATLASS 2.1.0

#### CATLASS Python

- 关键特性
  - 面向 Ascend 950 扩展低精度计算与寄存器编程能力：
    - 支持 MXFP8/MXFP4 矩阵乘、E8M0 缩放块及 MX 布局，新增 `copy(..., scale=...)` 和 `mmad_mx` 接口。
    - 扩展寄存器数据搬运能力，支持连续/非连续对齐搬入、多种 LoadDist 模式，以及单元素和双寄存器交织搬出。
    - 新增带 Mask 的寄存器向量/标量移位操作，支持有符号右移。
  - 新增[`@tla.extern`](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/api/host_api_reference.md)声明API：支持在 DSL Kernel 中声明和调用用户提供的 Ascend C 函数，复用已有底层实现。
  - 新增[AutoSync](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/dsl_development/feature_development/auto_sync_design.md)：通过 `@tla.kernel(auto_sync="v0")` 自动分析片上内存依赖并处理单个AIC或AIV内部各流水之间的核内同步：
  - 增强编译期复用能力：[`@tla.kernel` 支持 Constexpr Callable 入参](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/api/host_api_reference.md#constexpr-callable-%E5%85%A5%E5%8F%82)，可将后处理、Mask 和激活等逻辑作为编译期策略复用，并纳入特化与编译缓存。
  - 完善 DSL 发布交付能力，支持从源码构建并安装 [`ascend-catlass-dsl` Wheel 包](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/quick_start.md)。
- 文档资料
  - 新增 [Vector Op 执行指南](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/examples/end_to_end/vector_ops/README.md)，覆盖二元、单目、比较、搬运、归约及寄存器控制流等典型操作的编译、运行与结果验证。
  - 新增 [Host API 参考](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/api/host_api_reference.md)，补充 [DSL 控制流](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/kernel_development/core_concepts/control_flow.md)和 [AutoSync 设计与使用约束](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/dsl_development/feature_development/auto_sync_design.md)文档。
- Bugfix&优化
  - 优化 DSL JIT 执行与动态 Tensor 参数封装，重复启动复用已加载的 Binary 和 Function Handle，动态 Tensor 稳态启动开销由 28 μs 降至 15 μs。

#### CATLASS C++

- 更多样例（新增 Ascend 950 样例 1 个，Atlas A2系列产品、Atlas A3系列产品样例 1 个）
  - [Ascend 950 Basic SYRK](https://gitcode.com/cann/catlass/blob/v2.1.0/examples/82_ascend950_basic_syrk/README.md)：支持 `Y = X·Xᵀ` 对称秩更新，仅计算下三角分块，并通过一次计算完成对称位置写回。
  - [Atlas A2 X-Attention](https://gitcode.com/cann/catlass/blob/v2.1.0/examples/78_x_attention/README.md)：提供数据生成、Tiling、Kernel、Host 和 PyTorch 参考实现，融合 shared/unshared KV 注意力并支持两种缓存组合。
- Bugfix&优化
  - 修复 Basic Conv2D 大 padding 与输出通道非对齐场景的越界和精度问题。
  - 修复 MLA Tiling 在部分核数和 Shape 下选择错误、尾段任务未写回的问题。
  - 修复 BlockMmad Shuffle-K 边界除零和 Batched Matmul 大尺寸下的 stride 溢出风险。

### CATLASS 2.0.0

#### CATLASS Python

- 正式上线**CATLASS Python**支持Pythonic Kernel，原生支持Tile编程。在 AscendNPU-IR 的基础上构建 TLA Dialect，将 Python 中描述的 TLA 操作降级为 MLIR，并由 AscendNPU-IR 工具链编译为可执行的核函数产物。
  - 覆盖矩阵乘、向量计算、动态控制流等完整算子表达能力，`tla.print` 支持`GM/UB`上的格式化标量输出及动态控制流内 tensor/scalar 打印
  - Host 侧提供统一的 tensor 构造入口 `from_dlpack` / `make_fake_tensor`，支持 `@dataclass` 结构体作为 kernel 入参
- 样例
  - [Basic Mmad](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mmad/README.md)：基础矩阵乘示例，basic_matmul、basic_matmul_atomic_add、basic_matmul_mutex、basic_matmul_mutex_with、basic_mmad_ptr（mutex / atomic_add / ptr 多路径）
  - [Basic Mixed](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mixed/README.md)：基础CV算子示例，basic_mixed、basic_mixed_mutex、basic_mixed_fixpipe_nz2dn、basic_mixed_store_zN、basic_mixed_store_zNUnAlign、basic_mixed_ub2l1（混合 copy+mmad 场景）
  - [Matmul Epilogue](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mmad_epilogue/README.md)：后处理类CV融合样例，matmul_add、matmul_add_ub、matmul_bias、matmul_leaky_relu、matmul_sigmoid、matmul_silu、matmul_tanh
  - [StreamK Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mmad_streamk/README.md)：StreamK 调度矩阵乘，normal tile 全 K 计算 + 尾轮 tile 多核切 K 归约
  - [Multi Core SplitK Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/multi_core_splitk_matmul/README.md)：多核切 K 矩阵乘，multi_core_splitk_matmul、tail_multi_core_splitk_matmul
  - [Batched Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/batched_matmul/README.md)：批量矩阵乘
  - [Grouped Matmul Slice M](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/grouped_matmul_slice_m/README.md)：按 M 轴切分的分组矩阵乘
  - [Flash Attention Infer](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/flash_attention_infer/README.md)：推理Flash Attention样例demo，支持非Mask非Paged场景，支持对齐/非对齐输入
- 工具支持
  - 构建体系：基于 AscendNPU-IR 子模块构建，提供 Docker 开发镜像，支持 CANN >= 9.1.0
- 文档资料
  - 提供 [CATLASS Python 文档集](https://gitcode.com/cann/catlass/tree/v2.0.0/python/tla_dsl/docs/)，包含 [Kernel API Reference](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/docs/zh/kernel_api_reference.md)、[DSL Python 语法指南](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/docs/zh/dsl_python_syntax_guide.md)、[BC 后端集成文档](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/docs/zh/bc-backend-integration.md)、[环境变量说明](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/docs/zh/environment_variables.md)及[环境搭建指南](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/docs/zh/dev_guide/00_environment_setup.md)等

#### CATLASS C++

- 关键特性
  - 新增 [CATLASS官方文档站](https://catlass.readthedocs.io/zh-cn/latest/)，为开发者提供一站式学习与开发体验
  - 新增 [catlass_cppgen 代码生成框架](https://gitcode.com/cann/catlass/blob/v2.0.0/python/catlass_cppgen/README.md)：基于 Python 的算子代码生成框架，支持定义算子参数、选择优化策略并自动生成 C++ 核函数代码，覆盖 GEMM 与 GroupGEMM 类算子，配套 EVG、OpTensor 等 API 文档与单元测试
- 更多样例（新增样例 9 个，其中 Ascend 950 样例 6 个、Atlas A2 样例 3 个）
  - [Ascend 950 Svd Quant Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/61_ascend950_svd_quant_matmul/README.md)：SVD 低秩分解量化，主通路 W4A4 量化 + 低秩旁路高精度计算
  - [Ascend 950 Dual-Level Quant MX BatchMatmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/63_ascend950_dual_level_quant_mx_batch_matmul/README.md)：二级量化 + MXFP4 BatchMatmul
  - [Ascend 950 Grouped MXFP8 Matmul SwiGLU MX Quant](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/65_ascend950_fp8_mx_grouped_matmul_slice_m_swiglu_mx_quant/README.md)：Grouped MXFP8 矩阵乘 + SwiGLU + MXFP8 量化
  - [Ascend 950 Grouped MXFP8 Matmul Finalize Routing](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/71_ascend950_fp8_mx_grouped_matmul_finalize_routing/README.md)：Grouped MXFP8 矩阵乘 + Finalize Routing 融合，提供确定性与非确定性两个版本
  - [Ascend 950 A8W4 Grouped MX Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/74_ascend950_weight_quant_a8w4_grouped_mx_matmul/README.md)：伪量化场景的 A8W4 Grouped MX 矩阵乘
  - [Ascend 950 Grouped Matmul Slice M Gelu](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/80_ascend950_grouped_matmul_slice_m_gelu/README.md)：Grouped Matmul SliceM + Gelu 融合
  - [Atlas A2 Symm](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/75_symm/README.md)：对称矩阵乘
  - [Atlas A2 Trmm](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/76_trmm/README.md)：三角矩阵乘
  - [Atlas A2 Planar Complex Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/77_planar_complex_matmul/README.md)：平面复数矩阵乘，输出实部与虚部两路结果
- 工具支持
  - [optest](https://gitcode.com/cann/catlass/blob/v2.0.0/tests/optest/README.md) 接口扩展至 72 个，新增 Symm、Trmm、PlanarComplexMatmul、GroupedMatmulSliceMGelu、A8W4GroupedMxMatmul 等 10 个接口
  - Agent Skill 新增 [CANNBot CATLASS C++](https://gitcode.com/cann/cannbot/blob/master/plugins-official/catlass-op-generator/quickstart.md)、CANNBot CATLASS Python 算子自动生成工具链，及[A2/A3 向 Ascend 950 迁移工作流](https://gitcode.com/cann/catlass/tree/v2.0.0/.agents/skills/catlass-ascend950-migration)和[Tile 层级单元测试编写技能](https://gitcode.com/cann/catlass/tree/v2.0.0/.agents/skills/catlass-tile-level-ut)
- 文档资料
  - 更新 README 中 gcc 版本约束说明
  - 更新 Gemm/Tile UT 依赖说明
- Bugfix&优化
  - MLA 算子优化：加入 `AMLATp1Spec` 特化Kernel模板，采取KV-split 均衡分核策略，并修复golden类型读取错误问题
  - 修复 Ascend 950 A8W4 MxMatmul 样例在非对齐场景下的精度问题
  - 修复 Ascend 950 MxGroupedMatmulSliceM 样例在 MxFp4 类型和transB场景下的精度问题
  - 修复 optest下的Quant Optimized Matmul Tla 在非对齐 shape 下 JIT 编译失败的问题

## CATLASS 1.X

### CATLASS 1.6.0

- 关键特性
  - 全面支持 **Ascend 950**，新增全套 [Tile层组件](https://gitcode.com/cann/catlass/tree/v1.6.0/include/catlass/gemm/tile/ascend950)（文档见[Gemm/Tile类模板概述](https://gitcode.com/cann/catlass/blob/v1.6.0/docs/zh/3_API/include/catlass/gemm/tile/README.md)），兼容 Atlas A2系列产品、Atlas A3系列产品，并新增对 **Atlas A2/Atlas A3** 及 **Ascend 950** 架构下Gemm类全量Tile层组件的[**单元测试**](https://gitcode.com/cann/catlass/blob/v1.6.0/tests/unittest/catlass/gemm/tile/README.md)
  - 新增 [**MXFP8 / MXFP4 量化模板体系**](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/53_ascend950_fp8_mx_matmul/README.md)，基于Ascend 950架构支持 MXFP8/MXFP4 量化矩阵乘、A8W4 MX矩阵乘等样例
  - 新增 [**基于Mutex 同步原语的 BlockMmad**](https://gitcode.com/cann/catlass/blob/v1.6.0/include/catlass/gemm/block/block_mmad_pingpong_mutex_tla.hpp)，提供更简化的block组件代码实现
  - 新增 [**EVG 声明式后处理框架**](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/64_ascend950_matmul_evg/README.md)，支持以声明式方式描述 Epilogue 后处理逻辑
  - 支持使用 AscendC CMake 构建系统编译
- 更多样例 （新增Ascend 950 样例16个，Atlas A2系列产品、Atlas A3系列产品样例1个）
  - [Ascend 950 Flash Attention Chunk Prefill](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/70_ascend950_flash_attention_chunk_prefill/README.md)
  - [Ascend 950 MXFP8 Matmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/53_ascend950_fp8_mx_matmul/README.md)
  - [Ascend 950 MXFP4 Matmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/54_ascend950_fp4_mx_matmul/README.md)
  - [Ascend 950 A8W4 MX Matmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/59_ascend950_a8w4_mx_matmul/README.md)
  - [Ascend 950 MXFP8 BatchMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/58_ascend950_fp8_mx_batch_matmul/README.md)
  - [Ascend 950 MXFP8/MXFP4 GroupedMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/55_ascend950_mx_grouped_matmul_slice_m/README.md)
  - [Ascend 950 Matmul Full Dequant](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/57_ascend950_matmul_full_dequant/README.md)
  - [Ascend 950 Broadcast Matmul PerBlock Quant](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/62_ascend950_broadcast_matmul_perblock_quant/README.md)
  - [Ascend 950 matmul Evg](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/64_ascend950_matmul_evg/README.md)
  - [Ascend 950 GroupedMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/60_ascend950_grouped_matmul_slice_m/README.md)
  - [Ascend 950 BatchedMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/67_ascend950_batched_matmul/README.md)
  - [Ascend 950 Matmul FullLoadA](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/73_ascend950_matmul_full_loadA/README.md)
  - [Ascend 950 StreamK Matmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/66_ascend950_streamk_matmul/README.md)
  - [Ascend 950 MultiCoreSplitkMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/68_ascend950_multi_core_splitk_matmul/README.md)
  - [Ascend 950 TailMultiCoreSplitkMatmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/69_ascend950_tail_multi_core_splitk_matmul/README.md)
  - [Ascend 950 Conv2d](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/56_ascend950_basic_conv2d_tla/README.md)
  - [Atlas A2 Quant Matmul 多核切K](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/52_quant_multi_core_splitk_matmul_tla/README.md)
- 工具支持
  - 新增 [算子级测试框架（optest）](https://gitcode.com/cann/catlass/blob/v1.6.0/tests/optest/README.md)，支持 JIT 与 Prebuilt 两种模式，使用弱符号机制统一 prebuilt kernel 加载，并完成 63 个存量及新增样例的 torch_catlass 测试接口接入，覆盖 Matmul、GroupedMatmul、Flash Attention等算子类型
  - [msTuner 工具增强](https://gitcode.com/cann/catlass/blob/v1.6.0/tools/tuner/README.md)：支持 -xasc 编译及 Ascend 950 架构寻优
  - 新增 [Agent Skill 开发工具](https://gitcode.com/cann/catlass/tree/v1.6.0/.agents)，当前具备支持生成样例torch接口、生成样例optest交付件等场景的自动化功能
  - 新增 CI/构建辅助设施：pre-commit 脚本、依赖描述文件等
- 文档资料
  - 新增 [EVG 声明式后处理框架文档](https://gitcode.com/cann/catlass/tree/v1.6.0/docs/zh/2_Design/03_evg/01_evg_design.md)
  - 新增 [存量非 TLA 算子向 Ascend 950 平台迁移文档](https://gitcode.com/cann/catlass/tree/v1.6.0/docs/zh/1_Practice/others/migration_from_atlasA2_to_Ascend950_guideline.md)
  - [tile 相关 API 文档](https://gitcode.com/cann/catlass/tree/v1.6.0/docs/zh/3_API/README.md) 补充完善
  - 文档新增中英文目录，完成多轮纠错整改及跳转链接修复
- Bugfix&优化
  - 将原本的fftsAddr替换为hardwareSyncAddr，使用aclrtGetHardwareSyncAddr接口获取
  - 修复 EpilogueAtlasA2PerTokenDequant 同步缺少导致的 RAW 内存竞争问题
  - 修复 quant_matmul TLA 版本针对 zN 输入的 Bug
  - 修复 RemovePaddingNDAndCast 中 compute length 可能不对齐的问题
  - 修复部分样例的 uint32/int32 溢出隐患

### CATLASS 1.5.0

- 关键特性
  - 新增支持 **Ascend 950** 架构与配套底层模板组件
  - **TLA** 增强：引入 `origin_shape`，新增 `TileView`、`MakeTensorLike`、Tensor `operator()` 等接口，并完善布局与张量表达
  - **Matmul 泛化工程**扩展：支持 **W8A8 Per-Token + Per-Channel** 动态量化路径、**分批编译**，并补充相关设计文档
  - **FixPipe** 能力延伸：新增/完善 Matmul FixPipe 优化与 **GMM + FixPipe + Dequant** 等组合模板与样例
  - 适配 **CANN 9.0.0.beta2**；在使用 **g++** 与毕昇工具链链接时，需显式链接 **profapi**（编译器非兼容性变更说明）
  - 新增 **单元测试**（unittest）与 **CI** 对 Ascend 950 的适配
- 更多样例
  - [Ascend 950 基础 Matmul](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/43_ascend950_basic_matmul/README.md)
  - [Ascend 950 Matmul FixPipe 优化](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/46_ascend950_matmul_fixpipe_opti/README.md)
  - [Ascend 950 Grouped Matmul SliceM Per-Token Dequant](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/47_ascend950_grouped_matmul_slice_m_per_token_dequant/README.md)
  - [Ascend 950 Grouped Matmul Per-Tensor & Per-Channel Dequant](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/48_ascend950_grouped_matmul_slice_m_per_tensor_per_channel_dequant/README.md)
  - [Ascend 950 Flash Attention 推理](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/49_ascend950_flash_attention_infer/README.md)
  - [Ascend 950 基础 Matmul GEMV](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/50_ascend950_basic_matmul_gemv/README.md)
  - [Ascend 950 Quant Matmul Per-Group & Per-Block TLA](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/51_ascend950_quant_matmul_per_group_per_block_tla/README.md)（Per-Group*Per-Block 量化组合）
  - [Quant Optimized Matmul TLA](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/42_quant_optimized_matmul_tla/README.md)
  - [Quant Matmul Full LoadA TLA](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/44_quant_matmul_full_loadA_tla/README.md)
  - [Strided Batched Matmul TLA](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/45_strided_batched_matmul_tla/README.md)
  - [Matmul 泛化工程：动态 W8A8 Per-Token 量化](https://gitcode.com/cann/catlass/tree/v1.5.0/examples/103_dynamic_optimized_quant_matmul_per_token_basic/README.md)
- 工具支持
  - [shared\_lib](https://gitcode.com/cann/catlass/tree/v1.5.0/examples/shared_lib/README.md) 输出产物增加 **soname**，Python 扩展依赖的共享库切换为带版本信息的 `.so`
  - [Python 扩展](https://gitcode.com/cann/catlass/tree/v1.5.0/examples/python_extension/README.md) 支持 `build.sh` 编译选项传入，并支持异步模式；更新设备侧取指针等接入方式
  - [msTuner\_CATLASS](https://gitcode.com/cann/catlass/tree/v1.5.0/tools/tuner/README.md) 扩展 GEMM 配置与搜索空间；[MatmulGelu](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/27_matmul_gelu/README.md) 样例接入寻优示例
- 文档资料
  - 文档目录与资源路径调整（如 **figures** 目录），并做纠错与内容修订
  - 泛化工程补充 **MultiCoreSplitK**、**StreamK**、**单核切 K** 等相关说明文档
  - 修复 [ascendc\_dump 文档](https://gitcode.com/cann/catlass/blob/v1.5.0/docs/1_Practice/evaluation_tools/ascendc_dump.md) 中的错误表述
- Bugfix&优化
  - 修复 TLA **OriginShape** 与 **Flash Attention Golden** 等相关问题；完善 Ascend 950 FA 的 Block/Epilogue 等实现路径
  - 调整 [CopyGmToL1](https://gitcode.com/cann/catlass/blob/v1.5.0/include/catlass/gemm/tile/copy_gm_to_l1.hpp) 中 `blockLen` 计算逻辑，无需再为对齐 **C0\_NUM\_PER\_FRACTAL** 做不必要向上取整
  - **Nan 专项**：在 `exp11` 等路径为 **Ki=0** 场景补充清零，避免脏数据影响模型精度
  - 修复 **CopyL0CToDstQuantMode** 等问题；Ascend 950 架构标识由 **3501** 更正为 **3510**
  - 修复间接头文件引用、License 注释与多处文档笔误；持续消除代码规范告警与风格清理

### CATLASS 1.4.0

- 关键特性
  - [Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.4.0/examples/102_dynamic_optimized_matmul/README.md)新增
    - `LocalPaddingCPaddingCommonMatmul`模板，使用局部workSpace对C矩阵做padding
- 更多样例
  - [StreamK Matmul算子](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/37_streamk_matmul/README.md)
  - [W4A4低精度Matmul算子](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/38_w4a4_matmul_per_token_per_channel_dequant/README.md)
  - [Matmul算子L2层级切分+错位分核](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/39_big_matmul_tla/README.md)
  - [Sparse Matmul算子](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/41_sparse_matmul_tla/README.md)
- 工具支持
  - 增加[shared\_lib](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/shared_lib/basic_matmul_shared_lib.cpp)使用示例
- 文档资料
  - 新增[单核切K优化Matmul算子的详设文档](https://gitcode.com/cann/catlass/blob/v1.4.0/docs/contents/example_design/34_single_splitk_matmul.md)，介绍单核切K矩阵乘的设计思路和代码拆解
  - 新增[主页Matmul/GroupedMatmul算子性能展示数据](https://gitcode.com/cann/catlass/blob/v1.4.0/README.md)
  - [msdebug文档](https://gitcode.com/cann/catlass/blob/v1.4.0/docs/tools/msdebug.md)新增驱动支持检查
- Bugfix&优化
  - 优化[grouped\_matmul\_slice\_m](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/02_grouped_matmul_slice_m/README.md)样例支持`groupList`分段式输入
  - BlockMmad增加`TileShape`的32B对齐约束
  - 修复[w4a8 matmul](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/32_w4a8_matmul/w4a8.cpp)样例构造数据长度问题
  - [Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.4.0/examples/102_dynamic_optimized_matmul/README.md)支持Stride大于Shape的场景
  - [msTuner\_CATLASS工具](https://gitcode.com/cann/catlass/tree/v1.4.0/tools/tuner/README.md)支持`quant Matmul`做tiling寻优
  - 修复device侧对`cmath`函数的不规范使用
  - 修复[MatmulSilu](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/28_matmul_silu/README.md)精度问题和命名错误
  - 修复[cast\_int4\_to\_int8](https://gitcode.com/cann/catlass/blob/v1.4.0/include/catlass/gemm/tile/cast_int4_to_int8.hpp)组件的Vector同步问题
  - 修复[w8a16 Matmul](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/30_w8a16_matmul/w8a16_matmul.cpp)算子half类型使用问题
  - 修复[单核切K Matmul算子](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/34_single_core_splitk_matmul/single_core_splitk.cpp)在`RemovePaddingNDAndCastC`为空时的逻辑问题

### CATLASS 1.3.0

- 关键特性
  - 将`CMake`最低版本要求从3.22降至3.16
  - 支持[`FixPipe`随路量化](https://gitcode.com/cann/catlass/tree/v1.3.0/include/catlass/gemm/tile/tile_copy.hpp#L373)
  - [Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/102_dynamic_optimized_matmul/README.md)新增
    - `PaddingCommonMatmul`
    - `SmallMatmul`
    - `PaddingMultiCoreSplitkMatmul`
    - `PaddingStreamkMatmul`
    - `单核切K系列模板`
    - `动态Swizzle`
- 更多样例
  - [INT4类型反量化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/32_w4a8_matmul/README.md)
  - [2D卷积算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/33_basic_conv2d/README.md)
  - [单核切K优化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/34_single_core_splitk_matmul/README.md)
- 工具支持
  - 新增[msOpGen](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/ODtools/Operatordevelopmenttools/atlasopdev_16_0018.html)工具代码示例[basic_matmul](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/advanced/basic_matmul_aclnn/basic_matmul_aclnn.cpp)和[接入文档](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/advanced/basic_matmul_aclnn/README.md)
  - [msTuner_CATLASS工具](https://gitcode.com/cann/catlass/tree/v1.3.0/tools/tuner/README.md)新增
    - `GroupedMatmulSliceM算子`
    - `OptimizedMatmul算子`
- 文档资料
  - 新增[INT8类型反量化GroupedMatmul算子的详设文档](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/contents/example_design/10_grouped_matmul_slice_m_per_token_dequant.md)，介绍`groupMatmul+后处理`类型的算子的设计思路和代码拆解
  - 新增[矩阵乘模板总结文档](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/contents/advanced/matmul_template_summary.md)，介绍CATLASS已有的Matmul模板设计
  - 新增[CommonMatmul说明文档](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/102_dynamic_optimized_matmul/doc/CommonMatmul.md)，介绍泛化Matmul工程中的基础模板
- Bugfix&优化
  - 修复[Flash Attention推理算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/23_flash_attention_infer/README.md)在softmax拷贝mask时引入的内存问题
  - 修复文档错误
    - [catlass_optimize_guidance.md](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/contents/advanced/catlass_optimize_guidance.md)
    - [api.md](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/contents/advanced/api.md)
    - [quickstart.md](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/quickstart.md)
    - [tutorials.md](https://gitcode.com/cann/catlass/tree/v1.3.0/docs/tutorials.md)
  - [Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/102_dynamic_optimized_matmul/README.md)更新
    - 修改`TilingParams`读取方式增强可读性
    - 优化原有的`Splitk ReduceAdd`，UB空间利用更充分
    - 新增`CMakeLists.txt`中对python环境的判断
  - 修复[OptimizedMatmul算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/06_optimized_matmul/README.md)在kernel里没有支持PADDING_NZ的问题
  - 优化重构[FP8类型反量化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/29_a2_fp8_e4m3_matmul/README.md)，使其更符合Prologue范式
  - 修复[MatmulBias算子](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/20_matmul_bias/README.md)精度问题并增加对bf16的校验拦截
  - 优化仿真的编译逻辑以及在A3环境下的编译问题，现在编译`simulator`模式时逻辑与上板模式相同
  - [msTuner_CATLASS工具](https://gitcode.com/cann/catlass/tree/v1.3.0/tools/tuner/README.md)更新
    - 新增接口替换、非法字符、`groupCount`最大值检查等安全校验
    - 修复下发部分算子时默认传入`ffts_addr`被拦截的问题
  - 更改默认的跨核标志位可连续置位次数，避免超过次数后引发的系统卡死问题

### CATLASS 1.2.0

- 关键特性
  - 算子编译时支持传入计算平台架构
  - 新增[Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/102_dynamic_optimized_matmul/README.md)示例
    - 自动依照特征尺寸确定Tiling参数
    - 可在预设的算子模板中择优选取

- 更多样例
  - [Flash Attention推理算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/23_flash_attention_infer/README.md)
  - [3D卷积算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/24_conv_bias/README.md)
  - [A矩阵全加载Matmul算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/25_matmul_full_loadA/README.md)
  - [小矩阵优化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/31_small_matmul/README.md)
  - [MatmulRelu算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/26_matmul_relu/README.md)
  - [MatmulGelu算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/27_matmul_gelu/README.md)
  - [MatmulSilu算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/28_matmul_silu/README.md)
  - [FP8类型反量化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/29_a2_fp8_e4m3_matmul/README.md)
  - [INT8类型反量化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/30_w8a16_matmul/README.md)

- 工具支持
  - 更新[Python调用接口](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/python_extension/README.md)内容
    - 调整工程组织结构
    - 支持转置情况
  - 新增[`msTuner_CATLASS`](https://gitcode.com/cann/catlass/tree/v1.2.0/tools/tuner/README.md)工具，用于Tiling自动寻优，在搜索空间内全量运行并获取性能数据
  - 支持启用[`msSanitizer`](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/optool/atlasopdev_16_0039.html)地址消毒工具（编译选项加入`--enable_mssanitizer`）

- 文档资料
  - 新增[`catlass_optimize_guidance.md`](https://gitcode.com/cann/catlass/tree/v1.2.0/docs/contents/advanced/catlass_optimize_guidance.md)文档，介绍CATLASS赋能下`Gemm`类算子常用的调优方式

- Bugfix&优化
  - 优化[`OptimizedMatmul`](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/06_optimized_matmul/README.md)算子实现，支持任意Padding方式组合
  - 修复`ASCEND_RT_VISIBLE_DEVICES`环境变量启用下，`msTuner_CATLASS`工具无法取得实际运行`DeviceId`的问题
  - 修复[PFA算子样例](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/19_mla/README.md)在单行数据场景下`Set/Wait`错配的异常情形
  - 修复[`OptimizedMatmul`](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/06_optimized_matmul/README.md)算子样例计算`Workspace`大小出错
  - 隔离启用`AscendC::Dump`及`AscendC::print`功能的代码段
  - 修复[`GroupedMatmulSliceK`](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/05_grouped_matmul_slice_k/README.md)算子在Ki=0特例时的输出清零行为，并将真值比较逻辑调整为全尺寸(M,N,K)比较
  - 修改[`performance_tools.md`](https://gitcode.com/cann/catlass/tree/v1.2.0/docs/tools/performance_tools.md)，[`tutorials.md`](https://gitcode.com/cann/catlass/tree/v1.2.0/docs/tutorials.md)等文档中的错误

### CATLASS 1.1.0

- 关键特性
  - 提供Python调用CATLASS算子的工程组件
    - 可编译[pybind](https://github.com/pybind/pybind11)扩展及[PyTorch](https://pytorch.org/)扩展件
  - 支持算子仿真运行（编译选项启用`--simulator`）
  - 编译过程适配毕昇编译器（[bisheng](https://www.hiascend.com/cann/bisheng)）

- 更多样例
  - [带偏置的MatmulBias算子](https://gitcode.com/cann/catlass/blob/v1.1.0/examples/20_matmul_bias/README.md)
  - [预加载(Preload)优化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.1.0/examples/21_basic_matmul_preload_zN/README.md) （科大讯飞联创贡献）
  - [K轴切分(Split-K)优化Matmul算子](https://gitcode.com/cann/catlass/tree/v1.1.0/examples/22_padding_splitk_matmul/README.md) （科大讯飞联创贡献）

- 工具支持
  - 支持[`AscendC::Dump`](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0075.html)与[`AscendC::printf`](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0075.html)进行打印调试
    - 编译选项中加入`--enable_ascendc_dump`和`--enable_print`以启用上述功能
    - 请参阅文档: [`ascendc_dump`](https://gitcode.com/cann/catlass/tree/v1.1.0/docs/tools/ascendc_dump.md)和[`print`](https://gitcode.com/cann/catlass/tree/v1.1.0/docs/tools/print.md)

- 文档资料
  - 新增[tutorials快速上手示例](https://gitee.com/ascend/catlass/tree/v1.1.0/docs/tutorials.md)
  - 新增利用[msProf工具](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/ODtools/Operatordevelopmenttools/atlasopdev_16_0082.html)进行算子性能调测的文档：[msProf](https://gitee.com/ascend/catlass/tree/v1.1.0/docs/tools/performance_tools.md)性能调测

- Bugfix&优化
  - 优化`Kernel`层AIC程序，添加`PIPE_ALL`避免整网影响
  - 优化[`OptimizedMatmul`](https://gitcode.com/cann/catlass/tree/v1.1.0/examples/06_optimized_matmul/README.md)算子实现，在非必要Padding场景下不启动AIV核
  - 修复`Block`层预加载`nextBlock`时的错误
  - 隔离Kernel侧`AscendC`的`inline`定义，避免异构编程时无法使用部分标准库
  - 修改`l2offset`设置的重定义问题

### CATLASS 1.0.0

- [CATLASS](https://gitcode.com/cann/catlass/)正式开源发布

- 关键特性
  - 提供Kernel、Block、Tile、Basic分层算子开发能力

- 样例参考
  - 提供包括基础Matmul及各种不同的优化策略在内的算子样例
