<h1 align="center">CATLASS</h1>

<p align="center">
  <a href="https://deepwiki.com/ascend-catlass/catlass"><img src="https://deepwiki.com/badge.svg" alt="Ask AI on DeepWiki"></a>
</p>

<p align="center">
  <a href="README.md"><strong>中文</strong></a> |
  <a href="README_en.md"><strong>English</strong></a>
</p>

<p align="center">
  <a href="https://catlass.readthedocs.io/zh-cn/latest/"><strong>官方文档</strong></a> |
  <a href="https://www.hiascend.com/cn/developer/operator?tag=catlass&amp;tab=catlass"><strong>算子开发用户旅程</strong></a> |
  <a href="https://etherpad-cann.meeting.osinfra.cn/p/sig-catlass"><strong>社区例会</strong></a> |
  <a href="https://www.hiascend.com/"><strong>关于昇腾</strong></a>
</p>

## Latest News
- [2026/11] [v2.3.0](https://gitcode.com/cann/catlass/releases/v2.3.0) 发布：**CATLASS Python** 面向 Ascend 950。**矩阵计算**：`tla.mmad` 支持 HiFloat8 × HiFloat8、FP32 累加，并在 L0A 为一维 `VectorLayout` 时支持 GEMV。**数据搬运**：`tla.copy` 支持三维视图批量搬入 L1、非对齐数据搬运，以及通过 `cache_policy` 指定 GM 端数据是否进入 L2 缓存；L0C 搬出支持随路量化输出，并新增二维卷积所需的 Img2Col 展开搬运。**SIMD** 扩展 Reg 数据搬运的 Load/Store 模式，并扩展寄存器类型转换与矢量计算。**SIMT** 新增 Warp 内数据交换、归约、投票和逐线程原子加。同步、缓存与框架侧新增核间同步 `tla.sync_all` / `tla.sync_all_aiv`、核内屏障 `tla.data_sync_barrier`、缓存预取与失效接口，以及 CTRL 与 AR 寄存器访问，并支持显式设置 MIX Kernel 的 CV 配比；Host 侧新增 `tla.make_tensor` 与 `tla.from_dlpack`。随路原子写回新增取最大值与取最小值。新增样例 [Mixed Quant Sparse Flash MLA](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/mixed_quant_sparse_flash_mla/README.md)、[Block Mean Attention Score](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/block_mean_attention_score/README.md)、[Flash Attention Score Batch Invariant](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/attention/flash_attention_score_batch_invariant/README.md)、[Batch Invariant Mm](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/mm_batchinvariant/README.md) / [Batch Invariant Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/matmul_batchinvariant/README.md)、[Batch Invariant Reduce Mean](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/vec/reduce_mean_batch_invariant/README.md) 与 [Fused FFN](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/python/tla_dsl/tla/kernel/matmul/fused_ffn/README.md)。**CATLASS C++** [SYRK](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/84_ascend950_syrk/README.md) 扩展异操作数批量与多项式实现，[MX Batch Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/58_ascend950_mx_batch_matmul/README.md) 新增 FP4 支持。新增样例 [HiFloat8 Quant Batch Matmul](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/89_ascend950_hif8_quant_batch_matmul/README.md)、[BMM Broadcast](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/88_ascend950_bmm_broadcast/README.md)、[Basic Conv2D Tla](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/56_ascend950_basic_conv2d_tla/README.md) 与 [Basic Conv2D](https://gitcode.com/cann/catlass/blob/v2.3.0/examples/33_basic_conv2d/README.md)。更多变化见 [CHANGELOG](CHANGELOG.md)。

- [2026/10] [v2.2.0](https://gitcode.com/cann/catlass/releases/v2.2.0) 发布：围绕 **CATLASS Python** 面向 Ascend 950 扩展 SIMD OP 及配套能力，补齐 `PostModeUpdate` 搬运后地址自动更新、Histogram（`FREQUENCY`/`ACCUMULATE`）、PER_TENSOR/PER_CHANNEL 量化与 scale 搬入链路、L0C 搬出随路 ReLU，以及 L1→BiasTable 与普通 Matmul 带 Bias 计算；并正式上线 **SIMT** 编程能力（`tla.vec.func(mode="simt", ...)`、多 Block 任务划分与逐线程 GM/UB 访问）。CATLASS Python 新增 [Flash Attention Infer](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/flash_attention_infer/README.md)（KV 分页 + causal Mask）、[MX Matmul](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/mx_mmad/README.md)，以及 [SIMT 多 Block](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/simt/multiple_blocks_simt/README.md) / [多数学运算](https://gitcode.com/cann/catlass/blob/v2.2.0/python/tla_dsl/examples/end_to_end/simt/multi_ops_simt/README.md) 样例；CATLASS C++ 新增 [Ascend 950 HSTU Infer](https://gitcode.com/cann/catlass/blob/v2.2.0/examples/83_ascend950_hstu_infer/README.md)。同步对齐 CanImplement、Host 输入检查与 README 约束，提升非法输入的可定位诊断。

- [2026/09] [v2.1.0](https://gitcode.com/cann/catlass/releases/v2.1.0) 发布：围绕低精度计算、编译期复用和发布交付能力升级 **CATLASS Python**。面向 Ascend 950 新增 MXFP8/MXFP4 矩阵乘，扩展寄存器搬运与逻辑计算；[`@tla.kernel` 支持 Constexpr Callable 入参](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/api/host_api_reference.md#constexpr-callable-%E5%85%A5%E5%8F%82)，并支持构建安装 [`ascend-catlass-dsl` Wheel 包](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/quick_start.md)。新增实验性 [AutoSync](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/dsl_development/feature_development/auto_sync_design.md) 与 [`@tla.extern`](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/api/host_api_reference.md) 能力，降低流水同步和已有 Ascend C 实现复用的开发成本；补充 [Vector Op 执行指南](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/examples/end_to_end/vector_ops/README.md)及 [DSL 控制流](https://gitcode.com/cann/catlass/blob/v2.1.0/python/tla_dsl/docs/zh/kernel_development/core_concepts/control_flow.md)文档。CATLASS C++ 新增 [Ascend 950 Basic SYRK](https://gitcode.com/cann/catlass/blob/v2.1.0/examples/82_ascend950_basic_syrk/README.md)和 [Atlas A2 X-Attention](https://gitcode.com/cann/catlass/blob/v2.1.0/examples/78_x_attention/README.md)算子样例。

<details>
<summary>更多最新消息</summary>

- [2026/08] [v2.0.0](https://gitcode.com/cann/catlass/releases/v2.0.0) 发布：正式上线[**CATLASS Python**](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/README.md)支持Pythonic Kernel，原生支持Tile编程。基于 MLIR 编译栈与 AscendNPU-IR 工具链，将 Python 描述自动转换为高性能可执行 Kernel，相比 CATLASS C++ 编译时间缩短 80%+，代码开发更简洁，高性能表现一致，并提供 **8 个端到端样例**，覆盖矩阵乘（[Basic Mmad](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mmad/README.md)、[StreamK](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/basic_mmad_streamk/README.md)、[Multi Core SplitK](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/multi_core_splitk_matmul/README.md)、[Batched](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/batched_matmul/README.md)、[Grouped Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/grouped_matmul_slice_m/README.md) 等）、注意力（[Flash Attention Infer](https://gitcode.com/cann/catlass/blob/v2.0.0/python/tla_dsl/examples/end_to_end/flash_attention_infer/README.md)）等场景；新增 [catlass\_cppgen 代码生成框架](https://gitcode.com/cann/catlass/blob/v2.0.0/python/catlass_cppgen/README.md)，支持自动生成 C++ 核函数代码；新增**Ascend 950**算子样例6个（如[Svd Quant Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/61_ascend950_svd_quant_matmul/README.md)、[A8W4 Grouped MX Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/74_ascend950_weight_quant_a8w4_grouped_mx_matmul/README.md)等）、Atlas A2算子样例3个（[Symm](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/75_symm/README.md)、[Trmm](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/76_trmm/README.md)、[Planar Complex Matmul](https://gitcode.com/cann/catlass/blob/v2.0.0/examples/77_planar_complex_matmul/README.md)）。

- [2026/06] [v1.6.0](https://gitcode.com/cann/catlass/releases/v1.6.0) 发布：新增 [**MXFP8 / MXFP4 量化模板**](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/53_ascend950_fp8_mx_matmul/README.md)、[**EVG 声明式后处理框架**](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/64_ascend950_matmul_evg/README.md)、[**基于 Mutex 同步原语的 BlockMmad**](https://gitcode.com/cann/catlass/blob/v1.6.0/include/catlass/gemm/block/block_mmad_pingpong_mutex_tla.hpp)；新增 [Ascend 950 Tile 层组件](https://gitcode.com/cann/catlass/tree/v1.6.0/include/catlass/gemm/tile/ascend950) 及全量 [单元测试](https://gitcode.com/cann/catlass/blob/v1.6.0/tests/unittest/catlass/gemm/tile/README.md)；新增 [算子级测试框架（optest）](https://gitcode.com/cann/catlass/blob/v1.6.0/tests/optest/README.md)；新增 16 个**Ascend 950**算子样例（如 [StreamK Matmul](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/66_ascend950_streamk_matmul/README.md)、[Flash Attention Chunk Prefill](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/70_ascend950_flash_attention_chunk_prefill/README.md)、[Conv2d](https://gitcode.com/cann/catlass/blob/v1.6.0/examples/56_ascend950_basic_conv2d_tla/README.md) 等）。

- [2026/04] [v1.5.0](https://gitcode.com/cann/catlass/releases/v1.5.0) 发布：新增 **Ascend 950** 系列样例（如 [基础 Matmul](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/43_ascend950_basic_matmul/README.md)、[Flash Attention 推理](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/49_ascend950_flash_attention_infer/README.md)、[Per-Group & Per-Block Quant Matmul TLA](https://gitcode.com/cann/catlass/blob/v1.5.0/examples/51_ascend950_quant_matmul_per_group_per_block_tla/README.md) 等）、**TLA** 能力增强（含 `origin_shape`、`TileView` 等）；[Matmul 泛化工程](https://gitcode.com/cann/catlass/tree/v1.5.0/examples/102_dynamic_optimized_matmul/README.md) 新增 [103 动态 W8A8 Per-Token 量化](https://gitcode.com/cann/catlass/tree/v1.5.0/examples/103_dynamic_optimized_quant_matmul_per_token_basic/README.md)。

- [2026/03] 主线正式开始新增对下一代昇腾硬件Ascend 950PR&950DT系列产品的支持

- [2026/02] [v1.4.0](https://gitcode.com/cann/catlass/releases/v1.4.0)发布，新增 [StreamK Matmul](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/37_streamk_matmul/README.md)、[W4A4 Matmul](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/38_w4a4_matmul_per_token_per_channel_dequant/README.md)、[Sparse Matmul](https://gitcode.com/cann/catlass/blob/v1.4.0/examples/41_sparse_matmul_tla/README.md)等示例

- [2025/12] [v1.3.0](https://gitcode.com/cann/catlass/releases/v1.3.0)发布，支持[`FixPipe`随路量化](https://gitcode.com/cann/catlass/tree/v1.3.0/include/catlass/gemm/tile/tile_copy.hpp#L373)，[Matmul泛化工程](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/102_dynamic_optimized_matmul/README.md)新增多个模板，并新增[INT4反量化](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/32_w4a8_matmul/README.md)、[2D卷积](https://gitcode.com/cann/catlass/tree/v1.3.0/examples/33_basic_conv2d/README.md)等示例

- [2025/10] [v1.2.0](https://gitcode.com/cann/catlass/releases/v1.2.0)发布，新增[Matmul算子泛化](https://gitcode.com/cann/catlass/tree/v1.2.0/examples/102_dynamic_optimized_matmul/README.md)等示例

- [2025/09] CATLASS正式开源

</details>

请参阅[CHANGELOG](CHANGELOG.md)以查看当前及历史版本的详细更新内容。

---

## 📌 简介

CATLASS(**CA**NN **T**emplates for **L**inear **A**lgebra **S**ubroutine**s**)，即昇腾算子模板库，是一个聚焦于提供高性能矩阵乘类算子基础模板的代码库。  

通过抽象分层的方式将矩阵类算子代码模板化，从而实现算子计算逻辑的白盒化组装，让算子代码可复用，可替换，可局部修改。针对昇腾硬件特点进行设计，可以支持复杂场景流水排布，如`Flash Attention`等算子。在上层代码逻辑共享的同时，支持底层硬件差异特化。

CATLASS针对定制场景启用快速开发能力，提供不同场景下的性能优化模块供开发者组装定制，在定制shape下的性能能达到相应算子标杆性能的0.98~1.2倍。

<p align="center">
  <img src="docs/assets/images/homepage_perf_mm.png" alt="Matmul性能对比" width="70%">
</p>

<p align="center">
  <img src="docs/assets/images/homepage_perf_gmm.png" alt="GroupedMatmul性能对比" width="90%">
</p>

本代码库为CATLASS联创代码仓。结合昇腾生态力量，共同设计研发算子模板，并提供典型算子的高性能实现代码样例，概述详情参考[CATLASS项目介绍](docs/zh/2_Design/00_project_overview.md#catlass-项目介绍)。CATLASS Python 详情参考[CATLASS Python 介绍](./python/tla_dsl/README.md)

## ⚡️ 快速上手

为快速体验CATLASS的算子开发与使用，请参考下述内容。

- [快速入门](./docs/zh/1_Practice/01_quick_start.md)：快速上手CATLASS使用，编译执行已有的算子样例。

- [基础开发指南](./docs/zh/1_Practice/02_host_example_assembly.md)：以基础Matmul算子为例，介绍基于CATLASS的算子开发实践；

- [开发者实践](./docs/zh/README.md#1-开发实践): 从算子各层代码编写至编译测试，再到Tiling调优与算子优化，从新手到进阶的实践示例。

- [CATLASS Python 快速开始](./python/tla_dsl/README.md)：CATLASS Python的环境准备、编译测试、API接口文档等上手路径总入口。

## 📚 进阶参考

下述资料可助力深入开展CATLASS算子的开发与调优，实现更优性能的GEMM类算子。

- [创新样例开发流程指南](./docs/zh/1_Practice/10_innovative_example_development_guide.md)：从需求分析、方案设计到组件开发、测试合入的完整流程，帮助开发者快速掌握创新样例的开发方法；

- [矩阵乘模板总结](./docs/zh/2_Design/01_kernel_design/04_matmul_summary.md)：介绍CATLASS的Matmul理论模板和工程优化点，帮助开发者进行Matmul性能调优；

- [CATLASS设计总结](./docs/zh/README.md#2-模块设计): 汇总CATLASS工程的样例算法设计、swizzle策略、TLA设计等文档。

- [CATLASS API](./docs/zh/README.md#3-api-文档): 介绍CATLASS的分层特征与通用矩阵乘法GEMM API。

## 📁 目录结构说明

关键目录如下，详细目录参见[项目目录](docs/zh/2_Design/00_project_overview.md#项目目录)。

```bash
catlass
├── 3rdparty                     # 三方依赖
├── cmake                        # 工程配置
├── docs                         # 文档
├── examples                     # 算子样例
├── include                      # 模板头文件
├── python                       # python类框架
├── scripts                      # 脚本
├── tests                        # 测试
└── tools                        # 工具
```

## 💻 软硬件配套说明

CATLASS所需的软硬件环境依赖如下：

- 昇腾产品：
  - Atlas A2系列产品
  - Atlas A3系列产品
  - Ascend 950PR&950DT系列产品
- CPU架构：`aarch64`/`x86_64`
- 系统：CANN支持的Linux（进行[兼容性查询](https://www.hiascend.com/hardware/compatibility)）
- CATLASS C++ 软件依赖：
  - `gcc` >= 7.5, < 13.0
  - `cmake` >= 3.16
  - `python` >= 3.10, < 3.14
- CATLASS Python 软件依赖请参考[CATLASS Python README](./python/tla_dsl/README.md)
- 若编译阶段出现找不到C++标准头文件/标准库等环境类报错，请先参考[常见问题（FAQ）](./docs/zh/FAQ.md)

不同CATLASS发行版可支持的硬件平台及所需的最低[CANN](https://www.hiascend.com/zh/cann/download)版本如下表：

| CATLASS版本                                                                                                       | 最低支持CANN包版本                                                                                                                                                                                                            | 支持昇腾产品                                                                                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 当前                                                                                                                  | [8.5.0](https://www.hiascend.com/zh/cann/download?versionId=748)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品）<br>[9.2.0](https://www.hiascend.com/zh/cann/download)（**CATLASS Python** Ascend 950PR&950DT系列产品）     | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |
| [v2.3.0](https://gitcode.com/cann/catlass/releases/v2.3.0) | [8.5.0](https://www.hiascend.com/zh/cann/download?versionId=748)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品）<br>[9.2.0](https://www.hiascend.com/zh/cann/download)（**CATLASS Python** Ascend 950PR&950DT系列产品）     | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |
| [v2.2.0](https://gitcode.com/cann/catlass/releases/v2.2.0) | [8.5.0](https://www.hiascend.com/zh/cann/download?versionId=748)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品）<br>[9.2.0](https://www.hiascend.com/zh/cann/download)（**CATLASS Python** Ascend 950PR&950DT系列产品）     | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |
| [v2.1.0](https://gitcode.com/cann/catlass/releases/v2.1.0)~[v2.0.0](https://gitcode.com/cann/catlass/releases/v2.0.0) | [8.5.0](https://www.hiascend.com/zh/cann/download?versionId=748)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品）<br>[9.1.0](https://www.hiascend.com/zh/cann/download?versionId=796)（**CATLASS Python** Ascend 950PR&950DT系列产品）     | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |
| [v1.6.0](https://gitcode.com/cann/catlass/releases/v1.6.0)                                                            | [8.5.0](https://www.hiascend.com/zh/cann/download?versionId=748)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品）     | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |

<details>
<summary>更早版本的支持关系</summary>

| CATLASS版本                                                                                                       | 最低支持CANN包版本                                                                                                                                                                                                            | 支持昇腾产品                                                                                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [v1.5.0](https://gitcode.com/cann/catlass/releases/v1.5.0)                                                            | [8.2.RC1](https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.2.RC1)<br>[9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)（Ascend 950PR&950DT系列产品） | Atlas A2系列产品、Atlas A3系列产品<br>Ascend 950PR&950DT系列产品 |
| [v1.4.0](https://gitcode.com/cann/catlass/releases/v1.4.0)~[v1.2.2](https://gitcode.com/cann/catlass/releases/v1.2.2) | [8.2.RC1](https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.2.RC1)                                                                                                                              | [Atlas A2系列产品、Atlas A3系列产品](https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)                              |
| [v1.2.1](https://gitcode.com/cann/catlass/releases/v1.2.1)~[v1.0.0](https://gitcode.com/cann/catlass/releases/v1.0.0) | [8.2.RC1.alpha002](https://www.hiascend.com/developer/download/community/result?module=cann&cann=8.2.RC1.alpha002)                                                                                                            | [Atlas A2系列产品、Atlas A3系列产品](https://www.hiascend.com/document/detail/zh/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)                              |

</details>

- 若需使用`TorchNPU`进行精度测试等辅助开发，需要安装`cann-ops`包（如`cann-910b-ops`/`cann-a3-ops`/`cann-950-ops`）以调用其中的算子实现。在Ascend 950PR&950DT系列产品中，`cann-950-ops`仅在[CANN 9.0.0](https://www.hiascend.com/zh/cann/download?versionId=734)正式版及以上的版本提供。
- 为保证使用体验，请优先使用[CANN正式版](https://www.hiascend.com/zh/cann/download)，beta版本可能存在兼容性问题。

下述环境经测试支持[当前CATLASS](https://gitcode.com/cann/catlass)构建：

| 系统                           | `CANN`      | `gcc` | `cmake` | `python` |
| ------------------------------ | ----------- | ----- | ------- | -------- |
| Ubuntu 20.04.5                 | 8.5.0       | 9.3   | 3.16    | 3.10     |
| Ubuntu 22.04.5                 | 8.5.0       | 11.3  | 3.22    | 3.10     |
| openEuler 22.03 SP4            | 8.5.0       | 10.3  | 3.22    | 3.10     |
| Ubuntu 22.04.5 （编译950样例）  | 9.0.0 | 11.3  | 3.22    | 3.10     |

## 👥 合作贡献者

### [华南理工大学 陆璐老师团队](https://www2.scut.edu.cn/cs/2017/0629/c22284a328108/page.htm)

### 科大讯飞 研究院工程组

### [中国海洋大学 王胜科老师团队](https://it.ouc.edu.cn/wsk2/main.htm)

## 📝 相关信息

- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITYNOTE.md)
- [许可证](LICENSE)
