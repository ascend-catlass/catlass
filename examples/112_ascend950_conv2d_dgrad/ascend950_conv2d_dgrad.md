# Conv2D Dgrad 静态实现

## 计算关系

根据输出梯度 dY、权重 W 和前向输入形状计算普通卷积的输入梯度 dX。单轴坐标满足：

```text
t = input_coordinate + padding_before - kernel_coordinate * dilation
output_coordinate = t / stride
有效条件：t >= 0，t % stride == 0，output_coordinate < output_size
```

2D 以深度为 1、深度卷积核/stride/dilation 为 1、深度 padding 为 0 的视图复用 3D 逻辑。通道布局和实际跨度不由 shape 猜测；各模式使用明确的布局类型。

## 数据流

`Packed` 先展开 stride 对应的 dY 空洞，再打包 dY 和反序权重，将 dgrad 表达为 stride=1 的卷积，直接写回 dX。

```text
dY GM -> 展开/打包 -> packed dY GM -> L1 -> L0A
                                               MMAD (FP32) -> L0C -> Fixpipe -> dX GM
 W GM -> 反序打包 -> packed W GM  -> L1 -> L0B
```

每轴有效卷积核跨度为 `extent = (kernel - 1) * dilation`，转换后 padding 为 `extent - padding`。展开后的 dY 轴长为 `(output - 1) * stride + 1 + remainder`；`remainder` 是前向输出尺寸计算的除法余数，覆盖 stride 的尾部空洞。不能用非负对称 padding 表达的形状交给 Gather。

`Gather` 根据原始卷积坐标取数和补零，不反转原始权重。`GatherTile` 同时控制空间行数、输入通道块和归约块。向量寻址适用范围之外保留单行兜底，支持分组及非对称 padding。各任务独立写回，无需原子加或跨核归约。

`Pointwise` 在单位卷积核、stride=1、padding=0 的契约内，将权重转置视图与 dY 组装为 GEMM。M 为 Cin、N 为空间体积、K 为 Cout，逐 batch 启动；不需要输入打包或 GM 工作区。

## 分层职责

| 层级 | 职责 |
| --- | --- |
| Example | 静态配置、类型组装、Host 几何/容量检查、工作区规划、Kernel 启动及数据比较 |
| Kernel | 多核任务分配、转换 Kernel 的任务划分、Block 调用 |
| Block | 卷积归约、片上资源、搬运与计算流水的同步 |
| Tile | GM/UB/L1/L0 搬运、清零、布局转换、矩阵乘和输出转换 |

每个 example 的 `.cpp` 保留静态配置和按空间维数实例化的入口。`examples/common/dgrad_operation.hpp` 通过 `Rank` 统一 CLI 解析、Torch 维度映射、组件类型组装、参数构造及启动顺序，使用原有 Device 适配器。`dgrad_geometry.hpp` 保存共用几何、寻址条件、工作区布局和 Torch 参数映射。2D 以深度为 1 的视图复用 `block_conv3d_dgrad.hpp` 和 `basic_conv3d_dgrad.hpp`，不保留平行的 2D Block/Kernel 实现。转换的设备实现仍属于 Kernel/Tile。未新增公共 Tile hpp 或 Device 接口。

## 静态配置与边界

`StaticTiling` 的配置见 [README](README.md#公共组件与静态配置)。修改模式或分块后重新编译。
默认模式为 Packed；运行时检查该 shape 是否满足布局、指令字段和 L1 容量契约，不搜索替代性能配置。超出快速路径契约的合法形状使用 Gather，非法卷积参数在 launch 前拒绝。L0 分块对齐和容量在编译期检查。

Packed 工作区按 512 Byte 对齐，包含 packed dY、packed W 与零 bias。每次调用重新打包，不缓存权重，不分配完整 dX 中间副本。CLI 管理工作区；optest 使用既有 Torch 工作区分配回调，沿当前流完成使用后释放。Gather 与 Pointwise 不使用 GM 工作区。

主样例保留可配置的共用优化路径与合法参数兜底，不按具体 shape 编码性能特化。其他底层性能模板保持原位，历史性能分支的配置、离线筛选和测试交付件不由主样例入口调度。

## 存储策略与历史实现边界

`PackedDgradStorage` 明确打包深度切片的布局、物理归约通道跨度和连续输出布局。Block 和 Kernel 使用有名策略属性，不通过数字区间选择 Raw、Compact 或 SmallC0 语义。此主提交接口只接受已实现的打包契约。Raw/SmallC0、Direct OIHW 和局部 stride=2 等额外专用配置由独立性能实现提供，不属于当前静态接口的三条可配置路径。
