# 负载均衡矩阵乘

本样例在 Ascend 950PR&950DT系列产品上用 CATLASS Python 计算 `C = A @ B`。A、B 均支持行主序（`row`）或列主序（`col`），C 按行主序存储，逻辑形状分别为 (M, K)、(K, N)、(M, N)。三者使用相同的 FP16、BF16 或 FP32 类型，其中 FP32 输入在 Cube 上启用 HF32（`HF32_NEAREST_EVEN`）计算，核内均用 FP32 累加。

## 使用示例

按[快速开始](../../../../../../../python/tla_dsl/docs/zh/quick_start.md)安装 CATLASS Python、PyTorch 和 TorchNPU，在仓库根目录运行以下命令。

```bash
python examples/python/tla_dsl/tla/kernel/matmul/load_balance_matmul/load_balance_matmul.py --device 0
```

脚本用 PyTorch 在 CPU 上计算参考结果（FP32 输入先按 `HF32_NEAREST_EVEN` 舍入再做 FP32 矩阵乘，FP16、BF16 输入先转 FP32 矩阵乘再转回输出类型），再与 NPU 结果比较。校验通过时打印 `passed=True`，失败时返回退出码 1。

下面的例子用 BF16 计算三个维度都未对齐的矩阵乘，按列分组遍历输出块。

```bash
python examples/python/tla_dsl/tla/kernel/matmul/load_balance_matmul/load_balance_matmul.py \
    --device 0 --m 333 --n 444 --k 555 --dtype bf16
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--device` | 0 | NPU 设备号。 |
| `--m`、`--n`、`--k` | 3376、1396、4096 | 输出行数、输出列数、累加维度，均为正整数。 |
| `--layout-a`、`--layout-b` | `row`、`row` | 矩阵 A、B 的主序布局，均可选 `row` 或 `col`。 |
| `--dtype` | `f16` | 输入和输出类型，可选 `f16`、`bf16`、`f32`（`f32` 在 Cube 上启用 HF32）。 |
| `--mode` | `combined` | 选择下表中的一种调度模式。 |

## 调度原理

[tiling.py](tiling.py) 按输入形状、数据类型、Cube Core 数量和设备容量选择 M、N、K 分块和 swizzle 参数。当 M 大于 N 时使用 Zn 方向（`direction=0`），否则使用 Nz 方向（`direction=1`）。两种情况的分组宽度都是 `offset=3`。它从 `256*256` 的 M/N 候选块开始，使用负载均衡和空间判断逻辑。L1、L0A、L0B 和 L0C 容量由 `tla.arch.get_capacity_in_bytes` 查询。`do_tiling` 会继续根据 L1 的 M/N 分块和 L0A/L0B 容量选择 L0 的 M/N/K 分块。`load_balance_matmul.py` 使用这个结果分配 L1 和 L0 缓冲区，并把相同的 M/N 分块传给调度器。以默认形状和 28 个 Cube Core 为例，选择的 L1 分块为 `256*240*256`，L0 分块为 `256*240*64`。每个任务计算一个输出矩形，遍历完整的 K 维后直接写回 C。

A、B 在 L1 和 L0 使用双缓冲，每个缓冲区各有一把互斥锁（`tla.mutex`），内核用 `tla.mutex_guard` 保护 A、B 的搬运和计算。L0C 累加区通过 `unit_flag` 与结果写回同步：MMAD 中间步骤使用 `unit_flag=0b10`，K 维最后一步和 L0C 写回均使用 `unit_flag=0b11`，确保前一个任务写回完成后下一个任务才复用累加区。

[scheduler.py](scheduler.py) 在宿主机上计算调度参数。`NormalSwizzleScheduler.make_schedule` 使用传入的 M/N 分块构造与 `basic_matmul` 相同的 Zn/Nz 遍历，`LoadBalanceScheduler.make_schedule` 在此基础上增加边缘块调整和尾轮 M/N 拆分。每个调度对象的 `task_bounds` 方法将任务编号映射为起始行、起始列、高度和宽度。内核用 `tla.jit` 编译类内的映射逻辑，再用 `tla.get_tile` 按元素偏移读取 A、B 并写入 C。

| 模式 | 边缘分块调整 | 尾轮拆分 |
| --- | --- | --- |
| `baseline` | 关闭 | 关闭 |
| `edge` | 启用 | 关闭 |
| `tail` | 关闭 | 启用 |
| `combined` | 启用 | 启用 |

### 边缘分块调整

调度器按输入元素的字节数计算步长 `tile_step = max(16, 32 // element_bytes)`，单位为元素。当前内核运行时支持 FP16、BF16 和 FP32，三者对应的步长都是 16。

对 M、N 分别按基础分块大小 `tile` 计算分块数 `count = ceil(length / tile)`。当长度不能被 `tile` 整除且 `length > count * (tile - tile_step)` 时，调度器将部分块缩短一个步长，保持分块数不变。最后一块吸收余量。例如基础分块为 256、FP16 输入的 M 为 992 时，四块的高度从 256、256、256、224 调整为 256、256、240、240。

### 尾轮拆分

将输出块总数除以启动核数，余数记为 `tail`。当 `0 < tail <= core_num // 2` 时，每个尾轮块最多可分给 `core_num // tail` 个核。调度器根据剩余任务、可用核数以及各方向可容纳的 `tile_step` 块数选择拆分份数，并按 `tile_step` 对齐子块起点；窄边块切出的空子块由内核直接跳过。

例如 M 为 512、N 为 1280 时，输出有 10 个块。启动 8 个核后，首轮分配 8 个块，尾轮剩下 2 个块。每个尾轮块拆成 `2*2` 个子块后，8 个核各计算一个 `128*128` 的输出区域。

## 正确性验证

```bash
python examples/python/tla_dsl/tla/kernel/matmul/load_balance_matmul/load_balance_matmul.py \
    --device 0 --m 3376 --n 1396 --k 4096
```

脚本会从 NPU 硬件查询 Cube Core 数量，在 NPU 上运行一次内核，并将结果与 CPU 上的 FP32 参考矩阵乘结果比较。输出中的 `passed=True` 表示正确性验证通过。`--mode` 可以选择 `baseline`、`edge`、`tail` 或 `combined`。

## 性能对比

下表在空闲的 Ascend 950PR（`Ascend950PR_9579`，28 个 Cube Core，实测运行频率 1.65 GHz）上使用 `msprof op` 对比 `baseline` 与 `combined` 模式的性能。测试统一采用 BF16 数据类型与 `row`/`row` 布局，全部用例均通过精度校验；采集命令通过 `--aic-metrics=BasicInfo --warm-up=10 --kernel-name=load_balance_matmul_kernel` 读取 `OpBasicInfo.csv` 中的 `Task Duration`，每个模式连续采集 5 次取中位数。算力按 `2*M*N*K / 耗时` 折算，收益按 `(baseline 耗时 - combined 耗时) / baseline 耗时` 计算。不同硬件型号、CANN 版本与驱动环境下实测数值存在差异，以下结果供对照趋势参考。

```bash
msprof op --aic-metrics=BasicInfo --warm-up=10 --kernel-name=load_balance_matmul_kernel \
    python examples/python/tla_dsl/tla/kernel/matmul/load_balance_matmul/load_balance_matmul.py \
    --device 0 --m 3376 --n 1396 --k 4096 --dtype bf16
```

采集 `baseline` 数据时在上述命令末尾追加 `--mode baseline`。

| `M*N*K` | L1 分块 | 网格（尾轮块数） | `combined` 生效策略 | `baseline` 耗时（μs） | `combined` 耗时（μs） | `combined` 算力（TFLOPS） | 收益 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `3376*1396*4096` | `256*240*256` | `14*6`（0） | 边缘分块调整（M、N） | 124.96 | 118.41 | 326.1 | 5.2% |
| `4352*2304*40960` | `256*256*256` | `17*9`（13） | 尾轮拆分（`1*2`） | 2394.64 | 2232.67 | 367.9 | 6.8% |
| `3616*3616*8192` | `240*256*256` | `16*15`（16） | 边缘分块调整（M、N） | 698.68 | 631.73 | 339.1 | 9.6% |
| `3600*3600*8192` | `240*240*256` | `15*15`（1） | 尾轮拆分（`5*5`） | 654.70 | 600.70 | 353.5 | 8.2% |
| `4096*4096*8192` | `256*256*256` | `16*16`（4） | 尾轮拆分（`2*3`） | 805.55 | 755.57 | 363.8 | 6.2% |
| `4352*3600*8192` | `256*240*256` | `17*15`（3） | 尾轮拆分（`3*3`） | 771.02 | 722.13 | 355.5 | 6.3% |
| `2560*4608*8192` | `256*256*256` | `10*18`（12） | 尾轮拆分（`1*2`） | 565.88 | 526.31 | 367.2 | 7.0% |
| `2176*4352*8192` | `256*256*256` | `9*17`（13） | 边缘分块调整（M）+ 尾轮拆分（`1*2`） | 485.34 | 430.63 | 360.3 | 11.3% |
| `4864*2688*8192` | `256*256*256` | `19*11`（13） | 边缘分块调整（N）+ 尾轮拆分（`1*2`） | 646.05 | 600.36 | 356.8 | 7.1% |
| `2688*7936*4096` | `256*256*256` | `11*31`（5） | 边缘分块调整（M）+ 尾轮拆分（`2*2`） | 529.93 | 481.62 | 362.8 | 9.1% |

上表对应三类典型调度情况：

- 仅边缘分块调整生效（`3376*1396*4096`、`3616*3616*8192`）：输出块总数未触发尾轮拆分，但 M、N 长度不能被基础分块整除，且满足 `length > count * (tile - 16)`。缩短部分常规块后，最慢核的总工作量下降，实测耗时降低 5.2%～9.6%。
- 仅尾轮拆分生效（`4352*2304*40960`、`3600*3600*8192`、`4096*4096*8192`、`4352*3600*8192`、`2560*4608*8192`）：M、N 均对齐到基础分块，但尾轮块数落在 1～14（`core_num // 2 = 14`），`combined` 将尾轮块拆为 `1*2`、`5*5`、`2*3` 或 `3*3` 子块分摊到空闲核，实测耗时降低 6.2%～8.2%。
- 边缘分块调整与尾轮拆分同时生效（`2176*4352*8192`、`4864*2688*8192`、`2688*7936*4096`）：两项策略叠加减少核间负载差异，实测耗时降低 7.1%～11.3%。
