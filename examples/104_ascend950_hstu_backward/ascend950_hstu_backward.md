# HSTU Backward 算子设计方案

## 一、设计概述

HSTU backward 面向 Ascend 950，采用 packed TND 布局，支持 `fp16`、`bf16`、可选 RAB，以及 no-mask 和 bottom-right causal 两种 mask 模式。同一 batch 内，各样本的 Q/K 序列长度可独立变化。`Dqk` 和 `Dv` 在编译时分别固定，两者均为 16 的正整数倍，最大为 256。

整体采用一次 `MIX_AIC_1_2` Kernel 启动，由 AIC 完成矩阵计算，AIV 完成激活、mask、梯度转换与写回。以 `(batch, head, K Tile)` 为工作单元，固定 K/V 块并遍历相关 Q 块，在片上复用数据、累加 dK/dV，通过 FP32 工作区汇总 dQ。

## 二、整体架构

方案沿用 CATLASS 的分层结构：

| 层级 | 主要职责 |
|---|---|
| 样例 Host | `hstu_backward_tiling.h` 按编译期头维度确定分块模板，在运行时校验输入、规划工作区并按 dtype 和 mask 分派；`hstu_backward.cpp` 管理资源并直接启动 Kernel |
| `Gemm::Kernel` | 分配工作，组织 Q/K 分块循环、AIC/AIV 协作和梯度汇总 |
| `Gemm::Block` | 完成 QK、GV、dQ、dK、dV 五类矩阵计算 |
| `Epilogue::Block` | 完成 RAB、mask、SiLU 及其导数计算，以及梯度转换和写回 |

各 Block 共享一个 `Arch::Resource`，统一使用 L1、L0 和 UB 片上存储。Host 根据输入形状和序列偏移计算启动核数和工作区大小；每次启动前，在同一 stream 上异步清零 dQ 工作区。启用 RAB 时，若有因果掩码或任一样本未填满输出的 Q/K 维度，还会将 dRAB 清零，以覆盖内核跳过的位置。无掩码且所有样本均填满输出时，内核直接写入全部 dRAB 元素。

## 三、计算流程

对每个 batch 和 head，设 `dO` 为上游输出梯度，主要计算关系如下：

```text
X    = alpha * (Q @ K^T + RAB)
A    = silu_scale * MASK * SiLU(X)
GV   = dO @ V^T
dP   = alpha * silu_scale * MASK * SiLU'(X) * GV
dQ   = dP @ K
dK   = dP^T @ Q
dV   = A^T @ dO
dRAB = dP
```

未启用 RAB 时省略该项及 dRAB 输出。Q/K/V、dO 和对应梯度采用 packed TND 布局，由 `seqOffsetsQ/K` 标识各 batch 的 token 范围。

单个 K Tile 的执行过程为：

1. 将 K/V 块载入 L1，在当前工作单元内复用。
2. 分块加载 Q/dO，由 AIC 计算 QK 和 GV。
3. AIV 应用可选 RAB 和掩码，并计算 SiLU 及其导数，生成 A、dP 和可选的 dRAB。
4. AIC 根据 A、dP 计算 dV、dK、dQ；dV/dK 在片上累加，dQ 累加到共享工作区。
5. 完成所有有效 Q 块后，将该 K 块的 dK/dV 写回。

矩阵乘累加和 Score 中间运算使用 FP32；供后续矩阵计算使用的 A、dP，以及最终梯度，使用输入数据类型。

## 四、任务调度与 Tile 配置

每个 `(batch, head, K Tile)` 由一个 AIC 及其配对的两个 AIV 处理。调度器根据有效 Q Tile 数量分配工作，平衡不同序列长度和 mask 带来的负载差异。

对于多 batch、各 batch 的 Q/K 分块数量均达到最大值的 no-mask 输入，在任务数量充足且满足核心配对条件时，相邻两个 AIC 分担同一连续任务区间中的不同 K Tile，使其访问的 dQ 工作区更集中。其余输入采用通用任务分配。每个 K Tile 的 dK/dV 始终由唯一工作单元产生。

编译器根据 `HSTU_BACKWARD_HEAD_DIM_QK` 和 `HSTU_BACKWARD_HEAD_DIM_V` 选择分块模板。

| 配置 | 适用条件 | Q Tile | K Tile |
|---|---|---:|---:|
| D128 | `max(Dqk,Dv) <= 128` | 128 | 128 |
| D256 | `128 < max(Dqk,Dv) <= 256` | 128 | 64 |

配置名称表示分块方案，矩阵计算使用本次构建的 `Dqk` 和 `Dv`。D256 的满 Q 块以 128 行完成 QK/GV 计算，尾 Q 块和 dQ 按最多 64 行分段处理。

no-mask 与 bottom-right causal 均在各自的有效 Q Tile 区间内按 K Tile 奇偶交替正向、反向遍历，并按双缓冲 stage 追踪同一 `(batch, head)` 下已驻留 L1 的 Q/dO 块，在跨 K Tile 命中时直接复用。

## 五、片上资源与流水

- **K/V 复用**：K/V 块常驻 L1，供当前工作单元中的多个 Q 块使用。
- **dK/dV 累加**：梯度保留在 L0C，完成当前 K 块后统一写回。
- **双缓冲与预取**：Q/dO、A/dP、AIV Score 工作区以及启用 RAB 时的 RAB 输入均使用双缓冲；已完成读取的 Q/dO 缓冲区提前装入后续数据，与当前 dQ 计算重叠。
- **向量融合与布局直出**：RAB、缩放、mask、SiLU 及其导数在寄存器中连续完成，并复用中间结果。无 RAB、D128 配置（`Dqk`、`Dv` 均为 16 的正整数倍且 `<= 128`）的完整 `128x128` 全有效块（含 no-mask 与 causal 全有效块），由 AIC 直接输出 NZ 布局 QK/GV 至 UB，AIV 按同序连续向量读写并直接产出 zN 布局 A/dP；其余完整块（含启用 RAB 或 causal 边界满块）在寄存器内 Pack 生成后续矩阵计算所需的 zN 布局，其中启用 RAB 的完整块将 dRAB 写入独立行主序 UB 缓冲区后再异步写回 GM，尾块则通过行主序缓冲区仅搬运有效区域。
- **缓存分工**：D256 长序列场景（`Lq >= 4096`）对只读 Q/dO 关闭 L2 缓存提示，dQ 工作区保留默认缓存策略。

启动阶段 AIC 与配对 AIV 使用独立事件完成 Score 双缓冲就绪握手，与循环内数据就绪事件隔离；运行期缓冲区按“写入完成 → 通知消费者 → 读取完成 → 下一次覆盖”的顺序复用，矩阵计算、向量计算与数据搬运交错执行。

## 六、RAB 与 mask

RAB 采用 `[B,H,maxLq,maxLk]` 布局，按当前 Q/K 块的有效区域加载。每个 dRAB 元素由对应工作单元直接写回，无需跨核归约；实际序列范围外和 mask 无效区域保持为零。

在 Ascend 950PR、CANN 9.1.0-beta.1 上，用 msprof 采集 FP16、`B=2`、`H=4`、`Dqk=Dv=64`、`maxLq=maxLk=2048`、启用 RAB 的设备任务时间。每种配置运行 25 次，去掉前 5 次，取后 20 次的中位数。两条序列均为 Q/K 长度 2048 且无掩码时，省去了一次 64 MiB 的 dRAB 清零，原清零任务耗时 3.68 ms。因果掩码、Q 长度为 `[1024, 2048]`、K 长度为 `[1536, 2048]` 时仍需初始化跳过的位置，当前全量清零任务耗时 3.42 ms。

| 模式 | 参数 `(window_size_left, window_size_right)` | 有效范围 |
|---|---|---|
| no-mask | `(-1,-1)` | 实际 Q/K 序列范围内的全部元素 |
| bottom-right causal | `(-1,0)` | `k_local <= q_local + (Lk - Lq)` |

其中 `Lq`、`Lk` 为当前 batch 的实际长度。Tile 按有效范围分为全无效、全有效和边界三类，分别执行跳过、直接计算和逐元素 mask 处理；尾块仅写回有效区域。

## 七、dQ 汇总与 Kernel 尾部处理

各 K Tile 对同一 Q 区域产生的 dQ 局部贡献，通过 FP32 AtomicAdd 累加到单份 `dqAccum` 工作区，其内部布局为 `[H,totalQ,Dqk]`。

所有 AIC 完成工作后，通过 `DQ_ACCUM_READY_FLAG` 通知配对 AIV。全部 AIV 执行 `SyncAll()`，随后按 Q token 范围分工，读取汇总结果、转换为 `fp16` 或 `bf16`，并以 packed TND 布局 `[totalQ,H,Dqk]` 写回 `qGrad`。

dQ 汇总与转换在同一次 Kernel 内完成，最终输出 dQ、dK、dV 及可选的 dRAB。
