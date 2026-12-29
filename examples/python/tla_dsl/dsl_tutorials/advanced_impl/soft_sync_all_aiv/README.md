# AIV 软同步样例（soft_sync_all_aiv）

本目录不使用硬件接口 `tla.sync_all()`，而是基于 GM 工作区实现 4 个 AIV 核的
全核同步。工作区由 host 分配并在首次启动前清零；每个核只读写自身私有槽，槽内
记录本核的到达代数，等待阶段将整片工作区搬到 UB 求和，判断是否达到同步目标。

## 功能说明

### 同步需求

4 个 AIV 核各负责一行数据。核 `i` 先将 `src` 的第 `i` 行写入 `dst` 的第 `i`
行，同步后读取环上下一个参与核写入的 `dst` 行，搬到 `out` 的第 `i` 行。

问题在于：核 `i` 需要读取的数据由下一个参与核写入，核 `i` 无法确定该核何时完成
写入。硬件接口 `tla.sync_all()` 提供全核同步能力；本样例不使用该接口，而是在 GM
工作区上实现等价的同步语义。

### 实现方式

在工作区（GM，128 字节）中为每个核划分一个 32 字节（8 个 `int32`）私有槽。每个
核只读写自身私有槽，槽之间没有共享写入，因此不需要原子操作或锁。

每个槽内下标 0 的 `int32` 记录本核的到达代数（每次同步加 1）；初始值为 0，由
host 在首次启动前清零。

一次同步包含两个阶段：

1. **到达**：读取本核槽的代数，加 1 后写回。
2. **等待**：将 128 字节工作区整片读入 UB，累加参与核的槽代数，判断总和是否达到
   同步目标 `参与核数 * 本核到达代数`。

第一次同步时，各核到达后的代数为 1，核 0 的同步目标为 `4*1=4`：

```text
核 1、2 已到达，核 3 未到达：  1+1+1+0 = 3   未达到目标，重读
核 3 已到达：                 1+1+1+1 = 4   达到目标，放行
```

达到目标后，核 `i` 才读取环上下一个参与核的 `dst` 行。参与核按环相连，环长为
`aiv_num`：

```text
out[i] = src[(i + 1) % aiv_num]    # i < aiv_num
```

### 关键设计

**记录本核到达代数，而非全局到达总数。** 若记录全局到达总数，每轮同步前必须清零
工作区，否则上一轮计数会累加到下一轮。记录本核到达代数时，同步目标随代数递增：
第一代为 4，第二代为 8。kernel 内连续执行两代同步（`dst`/`out` 与 `dst2`/
`out2`）时复用同一块工作区，中途无需清零。

**判据使用「不小于」，而非「等于」。** 各核进度不同：核 0 等待第一代（目标 4）
时，核 1 可能已完成第一代并进入第二代，其槽代数为 2，核 0 求和得到
`1+2+1+1=5`。若判据为「等于 4」，核 0 将因总和单调递增而永久等待。

### 参与核数少于启动核数

`aiv_num` 是参与核数（`used_cores`，为 0 时取本次启动的 AIV 核数）。启动核数多于
参与核数时，非参与核照常执行完整 kernel、调用同步并将其槽代数加 1，但不计入
求和；其 `out`/`out2` 也不参与校验。因此 `generations` 中所有核均为 2，数据
校验只覆盖前 `aiv_num` 行。

### 仅检查输出正确性不足以证明同步阻塞

`dst`/`dst2`/`out`/`out2` 在 host 侧预填标记值（正常计算不会产生的值）；同步未
生效时，输出会残留标记值或读到未写完的数据。但输出正确只反映最终结果，不能证明
同步确实阻塞。

在 Ascend 950DT 上删除等待循环后，`soft-sync-all-aiv` 与 `soft-sync-all-aiv-core2`
两个用例各运行 3 次，共 6 次五项数据与槽检查全为 True；核间执行速度差异可能使结果
恰好正确。

因此样例提供 `--lag-core` 受控晚到：指定核按系统周期计数器等待 `--lag-cycles`
个刻度后再执行正常流程，等待结束时将探针写入本核槽下标 1，由 host 读取并校验。
`--lag-generation` 选择在第一代还是第二代屏障前等待。详见「受控晚到与探针」。

适用于多个 AIV 核在 GM 上存在先写后读依赖、且必须所有参与核到达后才能继续的
场景。

## 代码组织

```text
./soft_sync_all_aiv
├── soft_sync_all_aiv.py
└── README.md
```

| 组成部分 | 概述 |
| --- | --- |
| `soft_sync_all_aiv`（`@tla.jit`） | 同步本体：到达阶段读改写本核私有槽，等待阶段整片重读工作区求和，直到各槽代数之和达到同步目标。 |
| `slot_count`（`@tla.jit`） | 在 UB 上累加参与核的槽代数；只累加前 `aiv_num` 个槽。 |
| `lag_delay`（`@tla.jit`） | 晚到核按系统周期计数器等待，刻度数由 `--lag-cycles` 指定；循环条件依赖 `tla.arch.get_system_cycle()` 的计数差，不会被编译器消除。 |
| `soft_sync_all_kernel`（`@tla.kernel`） | 样板 kernel：同步前写本核行，同步后读环上下一个参与核的行，连续执行两代；`--lag-core` 指定的核在 `--lag-generation` 选择的屏障前等待，并将等待结束时的探针写入本核槽下标 1。 |
| `run` | host 侧分配 `src` / `dst` / `out` / `dst2` / `out2` / `workspace`，首次启动前清零工作区，校验输出、各槽代数与晚到探针。 |

## 实现要点

**工作区布局。** `workspace` 是一维连续的 `VectorLayout` 缓冲，长度为
`blocks * 8` 个 `int32`，每核占 32 字节（8 个 `int32`），核 `i` 的私有槽起始于
下标 `i * 8`。槽内下标 0 记录本核到达代数，其余位置保持 0。每个核只写自身私有
槽，槽之间没有竞争，因此到达阶段不需要原子操作。

**UB 缓冲复用。** kernel 在 `tla.vector()` 内分配一块同等大小的 UB 缓冲（128
字节，32 字节对齐），同样建成一维 `VectorLayout`，与 `workspace` 的 layout 一致，
`GM ↔ UB` 两端均为整块连续拷贝。到达阶段使用前 `SLOT` 个 `int32` 暂存本核槽
数据，等待阶段整块读取工作区镜像。两种用途不冲突：整片重读在写回 GM 完成
（`MTE3 → MTE2` 交接）后才开始，此时本核代数已计算完成，槽数据被覆盖不影响
结果。

`tla.allocate` 是编译期静态分配，因此该缓冲在 kernel 中只分配一次，两代同步共用。
若在同步函数内部分配，每次调用都会新增一块，UB 占用按调用次数累加。

**到达阶段顺序。**

1. 执行 `tla.pipe_barrier(tla.pipes.ALL)`，排空本核此前所有流水（含 `MTE3` 写）；
2. 将本核槽 DMA 到 UB（`MTE2`），经 `MTE2 → S` 交接后读取旧代数并加 1；
3. 经 `S → MTE3` 交接后 DMA 写回本核槽；
4. 经 `MTE3 → MTE2` 交接，确保写回完成后才允许后续整片重读。

**等待阶段顺序。** 将整片工作区 DMA 到 UB（`MTE2`），经 `MTE2 → S` 交接后在 UB
上累加参与核槽代数，再执行 `tla.pipe_barrier(tla.pipes.ALL)` 并判断：总和
**不小于** `参与核数 * 本核到达代数`。不满足则整片重读后再次判断；该 `while`
在前端降为 `scf.while`，是带回边的实际循环。

**整片 DMA 与逐槽读取。** 整片读取只需一次 DMA，读取后参与核的代数都在 UB 中，
求和为 UB 上的标量加法；逐槽从 GM 读取时每个槽需要一次访存。

**只在 AIV 上发射。** 整个 kernel 位于 `tla.vector()` 内，编译产物只在 AIV 上
执行，因此不需要判断当前核是 AIC 还是 AIV。

**`used_cores` 是运行时参数。** 传 0 时取 `tla.arch.block_num()`（本次启动的 AIV
核数）；传非 0 时使用传入值，参与核为下标 `0..used_cores-1` 的核。求和核数与
读邻居的环长均由它决定，不参与编译：不同取值编译出同一个 kernel（`cache_key`
相同）。非参与核读取邻居时回落到行 0，确保 `peer` 不超出 `blocks`。host 侧在
启动设备前校验 `0 <= used_cores <= blocks`，越界时打印 error 并返回 2，避免设备
因同步目标不可达而永久等待。

## 受控晚到与探针

输出正确性不能证明同步确实阻塞；受控晚到通过延迟一个核的到达，将等待行为转化为
可读取的数值。

`--lag-core` 指定编号为 N（`1..blocks-1`）的核为晚到核：该核在
`--lag-generation` 选择的屏障前按系统周期计数器等待 `--lag-cycles` 个刻度
（默认 100 万），等待时长应数倍于其余核完成两代同步的时间。等待由
`tla.arch.get_system_cycle()` 读取同一核的起始与当前计数、按计数差判断结束，
循环条件依赖每次读取的计数器值，不会被编译器消除。等待结束时，晚到核将探针
写入本核槽下标 1（下标 0 仍记录本核到达代数，语义不变）。

`--lag-generation` 取 1 或 2，默认 1：

- 取 1 时，晚到核在第一代同步前等待，探针记录核 0 当前的到达代数。
- 取 2 时，晚到核在第一代同步之后、写 `dst2` 之前等待，探针记录核 0 的 `out2`
  首元素。

各配置下的观测值互斥：

- 晚到核参与同步（如 `--lag-core 3`，四核全部参与）：核 2 的 `out` 依赖晚到核
  写入的 `dst` 行，同步正确时核 2 必须等待核 3 完成写入，`out_ok=True`；删除等待
  循环后核 2 读到标记值，`out_ok=False`。同时核 0 应停留在第一代，探针值为 1；
  若未等待，核 0 已完成两代，探针值为 2。
- 晚到核不参与同步（如 `--used-cores 2 --lag-core 2`）：核 0/1 不等待该核，应在
  其到达前完成两代同步，探针值为 2；若同步目标错误地包含全部启动核，核 0 会
  停留在第一代，探针值为 1，用例失败。
- 第二代等待（如 `--lag-core 3 --lag-generation 2`）：核 0 应停在第二代屏障，
  `out2` 保持预填标记值，探针值等于 `SENTINEL - 2`；若仅跳过第二代等待，核 0
  已完成两代并写入 `out2`，探针读到写入值，且依赖晚到核 `dst2` 行的核 2 读到
  标记值，`out2_ok=False`。
- 第二代不参与（如 `--used-cores 2 --lag-core 2 --lag-generation 2`）：核 0 在
  晚到核到达前已完成两代并写入 `out2`，探针读到 `out2` 首元素；若同步目标错误
  地包含全部启动核，核 0 停在第二代屏障，探针值为 `SENTINEL - 2`，用例失败。

探针值由 `lag_obs_ok` 单独校验；`slots_ok` 的零值检查豁免槽内下标 1。`lag_core=-1`
关闭晚到，探针与豁免同时关闭，行为与未启用晚到的用例一致。

**晚到核读取核 0 代数前需多次重读整片工作区（样例取 64 次）。** 核 A 写入 GM 的
数据，核 B 立即读取可能得到旧值。实测重读 1 次与 8 次均读到 0，重读 20 次以上
才稳定。重读不影响判据：核 0 无论停留在第一代（1）还是完成两代（2），读数均
非 0。第二代探针读 `out2` 首元素时正确等待的期望值恒为预填标记值，不依赖重读
稳定。

## 参数说明

| 参数 | 方向 | 说明 |
| --- | --- | --- |
| `src` | 输入 | GM，形状 `[blocks, tile]`，`int32` |
| `dst` / `dst2` | 中间缓冲 | GM，形状同上，预填不同的标记值；同步前写、同步后读 |
| `out` / `out2` | 输出 | GM，形状同上，预填标记值 |
| `workspace` | 输入/输出 | GM，一维 `VectorLayout`，长度 `blocks * 8`，`int32`，每核一个 32 字节私有槽，首次启动前清零；晚到核将探针写入本核私有槽下标 1（第一代记录核 0 的到达代数，第二代记录核 0 的 `out2` 首元素），其余位置保持 0 |
| `used_cores` | 输入 | 参与同步的核数，运行时标量，取值 `0..blocks`，0 表示取本次启动的 AIV 核数 |
| `lag_core` | 输入 | 受控晚到核编号，取值 `-1` 或 `1..blocks-1`，`-1` 关闭；等待结束时将探针写入本核槽下标 1 |
| `lag_cycles` | 输入 | 晚到核按系统周期计数器等待的刻度数，默认 100 万；`lag_core=-1` 时忽略 |
| `lag_generation` | 输入 | 晚到核在第几代屏障前等待，取值 `1` 或 `2`，默认 1；决定探针内容 |

`soft_sync_all_aiv` 使用四个 `Flag` 描述流水交接，由 kernel 创建后传入：

| Flag | 流水交接 |
| --- | --- |
| `slot_in` | `MTE2 → S`：本核槽 DMA 到 UB 后读取代数 |
| `slot_out` | `S → MTE3`：代数加 1 后写回本核槽 |
| `slot_ack` | `MTE3 → MTE2`：写回完成后允许整片重读 |
| `bulk_in` | `MTE2 → S`：整片工作区 DMA 到 UB 后求和 |

除这四个 Flag 外，`soft_sync_all_aiv` 还接收 kernel 分配的 UB 缓冲 `ub_workspace`
（一维 `VectorLayout`，长度 `blocks * 8`，32 字节对齐）和 GM 工作区。UB 缓冲由
调用方管理，整个 kernel 只分配一次，两代同步共用；同步函数只借用、不重新分配，
因此 UB 占用不随调用次数增加。

`block_num` 是启动的 AIV 核数（`artifact(..., block_num=blocks)`），`used_cores`
是参与同步的核数。样例固定启动 `blocks=4` 个核，host 侧要求
`0 <= used_cores <= blocks`，因此同步目标一定可达。启动核数多于 `used_cores` 时，
非参与核照常执行、写 `dst`/`dst2`、调用同步并累加自身槽代数，但不计入求和，
达到目标即放行；其 `out`/`out2` 与槽代数不参与校验。

## 约束说明

| 维度 | 说明 |
| --- | --- |
| 产品 / arch | Ascend 950PR，`--npu-arch 3510` |
| dtype | `int32` |
| 数据布局 | 工作区与 UB 中转缓冲均为 `VectorLayout`（一维连续） |
| 样例规模 | 4 个 AIV 核，每核 16384 Element |
| 同步范围 | 只统计 AIV 核 |
| `used_cores` 范围 | `0 <= used_cores <= blocks`，host 侧校验，越界返回 2 |
| `lag_core` 范围 | `-1` 或 `1..blocks-1`，host 侧校验，取 0 或越界返回 2（探针读取核 0 的状态，晚到核不能是核 0） |
| `lag_cycles` 取值 | 晚到核按系统周期计数器等待的刻度数，默认 100 万；等待时长不足时探针值受核间偏斜影响而落入错误分支（`lag_obs_ok` 抖动），真机上从大往小调整，出现抖动后取 10 倍余量 |
| `lag_generation` 范围 | `1` 或 `2`，host 侧校验，其他值返回 2 |
| `slot_count` 展开槽数 | `slot_count` 固定展开 4 个槽，与 `BLOCKS` 绑定；修改 `BLOCKS` 需同步扩展 |
| 工作区复位 | 只需首次启动前清零，同一 kernel 内可连续复用 |

## 运行方式

在 CATLASS 仓库根目录执行：

```bash
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0 --used-cores 4
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0 --lag-core 3
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0 --used-cores 2 --lag-core 2
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0 --lag-core 3 --lag-generation 2
python examples/python/tla_dsl/dsl_tutorials/advanced_impl/soft_sync_all_aiv/soft_sync_all_aiv.py --device 0 --used-cores 2 --lag-core 2 --lag-generation 2
```

输出示例（`--used-cores 0`）：

```text
--- soft_sync_all_aiv blocks=4 tile=16384 slot=8 used_cores=0 lag_core=-1 lag_cycles=1000000 lag_generation=1 ---
dst_ok=True out_ok=True dst2_ok=True out2_ok=True slots_ok=True lag_obs_ok=True generations=[2, 2, 2, 2]
```

输出行另有 `cache_key` 字段（编译缓存键），与 kernel 源码绑定，具体值随代码变化。

## 验证结果

设备端自验（Ascend 950DT，4 个 AIV 核，每核 16384 Element）：

| 场景 | 实测 |
| --- | --- |
| `--used-cores 0` | 六项检查全 True，`generations=[2, 2, 2, 2]` |
| `--used-cores 4` | 同上，`cache_key` 相同 |
| `--used-cores 3` | 六项检查全 True，`generations=[2, 2, 2, 2]`，`cache_key` 相同；数据只校验前 3 行，核 3 照常调用同步、代数也到 2，但不计入同步目标与参与核校验 |
| `--used-cores 2` | 六项检查全 True，`generations=[2, 2, 2, 2]`，`cache_key` 相同；数据只校验前 2 行，核 2/3 照常调用同步但不计入同步目标 |
| `--used-cores 5` / `-1` | 打印 `error: --used-cores must be in [0, 4], got N`，返回 2，不启动设备 |
| `--lag-generation 3` | 打印 `error: --lag-generation must be 1 or 2, got 3`，返回 2，不启动设备 |

四行合法配置的 `cache_key` 相同（具体值随 kernel 源码变化），说明 `used_cores`
与 `--lag-core` / `--lag-cycles` / `--lag-generation` 一样都是运行时参数而非编译期常量。

**晚到核用例（`--lag-core`）。** 探针记录等待结束时核 0 的状态：第一代记录到达代数，
第二代记录 `out2` 首元素，正确行为只有两种互斥取值，任何同步实现缺陷都会使探针或
数据判据落入错误分支：

| 场景 | 判据与预期 | 反例 |
| --- | --- | --- |
| `--lag-core 3` | `out_ok` / `out2_ok` 为 True（核 2 等到核 3 写完）；探针 `ws[3, 1] == 1`（核 0 第一代等待核 3） | 删除等待循环：`out_ok=False`、`out2_ok=False`、探针值为 2，`lag_obs_ok=False`，退出码 1 |
| `--used-cores 2 --lag-core 2` | 探针 `ws[2, 1] == 2`（核 0 在核 2 到达前完成两代）；数据判据照常 | 同步目标错误地包含四核：核 0 停留在第一代，探针值为 1，`lag_obs_ok=False`，退出码 1 |
| `--lag-core 3 --lag-generation 2` | `out2_ok` 为 True（核 2 等到核 3 写完 `dst2`）；探针 `ws[3, 1] == SENTINEL - 2`（核 0 停在第二代屏障） | 仅跳过第二代等待：`out2_ok=False`、探针为核 0 写入值，`lag_obs_ok=False`，退出码 1 |
| `--used-cores 2 --lag-core 2 --lag-generation 2` | 探针 `ws[2, 1]` 为核 0 写入的 `out2` 首元素（核 0 在核 2 到达前完成两代）；数据判据照常 | 同步目标错误地包含四核：核 0 停在第二代屏障，探针为 `SENTINEL - 2`，`lag_obs_ok=False`，退出码 1 |

三个用例已接入 `tests/dsl_battery`（`soft-sync-all-aiv-lag`、
`soft-sync-all-aiv-core2-lag` 与 `soft-sync-all-aiv-lag-gen2`）。`--lag-cycles`
默认 100 万刻度；等待时长不足时，探针值可能因核间偏斜落入错误分支，导致
`lag_obs_ok` 抖动；真机上从大往小调整，出现抖动后取 10 倍余量。

等待循环不再被编译器消除：保留与删除 `lag_delay` 调用生成的 `lowered.mlir` 中
`tla_get_system_cycle.vector()` 调用分别为 5 处与 0 处，`kernel.o` 哈希不同。

对照实验（其余代码不变）：

| 对照 | 实测 |
| --- | --- |
| 保留软同步 | 六项检查全 True，`generations=[2, 2, 2, 2]` |
| 删除软同步 | 除未启用的 `lag_obs_ok`（恒 True）外五项全 False，`generations=[0, 0, 0, 0]`，连续三次一致 |
| 删除等待循环，运行 `--lag-core 3` | `out_ok=False`、`out2_ok=False`、`lag_obs_ok=False`，退出码 1 |
| 同步目标固定为四核，运行 `--used-cores 2 --lag-core 2` | 探针值为 1，`lag_obs_ok=False`，退出码 1；`--lag-generation 2` 同理 |
| 仅跳过第二代等待，运行 `--lag-core 3 --lag-generation 2` | `out2_ok=False`、`lag_obs_ok=False`，退出码 1；第一代用例仍通过 |

删除软同步后各槽代数保持 0，`slots_ok` 反映同步是否被调用过。槽代数只证明
「到达写入已发生」，不能证明「其他核在该核到达前一直等待」：删除等待循环而保留
到达计数时，槽代数照常推进到 2，`slots_ok` 仍为 True。同步是否真正阻塞以
`--lag-core` 时序用例为准；数据判据只作旁证——缺少同步时单块 UB 缓冲会被后续
搬运覆盖，`copy(dst[aiv_idx], ub)` 可能读到邻核数据、未写完的数据或标记值，结果
取决于核间时序；实测中曾出现 `dst2_ok=True`、其余检查为 False 的结果。

### 重读次数的实测

在 Ascend 950DT 上实测晚到核读取核 0 代数所需的重读次数（`--lag-core 3`，每个
配置运行 3～4 次）：

| 重读次数 | `lag_obs_ok` |
| --- | --- |
| 1 | False（读到 0） |
| 8 | False（读到 0） |
| 20 / 30 / 40 / 50 / 64 | 全部 True |

样例取 64 次。另外，将 4 字节标记扩展为 32 字节后也能读到，印证 DMA 读的最小
粒度为 32 字节。
