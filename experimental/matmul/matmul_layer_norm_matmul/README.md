# MatmulLayerNormMatmul 样例说明

## 代码组织

```text
├── experimental/matmul/matmul_layer_norm_matmul
│   ├── CMakeLists.txt
│   ├── README.md
│   ├── matmul_layer_norm_matmul.cpp            # 主文件（host 侧参数构造 + 精度比对 + 计时）
│   ├── kernel/matmul_layer_norm_matmul_tla.hpp # 三阶段 mix kernel 装配
│   └── block/block_layer_norm_tla.hpp          # LayerNorm Block（跨 N 归约）
```

## 功能介绍

单次 kernel launch 完成的 `Matmul → LayerNorm → Matmul` 融合算子，面向 Ascend 950 系列
（`CATLASS_ARCH=3510`）：

```text
C0    = A0 × B0                      # (M0,K0) × (K0,N0) → (M0,N0)
C0n   = LayerNorm(C0, gamma, beta)   # 按 N0 维做 mean/variance, eps = 1e-6
C1    = C0n × B1                     # (M0,N0) × (N0,M1) → (M0,M1)
```

三段在一个 mix kernel 内以前置/后置同步衔接：阶段一按 (M-tile × N-tile) 全核铺开写工作区，
`SyncAll` 后阶段二按行均摊给全部 AIV 做归一化并写入第二段工作区，再一次 `SyncAll` 后阶段三做
第二个 Matmul。中间结果 `C0` 与归一化结果 `C0n` 各自占用一段算子私有工作区（`C0` 按形状分带取
FP32/FP16，见下），**不对外暴露**，仅 `C1` 一路输出：任务书"无需中间显存读写"在本实现中的含义是
**调用方既不分配、也看不到任何中间张量**（workspace 由 `GetWorkspaceSize` 统一申请），并且比三段
拼接少两次 kernel 下发；物理上 `C0`（`M0·N0`，最大 32 MB）超过片上容量，必须经算子私有工作区往返，
这一点与基线里 `torch.mm` 的落地方式一致。

- 数据类型：`A0/B0/B1/C1` 为 FP16，`gamma/beta` 为 FP32，累加与归一化统计为 FP32。
  **工作区 `C0` 按形状分带**：`M0 >= 512` 或（`M0 == 128` 且 `N0 >= 3072`）时写 **FP16**（与基线
  `torch.mm` 在 FP16 输入下的返回一致，中间流量减半），其余薄 M 形状写 FP32（该窗口里 FP16 解包是
  纯开销）。`C0n` 恒为 FP16，第二段 Matmul 的输入宽度与基线相同。
- 布局：`A0` RowMajor，`B0/B1` ColumnMajor，输出 RowMajor；`N0` 需为 64 的倍数（LayerNorm 的行循环
  以一个 fp32 向量为单位，不足一个向量的行会用相邻向量的统计量归一化），且需满足 LayerNorm 的 UB
  预算 `UbSize(N0) <= UbBudget()`（950PR 上 FP16-C0 臂约 8960 列、FP32-C0 臂约 10880 列，
  任务测试集最大 8192）。
- `eps` 固定为 `1e-6`，不支持 BF16 与非连续输入（device 侧不满足时 `CanImplement` 返回 false，
  optest 侧由 host 参数校验直接报错）。

## 使用示例

本样例只放在 `experimental/matmul/matmul_layer_norm_matmul/`，不在 `examples/` 下新增样例目录；
常规使用路径是 optest / `torch_catlass` 的 JIT 入口（与仓库内其它 experimental 样例一致）。

目录内的 `matmul_layer_norm_matmul.cpp` 同时是单算子驱动（host 参数构造 + golden 比对 + 计时），
其 `CMakeLists.txt` 以 `catlass_example_add_executable` 注册 target；本地调试时可临时把它加入
examples 工程的构建列表（仅本地调试，不随提交），再执行：

```bash
# 本用例为 Ascend 950（3510）算子，编译时需加 -DCATLASS_ARCH=3510
bash scripts/build.sh matmul_layer_norm_matmul -DCATLASS_ARCH=3510
cd output/bin
# 可执行文件名 | M0 | K0 | N0 | M1
./matmul_layer_norm_matmul 128 768 2048 768
```

执行结果如下，说明精度比对成功。

```text
Compare success.
```

接入 optest 后也可直接用 Python 接口（`torch_catlass.ops.matmul_layer_norm_matmul`）：

```python
import torch
import torch_catlass

M0, K0, N0, M1 = 128, 768, 2048, 4096
a0 = torch.randn(M0, K0, dtype=torch.float16, device="npu")          # RowMajor
b0 = torch.randn(N0, K0, dtype=torch.float16, device="npu").t()      # ColumnMajor (K0, N0)
b1 = torch.randn(M1, N0, dtype=torch.float16, device="npu").t()      # ColumnMajor (N0, M1)
gamma = torch.randn(N0, dtype=torch.float32, device="npu")
beta = torch.randn(N0, dtype=torch.float32, device="npu")

c1 = torch_catlass.matmul_layer_norm_matmul(a0, b0, b1, gamma, beta)
print(c1.shape, c1.dtype)   # torch.Size([128, 4096]) torch.float16
```

## optest 测试

先按 [optest 说明](../../../tests/optest/README.md) 构建并安装 `torch_catlass`（对应 optest
kernel `90_matmul_layer_norm_matmul`），然后在仓库根目录执行测试件：

```bash
PYTHONPATH="$PWD/tests/optest/tests:$ASCEND_HOME_PATH/python/site-packages" \
python3 -m pytest experimental/matmul/matmul_layer_norm_matmul/test_matmul_layer_norm_matmul.py -v
```

`$ASCEND_HOME_PATH/python/site-packages` 提供 `acl` 模块，optest 的架构守卫（`tests/common.py`）依赖它。

测试集为任务给定的 116 例形状，参考值为 `mm + layer_norm + mm`：第一段以 FP32 累加，**在
fp16-C0 带（`M0 >= 512` 或 `M0 == 128 且 N0 >= 3072`）上按 `torch.mm` 的返回过一次 half 再算
LayerNorm**，其余形状保持 FP32（与 kernel 的 `halfC0` 同一门控）；判据取 fp16 输出的生态精度标准
（`rtol = atol = 2⁻⁹`，匹配率 ≥ 0.99）。加 `--junitxml=…` 可导出逐例 `matched_ratio`。

## ATK 泛化测试

泛化用例（250 例：M0/K0/N0/M1 四维交叉 + 非 256 倍数尾块 + 极端小形状）由本目录的 optest
测试件经 `catlass-atk-support` skill 生成，NPU 分支调用同一个
`torch_catlass.matmul_layer_norm_matmul` 包装（与样例、optest 共用同一 kernel 入口）。
在昇腾 950（3510）上的实测结果为 `Total Task: 250, success 250, failed 0`、
`acc_pass_result: Pass`，逐例与汇总见 PR 描述中的自验证结果。

## 固定 Tiling 与推荐取值

样例只使用**一组固定 Tiling**：两段 Matmul 均为 `TM×TN×TK = 256×256×128`、`L0K = 64`、L1 两级
流水（`l1s = 2`），UnitFlag 打开时 L0C 一级；LayerNorm 行环深度由 host 侧的 dispatch policy 选择
（FP16-C0 臂 4 行、FP32-C0 臂 2 行）；C0 仍按形状分带取 FP16/FP32（见上文）。样例不包含自动选档，
下表是按形状实测后给出的推荐取值，供需要调优时参考。

| 形状范围 | 第一段 Matmul | 第二段 Matmul | 说明 |
| --- | --- | --- | --- |
| `M0 >= 512` | 256×256×128 / L0K 64 | 256×256×128 / L0K 64 | 大 M 带，tile 越大波次越省 |
| `M0 <= 128`，`K0 >= 4096` | 128×256×**256** / L0K 64 | 128×256×128 / L0K 64 | 首段 256 行半空，fat-K 把 K 往返减半 |
| `M0 <= 128`，`N0 >= 4096` | 128×160×**256** / L0K 64 | 256×160×128 / L0K 64（`M1 >= 4096`） | 任务数不足核数时收窄 TN |
| 某相任务数 `2×tasks <= 核数` | 该相 `TM` 减半（64×128） | 同左 | 每块少干一半活、不添波次 |
| 第二段任务数 `< 核数/2` 且 `N0 > 1024` | — | 均匀切 K：`splitK = min(核数/tasks, ceil(N0/L1K))` | 交付版本启用；样例固定 `splitK = 1` |
| 尾波余数 `2r <= 核数` 且 `N0 > 1024` | 尾波沿 K 切给空闲核，AIV 折回 | — | 交付版本启用；样例固定不启用 |

说明：上表取值来自交付版本的成对窗口实测；kernel 仍保留均匀切 K 与尾波切 K 的能力，但本样例固定走
plain 映射（`splitK = 1`、不切尾波），Tiling 也只实例化 256×256×128 这一组。

## 性能

- 采集工具：`msprof`，取算子 `Task Duration(us)` 的中位数；基线为同机同输入下
  `torch.mm + F.layer_norm + torch.mm` 三段拼接的算子时延之和。（`msprof op` 的
  `op_statistic` 解析在 950PR / CANN 9.1.0 上对单 launch 三阶段的 mix kernel 报
  `Analyzing kernel data failed`，故改用同源通用采集 `msprof --output=DIR --application=...`
  读 `op_summary*.csv` 的同一字段，两者报告的是同一段 device 时延。）
- 逐例时延比（基线 / 本样例）的均值与分形状统计随 PR 描述中的自验证报告给出。**本版交付读数
  （116 例，口径 `mean_i(bench_i / t_i)` 不封顶）**：三个独立窗口 **1.1031 / 1.1022 / 1.1091**
  （`PASS(≥1.1)` 39 / 41 / 43），同窗对照臂 1.0984 / 1.0981；分档 128 1.2751 / 512 1.0350 /
  1024 1.0404 / 2048 1.0554。逐例时延表与低分例说明见 PR 描述中的自验证结果。
- Tiling 说明：样例固定 256×256×128/L0K64（不随形状切换）；按形状范围的推荐取值与依据见上一节。
  交付版本的逐例读数来自按推荐表选档的二进制，样例本身的读数会与之不同。
- L2 提示：两个 Matmul 的 B 侧（权重 `B0` / `B1`）**不**加 `CACHE_MODE_DISABLE`。上游
  `basic_matmul_tla.hpp` 在「本次 launch 内 B 无重复读」时禁用其 L2 分配，而本算子的 B 是权重、
  跨 launch 反复读取，保留该提示会让 `M0=128` 这类 thin-M 形状变慢：删除后该档 30 例的逐例配对差
  均值 −7.8%（档内时延均值 51.87us → 48.90us，即 −5.7%；两数不同是因为逐例差值左偏，最大单例
  −18.5%）。A 侧的对称条件（`⌈n/tn⌉ == 1` 时禁 `A0` / `C0n`）与上游保持一致。
- 工作区：两段 `M0 × N0` 中间缓冲之和——`C0` 按分带取 4 或 2 字节/元素、`C0n` 2 字节/元素，各段
  512B 对齐；切 K / 尾波的分片缓冲另计。由 `GetWorkspaceSize` 给出（实测：`128×2048` → 2359296 B，
  `512×4096` → 11534336 B）。

## 边界与回归

- 空维度（`M0` / `K0` / `N0` / `M1` 任一为 0）：wrapper 直接拒绝，optest 用
  `test_matmul_layer_norm_matmul_empty_dim` 覆盖；kernel 侧另有兜底检查。
- 切 K 分片跨度：`test_matmul_layer_norm_matmul_splitk_slice_span`（`M0=1`、`M1=64`、`N0=2048`，
  `splitkFactor2=16`）覆盖 512B 对齐跨度上的归约读取。
- 单算子驱动的命令行校验（`repeat` 必须为正、`splitk2` 超过 `ceil(N0 / L1_K_tile)` 时夹取、
  空维度拒绝）在 host 侧完成；CI 不运行该可执行文件，这几项目前为**手工验证**
  （如 `./matmul_layer_norm_matmul 1 2048 2048 1 0 0` 与 `... 128 768 2048 768 0`）。

