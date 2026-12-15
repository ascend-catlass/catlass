# TorchNPU Graph 样例

[English](README_en.md)

## 功能说明

[npu_graph.py](npu_graph.py) 用三个有依赖关系的 CATLASS SIMD 算子演示 TorchNPU Graph。输入 `x`、中心值 `center`、缩放因子 `scale` 和偏置 `bias` 是形状相同的 `float32` Tensor。三个算子依次执行：

| 步骤 | 算子 | 写入的结果 |
| --- | --- | --- |
| 1 | 逐元素减法 | `centered = x - center` |
| 2 | 逐元素乘法 | `scaled = centered * scale` |
| 3 | 逐元素加法 | `out = scaled + bias` |

`centered` 和 `scaled` 都留在 NPU 上，直接作为下一步的输入。参数由样例给定，不计算输入统计量。Eager 由 Python 逐个下发三个算子；Graph 在同一条 NPU 流上捕获这三次下发，然后用一次 `graph.replay()` 执行整条链。样例不做算子融合，回放仍执行三个算子。

## 使用示例

支持产品型号：Ascend 950PR&950DT系列产品。参考 [CATLASS Python 快速开始](../../../../../python/tla_dsl/docs/zh/quick_start.md) 准备环境，在项目根目录运行：

```bash
python examples/python/tla_dsl/dsl_tutorials/npu_graph/npu_graph.py --device 0 --shape 16 32
```

`--shape` 默认为 `128`，接受空格分隔的正整数维度，元素总数不超过 8192。每组执行一次完整的三算子链。程序比对两级中间结果和最终输出后，打印三项耗时：

- `Eager`：逐个下发三个算子的稳态单组耗时。
- `Graph first run`：构图加首次回放的耗时，不含捕获前的 CATLASS JIT 编译；包含捕获过程中发生的首次加载开销。
- `Graph replay`：复用已构建的图时的稳态单组耗时，并给出 `Eager / replay` 倍率。

样例在首次下发时直接捕获，不先运行 Eager。计时结束后，样例用 `x.copy_()` 依次换入 `x + 8` 和 `x - 4` 两组数据，不更换缓冲区，也不重新构图。每次都用同一个图回放并校验新结果。换入数据和校验均不计时。`--warmup` 只控制稳态计时前不计时的执行次数，可设为 `0`。

## 接入已有算子

下面的接入代码参考 [TorchNPU 官方捕获与回放测试](https://github.com/Ascend/pytorch/blob/0b483ce8dfd62a8014013be6f2ec7bd61031dc18/test/npu/test_aclgraph_multi_stream.py#L129-L191) 中的写法：捕获一次，每批回放前用 `copy_()` 更新原输入缓冲区。这里将测试中的计算替换为同一条流上的三个 CATLASS 算子，不依赖导入样例文件。

先选定 NPU 设备，分配并绑定输入、中间结果和输出缓冲区，完成 `tla.compile()`。`subtract`、`multiply`、`add` 是已编译的算子，`tla_*` 是绑定后的 Tensor；`static_x` 是 `tla_x` 绑定的原输入，`batches` 提供与它同形状、同数据类型的输入。

```python
from torch_npu import npu


def launch():
    subtract(tla_x, tla_center, tla_centered, block_num=1)
    multiply(tla_centered, tla_scale, tla_scaled, block_num=1)
    add(tla_scaled, tla_bias, tla_out, block_num=1)


npu.synchronize()
stream = npu.Stream()
graph = npu.NPUGraph()
with npu.graph(graph, stream=stream):
    launch()

for batch in batches:
    with npu.stream(stream):
        static_x.copy_(batch)
        graph.replay()
    stream.synchronize()
    # 在下一批覆盖输出缓冲区前读取本批结果。
```

捕获前的 `npu.synchronize()` 等待输入准备完成，不执行算子链。捕获区域只做下发；编译、显式分配设备缓冲区、将结果读回主机和同步放在区域外。三个算子在同一条流上按顺序执行，无需在算子之间插入主机同步。

### 使用约束

- 本样例只演示固定形状的回放：保持算子序列、Tensor 形状和数据类型不变，保留编译产物和捕获时的缓冲区，只原地更新输入值。不演示动态参数更新。
- **包含 `tla.print()` 的 CATLASS kernel 不支持 `NPUGraph` 图模式。** 打印路径在每次下发后需要单独调用 `acl.rt.synchronize_stream()`，等待并读取调试输出；捕获期间不能执行这次流同步。调试打印时使用 Eager，切换到图模式前移除 kernel 中的打印。
