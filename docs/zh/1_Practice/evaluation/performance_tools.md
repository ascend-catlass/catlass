# 在CATLASS样例工程进行性能调优

本文说明如何在CATLASS样例工程中使用性能工具完成采集与可视化。工具能力、参数全集与字段说明见文档；拿到数据后的瓶颈判据与优化手段见[性能瓶颈分析及优化手段](./bottleneck_analysis_and_optimization.md)。调测文档全景见[CATLASS功能性能调测](../08_evaluation.md)。

## 工具选型建议

| 阶段     | 推荐工具                      | 目的                                         |
| -------- | ----------------------------- | -------------------------------------------- |
| 初测性能 | `msprof op`（上板）           | 获取算子实际耗时和流水占比，判断性能是否达标 |
| 深入定位 | `msprof op simulator`（仿真） | 查看指令级流水图，定位断流原因               |
| 整网场景 | Profiling（`msprof`）         | 在整网上下文中分析算子性能                   |

## 性能调优工具简介

CANN对单算子与整网场景分别提供性能调优工具：**msProf**（`msprof op` / `msopprof`）与 **Profiling**（`msprof`）。

### msProf简介

msProf用于采集和分析运行在昇腾AI处理器上算子的关键性能指标，支持上板与仿真两种运行模式，以及可执行文件或算子二进制`.o`文件两种输入形式。官方用户指南（命令、参数、约束）见[msOpProf用户指南](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)；CSV字段与优化建议见[msOpProf模式性能数据](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md)。

### <a name="profiling-introduction"></a>Profiling简介

Profiling用于采集AI任务运行性能数据、昇腾AI处理器系统数据等。快速上手流程见[msProf快速入门](https://gitcode.com/Ascend/msprof/blob/master/docs/zh/quick_start/msprof_quick_start.md)；输出目录与各文件字段见[性能数据文件参考](https://gitcode.com/Ascend/msprof/blob/master/docs/zh/user_guide/profile_data_file_references.md)。

## <a name="msprof-single-operator-analysis"></a>用`msProf`进行单算子性能分析

以`00_basic_matmul`为例，演示基于msProf的性能分析过程。更多参数与注意事项以[msOpProf用户指南](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)为准。

### 上板性能采集

通过上板性能采集，可以直接测定算子在NPU卡上的运行时间，可判断性能是否初步达到预期标准。

#### `msprof op`使用示例

1. 参考[快速上手](../01_quick_start.md)，编译算子样例。
2. 使用`msprof op *可选参数* app [arguments]`格式调用msProf工具。

```bash
msprof op --application="./00_basic_matmul 256 512 1024 0"
```

常用参数如下：

| 参数             | 是否必选       | 说明                                         | 取值                          | 配套参数/注意事项            |
| ---------------- | -------------- | -------------------------------------------- | ----------------------------- | ---------------------------- |
| `--application`  | 可选（二选一） | 指定可执行文件/执行指令                      | 有效路径或命令                | 与 `--config` 互斥           |
| `--config`       | 可选（二选一） | 指定算子配置文件（JSON，文件内给出算子二进制 `.o` 路径） | 有效路径                      | 与 `--application` 互斥      |
| `--kernel-name`  | 可选           | 指定采集的算子名称（支持模糊匹配和多个采集） | 例：`"conv*"` 或 `"add\|mul"` | 需配合 `--launch-count` 使用 |
| `--launch-count` | 可选           | 设置最大采集算子数量                         | 大于或等于1的整数（默认 1，上限以工具版本为准）          | 需配合 `--kernel-name` 使用  |
| `--warm-up`      | 可选           | 预热次数（解决芯片未提频问题）               | 整数（默认 5）                | 小 shape 场景建议提高到 30   |
| `--output`       | 可选           | 指定数据输出路径                             | 有效路径（默认当前目录）      | 需确保路径可写               |

- ⚠ 注意事项
  - 工具默认会读取第一个算子的性能，使用example进行调测时可直接获取到结果；若接入其他工程，工程中可能存在其他算子（虽然只跑某一个算子的用例），如果性能分析时未通过`--kernel-name`指定算子名称，则可能读取不到结果。
  - 可设置环境变量`ASCEND_RT_VISIBLE_DEVICES`指定上板调测的Device Id号。

```bash
# 指定当前进程仅可使用Device Id为0，1，2，3的Device
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
msprof op ./00_basic_matmul 256 512 1024 0
```

#### 性能数据说明

性能数据文件夹结构示例：

```bash
├──dump                       # 原始的性能数据，用户无需关注
├──ArithmeticUtilization.csv  # cube/vector指令cycle占比，建议优化算子逻辑，减少冗余计算指令
├──L2Cache.csv                # L2 Cache命中率，影响MTE2，建议合理规划数据搬运逻辑，增加命中率
├──Memory.csv                 # UB，L1和主存储器读写带宽速率，单位GB/s
├──MemoryL0.csv               # L0A，L0B，和L0C读写带宽速率，单位GB/s
├──MemoryUB.csv               # Vector和Scalar到UB的读写带宽速率，单位GB/s
├──OpBasicInfo.csv            # 算子基础信息
├──PipeUtilization.csv        # pipe类指令耗时和占比，建议优化数据搬运逻辑，提高带宽利用率
└──ResourceConflictRatio.csv  # UB上的 bank group、bank conflict和资源冲突率在所有指令中的占比，建议减少/避免对于同一个bank读写冲突或bank group的读读冲突
```

各CSV字段的详细含义与优化建议，见官方[msOpProf模式性能数据](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_performance_data.md)。拿到`PipeUtilization.csv`等结果后如何判瓶颈，见[性能瓶颈分析及优化手段](./bottleneck_analysis_and_optimization.md#上板profiling分析流水情况)。

### <a name="performance-pipeline-simulation"></a>性能流水仿真

通过仿真，可以获得**流水图**、**指令与代码行映射**、**代码热点图**、**内存热点图**等可视化数据，以便进一步分析优化算子计算瓶颈。仿真模式官方详细说明见[msOpProf仿真用户指南](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md)。

#### <a name="msprof-op-simulator-example"></a>msprof op simulator使用示例

将 `CANN_TOOLKIT_DIR` 设为本机 CANN toolkit 的安装目录。先执行该目录下的 `set_env.sh` 加载 CANN 环境，使 Python 能导入 `acl`，再执行下面的命令。后续命令需在同一终端中执行。

```bash
CANN_TOOLKIT_DIR=/usr/local/Ascend/ascend-toolkit/latest
source "${CANN_TOOLKIT_DIR}/set_env.sh"
```

1. 编译脚本增加选项`--simulator`， 以`simulator`模式编译算子。按目标设备选择对应的编译命令。

    目标设备为 Atlas A2系列产品、Atlas A3系列产品时，执行以下命令。

    ```bash
    bash scripts/build.sh --simulator 00_basic_matmul
    ```

    目标设备为 Ascend 950PR&950DT系列产品时，使用 [43_ascend950_basic_matmul](../../../../examples/43_ascend950_basic_matmul/README.md) 样例，编译时需额外指定 `-DCATLASS_ARCH=3510`。

    ```bash
    bash scripts/build.sh --simulator 43_ascend950_basic_matmul -DCATLASS_ARCH=3510
    ```

    - 该选项会改变链接方式与生成的二进制（非仿真构建会额外链接 `ascend_hal`；不加该选项编译的程序在 `msprof op simulator` 下通常无法正确采集仿真数据）。执行仿真采集前必须使用该选项重新编译，并按编译输出设置第2步的仿真器环境变量。

2. 编译完成后，按第 1 步 `build.sh --simulator` 的输出，将命令中的占位符 `Ascendxxxyy` 替换为仿真器库目录及对应库文件路径。执行前，确认目录及其中的 `libruntime_camodel.so`、`libnpu_drv_camodel.so` 存在。若输出的目录不存在，在当前 CANN 安装目录中找到包含这两个库文件的 simulator `lib` 目录，并使用该目录。

    ```bash
    # 使用第 1 步输出的路径，或当前 CANN 安装中存在的仿真器库目录
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH
    export LD_PRELOAD=/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib/libruntime_camodel.so:/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib/libnpu_drv_camodel.so
    ```

3. 在 `output/bin` 下运行仿真。按目标设备选择对应的运行命令。命令行参数依次为可执行文件名、矩阵 m 轴、n 轴、k 轴和可选的 Device ID。

    目标设备为 Atlas A2系列产品、Atlas A3系列产品时，执行以下命令。

    ```bash
    cd output/bin
    msprof op simulator ./00_basic_matmul 256 512 1024 0
    ```

    目标设备为 Ascend 950PR&950DT系列产品时，仿真必须通过 `--soc-version` 指定实际查询到的 SoC 版本。

    ```bash
    cd output/bin
    SOC_VERSION=$(python3 -c "import acl; print(acl.get_soc_name())")
    msprof op simulator --soc-version="${SOC_VERSION}" ./43_ascend950_basic_matmul 256 512 1024 0
    ```

- ⚠ 注意事项
    - 若需要查看**代码热点图**，需要在`examples/CMakeLists.txt`的开始位置增加以下代码：

      ```cmake
      add_compile_options("SHELL:$<$<COMPILE_LANGUAGE:ASC>:-Xaicore-start -g -Xaicore-end>")
      ```

    - 性能结果中有大量明显`Vector`操作（如`Add`、`Div`）映射为`Scalar`操作导致性能结果明显异常(`vector_ratio<10%`，`scalar>90%`)，这是编译优化等级造成的，可在`examples/CMakeLists.txt`的开始位置增加以下代码，用于提升优化等级：

      ```cmake
      add_compile_options("SHELL:$<$<COMPILE_LANGUAGE:ASC>:-Xaicore-start -O3 -Xaicore-end>")
      ```

    - 仿真只能在0卡运行，不能指定NPU卡号。

#### 仿真数据说明

```bash
├──dump                    # 原始的性能数据，用户无需关注
└──simulator               # 算子基础信息
   ├──core0.cubecore0
   ├──...
   ├──core23.cubecore0
   ├──trace.json           # Edge/Chrome Trace Viewer/Perfetto呈现文件
   └──visualize_data.bin   # MindStudio Insight呈现文件

```

#### 性能数据可视化查看

- 数据可视化依赖[MindStudio Insight](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/quick_start/system_tuning_quick_start.md)工具，需要提前下载安装。下载入口见[MindStudio下载页](https://www.hiascend.com/zh/developer/software/mindstudio/download?versionId=148)。

##### 代码热点图

获取仿真输出文件夹`simulator`下的`visualize_data.bin`，通过MindStudio Insight工具加载bin文件查看代码热点图。

![MindStudio Insight Source](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274910673.png)

##### 指令流水图

###### 使用Edge/Chrome Trace Viewer/Perfetto呈现

根据浏览器，选择以下工具：

- Edge浏览器使用工具Edge Trace Viewer：url输入`edge://tracing`
- Chrome浏览器使用工具Chrome Trace Viewer：url输入`chrome://tracing`
- 通用工具Perfetto：url输入`https://ui.perfetto.dev/`

导入`trace.json`即可查看仿真指令流水图。三种工具功能均一致，选择任一可用的即可。

###### 使用MindStudio Insight呈现

获取仿真输出文件夹`simulator/`下的`visualize_data.bin`。通过MindStudio Insight工具加载bin文件查看仿真流水图。

![MindStudio Insight Timeline](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274910873.png)

### 用MindStudio Insight查看更多可视化数据

msProf工具采集到的数据，可导入MindStudio Insight中，以便进一步分析算子计算瓶颈。将`visualize_data.bin`导入工具内，即可可视化地分析算子性能。快速入门见[系统调优快速入门](https://gitcode.com/Ascend/msinsight/blob/master/docs/zh/quick_start/system_tuning_quick_start.md)。

![MindStudio Insight Details](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274911037.png)

![MindStudio Insight Cache](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274870637.png)

## <a name="profiling-network-analysis"></a>用Profiling进行整网性能分析

虽然CATLASS只提供单算子的调用示例，但单算子调用示例也可使用Profiling工具进行性能分析。官方快速入门见[msProf快速入门](https://gitcode.com/Ascend/msprof/blob/master/docs/zh/quick_start/msprof_quick_start.md)。

下面以`00_basic_matmul`为例进行演示分析。

### `Profiling`使用示例

1. 基于[快速上手](../01_quick_start.md)，编译算子样例。

    ```bash
    bash scripts/build.sh 00_basic_matmul
    ```

2. 切换到可执行文件的编译目录`output/bin`下，用`msprof`执行算子样例程序。

    ```bash
    cd output/bin
    # 可执行文件名 |矩阵m轴|n轴|k轴|Device ID（可选）
    msprof ./00_basic_matmul 256 512 1024 0
    ```

可参考[性能数据文件参考](https://gitcode.com/Ascend/msprof/blob/master/docs/zh/user_guide/profile_data_file_references.md)了解性能数据各文件的功能。
