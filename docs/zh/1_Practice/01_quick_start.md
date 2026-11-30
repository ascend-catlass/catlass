# CATLASS快速上手

在学习各类CATLASS开发知识之前，先参考下面步骤完成基础环境搭建和源码下载，确保已安装NPU驱动和CANN软件（`Ascend-cann-toolkit`和`Ascend-cann-ops`）等，并尝试进行最基础的CATLASS示例编译和运行。

## 安装CANN

### 方式1：手动安装

请参考[CANN快速安装](https://www.hiascend.com/cann/download)，选择稳定版本（仅支持CANN 8.5.0及后续版本），并根据产品系列、CPU架构、操作系统等下载对应包，最后参考页面提供的命令完成安装。

### 方式2：使用Docker

CANN也提供Docker镜像用于快速部署。

- 镜像文件比较大，下载需要一定时间。关于Docker命令的选项介绍可通过`docker --help`查询。
- 环境默认安装最新版本CANN包，源码下载时注意与软件配套。

#### 安装驱动（运行态依赖）

驱动是运行态依赖，若仅编译算子，可以不安装。使用`npu-smi info`检查是否有NPU相关信息，若没有，请参考《[CANN快速安装](https://www.hiascend.com/cann/download)》完成驱动安装：

- 步骤1：在页面中选择自己的产品系列、CPU架构、操作系统，安装方式选择“在线安装（Yum）”。
- 步骤2：按照页面指引依次完成“配置用户属组”、“安装依赖&配源”、“安装NPU驱动”三个环节。
- 步骤3：执行`npu-smi info`，若能正常显示NPU设备信息，则说明驱动安装成功。

#### 下载镜像

- 步骤1：以root用户登录宿主机。确保宿主机已安装Docker引擎（版本1.11.2及以上），使用`docker --version`检查Docker版本，若没有，请参考[Docker官方安装指南](https://docs.docker.com/engine/install/)。
- 步骤2：从[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)拉取已预集成CANN软件包及`ops-nn`所需依赖的镜像。

示例如下，自行替换CANN版本号、芯片系列、操作系统、Python版本等信息，各字段支持的取值可在上述昇腾镜像仓库页面查询。镜像标签格式为`<CANN版本>-<芯片系列>-<操作系统>-<Python版本>-devel`。带`-devel`后缀的镜像为算子开发镜像，内含算子开发编译依赖。

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-ubuntu22.04-py3.12-devel
```

#### 运行Docker

拉取镜像后，需要以特定参数启动容器，以便容器内能访问宿主的昇腾设备。

=== "Atlas A2系列产品"

    ```bash
    export CANN_REPO=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann
    export CANN_TAG=9.2.0-910b-ubuntu22.04-py3.12-devel

    docker run \
        --name cann_container \
        --device /dev/davinci0 \
        --device /dev/davinci_manager \
        --device /dev/devmm_svm \
        --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -it $CANN_REPO:$CANN_TAG bash
    ```

=== "Atlas A3系列产品"

    ```bash
    export CANN_REPO=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann
    export CANN_TAG=9.2.0-a3-ubuntu22.04-py3.12-devel

    docker run \
        --name cann_container \
        --device /dev/davinci0 \
        --device /dev/davinci_manager \
        --device /dev/devmm_svm \
        --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -it $CANN_REPO:$CANN_TAG bash
    ```

=== "基于x86_64架构处理器的Ascend 950系列产品"

    ```bash
    export CANN_REPO=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann
    export CANN_TAG=9.2.0-950-openeuler24.03-py3.12-devel

    docker run \
        --name cann_container \
        --device /dev/davinci0 \
        --device /dev/davinci_manager \
        --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -it $CANN_REPO:$CANN_TAG bash
    ```

=== "基于aarch64架构处理器的Ascend 950系列产品"

    ```bash
    export CANN_REPO=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann
    export CANN_TAG=9.2.0-950-openeuler24.03-py3.12-devel

    docker run \
        --name cann_container \
        --device /dev/davinci0 \
        --device /dev/davinci_manager \
        --device /dev/hisi_hdc \
        --device /dev/ubcore \
        --device /dev/ummu \
        --device /dev/uburma \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -it $CANN_REPO:$CANN_TAG bash
    ```

> **说明**：`--name`用于指定容器名称，替换为便于识别的自定义名称；若该名称已被占用，容器会启动失败。

| 参数 | 说明 | 注意事项 |
| :--- | :--- | :--- |
| `--name cann_container` | 为容器指定名称，便于管理。 | 可自定义。 |
| `--device /dev/davinci0` | 核心：将宿主机的NPU设备卡映射到容器内，可指定映射多张NPU设备卡。 | 必须根据实际情况调整：`davinci0`对应系统中的第0张NPU卡。先在宿主机执行`npu-smi info`命令，根据输出显示的设备号（如`NPU 0`、`NPU 1`）来修改此编号。|
| `--device /dev/davinci_manager` | 映射NPU设备管理接口。 | - |
| `--device /dev/devmm_svm` | 映射设备内存管理接口。 | 仅在Atlas A2系列产品、Atlas A3系列产品上需要。 |
| `--device /dev/hisi_hdc` | 映射主机与设备间的通信接口。 | - |
| `--device /dev/ubcore` <br> `--device /dev/ummu` <br> `--device /dev/uburma` | 灵衢总线相关设备通信接口。 | 仅在基于aarch64架构处理器的Ascend 950系列产品上需要。 |
| `-v /usr/local/dcmi:/usr/local/dcmi` | 挂载设备容器管理接口（DCMI）相关工具和库。 | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | 挂载`npu-smi`工具。 | 使容器内可以直接运行此命令来查询NPU状态和性能信息。|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | 关键挂载：将宿主机的NPU驱动库映射到容器内。 | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | 挂载驱动版本信息文件。 | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | 挂载CANN软件安装信息文件。 | - |
| `-it` | `-i`（交互式）和`-t`（分配伪终端）的组合参数。 | - |
| `$CANN_REPO:$CANN_TAG` | 指定要运行的Docker镜像，取自上方`export`的两个变量。 | 镜像名和标签（tag）须与`docker pull`拉取的镜像完全一致。 |
| `bash` | 容器启动后立即执行的命令。 | - |

## 安装Python相关依赖

部分复杂样例需要使用Python生成、处理输入输出数据，因此需要安装Python及其相关依赖。请根据当前系统环境安装可用的Python版本，并确保已安装pip等包管理器，下文以pip为例。

### 安装PyTorch和TorchNPU

部分复杂样例的执行依赖于PyTorch和TorchNPU，可参考[PyTorch Ascend安装部署](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)，选择并安装所需的、与当前CANN版本兼容的TorchNPU版本。

以下给出安装`torch==2.9.0+cpu`和`torch-npu==2.9.0.post8`的示例命令：

```bash
pip install torch==2.9.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.9.0.post8 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/
```

## 安装其他基础依赖

请根据实际操作系统环境，参考[README-软硬件配套说明](../../../README.md#-软硬件配套说明)逐个安装基础依赖。

### 环境验证

安装完CANN包后，需验证环境和驱动是否正常。

- **检查NPU设备**

    ```bash
    # 运行npu-smi，若能正常显示设备信息，则驱动正常
    npu-smi info
    ```

- **检查CANN版本**

    ```bash
    arch=$(uname -m)

    # 查看CANN toolkit包版本信息（默认路径安装）
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info

    # 查看CANN ops包版本信息（默认路径安装）
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

    其中`${arch}`可通过`uname -m`查询当前架构，如aarch64、x86_64。

- **检查PyTorch和TorchNPU**

    ```bash
    python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
    ```

    输出如下类似信息说明安装成功。

    ```text
    tensor([[-0.6066,  6.3385,  0.0379,  3.3356],
            [ 2.9243,  3.3134, -1.5465,  0.1916],
            [-2.1807,  0.2008, -1.1431,  2.1523]], device='npu:0')
    ```

- **检查其他基础依赖**

    ```bash
    gcc --version
    cmake --version
    ```

### 环境变量配置

按需选择合适的命令使环境变量生效。

```bash
# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/cann/set_env.sh
# 指定路径安装
# source ${install_path}/cann/set_env.sh
```

### 下载源码

将CATLASS代码仓下载到本地。

```bash
# 下载项目源码，以master分支为例
git clone https://gitcode.com/cann/catlass.git
```

进入仓库根目录，安装常用Python软件包：

```bash
pip install -r requirements.txt
```

## 编译执行

CATLASS提供了一套可复用的模板、基础组件，用于矩阵乘法算子开发，算子样例可见[样例目录](../../../examples)。

- 样例名称里带`ascend950`字样的仅支持Ascend 950PR&950DT系列产品。
- 其他样例仅支持Atlas A2系列产品、Atlas A3系列产品，代码中架构标签`ArchTag`统一使用`Arch::AtlasA2`。

### 编译样例

进入项目根目录，执行下述编译指令：

```bash
bash scripts/build.sh [options] <target>
```

- `options`：可选编译选项，当前支持的选项包括：
  - `--clean`：清理仓库根目录下的 `build` 和 `output` 目录。
  - `--debug`：以Debug模式进行编译。
  - `--msdebug`：启用[msDebug](https://www.hiascend.com/document/redirect/CannCommunityToolMsdebug)工具，详见[在CATLASS样例工程使用msDebug](./evaluation/msdebug.md)。
  - `--simulator`：启用仿真器模式，该选项启用后将不在实际NPU上执行，详见[CATLASS样例仿真](./evaluation/performance_tools.md#msprof-op-simulator-example)。
  - `-DCATLASS_ARCH`：指明NPU架构，当前支持`2201`（Atlas A2系列产品、Atlas A3系列产品）和`3510`（Ascend 950PR&950DT系列产品），不指明则默认为`2201`。
  - `-D<option>`：给CMake传递其他的编译选项。

- `target`：要编译的算子样例，可指定为特定的样例名，也可指定为：
  - `catlass_examples`：对当前仓样例进行全量编译。
  - `python_extension`：编译pybind扩展，详见[Python调用CATLASS样例](../../../examples/python_extension/README.md)。
  - `torch_library`：编译torch扩展，详见[Python调用CATLASS样例](../../../examples/python_extension/README.md)。
  - `mstuner_catlass`：编译msTuner_CATLASS工具，详见[`mstuner_catlass`使用说明](../../../tools/tuner/README.md)。

以[00_basic_matmul](../../../examples/00_basic_matmul/README.md)样例编译过程为例，执行下述指令（若为其他支持Ascend 950PR&950DT系列产品的样例，需要添加`-DCATLASS_ARCH=3510`）：

```bash
# 编译算子组件
bash scripts/build.sh 00_basic_matmul
```

若有下述提示信息，则编译成功。

```text
[INFO] Target '00_basic_matmul' built successfully
```

编译失败时`build.sh`以非零状态退出并打印错误信息，常见回显包括：

- `[ERROR] No target specified`：未指定样例名。
- `[ERROR] ASCEND_HOME_PATH environment variable is not set!`：未执行CANN环境变量脚本（见[环境变量配置](#环境变量配置)）。
- `[ERROR] Multiple targets specified`：一次指定了多个样例名。

其余失败为CMake配置或编译器报错，回显中包含出错文件与行号，可据此定位头文件缺失、架构标签不匹配等问题。

若编译期报找不到C++标准头文件（如 `fatal error: 'cstdint' file not found`），或链接期报找不到标准库（如 `unable to find library -lstdc++`），通常由系统C++头文件/库搜索路径未注入CANN编译器导致，处理方式见[常见问题（FAQ）](../FAQ.md)。

### 执行算子

算子编译产物在`output/bin`路径下，切换至该目录下可运行算子样例程序。
以[00_basic_matmul](../../../examples/00_basic_matmul/README.md)样例为例，可通过下述指令执行该算子：

```bash
# 切换至编译产物目录
cd output/bin
# ./00_basic_matmul m n k [deviceId]
./00_basic_matmul 256 512 1024 0
```

- `256`、`512`、`1024`分别为矩阵乘法在m轴、n轴、k轴的维度（左/右矩阵数据随机生成）。
- `deviceId`可选（默认为0），指定NPU卡的ID号。

执行该算子样例后，如出现下述结果则表明其计算符合精度预期（该样例中Matmul的左、右矩阵使用随机数填充，真值以CPU计算为准）。

```text
Compare success.
```

精度比对失败时输出`Compare failed. Error count: <N>`，其中`N`为超出误差容限的元素个数。出现该输出时，先核对输入数据的生成方式与标杆计算是否一致，再检查数据搬运范围与累加过程。

进一步参考[创新样例开发流程指南](./10_innovative_example_development_guide.md)开始第一个创新算子的完整开发，或参考[Host侧代码组装指南](./02_host_example_assembly.md)开始Host侧算子模板组装体验。
