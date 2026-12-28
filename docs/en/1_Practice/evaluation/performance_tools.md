# Tuning Performance in a CATLASS Sample Project

This page explains how to collect and visualize profile data in CATLASS samples. For tool capabilities, full parameter lists, and field definitions, see the docs. For bottleneck criteria and optimization tactics after you have data, see [Performance Bottleneck Analysis and Optimization](./bottleneck_analysis_and_optimization.md). For the evaluation doc map, see [CATLASS Functional Performance Profiling and Tuning](../08_evaluation.md).

## Tool Selection Guide

| Stage | Recommended tool | Purpose |
| ----- | ---------------- | ------- |
| Initial measurement | `msprof op` (onboard) | Measure real operator latency and pipe ratios; check if performance is acceptable |
| Deep dive | `msprof op simulator` | Inspect instruction-level traces to find pipeline stalls |
| Whole-network | Profiling (`msprof`) | Analyze the operator in a whole-network context |

## Performance Tuning Tool Overview

CANN provides **msProf** (`msprof op` / `msopprof`) for single-operator tuning and **Profiling** (`msprof`) for whole-network tuning.

### msProf

msProf collects and analyzes key metrics of operators on Ascend AI processors. It supports onboard and simulation modes, and executable or `.o` inputs. Official user guide (commands, parameters, constraints): [msOpProf User Guide](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md). CSV fields and tuning tips: [msOpProf Performance Data](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md).

### Profiling Overview

Profiling collects AI job runtime data and Ascend AI processor system data. Quick start: [msProf Quick Start](https://gitcode.com/Ascend/msprof/blob/master/docs/en/quick_start/msprof_quick_start.md). Output layout and field reference: [Profile Data File Reference](https://gitcode.com/Ascend/msprof/blob/master/docs/en/user_guide/profile_data_file_references.md).

## <a name="single-operator-profiling-using-msprof"></a>Single-Operator Profiling Using `msProf`

Using `00_basic_matmul` as an example. For more parameters and constraints, follow [msOpProf User Guide](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md).

### Onboard Profiling

Onboard profiling measures operator runtime on the NPU so you can check whether performance is roughly on target.

#### Example with `msprof op`

1. Compile the operator sample by referring to [Quick Start](../01_quick_start.md).
2. Call msProf in the format of `msprof op *optional_parameters* app [arguments]`.

```bash
msprof op --application="./00_basic_matmul 256 512 1024 0"
```

Common parameters:

| Parameter        | Mandatory        | Description                                                                                               | Value                                       | Note/Associated Parameter                             |
| ---------------- | ---------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ----------------------------------------------------- |
| `--application`  | Yes (one of two) | Specifies the executable file or command.                                                                 | Valid path or command                       | Mutually exclusive with `--config`.                   |
| `--config`       | Yes (one of two) | Specifies the operator JSON configuration file (the file provides the path to the `.o` binary).           | Valid path                                  | Mutually exclusive with `--application`.              |
| `--kernel-name`  | No               | Specifies the name of the operator to collect. (Fuzzy match and multi-operator collection are supported.) | Example: `"conv*"` or `"add\|mul"`          | Must be used with `--launch-count`.                   |
| `--launch-count` | No               | Specifies the maximum number of operators to collect.                                                     | Integer greater than or equal to 1 (default: 1, The upper limit is subject to the tool version.)  | Must be used with `--kernel-name`.                    |
| `--warm-up`      | No               | Specifies the number of warm-up times (for chip frequency increasing).                                    | Integer (default: 5)                        | For small shape scenarios, consider increasing to 30. |
| `--output`       | No               | Specifies the data output path.                                                                           | Valid path (default: the current directory) | Ensure that the path is writable.                     |

- ⚠ Precautions
  - The tool reads the performance of the first operator by default. When debugging with the example, results can be obtained directly. If integrating with another project where other operators may exist (even if you test only one operator), results may not be obtained if the operator name is not specified with `--kernel-name` during profiling.
  - You can set the environment variable `ASCEND_RT_VISIBLE_DEVICES` to specify the device ID for onboard debugging.

```bash
# Specify that the current process can only use devices with device IDs 0, 1, 2, and 3.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
msprof op ./00_basic_matmul 256 512 1024 0
```

#### Profile Data Description

The following is an example of the profile data folder structure:

```bash
├──dump                       # Raw profile data, which you can ignore.
├──ArithmeticUtilization.csv  # Cube/vector instruction cycle ratio. It is advised to optimize operator logic and reduce redundant computation instructions.
├──L2Cache.csv                # L2 cache hit rate, which affects MTE2. You are advised to properly plan the data transfer logic to increase the hit rate.
├──Memory.csv                 # UB, L1, and main memory read/write bandwidth (GB/s).
├──MemoryL0.csv               # L0A, L0B, and L0C read/write bandwidth (GB/s).
├──MemoryUB.csv               # Vector and scalar read/write bandwidth to/from the UB (GB/s).
├──OpBasicInfo.csv            # Basic operator information.
├──PipeUtilization.csv        # Pipe class instruction execution time and ratio. It is advised to optimize data movement logic to improve bandwidth utilization.
└──ResourceConflictRatio.csv  # Ratio of bank group conflicts, bank conflicts, and resource conflicts on UB across all instructions. It is advised to reduce/avoid read/write conflicts on the same bank or read-read conflicts on the same bank group.
```

For CSV field details, see [msOpProf Performance Data](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md). After you have files such as `PipeUtilization.csv`, see [Analyzing Pipelines from Onboard Profiling](./bottleneck_analysis_and_optimization.md#analyzing-pipelines-from-onboard-profiling) for bottleneck judgment.

### <a name="profile-pipeline-simulation"></a>Profile Pipeline Simulation

Through simulation, you can obtain visual data such as **pipeline diagrams**, **instruction-to-code-line mapping**, **code hotspot maps**, and **memory hotspot maps** for further analysis of operator computation bottlenecks. For official simulation-mode details, see [msOpProf Simulator User Guide](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_simulator_user_guide.md).

#### Example with msprof op simulator

Set `CANN_TOOLKIT_DIR` to the local CANN toolkit installation directory. Run `set_env.sh` from that directory to load the CANN environment so that Python can import `acl`, then run the commands below. Run the remaining commands in the same terminal.

```bash
CANN_TOOLKIT_DIR=/usr/local/Ascend/ascend-toolkit/latest
source "${CANN_TOOLKIT_DIR}/set_env.sh"
```

1. Add the `--simulator` option to the build script to compile the operator in `simulator` mode. Choose the commands for your target device.

    For Atlas A2 series products and Atlas A3 series products, run the following command.

    ```bash
    bash scripts/build.sh --simulator 00_basic_matmul
    ```

    For Ascend 950PR&950DT series products, use the [43_ascend950_basic_matmul](../../../../examples/43_ascend950_basic_matmul/README_en.md) example and add `-DCATLASS_ARCH=3510` when building.

    ```bash
    bash scripts/build.sh --simulator 43_ascend950_basic_matmul -DCATLASS_ARCH=3510
    ```

    - This option changes linking and the generated binary (non-simulator builds additionally link `ascend_hal`; binaries built without it usually cannot collect simulation data under `msprof op simulator`). Rebuild with this option before simulation profiling, and set the simulator environment variables from the build output in step 2.

2. After the build completes, replace the `Ascendxxxyy` placeholder in the commands with the simulator library directory and corresponding library file paths printed by `build.sh --simulator` in step 1. Before running the commands, verify that the directory and its `libruntime_camodel.so` and `libnpu_drv_camodel.so` files exist. If the printed directory does not exist, locate and use the simulator `lib` directory containing both library files in the current CANN installation.

    ```bash
    # Use the paths printed in step 1 or the simulator library directory in the current CANN installation.
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH
    export LD_PRELOAD=/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib/libruntime_camodel.so:/usr/local/Ascend/ascend-toolkit/latest/tools/simulator/Ascendxxxyy/lib/libnpu_drv_camodel.so
    ```

3. Run the simulation from `output/bin`. Choose the commands for your target device. The command-line arguments are the executable name, matrix m, n, and k axes, and the optional Device ID.

    For Atlas A2 series products and Atlas A3 series products, run the following command.

    ```bash
    cd output/bin
    msprof op simulator ./00_basic_matmul 256 512 1024 0
    ```

    For Ascend 950PR&950DT series products, simulation requires the queried SoC version in `--soc-version`.

    ```bash
    cd output/bin
    SOC_VERSION=$(python3 -c "import acl; print(acl.get_soc_name())")
    msprof op simulator --soc-version="${SOC_VERSION}" ./43_ascend950_basic_matmul 256 512 1024 0
    ```

    - ⚠ Precautions
      - To view **code hotspot maps**, add the following code at the beginning of `examples/CMakeLists.txt`:

        ```cmake
        add_compile_options("SHELL:$<$<COMPILE_LANGUAGE:ASC>:-Xaicore-start -g -Xaicore-end>")
        ```

      - If a large number of obvious `Vector` operations (such as `Add` and `Div`) are mapped to `Scalar` operations in the profiling results, causing significant anomalies in the results (`vector_ratio<10%`, `scalar>90%`), this is due to the compilation optimization level. You can add the following code at the beginning of `examples/CMakeLists.txt` to raise the optimization level:

        ```cmake
        add_compile_options("SHELL:$<$<COMPILE_LANGUAGE:ASC>:-Xaicore-start -O3 -Xaicore-end>")
        ```

      - Simulation can only run on card 0; the NPU ID cannot be specified.

#### Simulation Data Description

```bash
├──dump                    # Raw profile data, which you can ignore.
└──simulator               # Basic operator information.
   ├──core0.cubecore0
   ├──...
   ├──core23.cubecore0
   ├──trace.json           # File for presentation in Edge/Chrome Trace Viewer/Perfetto.
   └──visualize_data.bin   # File for presentation in MindStudio Insight.

```

#### Visualizing Profile Data

- Data visualization relies on [MindStudio Insight](https://gitcode.com/Ascend/msinsight/blob/master/docs/en/quick_start/system_tuning_quick_start.md). Download builds from the [MindStudio download page](https://www.hiascend.com/zh/developer/software/mindstudio/download?versionId=148).

##### Code Hotspot Maps

Obtain the `visualize_data.bin` file from the `simulator` output folder and load the bin file using MindStudio Insight to view the code hotspot map.

![MindStudio Insight Source](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274910673.png)

##### Instruction Pipeline Chart

###### Presentation Using Edge/Chrome Trace Viewer/Perfetto

Choose the appropriate tool based on your browser:

- Use the Edge Trace Viewer tool in the Edge browser: enter `edge://tracing` in the address bar (Microsoft Edge)
- Use the Chrome Trace Viewer tool in the Chrome browser: enter `chrome://tracing` in the address bar (Google Chrome or Chrome-based browsers)
- [Perfetto](https://ui.perfetto.dev/) (general)

Import the `trace.json` file to view the simulation instruction pipeline chart. All three tools provide the same functionality; use whichever is available.

###### Presentation Using MindStudio Insight

Obtain the `visualize_data.bin` file from the `simulator/` output folder. Load the bin file using MindStudio Insight to view the simulation pipeline chart.

![MindStudio Insight Timeline](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274910873.png)

### Viewing More Visual Data with MindStudio Insight

Data collected by msProf can be imported into MindStudio Insight for further analysis. Import `visualize_data.bin` to visualize operator performance. Quick start: [System Tuning Quick Start](https://gitcode.com/Ascend/msinsight/blob/master/docs/en/quick_start/system_tuning_quick_start.md).

![MindStudio Insight Details](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274911037.png)

![MindStudio Insight Cache](https://www.hiascend.com/doc_center/source/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/figure/zh-cn_image_0000002274870637.png)

## <a name="whole-network-profiling"></a>Whole-Network Profiling

Although CATLASS only provides single-operator call examples, those examples can also be profiled with Profiling. Official quick start: [msProf Quick Start](https://gitcode.com/Ascend/msprof/blob/master/docs/en/quick_start/msprof_quick_start.md).

The following uses `00_basic_matmul` as an example.

### Example with `msProf`

1. Following [Quick Start](../01_quick_start.md), compile the operator sample.

    ```bash
    bash scripts/build.sh 00_basic_matmul
    ```

2. Change to the executable build directory `output/bin` and execute the operator sample program with `msprof`.

    ```bash
    cd output/bin
    # Executable file name | Matrix M-axis | N-axis | K-axis | Device ID (optional)
    msprof ./00_basic_matmul 256 512 1024 0
    ```

For details about each profile data file, see [Profile Data File Reference](https://gitcode.com/Ascend/msprof/blob/master/docs/en/user_guide/profile_data_file_references.md).
