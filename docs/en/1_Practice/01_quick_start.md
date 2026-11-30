# CATLASS Quick Start

Before learning about CATLASS development, complete the basic environment setup and source code download by referring to the following steps. Ensure that the NPU driver and CANN software (`Ascend-cann-toolkit` and `Ascend-cann-ops`) are installed, and then try to build and run a basic CATLASS sample.

## Installing CANN

### Option 1: Manual Installation

See [CANN Quick Installation](https://www.hiascend.com/cann/download), select the stable version (only CANN 8.5.0 and later are supported), download the corresponding package based on your product series, CPU architecture, and OS, and complete the installation by following the commands provided on the page.

### Option 2: Using Docker

CANN also provides Docker images for quick deployment.

- Image files are large, so the download takes some time. To learn about the `docker` command options, run `docker --help`.
- The environment installs the latest CANN package by default. When downloading the source code, make sure it matches the software.

#### Installing the Driver (Runtime Dependency)

The driver is a runtime dependency and can be skipped when you only compile operators. Run `npu-smi info` to check whether NPU information is present. If it is not, complete the driver installation by following [CANN Quick Installation](https://www.hiascend.com/cann/download):

- Step 1: On the page, select your product series, CPU architecture, and OS, and choose "Online installation (Yum)" as the installation method.
- Step 2: Follow the page instructions to complete "Configuring user groups", "Installing dependencies and configuring sources", and "Installing the NPU driver" in order.
- Step 3: Run `npu-smi info`. If the NPU device information is displayed properly, the driver is installed successfully.

#### Downloading the Image

- Step 1: Log in to the host as the root user. Make sure the Docker engine (version 1.11.2 or later) is installed on the host. Run `docker --version` to check the Docker version. If Docker is not installed, see the [official Docker installation guide](https://docs.docker.com/engine/install/).
- Step 2: Pull an image that already integrates the CANN packages and the dependencies required by `ops-nn` from the [Ascend image repository](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884).

The following is an example. Replace the CANN version, chip series, OS, Python version, and other fields as needed. The supported values of each field can be found on the Ascend image repository page above. The image tag format is `<CANN version>-<chip series>-<OS>-<Python version>-devel`. An image with the `-devel` suffix is an operator development image that contains the operator development and build dependencies.

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-910b-ubuntu22.04-py3.12-devel
```

#### Running Docker

After pulling the image, start the container with specific parameters so that it can access the Ascend devices on the host.

=== "Atlas A2 series products"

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

=== "Atlas A3 series products"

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

=== "Ascend 950 series products with x86_64 CPUs"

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

=== "Ascend 950 series products with aarch64 CPUs"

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

> **Note**: `--name` specifies the container name. Replace it with a custom name that is easy to identify. If the name is already in use, the container fails to start.

| Parameter | Description | Note |
| :--- | :--- | :--- |
| `--name cann_container` | Specifies a name for the container for easier management. | Customizable. |
| `--device /dev/davinci0` | Core parameter: maps the NPU device on the host into the container. Multiple NPUs can be mapped. | Must be adjusted to the actual situation: `davinci0` corresponds to NPU 0 in the system. First run `npu-smi info` on the host, and change this number according to the device numbers in the output (such as `NPU 0`, `NPU 1`). |
| `--device /dev/davinci_manager` | Maps the NPU device management interface. | - |
| `--device /dev/devmm_svm` | Maps the device memory management interface. | Required only on Atlas A2 series products and Atlas A3 series products. |
| `--device /dev/hisi_hdc` | Maps the communication interface between the host and the device. | - |
| `--device /dev/ubcore` <br> `--device /dev/ummu` <br> `--device /dev/uburma` | Communication interfaces for devices related to the Lingqu bus. | Required only on Ascend 950 series products with aarch64 CPUs. |
| `-v /usr/local/dcmi:/usr/local/dcmi` | Mounts the tools and libraries related to the device container management interface (DCMI). | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | Mounts the `npu-smi` tool. | Lets you run this command inside the container to query NPU status and performance information. |
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | Key mount: maps the NPU driver library on the host into the container. | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | Mounts the driver version information file. | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | Mounts the CANN software installation information file. | - |
| `-it` | Combination of `-i` (interactive) and `-t` (allocate a pseudo-TTY). | - |
| `$CANN_REPO:$CANN_TAG` | Specifies the Docker image to run, taken from the two variables exported above. | The image name and tag must be exactly the same as those of the image pulled with `docker pull`. |
| `bash` | The command executed immediately after the container starts. | - |

## Installing Python Dependencies

Some complex samples use Python to generate and process input and output data, so Python and its dependencies must be installed. Install a Python version available for your operating system, and ensure that pip or another package manager is installed. The following uses pip as an example.

### Installing PyTorch and TorchNPU

Some complex samples use PyTorch and TorchNPU. See [PyTorch Ascend Installation and Deployment](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download), and select and install the TorchNPU version that matches your CANN version.

The following example installs `torch==2.9.0+cpu` and `torch-npu==2.9.0.post8`:

```bash
pip install torch==2.9.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.9.0.post8 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/
```

## Installing Other Basic Dependencies

Install the basic dependencies one by one by referring to [Required Software and Hardware](../../../README_en.md#-software-and-hardware-requirements) according to your actual OS environment.

### Environment Verification

After installing the CANN package, verify that the environment and driver work properly.

- **Check the NPU device**

    ```bash
    # Run npu-smi. If the device information is displayed properly, the driver is working.
    npu-smi info
    ```

- **Check the CANN version**

    ```bash
    arch=$(uname -m)

    # View the CANN toolkit package version (default installation path).
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info

    # View the CANN ops package version (default installation path).
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

    `${arch}` can be queried using `uname -m`, for example, aarch64 or x86_64.

- **Check PyTorch and TorchNPU**

    ```bash
    python3 -c "import torch;import torch_npu; a = torch.randn(3, 4).npu(); print(a + a);"
    ```

    Output similar to the following indicates a successful installation.

    ```text
    tensor([[-0.6066,  6.3385,  0.0379,  3.3356],
            [ 2.9243,  3.3134, -1.5465,  0.1916],
            [-2.1807,  0.2008, -1.1431,  2.1523]], device='npu:0')
    ```

- **Check other basic dependencies**

    ```bash
    gcc --version
    cmake --version
    ```

### Environment Variable Configuration

Run the appropriate command to make the environment variables take effect.

```bash
# Default installation path (using the root user as an example; for a non-root user, replace /usr/local with ${HOME})
source /usr/local/Ascend/cann/set_env.sh
# Custom installation path
# source ${install_path}/cann/set_env.sh
```

### Downloading the Source Code

Download the CATLASS code repository to the local PC.

```bash
# Download the project source code, using the master branch as an example.
git clone https://gitcode.com/cann/catlass.git
```

Go to the repository root and install the common Python packages:

```bash
pip install -r requirements.txt
```

## Build and Execution

> CATLASS provides a set of reusable templates and basic components for matrix multiplication operator development. Operator samples can be found [here](../../../examples).

- Samples whose names contain `ascend950` are supported only on Ascend 950PR&950DT series products.
- Other samples are supported only on Atlas A2 series products and Atlas A3 series products, and the architecture tag `ArchTag` in the code is uniformly `Arch::AtlasA2`.

### Building the Sample

Go to the root directory of the project and run the following build command:

```bash
bash scripts/build.sh [options] <target>
```

- `options`: Optional build options. Currently supported options include:
  - `--clean`: Removes the `build` and `output` directories under the repository root.
  - `--debug`: Compiles in debug mode.
  - `--msdebug`: Enables [msDebug](https://www.hiascend.com/en/document/redirect/CannCommunityToolMsdebug). For details, see [Using msDebug in a CATLASS Sample Project](./evaluation/msdebug.md).
  - `--simulator`: Enables the simulator mode. After this option is enabled, the code will not run on an actual NPU. For details, see [CATLASS Sample Simulation](./evaluation/performance_tools.md#example-with-msprof-op-simulator).
  - `-DCATLASS_ARCH`: Specifies the NPU architecture. Currently, `2201` (Atlas A2 series products and Atlas A3 series products) and `3510` (Ascend 950PR&950DT series products) are supported. If not specified, the default is `2201`.
  - `-D<option>`: Passes other build options to CMake.

- `target`: Specifies the operator sample to build. You can specify a specific sample name or one of the following:
  - `catlass_examples`: Builds all samples in the repository.
  - `python_extension`: Builds the Pybind extension. For details, see [Python-based CATLASS Sample Calls](../../../examples/python_extension/README.md).
  - `torch_library`: Builds the Torch extension. For details, see [Python-based CATLASS Sample Calls](../../../examples/python_extension/README.md).
  - `mstuner_catlass`: Builds msTuner_CATLASS. For details, see [`mstuner_catlass` Usage Guide](../../../tools/tuner/README.md).

Take the [basic_matmul](../../../examples/00_basic_matmul/README.md) sample as an example. Run the following command (for other samples that support the Ascend 950PR&950DT series products, add `-DCATLASS_ARCH=3510`):

```bash
# Build the operator component.
bash scripts/build.sh 00_basic_matmul
```

If the following prompt appears, the build succeeded.

```text
[INFO] Target '00_basic_matmul' built successfully
```

When the build fails, `build.sh` exits with a non-zero status and prints error messages. Common outputs include:

- `[ERROR] No target specified`: no sample name was specified.
- `[ERROR] ASCEND_HOME_PATH environment variable is not set!`: the CANN environment script has not been sourced (see [Environment Variable Configuration](#environment-variable-configuration)).
- `[ERROR] Multiple targets specified`: more than one sample name was specified.

Other failures come from CMake configuration or the compiler. The output contains the file and line number of the error, which can be used to locate issues such as missing headers or mismatched architecture tags.

If the build fails with a missing C++ standard header (for example, `fatal error: 'cstdint' file not found`) or a missing standard library at link time (for example, `unable to find library -lstdc++`), the usual cause is that the system C++ header/library search paths were not passed to the CANN compiler. See the [FAQ](../FAQ.md) for the workaround.

### Executing Operators

The operator build output is located in the `output/bin` directory. Switch to this directory to run the operator sample program.
Take the [basic_matmul] sample as an example. You can run the operator by executing the following commands:

```bash
# Switch to the build output directory.
cd output/bin
# ./00_basic_matmul m n k [deviceId]
./00_basic_matmul 256 512 1024 0
```

- `256`, `512`, and `1024` are the dimensions of the matrix multiplication along the M-axis, N-axis, and K-axis, respectively (left/right matrix data is randomly generated).
- `deviceId` (optional, default value: 0) specifies the NPU ID.

After executing the operator sample, the following result indicates that the computation meets the precision expectations (in this sample, the left and right matrices of the matmul are filled with random numbers, and the ground truth is based on CPU computation).

```text
Compare success.
```

When the precision comparison fails, the program prints `Compare failed. Error count: <N>`, where `N` is the number of elements outside the error tolerance. In that case, first verify that the input data generation matches the golden computation, then check the data copy ranges and the accumulation process.

To start complete development of your first innovative operator, see the [Innovative Example Development Guide](./10_innovative_example_development_guide.md). To try host-side operator template assembly, see the [Host-Side Code Assembly Guide](./02_host_example_assembly.md).
