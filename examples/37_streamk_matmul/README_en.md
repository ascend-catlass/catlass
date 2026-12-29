# StreamkMatmul Example Readme

## Code Organization

```text
├── 37_streamk_matmul
│   ├── CMakeLists.txt # CMake build file
│   ├── README.md
│   └── streamk_matmul.cpp # Main file
```

## Template Description

Stream-K splits tail blocks along K to use more cores.
See the [StreamkMatmul design document](../102_dynamic_optimized_matmul/docs/en/StreamkMatmul_en.md) for details.

```sh
# Compiling a specified case
bash scripts/build.sh 37_streamk_matmul
cd output/bin
# Executable file name | Matrix M-axis | N-axis | K-axis | Device ID
# The device ID is optional. The default value is 0.
./37_streamk_matmul 896 2048 4096 0
```

If the following result is displayed, precision verification is successful.

```text
Compare success.
```

With 24 cores, the 56 basic blocks form two full rounds and an 8-block tail.

## Usage Scenarios

Let `B = ceil(M/128)*ceil(N/256)` be the basic block count and `C` the Cube Core count. Consider Stream-K when `B % C > 0`. If `B < C`, the first round is the tail.

Measure kernel time separately when benchmarking this sample.
