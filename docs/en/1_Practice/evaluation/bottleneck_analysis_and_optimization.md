# Performance Bottleneck Analysis and Optimization

## Preface

This document explains how to locate performance bottlenecks from collected profile data during CATLASS operator development, and how to choose optimization strategies for each bottleneck type.

- Tool usage and output directories in samples: [Tuning Performance in a CATLASS Sample Project](./performance_tools.md).
- Evaluation overview and tool entry points: [CATLASS Functional Performance Profiling and Tuning](../08_evaluation.md).
- Single-operator CSV field reference: [msOpProf Performance Data](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md).

## Test Environment

Measured data and criteria in this document were collected in the following environment and are not repeated later:

| Item | Configuration |
| ---- | ------------- |
| Processor | Ascend 910B3 (20 AI Cores, 1.8 GHz) |
| CANN toolkit | 9.2.0-beta.2 |
| Profile collection | `msprof op` |

## Collecting Profile Data

Select a tool by stage, collect profile data, then return here for bottleneck judgment.

| Stage | Recommended action | Focus reading |
| ----- | ------------------ | ------------- |
| Initial measurement | Onboard `msprof op` | Onboard example and outputs such as `PipeUtilization.csv` in [Single-Operator Profiling Using msProf](./performance_tools.md#single-operator-profiling-using-msprof) |
| Deep dive | Simulation `msprof op simulator` | [Profile Pipeline Simulation](./performance_tools.md#profile-pipeline-simulation); focus on `trace.json` / Insight traces |
| Whole-network | `msprof` | [Whole-Network Profiling](./performance_tools.md#whole-network-profiling); fields in [Profile Data File Reference](https://gitcode.com/Ascend/msprof/blob/master/docs/en/user_guide/profile_data_file_references.md) |

## Theoretical Performance Calculation

Before analyzing profile data, calculate the theoretical performance values as a reference. Theoretical values represent the ideal upper bound of operator performance and are used to gauge the room for tuning.

### Theoretical Execution Time of Movement Pipelines

The theoretical execution time of movement-related pipelines (MTE1/MTE2/MTE3) is calculated as "amount of data moved (bytes) divided by theoretical bandwidth". For Atlas A2 training series products, the on-chip memory peak bandwidth is 1.6 TB/s, as described in [Atlas 800T A2 Training Server User Guide - Technical Specifications](https://support.huawei.com/enterprise/zh/doc/EDOC1100317202/f3dba488). The theoretical movement time for a `float16` matrix of size 4096*4096 is:

```text
2Byte*4096*4096 / 1.6TB/s ≈ 20.97 μs
```

Note the following three points:

- The on-chip memory peak bandwidth differs between products. Replace it with the bandwidth value in the specification table of the target model.
- When multiple movement instructions execute simultaneously, they share the bandwidth. For example, when MTE2 and MTE3 perform concurrent GM reads and writes, the total execution time is the sum of their data volumes divided by the GM bandwidth.
- For small data volumes, bandwidth utilization is low, and measured performance will not reach the theoretical bandwidth; the actual effective bandwidth should be used instead.

### Theoretical Execution Time of Computation Pipelines

The theoretical execution time of computation-related pipelines (Vector/Scalar) is calculated as "amount of computation (elements) divided by theoretical compute"; the Cube pipeline is calculated as "FLOPs (2*m*n*k) divided by theoretical compute". Using the Vector theoretical peak compute of 11.06 TFLOPS for `float16` as an example, the theoretical execution time for a single instruction operating on 32768 `float16` elements is:

```text
32768 / 11.06TFLOPS ≈ 3 ns
```

Note: the value 11.06 TFLOPS is derived from the bytes processed per cycle by the Vector Unit, the number of Vector cores, and the core frequency. These parameters differ between models, so replace them with the actual specification values of the target model; the core count can be queried through the `GetCoreNumAiv` interface of `platform_ascendc`.

Cube and Vector/Scalar are calculated separately and then summed, because the three can execute in parallel to a certain extent. In practice, the larger of the theoretical movement-pipeline and computation-pipeline execution times is used as the primary reference.

## Performance Bottleneck Analysis Methods

After obtaining profile data and calculating theoretical values, processes that differ significantly from theoretical values or have high execution times are the bottlenecks. The following four analysis methods are recommended; use them in combination based on the actual situation.

### <a name="analyzing-pipelines-from-onboard-profiling"></a>Analyzing Pipelines from Onboard Profiling

Analyze the utilization of each pipeline using the `PipeUtilization.csv` file. Field meanings can also be checked against [msOpProf Performance Data](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md).

Key metrics:

| Metric | Meaning |
| ------ | ------- |
| `aic_mac_ratio` | Cube pipeline utilization. A value closer to 100% indicates higher compute unit utilization. |
| `aic_mte2_ratio` | MTE2 pipeline utilization |
| `aiv_mte2_time` / `aic_mte2_time` | Actual MTE2 execution time (μs) |
| `aiv_vec_time` | Vector instruction execution time (counted in both SIMT and SIMD scenarios) |

The analysis steps are as follows:

1. Calculate the theoretical movement time and theoretical computation time based on the operator's data volume.
2. Calculate the movement time ratio, that is, `aic_mte2_time` / theoretical movement time, and use the ratio for the following judgment:
   - Not greater than 1.5: This is the normal range. Unaligned GM addresses, split movement instructions, and ND2NZ on-the-fly conversion all add overhead. The CANN best practice [Using 512-Byte Alignment for the GM Address](https://gitcode.com/cann/asc-devkit/blob/master/docs/en/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.md), measured on Atlas A2 series products, shows that in the worst case (32-byte alignment) the bandwidth is only 70% of that with 512-byte alignment, equivalent to about 1.43 times the theoretical time.
   - Greater than 1.5 and not greater than 2: Check movement address alignment, the size of each movement (a single movement of 16 KB or more is required to achieve good bandwidth), and whether double buffering is enabled.
   - Greater than 2: This is judged as redundant data movement or severely low movement efficiency. The former means that data already moved in cannot be reused between basic blocks (for example, the total input size exceeds the L1 capacity), and the latter means that the effective bandwidth is less than half of the theoretical bandwidth.
3. Check `aic_mac_ratio` and use empirical thresholds to determine whether the compute units are fully utilized:
   - Not less than 70%: The Cube pipeline is nearly saturated, and the compute side is not the bottleneck.
   - Less than 70%: The compute units are underutilized. Determine whether the operator is MTE2 bound based on step 2.
   - Less than 20%: The compute units are essentially idle. Check data movement and pipeline overlap first.
4. Determine the bottleneck type based on the comparison results above.

| Symptom | Bottleneck Type | Optimization Target |
| ------- | --------------- | ------------------- |
| MTE2 execution time comparable to total execution time | MTE2 bound | Pipeline + Tiling |
| High Cube/Vector execution time | Compute bound | Computation pipeline |
| Neither close to theoretical value | Insufficient pipeline overlap | Further analysis using simulation trace |

Example: A matmul operator with shape (2048, 12288)*(12288, 6144) and bfloat16 type. Based on the 1.6 TB/s bandwidth of Atlas A2 training series products, the theoretical movement time is approximately 125.8 μs. In this scenario, the total input size exceeds the L1 capacity (512 KB on Atlas A2 series products, see [NPU Architecture Version 2201](https://gitcode.com/cann/asc-devkit/blob/master/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md)), and matrices A and B cannot be reused between basic blocks. The measured `aic_mte2_time` is approximately 1215 μs and the Task Duration is approximately 1276 μs, giving a movement time ratio of approximately 9.7, with an `aic_mte2_ratio` of approximately 0.96. This is judged as redundant data movement according to the criteria above. Further analysis should combine tiling optimization and simulation traces.

### On-board Profiling: Tiling Analysis

Analyze the multi-core utilization based on the Block Dim information in the `OpBasicInfo.csv` file. If Block Dim does not reach the upper limit of available cores on the hardware (for example, an AI processor has 48 Vector cores but Block Dim < 48), there is wasted compute capacity. Prioritize adjusting the tiling policy to involve more cores in computation.

### Simulation Trace: Pipeline Analysis

When on-board profiling shows pipeline bottlenecks but `PipeUtilization.csv` alone cannot pinpoint the specific cause, use simulation traces to analyze at the instruction level. Sample collection steps: [Profile Pipeline Simulation](./performance_tools.md#profile-pipeline-simulation).

Key observations:

| Symptom | Possible Cause | Troubleshooting |
| ------- | -------------- | --------------- |
| Regular stalls in MTE2/MTE3 | Data movement not fully overlapping with computation | Check the arrangement of movement and computation instructions and the double-buffering policy |
| Long gap between Cube and Vector | Waiting due to data dependencies | Check the CV pipeline synchronization points and intermediate data paths |
| A persistently idle pipeline | Insufficient task volume for that pipeline, or it is blocked | Check the task allocation of each pipeline decided by TileShape |
| Significant trace differences across cores | Multi-core load imbalance | Check core distribution policy and tail tile processing |

The priority order for optimizations is: pipeline optimization > tiling optimization > memory optimization.

### On-Board Profiling: Launch Overhead Analysis

Launch overhead includes kernel launch, instruction fetch TLB misses, bank conflicts, variable resource initialization, etc. For inference operators with microsecond latency, launch overhead accounts for a significant portion and is worth tuning. Using the Atlas A2 training/inference products as an example, the full-core launch overhead is approximately 20–21 μs.

The operation steps are as follows:

1. Construct an empty kernel: start from the target example, keep the number of cores (Block Dim) and the Kernel Type configuration, and remove the movement and computation logic so that the kernel only goes through the launch process.
2. Collect empty-kernel profile data: after building, run `msprof op` as described in [Single-Operator Profiling Using msProf](./performance_tools.md#single-operator-profiling-using-msprof) to obtain the profile data directory.
3. Read the launch overhead: check the kernel execution duration (Task Duration) in `OpBasicInfo.csv`. For an empty kernel, this duration is the launch overhead under that core configuration.
4. Adjust the core configuration and repeat steps 1 to 3, recording the launch overhead for each core count.
5. Adjust the Kernel Type and repeat steps 1 to 3. Kernel Type determines the core type used by the operator: AIC is the Cube core, AIV is the Vector core, and MIX means AIC and AIV work together. It is set through the `KERNEL_TASK_TYPE_DEFAULT` macro at the kernel entry, as in `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` in [`x_attention_device.hpp`](../../../../examples/78_x_attention/x_attention_device.hpp).
6. Balance launch overhead against compute parallelism and select the core count and Kernel Type combination with the best overall duration.

## Optimization Methods

Select optimization strategies based on bottleneck analysis. The following table summarizes measured gains. Collection environment: [Test Environment](#test-environment). Inputs are `float16`. Durations are Task Duration medians (5 runs; padding preprocessing group uses 2). Gain is `(baseline − candidate) / baseline`.

| Optimization category | Baseline | Candidate | `m*n*k` | Baseline (μs) | Candidate (μs) | Gain |
| --------------------- | -------- | --------- | ------- | ------------- | -------------- | ---- |
| Pipeline (Preload, ShuffleK) | `00_basic_matmul` | `06_optimized_matmul` | `4096*4096*4096` | 532.39 | 507.69 | 4.6% |
| Full load (reuse matrix A) | `00_basic_matmul` | `25_matmul_full_loadA` | `256*4096*1024` | 21.44 | 18.38 | 14.3% |
| Split-K across cores | `00_basic_matmul` | `09_splitk_matmul` | `1024*256*8192` | 70.72 | 50.34 | 28.8% |
| Padding preprocessing | `00_basic_matmul` | `04_padding_matmul` | `1000*1000*1000` | 57.07 | 34.86 | 38.9% |

Gains vary with shape, dtype, and tiling. Use the table for magnitude only; reproduce with the same shape and dtype in paired runs.

### Pipeline Optimization

Applicable when simulation traces show regular stalls, or clear wait gaps among MTE2/Cube/Vector.

Main approaches:

- Schedule movement and compute so they overlap.
- Hide movement latency with Double Buffer / Triple Buffer.
- Reduce pipeline sync waits and raise parallelism across pipes.
- For CV fusion, increase workspace stages to widen pipeline coverage. Workspace stages are the number of intermediate buffers between AIC and AIV (`2` means double buffering). More stages increase AIC lead time but also workspace size and sync cost; see [CV Fusion Tuning](../others/fused_kernel_optimization.md).

### Tiling Optimization

Applicable when Block Dim does not use all available cores, or a single movement exceeds L1 and causes redundant movement.

Main approaches:

- Adjust L0/L1 TileShape so the number of basic blocks matches AI Core count and reduces long-tail from leftover rounds.
- Choose Swizzle to improve A/B locality.

### Memory Optimization

Applicable when `Memory.csv`/`MemoryL0.csv` show low bandwidth utilization, `L2Cache.csv` shows low hit rate, or `ResourceConflictRatio.csv` shows high UB bank conflict.

Main approaches:

- Tune movement granularity to match hardware bandwidth.
- Improve data layout for L2 hit rate.
- Reduce same-bank read/write conflicts or bank-group read-read conflicts on UB.
- Prefer on-chip buffers for CV fusion intermediates; avoid the inefficient UB→GM→L1 path.

### Launch Overhead Optimization

Applicable when inference latency is in microseconds and launch overhead is significant.

Main approaches:

- Balance core count between compute parallelism and launch cost.
- Choose Kernel Type to avoid unnecessary resource initialization.

### Matmul Optimization References

After identifying a performance bottleneck in a Matmul operator, use the following guides to choose your next tuning step.

| Document | Topics |
| --- | --- |
| [CATLASS Optimization Guide](../11_matmul_optimization.md) | How to select a sample and adjust TileShape and Swizzle. |
| [Matrix Multiplication Template Summary](../../2_Design/01_kernel_design/04_matmul_summary.md) | When to use each matrix multiplication template, which components it combines, and how it implements optimizations. |
