# CATLASS Functional Performance Profiling and Tuning

The CATLASS sample project natively integrates with most profiling and debugging tools provided by [CANN](https://www.hiascend.com/cann). During the operator development phase, you can perform initial development and optimization directly in the CATLASS sample project without needing to configure complex tool configurations. Once the foundational functionality and performance of the operator meet your target expectations, the implementation can be migrated to other production projects.

The following sections detail development practices for debugging and tuning using existing [CANN](https://www.hiascend.com/cann) tools.

## Functional Debugging

Introduction:

- [msDebug](./evaluation/msdebug.md): A GDB/LLDB-like debugging tool, see [msDebug User Guide](https://gitcode.com/Ascend/msdebug/blob/master/docs/en/user_guide/msdebug_user_guide.md).
- [ascendc_dump](./evaluation/ascendc_dump.md): Inspects and debugs critical data points by leveraging the native AscendC API, see [native AscendC API](https://www.hiascend.com/en/document/redirect/CannCommunityascendcapidumptensor).

Related practices:

- [precision_analysis_basics](./evaluation/precision_analysis_basics.md): concepts and methods used before locating precision issues.
- [precision_debug](./evaluation/precision_debug.md): precision troubleshooting practices based on CATLASS samples.

## Performance Tuning

Introduction:

- [msProf&Profiling](./evaluation/performance_tools.md): Optimization practices driven by the performance profiling tools, see [msOpProf User Guide](https://gitcode.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md) and [msProf Quick Start](https://gitcode.com/Ascend/msprof/blob/master/docs/en/quick_start/msprof_quick_start.md).
  - [Single-operator profiling: msProf](./evaluation/performance_tools.md#single-operator-profiling-using-msprof).
  - [Whole-network profiling: Profiling](./evaluation/performance_tools.md#whole-network-profiling).

Related practices:

- [Performance Bottleneck Analysis and Optimization](./evaluation/bottleneck_analysis_and_optimization.md): locate bottlenecks from collected profile data and choose optimization methods.
