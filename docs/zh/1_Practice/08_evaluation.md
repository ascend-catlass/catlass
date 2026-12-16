# CATLASS功能性能调测

CATLASS示例工程可适配大多数[CANN](https://www.hiascend.com/cann)提供的调测工具，算子开发阶段，可基于CATLASS示例工程进行初步开发调优，无需关注具体的工具适配操作，待算子基础功能、性能达到预期，再迁移到其他工程中。

下述文档介绍使用[CANN](https://www.hiascend.com/cann)已有的工具进行调试、调优的开发实践。

## 功能调试

工具介绍：

- [msDebug](./evaluation/msdebug.md)：类gdb/lldb的调试工具，完整工具说明见[msDebug用户指南](https://gitcode.com/Ascend/msdebug/blob/master/docs/zh/user_guide/msdebug_user_guide.md)。
- [ascendc_dump](./evaluation/ascendc_dump.md)：基于原生AscendC API，对关键数据打点调测，接口说明见[原生AscendC API](https://www.hiascend.com/document/redirect/CannCommunityascendcapidumptensor)。

相关实践：

- [精度分析基础](./evaluation/precision_analysis_basics.md)：精度问题定位前的基础概念与分析方法。
- [样例精度问题定位](./evaluation/precision_debug.md)：基于CATLASS样例的精度问题排查实践。

## 性能调优

工具介绍：

- [msProf&Profiling](./evaluation/performance_tools.md)：基于性能调优工具进行调优实践，完整工具说明见[msOpProf用户指南](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)和[msProf快速入门](https://gitcode.com/Ascend/msprof/blob/master/docs/zh/quick_start/msprof_quick_start.md)。
  - [单算子性能分析：msProf](./evaluation/performance_tools.md#msprof-single-operator-analysis)。
  - [整网性能分析：Profiling](./evaluation/performance_tools.md#profiling-network-analysis)。

相关实践：

- [性能瓶颈分析及优化手段](./evaluation/bottleneck_analysis_and_optimization.md)：基于已采集性能数据定位瓶颈并选择优化手段。
