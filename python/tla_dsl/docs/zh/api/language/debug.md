---
nav_order: 10
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/debug.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 调试与打印

[语言参考](index.md) | [API 速查](../quick_reference.md)

在 kernel 内打印标量和 Tensor、通过异常终止 kernel、采集性能数据或跟踪指定流水线上的执行区间。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.print`](#tlaprint) | 在 kernel 内打印标量、格式化字符串、Tensor 连续前缀或 SIMD 寄存器值。 |
| [`tla.trap`](#tlatrap) | 以 trap 异常终止 AI Core：设备上核心停止、kernel 启动失败，该 kernel 的全部输出未定义。 |
| [`tla.prof_start`](#tlaprof_start) | 在当前位置启动尽力而为的设备性能采集。 |
| [`tla.prof_end`](#tlaprof_end) | 结束 `tla.prof_start()` 开启的区间。 |
| [`tla.prof_scope`](#tlaprof_scope) | 在代码块前后发出相同的 start/end 对，不移动或扩大区间。 |
| [`tla.trace_start`](#tlatrace_start) | 在指定流水线上开始一个跟踪区间。 |
| [`tla.trace_end`](#tlatrace_end) | 结束 `tla.trace_start` 开启的跟踪区间。 |

## `tla.print`

**源码：** [`catlass.core_api.print`](../../../../catlass/core_api.py)

功能说明：

在 kernel 内打印标量、格式化字符串、Tensor 连续前缀或 SIMD 寄存器值。

函数原型：

```python
tla.print(*args: object, **kwargs: object) -> None
```

参数说明：

- *`args`*（`object`）：要打印的值（可变位置参数）。必填。
- `desc`（`int | None`）：可选标签，用于区分标量区域内的 Tensor 打印记录，标签会显示在输出中。传入整数时须为编译期确定的 Python `int`，取值须在 `uint32` 范围内。

约束说明：

- 须在 `tla.cube()`／`tla.vector()` 或其中的 SIMD／SIMT `tla.vec.func` 内调用；不同线程、核和打印通道之间不保证输出顺序。
- 支持的 dtype 为 `f16`、`f32`、`i8`、`i16`、`i32`、`u8`、`u16`、`u32`。Cube 打印 GM／L1／L0C Tensor，外层 Vector 打印 GM／UB Tensor，SIMD 打印标量、寄存器和 UB Tensor，SIMT 打印线程标量和静态形状的 GM／UB Tensor。外层 Cube 和外层 Vector 打印 Tensor 时，还支持 Bool、BF16、Int64、UInt64，以及 FP8 E4M3FN、E5M2、E8M0 和 HiFloat8。
- 字符串须为 host 侧 `str`，仅含 ASCII 字符且不含 NUL 字节。格式串最多 8 个空 `{}` 字段，字段数须与参数个数一致；`{:d}`、`{0}`、`{name}` 等格式说明符、索引和名称会被拒绝。`{{`、`}}` 输出字面花括号，`%` 按字面输出。
- GM／UB Tensor 须为一维或二维；从视图起始地址连续取数，不按 stride 选取元素。调用方保证数据已就绪且这段内存可读。
- `length` 为整数，单位为元素，仅当 Tensor 形状静态且全部元素能在一次调用内打印时可省略。寄存器默认使用有效元素数，该值为动态值时使用物理容量。
- 在 L1、L0A、L0B 和 L0C 中，仅支持打印 L1 和 L0C Tensor。
- 同一个 kernel 不能同时打印 L1 和 L0C Tensor。
- L1 Tensor 须位于 Cube，最多打印 64 个元素。
  - `VectorLayout` 和 `zN`/`nZ` 的起始地址均须按 32 字节对齐。
  - `VectorLayout` 仅支持连续前缀。
  - `zN`/`nZ` 仅支持稠密前缀，且 `C0` 维度须占 32 字节。
- L0C Tensor 须位于 Cube，并使用 `L0Clayout`。
  - 视图须为 16 × 16（256 个元素），起始地址须按 32 字节对齐。
- SIMD 会安排打印取数与前后 Vector store 的顺序。SIMT 打印不代替线程同步；共享 UB 需要全线程屏障。其他数据依赖由调用方负责。
- 打印增加缓冲区、传输和设备流同步开销；性能测量前移除调用。
- 单次上限：Cube 打印 GM Tensor、外层 Vector 打印 GM／UB Tensor 时，Int64 和 UInt64 最多 131056 个元素，其他 dtype 最多 262112 个元素；SIMD 寄存器打印最多覆盖一个 256 字节寄存器；SIMD UB Tensor 打印的数据最多 1952 字节；SIMT 打印静态形状的 GM／UB Tensor，最多 262112 个元素。对齐、运行时长度、同步示例、日志容量、截断及异常恢复规则见[打印指南](../../kernel_development/evaluation/print.md)。

调用示例：

```python
# source_gm 和 source_ub 含有 64 个已就绪的 FP32 元素。
with tla.vector():
    tla.print("length={}", 64)
    tla.print(source_gm, 8)
    with tla.vec.func(mode="simd"):
        values = source_ub.load()
        tla.print(values, 4)
        tla.print(source_ub, 4)

    with tla.vec.func(mode="simt", thread_block_dim=32):
        thread, _, _ = tla.arch.thread_idx()
        if thread < 4:
            tla.print("thread={} value={}", thread, source_gm[thread])
        if thread == 0:
            tla.print(source_gm, 8)
```

---

## `tla.trap`

**源码：** [`catlass.core_api.trap`](../../../../catlass/core_api.py)

功能说明：

以 trap 异常终止 AI Core：设备上核心停止、kernel 启动失败，该 kernel 的全部输出未定义。

函数原型：

```python
tla.trap() -> None
```

参数说明：

- 无。

约束说明：

- 须在 `@tla.kernel` 函数内调用：kernel 函数体本身（未包在 `tla.cube()` / `tla.vector()` 内），或这两个区域内的标量代码（AIC / AIV 标量单元）。写在 SIMD / SIMT 的 `tla.vec.func` 内会在编译期被拒绝；`vec.func` 内的降级尚未支持，当前请把判断移到区域外。
- 仅在 kernel 必须失败时调用。`tla.trap` 无条件执行且不返回，其后的代码在运行期不可达。
- trap 之后 stream 与 context 不可恢复。应退出进程，不要复用 stream 或再次 launch。

调用示例：

```python
with tla.vector():
    divisor = src_gm[0]
    if divisor == 0:
        tla.trap()
```

---

## `tla.prof_start`

**源码：** [`catlass.core_api.prof_start`](../../../../catlass/core_api.py)

在当前位置启动尽力而为的设备性能采集。在 Ascend 950 上，通过 `msprof op` 的 `KernelScale` 指标采集。降低为原生序列：`PIPE_ALL` 屏障、设置 CTRL 位 0、`PIPE_ALL` 屏障。

函数原型：

```python
tla.prof_start() -> None
```

参数说明：

- 无。

约束说明：

每个 kernel 特化仅使用一对 start/end。调用方负责位置、执行次数和同步；不提供计时保证。

调用示例：

```python
with tla.cube():
    tla.prof_start()
    tla.mmad(acc, lhs, rhs, init_c=True)
    tla.prof_end()
```

## `tla.prof_end`

**源码：** [`catlass.core_api.prof_end`](../../../../catlass/core_api.py)

功能说明：

结束 `tla.prof_start()` 开启的区间。降低为原生序列：`PIPE_ALL` 屏障、清除 CTRL 位 0、`PIPE_ALL` 屏障。

函数原型：

```python
tla.prof_end() -> None
```

参数说明：

- 无。

约束说明：

构建 IR 时要求存在尚未结束的 start，但不证明动态配对。错误的位置可能导致编译失败或 kernel 挂起。

调用示例：

```python
with tla.cube():
    tla.prof_start()
    tla.mmad(acc, lhs, rhs, init_c=True)
    tla.prof_end()
```

## `tla.prof_scope`

**源码：** [`catlass.core_api.prof_scope`](../../../../catlass/core_api.py)

功能说明：

在代码块前后发出相同的 start/end 对，不移动或扩大区间。仅添加原生性能采集屏障；这些屏障会改变重叠关系，不保证得到隔离的计时。

函数原型：

```python
tla.prof_scope() -> _ProfScope
```

无参数。每个 kernel 特化仅使用一个区间。构建 IR 时拒绝可直接检测的嵌套或重复配对，但不证明执行次数和同步。在 Ascend 950 上验证的 Vector 位置是在标量调用方中包围完整的 `tla.vec.func` 调用；不支持的位置可能编译失败。不承诺支持 SIMT、多个区间或嵌套区间。

调用示例：

```python
with tla.vector():
    with tla.prof_scope():
        with tla.vec.func(mode="simd"):
            dst.store(tla.add(lhs.load(), rhs.load()))
```

---

## `tla.trace_start`

**源码：** [`catlass.core_api.trace_start`](../../../../catlass/core_api.py)

功能说明：

在指定流水线上开始一个跟踪区间。起始标记前后各有一个全流水线屏障。

打开 `basic_mixed.py`，找到 `basic_mixed` 函数。按下面的代码在 `with tla.cube():` 内的 `tla.mmad` 前后插入跟踪标记。

```python
tla.trace_start(tla.pipes.CUBE, 2)
tla.mmad(l0_c, l0_a, l0_b, init_c=True)
tla.trace_end(tla.pipes.CUBE, 2)
```

在 CATLASS 仓库根目录执行下面的采集命令。使用 msProf（`msprof op` / `msopprof`）采集时，启用 `PipeTimeline` 指标。采集其他算子时，换成已插入标记的脚本路径，并将 `--kernel-name` 设为该脚本中由 `@tla.kernel` 装饰的函数名。

```bash
msopprof --aic-metrics=PipeTimeline --kernel-name=basic_mixed --application="python examples/python/tla_dsl/tla/kernel/matmul/basic_mixed/basic_mixed.py"
```

采集结束后，在 `--output` 指定目录或当前目录下生成 `OPPROF_` 开头的性能数据目录，其中包含 `trace.json` 和 `visualize_data.bin`。将产物导入 MindStudio Insight 查看 Pipe 流水图，各流水线按轨道展示。采集参数、产物目录和界面说明见[msOpProf模式用户指南](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)，单算子采集的通用参数见[性能调优](../../kernel_development/evaluation/performance_tools.md)。

读取结果时按同一 `apid`、同一核和同一流水线配对起始与结束标记。Pipe 流水图基于采样实现，即使开启全部核，最终也只展示 6 个核的数据。打点数量或密度过高时可能出现打点数据丢失，可减少打点数量或密度。

CATLASS Python 仅支持 Ascend 950PR&950DT系列产品，要求 CANN `>=9.2.0`。详见[环境准备](../../dsl_development/build_guide/environment.md)。

函数原型：

```python
tla.trace_start(pipe: PipeLike | int = tla.pipes.SCALAR, apid: int | None = None) -> None
```

参数说明：

- `pipe` 在编译时从 `tla.pipes` 中选择一条流水线，不能取 `ALL`。
- `apid` 为区间 ID，须为编译时已知的 Python 整数，取值范围为 0～1023。
- `tla.trace_start(apid)` 使用 `SCALAR` 流水线，`tla.trace_start(pipe, apid)` 显式指定流水线。

约束说明：

- 两类核均支持 `SCALAR` 和 `MTE2`。Cube 还支持 `CUBE`、`MTE1` 和 `FIX`，Vector 还支持 `VECTOR` 和 `MTE3`。
- 在单核 kernel 中或在 `tla.cube()`、`tla.vector()` 区域内指定当前核不支持的流水线会导致编译报错。
- 在 MIX kernel 中，`tla.cube()` 和 `tla.vector()` 区域外仅支持 `SCALAR` 和 `MTE2`。其他流水线的跟踪标记须放在对应的核区域内。
- 复用区间 ID 前，须在同一核的同一流水线上调用 `tla.trace_end` 结束该区间。在 MIX kernel 中，落到同一核上的 kernel 外层标记和区域内标记共用区间 ID。
- 在 SIMD 和 SIMT 模式下，跟踪标记均须放在 `tla.vec.func()` 外部。

调用示例：

```python
with tla.cube():
    tla.trace_start(tla.pipes.CUBE, 2)
    tla.mmad(acc, lhs, rhs, init_c=True)
    tla.trace_end(tla.pipes.CUBE, 2)
```

---

## `tla.trace_end`

**源码：** [`catlass.core_api.trace_end`](../../../../catlass/core_api.py)

功能说明：

结束 `tla.trace_start` 开启的跟踪区间。结束标记前后各有一个全流水线屏障。

函数原型：

```python
tla.trace_end(pipe: PipeLike | int = tla.pipes.SCALAR, apid: int | None = None) -> None
```

参数说明：

- `pipe` 和 `apid` 必须与同一核上的起始标记一致。
- `tla.trace_end(apid)` 使用 `SCALAR` 流水线，`tla.trace_end(pipe, apid)` 显式指定流水线。

约束说明：

- 每条执行路径上的起始标记和结束标记都必须配对。编译器按核检查实际生成的标记顺序。
- 在 MIX kernel 中，`tla.cube()` 和 `tla.vector()` 区域外仅支持 `SCALAR` 和 `MTE2`。
- 在 SIMD 和 SIMT 模式下，跟踪标记均须放在 `tla.vec.func()` 外部。

调用示例：

```python
with tla.cube():
    tla.trace_start(0)
    tla.mmad(acc, lhs, rhs, init_c=True)
    tla.trace_end(0)
```
