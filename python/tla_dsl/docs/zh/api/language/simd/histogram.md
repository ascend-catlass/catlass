---
nav_order: 510
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/simd/histogram.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 直方图计算

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

寄存器向量上的直方图累加。

## `tla.histograms`

**源码：** [`catlass.core_api.histograms`](../../../../../catlass/core_api.py)

功能说明：

寄存器驻留的 FREQUENCY 或 ACCUMULATE 直方图。

函数原型：

```python
tla.histograms(src: VectorSSA, dst: VectorSSA, params: HistogramsParams, mask: MaskSSA | None = None) -> VectorSSA
```

参数说明：

- `src`（`VectorSSA`）：`i8` / `ui8` 源寄存器（256 lane）。必填。
- `dst`（`VectorSSA`）：`i16` / `ui16` 累加器（128 lane）。必填。在已有
  `dst` 值上累加；全新直方图须先传入 `tla.full(0, dtype=...)`。
- `params`（`HistogramsParams`）：必填。字段：
    - `mode`（`HistogramsBinType`）：取值区间 / 半区切片（`BIN0` / `BIN1`；见下表）。
    - `type`（`HistogramsType`）：`FREQUENCY` 或 `ACCUMULATE`（见下表）。
- `mask`（`MaskSSA`）：可选 lane mask；默认全真。

`HistogramsParams.mode` 取值：

| 取值 | 含义 |
|---|---|
| `BIN0` | 低半区 / CDF 切片 ``n ∈ [0, 127]`` |
| `BIN1` | 高半区 / CDF 切片（见 mode × type 表） |

`HistogramsParams.type` 取值：

| 取值 | 含义 |
|---|---|
| `FREQUENCY` | 半区间逐值计数 |
| `ACCUMULATE` | 对全 u8 做 CDF 后再切成两半 |

mode × type（仅统计被 mask 打开的 ``src`` lane；结果累加到原 ``dst``）。比较按**无符号字节**（`u8`）解释每个源元素；允许 ``i8`` 源，但按其底层字节取值（例如 ``i8(-1)`` → 255）：

| `type` \\ `mode` | `BIN0` | `BIN1` |
|---|---|---|
| `FREQUENCY` | ``dst[v] += #{src == v}``，``v ∈ [0, 127]`` | ``dst[v - 128] += #{src == v}``，``v ∈ [128, 255]`` |
| `ACCUMULATE` | ``dst[n] += #{src <= n}``，``n ∈ [0, 127]`` | ``dst[n] += #{src <= 128 + n}``，``n ∈ [0, 127]``（含低半区输入；**不是**仅 `[128, 255]`） |

约束说明：

- 须在 `@tla.kernel` 与 `tla.vec.func()` 内调用。
- ``ACCUMULATE`` 下 ``BIN1`` 是到 ``128 + n`` 的 CDF 前缀，不是高半区独占桶
  （见 mode × type 表）。

调用示例：

```python
hist_params = tla.params.HistogramsParams(
    mode=tla.params.HistogramsBinType.BIN0,
    type=tla.params.HistogramsType.ACCUMULATE,
)
with tla.vec.func(mode="simd"):
    hist_lo = tla.full(0, dtype=tla.Int16)
    hist_lo = tla.histograms(keys_u8, hist_lo, hist_params, mask=m)
```
